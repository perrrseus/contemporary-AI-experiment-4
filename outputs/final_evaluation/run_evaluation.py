"""Frozen, resumable inference-only queue using the original evaluation entry point."""
from pathlib import Path
import os, sys, json, time, subprocess, traceback, hashlib, random
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
os.environ.update(HF_HOME=str(ROOT/'.cache/huggingface'),HF_HUB_CACHE=str(ROOT/'.cache/huggingface/hub'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',USE_TF='0',USE_FLAX='0',PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8')
from utils import file_sha256, write_json
from filelock import FileLock

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def event(**kw):
    row={'time':time.strftime('%Y-%m-%dT%H:%M:%S%z'),**kw}
    with (OUT/'logs/events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    write_json(OUT/'status.json',row)
    print(json.dumps(row,ensure_ascii=False),flush=True)

def prepare():
    from checkpoint import load_checkpoint
    from data import load_prepared
    from models import build_model,parameter_counts
    import torch
    torch.set_num_threads(1)
    protected=read(ROOT/'outputs/engineering/final_acceptance_protected_before.json')
    changed=[p for p,h in protected.items() if file_sha256(ROOT/p)!=h]
    if changed: raise RuntimeError(f'Protected files changed: {changed}')
    write_json(OUT/'protected_before.json',protected)
    suite=read(ROOT/'outputs/suite/suite_summary.json')
    assert suite['status']=='completed' and all(r['status'] in ('completed','early_stopped') for r in suite['runs'])
    runs={r['id']:r for r in suite['runs']}
    assert max((runs[k] for k in ['G1','G2','G3']),key=lambda r:r['best_validation_bleu4'])['id']=='G1'
    assert max((runs[k] for k in ['T1','T2','T3']),key=lambda r:r['best_validation_bleu4'])['id']=='T1'
    data=load_prepared(ROOT/'data/processed')
    conditions=[]
    for id in ['G1','A1','T1','G4','A2','T4']:
        r=runs[id]; p=Path(r['checkpoint']); c=load_checkpoint(p,map_location='cpu')
        assert c['kind']=='best' and c['config']==r['config'] and c['data_fingerprint']==data.fingerprint
        seed=c['config']['training']['seed']; assert seed==(42 if id.endswith('1') else 2026)
        model=build_model(c['config']['model'],len(data.src_vocab),len(data.tgt_vocab));model.load_state_dict(c['model_state'],strict=True)
        conditions.append({'id':id,'model':c['config']['model']['type'],'seed':seed,'checkpoint':str(p),'checkpoint_sha256':file_sha256(p),'config':c['config'],'parameters':parameter_counts(model),'widths':[1,3,5] if seed==42 else [1]})
        del model,c
    bm=read(ROOT/'outputs/engineering/bertscore_manifest.json')
    assert Path(bm['main_ref']).read_text().strip()==bm['revision']
    for f in bm['files']:
        assert file_sha256(f['path'])==f['sha256'],f['name']
    plan={'conditions':conditions,'data_fingerprint':data.fingerprint,'test_count':len(data.splits['test']),'test_ids':[r['id'] for r in data.splits['test']],'max_length':80,'alpha':0.6,'test_timing_repeats':3,'warmup_sentences':5,'bertscore':bm,'fixed_case_ids':[f'test:{i}' for i in sorted(random.Random(42).sample(range(1000),30))],'selection':'seed42 validation winner G1/T1; A1; paired G4/T4/A2; never select on test','training_authorized':False}
    if (OUT/'frozen_plan.json').exists():
        assert read(OUT/'frozen_plan.json')==plan,'Frozen plan changed'
    else: write_json(OUT/'frozen_plan.json',plan)
    return plan

def child(args,label):
    if args[0]=='code/evaluate.py':args[0]=str(OUT/'evaluation_worker.py')
    stamp=time.strftime('%Y%m%d_%H%M%S')
    log=OUT/'logs'/f'{label}_{stamp}.log'
    event(status='running',task=label,command=[sys.executable,*args],log=str(log))
    with log.open('w',encoding='utf-8') as f:
        result=subprocess.run([sys.executable,'-u',*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,env=os.environ.copy())
    if result.returncode:
        event(status='failed_attempt',task=label,returncode=result.returncode,log=str(log))
    return result.returncode,log

def condition(c,split,width,protocol=None):
    label=f'{split}_{c["id"]}_b{width}'
    target=OUT/('validation' if split=='validation' else 'predictions')/('greedy' if width==1 else 'beam')/f'{c["id"]}_b{width}'
    metric=target/'metrics.json'
    if metric.exists():
        m=read(metric)
        assert m['checkpoint_sha256']==c['checkpoint_sha256'] and m['split']==split and m['beam_width']==width
        assert file_sha256(target/'predictions.jsonl')==m['prediction_sha256']
        assert m['prediction_ids']==[f'{split}:{i}' for i in range(1014 if split=='validation' else 1000)]
        assert split!='test' or m['complete_five_metrics']
        if split=='test':assert m['decoding_implementation']==read(OUT/'decoding_implementation.json')
        event(status='skipped_complete',task=label)
        return metric
    if target.exists():
        if not (target/'generation.json').exists():raise RuntimeError(f'Incomplete output requires inspection: {target}')
        args=['code/evaluate.py','score','--predictions',str(target/'predictions.jsonl'),'--metadata',str(target/'generation.json'),'--output',str(metric)]
    else:
        args=['code/evaluate.py','run','--checkpoint',c['checkpoint'],'--split',split,'--beam-width',str(width),'--timing-repeats','3' if split=='test' else '1','--device','cuda','--output',str(target)]
        if protocol:args+=['--protocol',str(protocol)]
        if split=='test' and c['id']=='A1' and width==1:args+=['--attention']
    args+=['--skip-bertscore'] if split=='validation' else ['--bert-device','cuda']
    rc,log=child(args,label)
    if rc and split=='test' and (target/'generation.json').exists():
        error=log.read_text(encoding='utf-8',errors='replace')
        if 'out of memory' in error.lower():
            args=['code/evaluate.py','score','--predictions',str(target/'predictions.jsonl'),'--metadata',str(target/'generation.json'),'--output',str(metric),'--bert-device','cpu']
            rc,log=child(args,label+'_cpu_score_retry')
    if rc:raise RuntimeError(f'{label} failed; preserved output and log {log}')
    event(status='completed_condition',task=label,metrics=str(metric))
    return metric

def main():
    (OUT/'logs').mkdir(parents=True,exist_ok=True)
    with FileLock(str(OUT/'evaluation.lock'),timeout=0):
        try:
            plan=prepare();event(status='prepared',conditions=12)
            if '--prepare-only' in sys.argv:return
            from evaluate import freeze_protocol
            protocols={}
            for seed in [42,2026]:
                paths=[]
                for c in plan['conditions']:
                    if c['seed']==seed:
                        for width in c['widths']:paths.append(condition(c,'validation',width))
                path=OUT/f'protocol_seed{seed}.json'
                if not path.exists():freeze_protocol(paths,path,greedy_replication=(seed==2026))
                else:
                    for e in read(path)['validation_evidence']:assert file_sha256(e['path'])==e['sha256']
                protocols[seed]=path
            for c in plan['conditions']:
                for width in c['widths']:condition(c,'test',width,protocols[c['seed']])
            event(status='all_evaluations_completed',conditions=12)
        except BaseException:
            event(status='stopped_with_error',traceback=traceback.format_exc());raise
if __name__=='__main__':main()
