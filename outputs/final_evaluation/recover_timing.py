"""Remeasure only sleep-contaminated repeats after the main queue exits."""
from pathlib import Path
import sys,os,json,time,threading,gc
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from filelock import FileLock
from timing_records import read,sha,invalid_repeats,effective_metrics
from utils import write_json,synchronize
from checkpoint import load_checkpoint
from data import load_prepared
from models import build_model
import decode_equivalent_candidate as decoder
import torch

def main():
    with FileLock(str(OUT/'evaluation.lock'),timeout=0):
        plan=read(OUT/'frozen_plan.json');implementation=read(OUT/'decoding_implementation.json')
        assert sha(Path(decoder.__file__))==implementation['sha256']
        assert torch.get_num_threads()==read(OUT/'runtime_manifest.json')['torch_threads']
        for c in plan['conditions']:
            for width in c['widths']:
                directory=OUT/'predictions'/('greedy' if width==1 else 'beam')/f'{c["id"]}_b{width}'
                m=read(directory/'metrics.json');bad=invalid_repeats(directory)
                if not bad:continue
                destination=directory/'timing_recovery.json'
                recovery=read(destination) if destination.exists() else {'status':'running','original_metrics_sha256':sha(directory/'metrics.json'),'prediction_sha256':m['prediction_sha256'],'checkpoint_sha256':m['checkpoint_sha256'],'decoding_implementation':implementation,'script_sha256':sha(Path(__file__)),'replacements':[],'scope':'Same complete test split, batch1, CUDA, same decoder and 5-sentence warmup; only invalid repeats replaced. Scores and original files retained.'}
                assert recovery['original_metrics_sha256']==sha(directory/'metrics.json')
                done={r['repeat_index'] for r in recovery['replacements']}
                if set(bad)==done:
                    recovery['status']='completed';write_json(destination,recovery)
                    effective_metrics(directory);continue
                print('TIMING_RECOVERY',c['id'],width,'invalid',bad,'completed',sorted(done),flush=True)
                saved=load_checkpoint(c['checkpoint'],map_location='cpu');assert sha(c['checkpoint'])==c['checkpoint_sha256']
                prepared=load_prepared(ROOT/'data/processed');assert prepared.fingerprint==m['data_fingerprint']
                predictions=[json.loads(x) for x in (directory/'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
                assert sha(directory/'predictions.jsonl')==m['prediction_sha256']
                torch.manual_seed(c['seed']);device=torch.device('cuda')
                model=build_model(saved['config']['model'],len(prepared.src_vocab),len(prepared.tgt_vocab)).to(device)
                model.load_state_dict(saved['model_state'],strict=True);model.eval();del saved
                tensors=[(torch.tensor([r['src_ids']],device=device),torch.tensor([len(r['src_ids'])],device=device)) for r in prepared.splits['test']]
                for src,lengths in tensors[:5]:decoder.generate(model,src,lengths,beam_width=width,max_length=80,alpha=.6)
                synchronize(device)
                for index in bad:
                    if index in done:continue
                    stop=threading.Event();gaps=[];last=[time.time()]
                    def heartbeat():
                        while not stop.wait(5):
                            now=time.time()
                            if now-last[0]>20:gaps.append({'from_unix':last[0],'to_unix':now})
                            last[0]=now
                    thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
                    synchronize(device);start_wall=time.time();started=time.perf_counter()
                    generated=[decoder.generate(model,src,lengths,beam_width=width,max_length=80,alpha=.6,return_attention=False) for src,lengths in tensors]
                    synchronize(device);elapsed=time.perf_counter()-started;end_wall=time.time()
                    stop.set();thread.join()
                    if end_wall-last[0]>20:gaps.append({'from_unix':last[0],'to_unix':end_wall})
                    assert not gaps,'Recovery itself interrupted; keep raw artifacts and retry this repeat'
                    assert len(generated)==len(predictions)==1000
                    assert all(x.tokens==r['token_ids'] and x.ended==r['ended'] for x,r in zip(generated,predictions))
                    recovery['replacements'].append({'repeat_index':index,'elapsed_seconds':elapsed,'start_unix':start_wall,'end_unix':end_wall,'heartbeat_gaps':gaps,'outputs_match':True})
                    write_json(destination,recovery)
                    print('REPLACED',c['id'],width,index,elapsed,flush=True)
                recovery['status']='completed';write_json(destination,recovery);effective_metrics(directory)
                del generated,model,tensors;gc.collect();torch.cuda.empty_cache()
        print('All formal timing repeats verified/recovered.',flush=True)
if __name__=='__main__':main()
