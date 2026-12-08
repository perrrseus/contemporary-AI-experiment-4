"""CPU-only validation of a proposed exact beam bound; does not adopt it."""
from pathlib import Path
import sys,os,json,time,random,math
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(ROOT/'code'))
import torch
torch.set_num_threads(1)
import decode
import decode_equivalent_candidate as candidate
from checkpoint import load_checkpoint
from data import load_prepared
from models import build_model
from utils import write_json,file_sha256

if '--unit-tests' in sys.argv:
    import pytest
    decode.generate=candidate.generate
    raise SystemExit(pytest.main(['-q','-p','no:cacheprovider',str(ROOT/'code/tests/test_decode.py'),'--junitxml='+str(OUT/'logs/equivalent_candidate_pytest.xml')]))

plan=json.loads((OUT/'frozen_plan.json').read_text(encoding='utf-8'))
data=load_prepared(ROOT/'data/processed')
validation=data.splits['validation']
positions=sorted(set([0,42,min(range(len(validation)),key=lambda i:validation[i]['src_length']),max(range(len(validation)),key=lambda i:validation[i]['src_length'])]))
report={'status':'running','adopted':False,'device':'cpu','torch_threads':1,'candidate_sha256':file_sha256(OUT/'decode_equivalent_candidate.py'),'original_sha256':file_sha256(ROOT/'code/decode.py'),'sample_ids':[validation[i]['id'] for i in positions],'selection':'fixed indices 0/42 plus shortest/longest source in validation, before inspecting outputs','checks':[]}
write_json(OUT/'metrics/equivalent_candidate_validation.json',report)
for c in plan['conditions']:
    saved=load_checkpoint(c['checkpoint'],map_location='cpu')
    model=build_model(saved['config']['model'],len(data.src_vocab),len(data.tgt_vocab));model.load_state_dict(saved['model_state']);model.eval()
    del saved
    original_step=model.decode_step
    calls=[0]
    def count_step(*a,**kw):calls[0]+=1;return original_step(*a,**kw)
    model.decode_step=count_step
    for pos in positions:
        row=validation[pos];src=torch.tensor([row['src_ids']]);lengths=torch.tensor([len(row['src_ids'])])
        for width in [1,3,5]:
            results=[];durations=[];counts=[]
            for fn in [decode.generate,candidate.generate]:
                calls[0]=0;t=time.perf_counter()
                results.append(fn(model,src,lengths,beam_width=width,max_length=80,alpha=.6,return_attention=True))
                durations.append(time.perf_counter()-t);counts.append(calls[0])
            a,b=results
            assert (a.tokens,a.ended,a.score,a.log_probability)==(b.tokens,b.ended,b.score,b.log_probability),(c['id'],pos,width)
            assert (a.attention is None)==(b.attention is None)
            if a.attention is not None:
                assert len(a.attention)==len(b.attention) and all(torch.equal(x,y) for x,y in zip(a.attention,b.attention))
            rec={'id':c['id'],'sample_id':row['id'],'beam_width':width,'equal':True,'original_steps':counts[0],'candidate_steps':counts[1],'original_cpu_seconds':durations[0],'candidate_cpu_seconds':durations[1]}
            report['checks'].append(rec)
            write_json(OUT/'metrics/equivalent_candidate_validation.json',report)
            print(json.dumps(rec),flush=True)
    del model
report['status']='PASS';report['all_exact']=True
report['original_steps']=sum(r['original_steps'] for r in report['checks']);report['candidate_steps']=sum(r['candidate_steps'] for r in report['checks'])
write_json(OUT/'metrics/equivalent_candidate_validation.json',report)
print('PASS',len(report['checks']),flush=True)
