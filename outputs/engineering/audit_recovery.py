import sys,json,gc,ctypes,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'code'))
import torch
from checkpoint import load_checkpoint,restore_rng_state
from models import build_model
from experiment_suite import inspect_run
from utils import read_config
from sampler import StatefulBatchSampler
from data import load_prepared
torch.set_num_threads(1)
root=Path.cwd(); data=load_prepared(root/'data/processed'); out={}
def tensors(x):
 if isinstance(x,torch.Tensor): yield x
 elif isinstance(x,dict):
  for v in x.values(): yield from tensors(v)
 elif isinstance(x,(list,tuple)):
  for v in x: yield from tensors(v)
for p in (root/'runs/transformer/lr3e-4_drop0.2_seed42').glob('*.pt'):
 try:
  c=load_checkpoint(p); model=build_model(c['config']['model'],8025,6225); model.load_state_dict(c['model_state'],strict=True)
  assert c['config']==read_config(p.parent/'config.yaml');assert c['data_fingerprint']==data.fingerprint
  ts=list(tensors(c));assert all(torch.isfinite(t).all() for t in ts)
  if c['kind']=='latest':
   opt=torch.optim.Adam(model.parameters(),lr=c['config']['training']['lr']);opt.load_state_dict(c['optimizer_state'])
   assert len(opt.state)==len(list(model.parameters()))
   for param,s in opt.state.items():
    assert s['exp_avg'].shape==param.shape==s['exp_avg_sq'].shape
    assert int(s['step'])==c['global_step']
   sampler=StatefulBatchSampler(29000,64,42);sampler.load_state_dict(c['sampler_state']);restore_rng_state(c['rng_state'])
   del opt,sampler
  out[p.name]={'valid':True,'kind':c['kind'],'epoch':c.get('epoch'),'next_batch':c.get('next_batch'),'global_step':c.get('global_step'),'history_epochs':len(c.get('history',[])),'best_epoch':c['best_epoch'],'best_metric':c['best_metric'],'tensor_bytes':sum(t.numel()*t.element_size() for t in ts)}
  del ts,c,model
 except Exception as e: out[p.name]={'valid':False,'error':str(e)}
 gc.collect();print(p.name,out[p.name],flush=True)
suite=json.loads((root/'outputs/suite/suite_summary.json').read_text())
for r in suite['runs'][:3]:
 c=inspect_run(root/'runs'/r['model']/r['run_name'],read_config(root/'runs'/r['model']/r['run_name']/'config.yaml'),data.fingerprint)
 out[r['id']]={'valid':True,'status':c['status'],'best_metric':c['best_metric'],'best_epoch':c['best_epoch']};del c;gc.collect()
(root/'outputs/engineering/recovery_checkpoint_audit.json').write_text(json.dumps(out,indent=2))
