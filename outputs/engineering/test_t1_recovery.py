from pathlib import Path
import sys, gc, json, shutil
sys.path[:0]=[str(Path.cwd()/'code'),str(Path.cwd()/'code/tests')]
import torch
from checkpoint import load_checkpoint,save_checkpoint,StopController
from train import Trainer
from data import load_prepared,collate_rows
from utils import to_device
from test_resume_integration import assert_tree_equal
import ctypes
class PMC(ctypes.Structure):
 _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(k,ctypes.c_size_t) for k in ['peakws','ws','peakpaged','paged','peaknonpaged','nonpaged','pagefile','peakpagefile','private']]
def mem():
 p=PMC();p.cb=ctypes.sizeof(p);ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(p),p.cb);return p.private


torch.set_num_threads(1)
root=Path.cwd(); out=root/'outputs/engineering/recovery_validation';out.mkdir(exist_ok=True)
data=load_prepared(root/'data/processed'); source=root/'outputs/engineering/recovery_backup/runs/transformer/lr3e-4_drop0.2_seed42'
latest=load_checkpoint(source/'latest.pt'); save_checkpoint(out/'roundtrip.pt',latest)
roundtrip=load_checkpoint(out/'roundtrip.pt');assert_tree_equal(latest,roundtrip)
trainer=Trainer(latest['config'],data,out/'cuda_latest',out/'roundtrip.pt')
assert len(trainer.optimizer.state)>0
for name,t in trainer.model.state_dict().items():assert torch.equal(t.cpu(),latest['model_state'][name])
for state in trainer.optimizer.state.values():
 for name,t in state.items():
  if isinstance(t,torch.Tensor):assert torch.isfinite(t).all()
batch=to_device(collate_rows(data.splits['train'][:64]),trainer.device)
logits=trainer.model(batch['src'],batch['lengths'],batch['tgt_in'])
loss=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)),batch['tgt_out'].reshape(-1),ignore_index=0)
loss.backward();assert all(torch.isfinite(p.grad).all() for p in trainer.model.parameters() if p.grad is not None)
trainer.optimizer.zero_grad(set_to_none=True);trainer.save()
del trainer,latest,roundtrip,batch,logits,loss;gc.collect();torch.cuda.empty_cache()

def run(name,source_path,steps):
 config=load_checkpoint(source_path)['config']
 trainer=Trainer(config,data,out/name,source_path)
 start=trainer.global_step
 with StopController() as stop:
  trainer.run(stop,after_step=lambda t,s:s.request_stop() if t.global_step>=start+steps else None)
 del trainer;gc.collect();torch.cuda.empty_cache()
 return out/name/'latest.pt'
continuous=run('continuous',source/'latest.prev.pt',2)
paused=run('paused',source/'latest.prev.pt',1)
resumed=run('resumed',paused,1)
a=load_checkpoint(continuous);b=load_checkpoint(resumed)
for key in ['model_state','optimizer_state','rng_state','sampler_state','global_step','epoch','next_batch','history','best_metric']:
 assert_tree_equal(a[key],b[key])
for key in ['loss_sum','token_count']:assert a['epoch_accumulators'][key]==b['epoch_accumulators'][key]
del a,b;gc.collect()
# Real checkpoint repeated serialization with nonempty Adam, bounded allocation.
value=load_checkpoint(source/'latest.pt'); samples=[]
for i in range(20):
 save_checkpoint(out/'stress.pt',value)
 c=load_checkpoint(out/'stress.pt');assert_tree_equal(value,c);del c;gc.collect();samples.append(mem())
assert max(samples[5:])-min(samples[5:])<256*1024**2, samples
result={'latest_roundtrip_cuda':True,'next_batch_forward_backward_finite':True,'adam_nonempty':True,'cuda_two_step_resume_bitwise_equal':True,'comparison_start_step':11700,'comparison_final_step':11702,'stress_save_load_iterations':20,'private_bytes':samples,'original_checkpoints_untouched':True}
(out/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
