import sys,gc,ctypes,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'code'))
import torch
torch.set_num_threads(1)
class PMC(ctypes.Structure):
 _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(k,ctypes.c_size_t) for k in ['peakws','ws','peakpaged','paged','peaknonpaged','nonpaged','pagefile','peakpagefile','private']]
def mem():
 p=PMC();p.cb=ctypes.sizeof(p);ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(p),p.cb);return p.private
path=Path('runs/transformer/lr3e-4_drop0.2_seed42/latest.pt'); gc.collect();values=[mem()]
gc.disable()
for i in range(12):
 c=torch.load(path,map_location='cpu',weights_only=False);del c;values.append(mem())
collected=gc.collect();after=mem();gc.enable()
print(json.dumps({'private_bytes_without_collection':values,'after_gc':after,'objects_collected':collected}),flush=True)
Path('outputs/engineering/recovery_memory_probe.json').write_text(json.dumps({'private_bytes_without_collection':values,'after_gc':after,'objects_collected':collected},indent=2))


for mode in ['gc_each','mmap']:
 vals=[]
 for i in range(16):
  c=torch.load(path,map_location='cpu',weights_only=False,mmap=mode=='mmap');del c;gc.collect();vals.append(mem())
 print(mode,vals,flush=True)
 p=Path('outputs/engineering/recovery_memory_probe.json');r=json.loads(p.read_text());r[mode]=vals;p.write_text(json.dumps(r,indent=2))
