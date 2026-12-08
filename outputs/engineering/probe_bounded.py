import pickle,types
class U(pickle.Unpickler):
 def load(self):
  try:return super().load()
  finally:
   self.persistent_load=lambda _:None
   self.memo.clear()
pm=types.ModuleType('bounded_pickle');pm.Unpickler=U;pm.load=pickle.load
exec(open('outputs/engineering/probe_memory.py',encoding='utf-8').read().split("path=Path(")[0])
path=Path('runs/transformer/lr3e-4_drop0.2_seed42/latest.pt')
vals=[]
for i in range(16):
 c=torch.load(path,map_location='cpu',weights_only=False,pickle_module=pm);del c;gc.collect();vals.append(mem())
print(vals)
Path('outputs/engineering/recovery_bounded_probe.json').write_text(json.dumps(vals))
