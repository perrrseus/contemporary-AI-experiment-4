"""Use original evaluate CLI; add non-invasive BERTScore phase timing only."""
from pathlib import Path
import sys,time,json,importlib,inspect,hashlib,threading,os
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'))
import evaluate
from filelock import FileLock
implementation_path=Path(__file__).resolve().parent/'decoding_implementation.json'
if implementation_path.exists():
    implementation=json.loads(implementation_path.read_text(encoding='utf-8'))
    from utils import file_sha256
    worker_source_sha256=file_sha256(Path(__file__))
    import decode_equivalent_candidate
    if file_sha256(Path(decode_equivalent_candidate.__file__))!=implementation['sha256']:
        raise RuntimeError('Approved decoder implementation hash changed')
    evaluate.generate=decode_equivalent_candidate.generate
    original_write=evaluate.write_json
    def tagged_write(path,value):
        if Path(path).name=='generation.json':
            value['decoding_implementation']=implementation
            value['evaluation_worker_sha256']=worker_source_sha256
        return original_write(path,value)
    evaluate.write_json=tagged_write
trace={'started_unix':time.time(),'synchronizations':[],'heartbeat_gaps':[],'completed_generate_calls':0}
base_generate=evaluate.generate
def counted_generate(*args,**kwargs):
    result=base_generate(*args,**kwargs)
    trace['completed_generate_calls']+=1
    return result
evaluate.generate=counted_generate
progress_key=hashlib.sha256(sys.argv[sys.argv.index('--output')+1].encode()).hexdigest()[:20]
progress_path=Path(__file__).resolve().parent/'logs'/f'progress_{progress_key}.json'
trace_stop=threading.Event()
def heartbeat():
    before=time.time()
    while not trace_stop.wait(5):
        after=time.time()
        if after-before>20:trace['heartbeat_gaps'].append({'from_unix':before,'to_unix':after,'elapsed_seconds':after-before})
        from utils import write_json
        write_json(progress_path,{'pid':os.getpid(),'updated_unix':after,'output':sys.argv[sys.argv.index('--output')+1],'completed_generate_calls':trace['completed_generate_calls'],'completed_sync_boundaries':len(trace['synchronizations'])})
        before=after
threading.Thread(target=heartbeat,daemon=True).start()
original_sync=evaluate.synchronize
def traced_sync(device):
    original_sync(device)
    trace['synchronizations'].append(time.time())
evaluate.synchronize=traced_sync
timings={'download_seconds':0,'offline':True,'note':'Phase timings exclude translation generation. get_model is CPU loading; device transfer and remaining overhead are included only in metric_seconds.'}
if '--skip-bertscore' not in sys.argv:
    module=importlib.import_module('bert_score.score')
    timings['score_defaults']={k:v.default for k,v in inspect.signature(module.score).parameters.items() if v.default is not inspect.Parameter.empty}
    for name in ['get_model','get_tokenizer','bert_cos_score_idf']:
        original=getattr(module,name)
        def wrapped(*a,_name=name,_fn=original,**kw):
            start=time.perf_counter()
            try:
                value=_fn(*a,**kw)
                if _name=='get_model':
                    timings['actual_model_config']=value.config.to_dict()
                    timings['actual_model_revision']=getattr(value.config,'_commit_hash',None)
                    timings['model_class']=type(value).__name__
                    timings['actual_encoder_layers']=len(value.encoder.layer)
                    original_to=value.to
                    def timed_to(*args,**kwargs):
                        started=time.perf_counter()
                        result=original_to(*args,**kwargs)
                        import torch
                        if next(result.parameters()).device.type=='cuda':torch.cuda.synchronize()
                        timings['model_device_transfer_seconds']=time.perf_counter()-started
                        return result
                    value.to=timed_to
                return value
            finally:timings[_name+'_seconds']=timings.get(_name+'_seconds',0)+time.perf_counter()-start
        setattr(module,name,wrapped)
try:
    output_path=Path(sys.argv[sys.argv.index('--output')+1]).resolve()
    lock_key=output_path.parent if output_path.suffix=='.json' else output_path
    lock_name=hashlib.sha256(str(lock_key).encode()).hexdigest()[:20]+'.lock'
    with FileLock(str(Path(__file__).resolve().parent/'logs'/lock_name),timeout=0):
        evaluate.main()
finally:
    trace_stop.set()
    trace['finished_unix']=time.time()
    trace_path=Path(sys.argv[sys.argv.index('--output')+1])
    if trace_path.suffix=='.json':trace_path=trace_path.parent
    if trace_path.exists():
        (trace_path/f'execution_trace_{time.strftime("%Y%m%d_%H%M%S")}.json').write_text(json.dumps(trace,indent=2),encoding='utf-8')
    if '--skip-bertscore' not in sys.argv:
        destination=Path(sys.argv[sys.argv.index('--output')+1])
        if destination.suffix=='.json':destination=destination.parent
        if destination.exists():
            timings['device']=sys.argv[sys.argv.index('--bert-device')+1] if '--bert-device' in sys.argv else 'auto'
            (destination/f'scoring_timing_{time.strftime("%Y%m%d_%H%M%S")}.json').write_text(json.dumps(timings,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
