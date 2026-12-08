"""Read raw timing and optional audited remeasurement, never rewrite originals."""
from pathlib import Path
import json,statistics,hashlib
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def invalid_repeats(directory):
    traces=[read(p) for p in Path(directory).glob('execution_trace_*.json')]
    traces=[t for t in traces if len(t['synchronizations'])==9]
    if len(traces)!=1:raise ValueError('Expected exactly one original three-repeat generation trace')
    t=traces[0];bad=[]
    for i in range(3):
        start,end=t['synchronizations'][3+2*i:5+2*i]
        if any(g['from_unix']<end and g['to_unix']>start for g in t['heartbeat_gaps']):bad.append(i)
    return bad
def effective_metrics(directory):
    directory=Path(directory);m=read(directory/'metrics.json');bad=invalid_repeats(directory)
    if not bad:return m
    p=directory/'timing_recovery.json'
    if not p.exists():raise RuntimeError(f'Timing recovery required: {directory}, repeats {bad}')
    r=read(p)
    assert r['status']=='completed' and r['original_metrics_sha256']==sha(directory/'metrics.json')
    assert r['prediction_sha256']==m['prediction_sha256'] and r['checkpoint_sha256']==m['checkpoint_sha256']
    assert r['decoding_implementation']==m['decoding_implementation']
    assert sorted(x['repeat_index'] for x in r['replacements'])==bad
    values=list(m['generation_seconds_repeats'])
    for x in r['replacements']:
        assert x['outputs_match'] and not x['heartbeat_gaps'] and x['elapsed_seconds']>0
        values[x['repeat_index']]=x['elapsed_seconds']
    m['raw_generation_seconds_repeats']=m['generation_seconds_repeats']
    m['raw_generation_seconds']=m['generation_seconds']
    m['generation_seconds_repeats']=values;m['generation_seconds']=statistics.median(values)
    m['milliseconds_per_sentence']=m['generation_seconds']*1000/len(m['prediction_ids'])
    m['timing_recovery']={'path':str(p.resolve()),'sha256':sha(p),'replaced_indices':bad}
    return m
