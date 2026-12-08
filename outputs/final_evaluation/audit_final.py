"""Independent arithmetic/provenance checks; no model inference or training."""
from pathlib import Path
import sys,json,csv,math,statistics
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from data import load_prepared,detokenize,EOS
from utils import file_sha256,write_json
from evaluate import validate_protocol
from timing_records import effective_metrics
from sacrebleu.metrics import BLEU
from rouge_score.rouge_scorer import RougeScorer
import numpy as np
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def main():
    plan=read(OUT/'frozen_plan.json');data=load_prepared(ROOT/'data/processed');results=[]
    expected=data.splits['test'];rouge=RougeScorer(['rougeL'],use_stemmer=False);effective_sources=[]
    for c in plan['conditions']:
        for width in c['widths']:
            target=OUT/'predictions'/('greedy' if width==1 else 'beam')/f'{c["id"]}_b{width}'
            m=read(target/'metrics.json');g=read(target/'generation.json')
            rows=[json.loads(x) for x in (target/'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
            assert len(rows)==1000 and [r['id'] for r in rows]==plan['test_ids']==m['prediction_ids']
            assert m['prediction_sha256']==g['prediction_sha256']==file_sha256(target/'predictions.jsonl')
            assert file_sha256(c['checkpoint'])==c['checkpoint_sha256']==m['checkpoint_sha256']
            assert m['data_fingerprint']==data.fingerprint==plan['data_fingerprint']
            assert m['decoding_implementation']==read(OUT/'decoding_implementation.json')
            proto=OUT/f'protocol_seed{c["seed"]}.json';validate_protocol(read(proto),m)
            assert m['protocol_sha256']==file_sha256(proto)
            assert m['timing_repeats']==3 and len(m['generation_seconds_repeats'])==3
            assert m['batch_size']==1 and m['max_length']==plan['max_length']==80 and m['alpha']==plan['alpha']==.6
            traces=[read(p) for p in target.glob('execution_trace_*.json')]
            generation_traces=[t for t in traces if len(t['synchronizations'])==9]
            assert len(generation_traces)==1,'Missing/ambiguous three-repeat timing trace'
            tr=generation_traces[0];invalid=[]
            assert tr['completed_generate_calls']==(4005 if c['id']=='A1' and width==1 else 3005)
            for repeat in range(3):
                start,end=tr['synchronizations'][3+repeat*2:5+repeat*2]
                if any(gap['from_unix']<end and gap['to_unix']>start for gap in tr['heartbeat_gaps']):invalid.append(repeat)
            if invalid:
                recovered=effective_metrics(target)
                assert recovered['timing_recovery']['replaced_indices']==invalid
            effective_sources.append(effective_metrics(target))
            assert m['generation_seconds']==statistics.median(m['generation_seconds_repeats'])
            assert math.isclose(m['milliseconds_per_sentence'],m['generation_seconds']) # N=1000
            assert all(v>0 and math.isfinite(v) for v in m['generation_seconds_repeats'])
            for row,original in zip(rows,expected):
                assert row['id']==original['id'] and row['reference']==original['reference'] and row['source']==original['source']
                assert row['source_tokens']==original['src_tokens'] and row['reference_tokens']==original['tgt_tokens']
                ids=row['token_ids'];assert 0<len(ids)<=80 and not {0,2}.intersection(ids)
                assert row['ended']==(ids[-1]==EOS) and EOS not in ids[:-1]
                assert row['tokens']==[data.tgt_vocab.itos[t] for t in ids]
                assert row['prediction']==detokenize(data.tgt_vocab.decode(ids),'en')
                if row['attention'] is not None:
                    att=np.asarray(row['attention']);assert att.shape==(len(ids),len(original['src_ids']))
                    assert np.isfinite(att).all() and (att>=0).all() and np.allclose(att.sum(1),1,atol=1e-4)
            predictions=[r['prediction'] for r in rows];refs=[r['reference'] for r in rows]
            for n in [1,2,4]:
                metric=BLEU(tokenize='13a',lowercase=False,smooth_method='exp',effective_order=False,max_ngram_order=n)
                assert math.isclose(metric.corpus_score(predictions,[refs]).score,m[f'bleu{n}'],abs_tol=1e-10)
                assert str(metric.get_signature())+f'|max_order:{n}'==m['bleu_signatures'][f'bleu{n}']
            rv=[rouge.score(ref,hyp)['rougeL'].fmeasure for ref,hyp in zip(refs,predictions)]
            assert np.allclose(rv,m['rougeL_per_sentence'],atol=1e-12)
            assert math.isclose(sum(rv)/1000,m['rougeL'],abs_tol=1e-12)
            f1=m['bertscore_f1_per_sentence'];assert len(f1)==1000 and all(math.isfinite(v) for v in f1)
            assert math.isclose(float(np.asarray(f1,dtype=np.float32).mean()),m['bertscore_f1'],abs_tol=2e-7)
            assert m['metric_config']['bertscore_model']=='microsoft/deberta-large-mnli' and m['metric_config']['bertscore_language']=='en'
            assert m['metric_config']['bertscore_auto_layer']==18
            timings=[read(p) for p in target.glob('scoring_timing_*.json')]
            successful=[t for t in timings if 'bert_cos_score_idf_seconds' in t and 'actual_model_config' in t and t['device']==m['metric_config']['bertscore_device_override']]
            assert successful
            t=successful[-1];d=t['score_defaults'];assert d['batch_size']==64 and d['idf']==False and d['rescale_with_baseline']==False and d['num_layers'] is None
            assert t['actual_encoder_layers']==18 and t['actual_model_config']['model_type']=='deberta'
            assert t['actual_model_revision']==plan['bertscore']['revision']
            assert math.isclose(m['unfinished_fraction'],sum(not r['ended'] for r in rows)/1000)
            ratio=sum(sum(x!=EOS for x in r['token_ids']) for r in rows)/sum(len(r['reference_tokens']) for r in rows)
            assert math.isclose(ratio,m['generated_reference_length_ratio'])
            results.append({'id':c['id'],'beam_width':width,'status':'PASS','bleu_rouge_recomputed':True,'bertscore_mean_verified':True,'bert_rescored':False,'attention_checked':any(r['attention'] is not None for r in rows)})
    all_metrics=read(OUT/'metrics/test_metrics.json')
    assert all_metrics==effective_sources,'Aggregated metrics must equal verified original metrics plus recorded timing recovery'
    def csvrows(name):return list(csv.DictReader((OUT/'metrics'/name).open(encoding='utf-8-sig')))
    for row in csvrows('greedy_comparison.csv')+csvrows('beam_comparison.csv'):
        source=next(m for m in all_metrics if m['model']==row['model'] and m['seed']==int(row['seed']) and m['beam_width']==int(row['beam_width']))
        for key in ['bleu1','bleu2','bleu4','rougeL','bertscore_f1','milliseconds_per_sentence','unfinished_fraction','generated_reference_length_ratio']:
            assert float(row[key])==source[key]
        if 'relative_to_greedy' in row:
            base=next(m for m in all_metrics if m['model']==row['model'] and m['seed']==int(row['seed']) and m['beam_width']==1)
            assert math.isclose(float(row['relative_to_greedy']),source['generation_seconds']/base['generation_seconds'])
    for row in csvrows('seed_comparison.csv'):
        vals=[m[row['metric']] for m in all_metrics if m['model']==row['model'] and m['beam_width']==1]
        assert len(vals)==2 and float(row['mean'])==statistics.mean(vals) and float(row['min'])==min(vals) and float(row['max'])==max(vals)
        assert float(row['population_sd'])==statistics.pstdev(vals) and int(row['n_seeds'])==2
    suite=read(ROOT/'outputs/suite/suite_summary.json')
    curve_data=read(OUT/'metrics/training_curve_data.json')
    training_times={r['id']:r for r in csvrows('training_times.csv')}
    for run in suite['runs']:
        source=Path(run['checkpoint']).parent/'metrics.csv'
        original=list(csv.DictReader(source.open(encoding='utf-8')))
        assert curve_data[run['id']]==original
        timing=training_times[run['id']]
        assert float(timing['active_seconds'])==run['training_time_seconds']
        assert float(timing['batch_elapsed_seconds'])==sum(float(r['train_seconds']) for r in original)
        assert float(timing['validation_elapsed_seconds'])==sum(float(r['validation_seconds']) for r in original)
        assert float(timing['sleep_annotation_seconds'])==(2786.1004894 if run['id']=='T2' else 0)
    for c in plan['conditions']:
        assert c['parameters']==read(Path(c['checkpoint']).parent/'parameters.json')
    for row in csvrows('length_group_metrics.csv'):
        m=next(x for x in all_metrics if x['model']==row['model'] and x['seed']==int(row['seed']) and x['beam_width']==1)
        folder=OUT/'predictions/greedy'/f'{row["id"]}_b1'
        predictions=[json.loads(line) for line in (folder/'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
        boundaries=data.manifest['length_thresholds']
        indices=[i for i,r in enumerate(expected) if ('short' if r['src_length']<=boundaries[0] else ('medium' if r['src_length']<=boundaries[1] else 'long'))==row['group']]
        score=BLEU(tokenize='13a',lowercase=False,smooth_method='exp',effective_order=False,max_ngram_order=4).corpus_score([predictions[i]['prediction'] for i in indices],[[expected[i]['reference'] for i in indices]]).score
        assert int(row['count'])==len(indices) and math.isclose(float(row['bleu4']),score,abs_tol=1e-10)
        assert math.isclose(float(row['bertscore_f1']),sum(m['bertscore_f1_per_sentence'][i] for i in indices)/len(indices),abs_tol=1e-10)
        oov=sum(expected[i]['src_ids'].count(1) for i in indices)/sum(expected[i]['src_length'] for i in indices)
        assert math.isclose(float(row['source_token_oov_rate']),oov,abs_tol=1e-12)
    for f in plan['bertscore']['files']:assert file_sha256(f['path'])==f['sha256']
    case_rows=list(csv.DictReader((OUT/'examples/translation_cases.csv').open(encoding='utf-8-sig')))
    assert [r['id'] for r in case_rows]==plan['fixed_case_ids']
    for model_id,label in [('G1','GRU'),('A1','GRU + Attention'),('T1','Transformer')]:
        source_rows={r['id']:r for r in [json.loads(x) for x in (OUT/f'predictions/greedy/{model_id}_b1/predictions.jsonl').read_text(encoding='utf-8').splitlines()]}
        for r in case_rows:
            assert r[label]==source_rows[r['id']]['prediction']
            assert r['source']==source_rows[r['id']]['source'] and r['reference']==source_rows[r['id']]['reference']
    review=read(OUT/'examples/case_review.json');assert review['status']=='reviewed'
    assert review['analysis_markdown'] and review['findings_markdown'] and review['summary_markdown']
    heatmaps=read(OUT/'examples/attention_heatmaps.json');assert {h['role'] for h in heatmaps}=={'success','failure'}
    from analyze import attention_axes
    a1path=OUT/'predictions/greedy/A1_b1/predictions.jsonl'
    a1rows={r['id']:r for r in [json.loads(x) for x in a1path.read_text(encoding='utf-8').splitlines()]}
    for h in heatmaps:
        assert h['sample_id'] in plan['fixed_case_ids'] and h['selection_reason']
        assert h['prediction_sha256']==file_sha256(a1path)
        matrix,source,target=attention_axes(a1rows[h['sample_id']])
        assert h['shape']==list(matrix.shape) and h['source_tokens']==source and h['generated_tokens']==target
        assert file_sha256(h['output'])==h['image_sha256']
    figures=['training_curves','validation_bleu','validation_bleu_time','parameter_comparison','model_comparison','beam_comparison','length_group_comparison','attention_heatmap_success','attention_heatmap_failure']
    assert all((OUT/'visualizations'/f'{name}.png').stat().st_size>1000 for name in figures)
    protected=read(OUT/'protected_before.json');changed=[p for p,h in protected.items() if file_sha256(ROOT/p)!=h]
    assert not changed,changed
    report={'status':'PASS','conditions':results,'protected_files_checked':len(protected),'changed_protected_files':changed,'test_samples':1000,'same_test_order_reference_vocab':True,'no_test_based_selection':'frozen_plan and protocol identities checked; selection fixed before test','reference_leakage_review':'generation tensors derive only src_ids and lengths; references enter metrics after generation','bertscore_limit':'verified actual loader config, library defaults, revision, per-sentence values and mean; no redundant full rescoring'}
    write_json(OUT/'metrics/final_technical_audit.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
