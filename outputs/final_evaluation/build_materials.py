"""Build tables/plots from immutable logs and completed inference artifacts."""
from pathlib import Path
import sys,json,csv,statistics,math
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from analyze import analyze_length,read_predictions,verify_cached_pair
from utils import file_sha256,write_json
from timing_records import effective_metrics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
LABEL={'gru':'GRU','gru_attention':'GRU + Attention','transformer':'Transformer'}
COLOR={'gru':'#377eb8','gru_attention':'#e58626','transformer':'#3a9e75'}
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(fig,name):
    fig.savefig(OUT/'visualizations'/name,dpi=180,bbox_inches='tight');plt.close(fig)
def table(name,rows):
    with (OUT/'metrics'/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    for folder in ['visualizations','metrics','examples']:(OUT/folder).mkdir(exist_ok=True)
    plan=read(OUT/'frozen_plan.json');suite=read(ROOT/'outputs/suite/suite_summary.json')
    runs={r['id']:r for r in suite['runs']};curve_data={};timing=[]
    for id,r in runs.items():
        path=Path(r['checkpoint']).parent/'metrics.csv'
        rows=list(csv.DictReader(path.open(encoding='utf-8')));curve_data[id]=rows
        timing.append({'id':id,'model':r['model'],'seed':r['seed'],'epochs':len(rows),'batch_elapsed_seconds':sum(float(x['train_seconds']) for x in rows),'validation_elapsed_seconds':sum(float(x['validation_seconds']) for x in rows),'active_seconds':r['training_time_seconds'],'sleep_annotation_seconds':2786.1004894 if id=='T2' else 0,'sleep_source':'T2_post_training_diagnosis.md' if id=='T2' else 'not independently excluded'})
    table('training_times.csv',timing)
    write_json(OUT/'metrics/training_curve_data.json',curve_data)
    chosen=['G1','A1','T1']
    fig,axes=plt.subplots(1,3,figsize=(13,3.6),constrained_layout=True)
    for ax,id in zip(axes,chosen):
        rows=curve_data[id];x=[int(r['epoch']) for r in rows]
        ax.plot(x,[float(r['train_loss']) for r in rows],label='Train CE')
        ax.plot(x,[float(r['validation_loss']) for r in rows],label='Validation CE')
        ax.set(title=LABEL[runs[id]['model']],xlabel='Epoch',ylabel='Token cross entropy');ax.legend();ax.grid(alpha=.2)
    save(fig,'training_curves.png')
    fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
    for id in ['G1','G4','A1','A2','T1','T4']:
        r=runs[id];rows=curve_data[id]
        ax.plot([int(x['epoch']) for x in rows],[float(x['validation_bleu4']) for x in rows],color=COLOR[r['model']],linestyle='-' if r['seed']==42 else '--',label=f'{LABEL[r["model"]]} seed {r["seed"]}')
    ax.set(xlabel='Epoch',ylabel='Validation corpus BLEU-4 (0-100)');ax.legend(fontsize=8);ax.grid(alpha=.2);save(fig,'validation_bleu.png')
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for id in chosen:
        rows=curve_data[id];cum=[];v=0
        for r in rows:v+=float(r['train_seconds']);cum.append(v/60)
        ys=[float(r['validation_bleu4']) for r in rows];label=LABEL[runs[id]['model']]
        axes[0].plot(cum,ys,label=label);axes[1].plot([float(r['cumulative_seconds'])/60 for r in rows],ys,label=label)
    for ax in axes:ax.set_ylabel('Validation BLEU-4');ax.grid(alpha=.2);ax.legend()
    axes[0].set_xlabel('Accumulated batch elapsed time (min; excludes validation)')
    axes[1].set_xlabel('Accumulated active time (min; includes validation)')
    save(fig,'validation_bleu_time.png')
    fig,ax=plt.subplots(figsize=(6,4),constrained_layout=True)
    cs=[c for c in plan['conditions'] if c['seed']==42]
    ax.bar([LABEL[c['model']] for c in cs],[c['parameters']['total']/1e6 for c in cs],color=[COLOR[c['model']] for c in cs]);ax.set_ylabel('Trainable parameters (millions)');save(fig,'parameter_comparison.png')
    if '--training-only' in sys.argv:return
    allrows=[];full=[];groups=[];cases={};provenance=[]
    for c in plan['conditions']:
        for width in c['widths']:
            directory=OUT/'predictions'/('greedy' if width==1 else 'beam')/f'{c["id"]}_b{width}'
            m=effective_metrics(directory);rows=read_predictions(directory/'predictions.jsonl');verify_cached_pair(directory/'predictions.jsonl',rows,m)
            assert m['complete_five_metrics'] and m['timing_repeats']==3 and len(rows)==1000
            assert m['checkpoint_sha256']==c['checkpoint_sha256'] and m['seed']==c['seed']
            assert m['prediction_ids']==plan['test_ids'] and m['max_length']==80 and m['alpha']==.6
            for row in rows:assert not {0,2}.intersection(row['token_ids'])
            keys=['model','seed','beam_width','bleu1','bleu2','bleu4','rougeL','bertscore_f1','milliseconds_per_sentence','generated_reference_length_ratio','unfinished_fraction']
            with (directory/'prediction_text.csv').open('w',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['id','source','reference','generated_token_text','detokenized_prediction','ended'])
                writer.writeheader()
                for r in rows:writer.writerow({'id':r['id'],'source':r['source'],'reference':r['reference'],'generated_token_text':' '.join(r['tokens']),'detokenized_prediction':r['prediction'],'ended':r['ended']})
            allrows.append({'id':c['id'],**{k:m[k] for k in keys}});full.append(m)
            provenance.append({'metrics':str(directory/'metrics.json'),'sha256':file_sha256(directory/'metrics.json'),'timing_recovery':m.get('timing_recovery')})
            if width==1:
                group=analyze_length(directory/'predictions.jsonl',directory/'metrics.json',ROOT/'data/processed',OUT/'metrics'/f'length_{c["id"]}.json')
                for name,g in group['groups'].items():groups.append({'id':c['id'],'model':c['model'],'seed':c['seed'],'group':name,**{k:g[k] for k in ['count','bleu4','bertscore_f1','source_token_oov_rate']}})
                if c['seed']==42:cases[c['model']]={r['id']:r for r in rows}
    write_json(OUT/'metrics/test_metrics.json',full);write_json(OUT/'metrics/result_provenance.json',provenance)
    greedy=[r for r in allrows if r['beam_width']==1];table('greedy_comparison.csv',greedy)
    seedrows=[]
    for model in LABEL:
        paired=[r for r in greedy if r['model']==model]
        for metric in ['bleu1','bleu2','bleu4','rougeL','bertscore_f1']:
            vals=[r[metric] for r in paired];seedrows.append({'model':model,'metric':metric,'mean':statistics.mean(vals),'min':min(vals),'max':max(vals),'population_sd':statistics.pstdev(vals),'n_seeds':2})
    table('seed_comparison.csv',seedrows)
    beam=[r for r in allrows if r['seed']==42]
    for r in beam:r['relative_to_greedy']=r['milliseconds_per_sentence']/next(g['milliseconds_per_sentence'] for g in greedy if g['model']==r['model'] and g['seed']==42)
    table('beam_comparison.csv',beam);table('length_group_metrics.csv',groups)
    examples=[]
    for id in plan['fixed_case_ids']:
        r=cases['gru'][id]
        examples.append({'id':id,'source':r['source'],'reference':r['reference'],**{LABEL[m]:cases[m][id]['prediction'] for m in LABEL},'selection':'pre-frozen uniform sample seed42; 30 of 1000','assessment':'pending qualitative review'})
    with (OUT/'examples/translation_cases.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(examples[0]));w.writeheader();w.writerows(examples)
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for ax,metric in zip(axes,['bleu4','bertscore_f1']):
        for i,model in enumerate(LABEL):
            vs=[r[metric] for r in greedy if r['model']==model]
            ax.bar(i,statistics.mean(vs),color=COLOR[model],alpha=.75)
            ax.scatter([i-.08,i+.08],vs,c='black',s=20,zorder=3)
        ax.set_xticks(range(3),list(LABEL.values()));ax.set_ylabel(metric);ax.set_title('Two-seed mean; dots are individual seeds')
    save(fig,'model_comparison.png')
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for model in LABEL:
        rs=sorted([r for r in beam if r['model']==model],key=lambda r:r['beam_width'])
        for ax,key in zip(axes,['bleu4','bertscore_f1','milliseconds_per_sentence']):
            ax.plot([r['beam_width'] for r in rs],[r[key] for r in rs],marker='o',label=LABEL[model],color=COLOR[model]);ax.set(xlabel='Beam width (1 = Greedy)',ylabel=key);ax.set_xticks([1,3,5]);ax.grid(alpha=.2)
    axes[0].legend();save(fig,'beam_comparison.png')
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for model in ['gru','gru_attention']:
        for ax,key in zip(axes,['bleu4','bertscore_f1']):
            ax.plot(['short','medium','long'],[next(r[key] for r in groups if r['model']==model and r['seed']==42 and r['group']==g) for g in ['short','medium','long']],marker='o',label=LABEL[model],color=COLOR[model]);ax.set_ylabel(key);ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Seed 42; fixed training thresholds: short <=10, medium <=14, long >14')
    save(fig,'length_group_comparison.png')
    print('Built tables and figures; qualitative review and final audit still required.',flush=True)
if __name__=='__main__':main()
