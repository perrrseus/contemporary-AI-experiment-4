"""Render the final evidence report only after numerical and qualitative audits."""
from pathlib import Path
import csv,json,datetime
OUT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def rows(name):return list(csv.DictReader((OUT/'metrics'/name).open(encoding='utf-8-sig')))
def mdtable(data,columns):
    lines=['| '+' | '.join(label for key,label in columns)+' |','|'+'|'.join('---' for _ in columns)+'|']
    for row in data:
        cells=[]
        for key,label in columns:
            v=row[key]
            if isinstance(v,float):v=f'{v:.6f}'
            cells.append(str(v).replace('|','\\|').replace('\n',' '))
        lines.append('| '+' | '.join(cells)+' |')
    return '\n'.join(lines)
def main():
    audit=read(OUT/'metrics/final_technical_audit.json');assert audit['status']=='PASS' and len(audit['conditions'])==12
    review=read(OUT/'examples/case_review.json');assert review['status']=='reviewed'
    plan=read(OUT/'frozen_plan.json');runtime=read(OUT/'runtime_manifest.json');ds=read(OUT/'metrics/dataset_summary.json')
    greedy=rows('greedy_comparison.csv');beam=rows('beam_comparison.csv');seeds=rows('seed_comparison.csv');groups=rows('length_group_metrics.csv');train=rows('training_times.csv')
    for dataset in [greedy,beam,seeds,groups,train]:
        for r in dataset:
            for k,v in list(r.items()):
                try:r[k]=float(v) if '.' in v or 'e-' in v else int(v)
                except (ValueError,TypeError):pass
    allm=read(OUT/'metrics/test_metrics.json')
    sleep_events=[read(p) for p in sorted((OUT/'logs').glob('sleep_*.json'))]
    sleep_text='\n\n'.join(f"{e['stage']}：睡眠UTC {e['sleep_utc']}，恢复UTC {e['wake_utc']}，持续{e['duration_seconds']:.2f}秒。证据：{e['source']}。" for e in sleep_events)
    recovery_rows=[{'model':m['model'],'seed':m['seed'],'width':m['beam_width'],'raw':str(m['raw_generation_seconds_repeats']),'effective':str(m['generation_seconds_repeats']),'indices':str(m['timing_recovery']['replaced_indices'])} for m in allm if 'timing_recovery' in m]
    recovery_text=mdtable(recovery_rows,[('model','模型'),('seed','Seed'),('width','Beam'),('raw','原始三次秒数'),('effective','有效三次秒数'),('indices','补测序号（从0起）')]) if recovery_rows else '正式测试未发现需补测的计时中断。'
    scoring_devices=sorted({m['metric_config']['bertscore_device_override'] for m in allm})
    five=[('bleu1','BLEU-1'),('bleu2','BLEU-2'),('bleu4','BLEU-4'),('rougeL','ROUGE-L'),('bertscore_f1','BERTScore F1')]
    text=['# P4 最终测试集评价与报告素材',f'生成时间：{datetime.datetime.now().astimezone().isoformat(timespec="seconds")}。',
    '**范围：只使用已完成训练的六个验证集选定 checkpoint，完成12个预先声明的正式测试条件；没有训练、续训、微调或优化器更新。没有修改报告模板或生成最终PDF。**',
    '## 1. 冻结与数据身份',
    'seed42代表模型固定为G1、A1、T1；对应第二种子为G4、A2、T4。模型身份和种子从checkpoint元数据确认，测试集成绩不参与选择。验证集的九条件协议和第二种子三条件协议先完成，再执行测试。',
    mdtable([{'id':c['id'],'model':c['model'],'seed':c['seed'],'parameters':c['parameters']['total'],'path':c['checkpoint'],'sha':c['checkpoint_sha256']} for c in plan['conditions']],[('id','ID'),('model','模型'),('seed','Seed'),('parameters','参数量'),('path','Checkpoint'),('sha','SHA256')]),
    f'Multi30k原始test：{ds["count"]}句，保持test:0至test:999顺序，指纹 `{ds["fingerprint"]}`，revision `{ds["revision"]}`。源/目标词表{ds["source_vocab_size"]}/{ds["target_vocab_size"]}，只从训练集建词表。源token OOV={ds["source_statistics"]["oov_rate"]:.6%}，目标token OOV={ds["target_statistics"]["oov_rate"]:.6%}；参考英文保持原词，不经UNK替换。',
    '## 2. 五指标与推理计时口径',
    'BLEU-1/2/4分别为SacreBLEU语料级累计1/2/4阶：tokenize=13a、lowercase=False、smooth_method=exp、effective_order=False，单位0–100。ROUGE-L使用RougeScorer(["rougeL"],use_stemmer=False)，逐句F1后算术平均；不是ROUGE-Lsum。ROUGE-L为0–1 F1；BERTScore报告未乘100、未重标定的原始F1。',
    'BERTScore固定microsoft/deberta-large-mnli、lang=en、F1.mean().item()，其余评分参数默认：batch64、idf=False、rescale_with_baseline=False、use_fast_tokenizer=False，默认自动选择18层。实际加载revision、config、层数、设备和默认参数由每个scoring_timing文件记录。已离线校验缓存，下载耗时为0；模型加载、设备搬运和评分属于独立metric_seconds，不计入翻译推理时间。',
    '所有生成从BOS开始，禁PAD/BOS、允许UNK，遇EOS停止，长度上限80不依赖参考译文。长度归一化为sum(logp)/((5+L)/6)^0.6，L含EOS、不含BOS。生成/参考长度比另按内容token计算，两端均不含BOS/EOS/PAD。',
    '正式测速batch1，5句预热，完整1000句测试集重复3次，GPU前后同步，报告总耗时中位数/1000。分词、张量准备、模型加载、指标计算和Attention额外导出均排除。所有正式条件统一使用用户批准的等价上界提前停止副本；模型、宽度、长度惩罚均不变，旧解码文件保持原样。证明与验证见BEAM_EQUIVALENCE_REVIEW.md，实际实现SHA见decoding_implementation.json。',
    f'运行环境：{runtime["gpu"]}；PyTorch {runtime["torch"]}，CUDA {runtime["cuda_runtime"]}。实际BERTScore评分设备集合：{scoring_devices}，逐条件设备见metrics.json。评分库版本：`{json.dumps(runtime["versions"],ensure_ascii=False)}`。',
    '完整SacreBLEU signatures：\n\n'+ '\n\n'.join('`'+s+'`' for s in allm[0]['bleu_signatures'].values()),
    '## 3. 六个Greedy条件',mdtable(greedy,[('id','ID'),('model','模型'),('seed','Seed')]+five+[('milliseconds_per_sentence','毫秒/句'),('unfinished_fraction','未EOS比例')]),
    '## 4. 两种子均值与范围',
    '两个种子使用同一份test，并非两个独立测试集。以下仅描述初始化/训练随机性带来的两次观测，不作显著性结论，也不按测试表现重新挑选种子。',
    mdtable(seeds,[('model','模型'),('metric','指标'),('mean','均值'),('min','最小'),('max','最大'),('population_sd','总体SD')]),
    '## 5. Beam Search质量与时间',mdtable(beam,[('model','模型'),('beam_width','宽度')]+five+[('milliseconds_per_sentence','毫秒/句'),('relative_to_greedy','相对Greedy倍数'),('generated_reference_length_ratio','长度比'),('unfinished_fraction','未EOS比例')]),
    'Greedy即宽度1。倍率使用各模型自身Greedy作分母；全部seed42条件使用同一份该模型best.pt。',
    '## 6. 句长分组',
    '边界仅由训练源token长度的三分位点确定：short≤10，10<medium≤14，long>14。测试时不重选边界。组内BLEU是重新计算的语料BLEU，BERTScore是组内逐句F1平均，OOV按组内未知源token总数/源token总数计算。',
    mdtable([r for r in groups if r['model'] in ['gru','gru_attention']],[('model','模型'),('seed','Seed'),('group','组'),('count','N'),('source_token_oov_rate','源OOV'),('bleu4','BLEU-4'),('bertscore_f1','BERTScore')]),
    '## 7. 训练耗时和曲线',mdtable(train,[('id','ID'),('epochs','轮数'),('batch_elapsed_seconds','Batch elapsed秒'),('validation_elapsed_seconds','验证秒'),('active_seconds','累计活动秒'),('sleep_annotation_seconds','历史睡眠注释秒')]),
    'Batch elapsed含数据整理/传输/前后向/更新/同步，并非纯GPU kernel时间；active含已记录的验证和工程开销，亦不等于首启至结束的全部日历时间。T2原始batch计时含约2786.10秒睡眠，表中保留原值并单独标注，绝不将该停顿解释为计算开销。代表曲线选G1/A1/T1，不混用T2污染时间。',
    '## 8. 固定翻译案例和Attention',
    '检查集合在查看测试预测前用Random(42)固定抽取30句，保留原始顺序；全部译文在examples/translation_cases.csv。下列展示样例从该集合选取，记录具体理由及失败类型，不代表整体错误率。Attention来自A1真实自回归生成，展示源BOS/EOS与实际生成EOS，不含PAD；权重仅展示模型行为，不作因果解释。',
    review['analysis_markdown'],
    '## 9. 三个核心发现与报告摘要',review['findings_markdown'],
    '## 10. 图表与原始文件索引',
    '\n\n'.join(f'![{p.stem}](visualizations/{p.name})' for p in sorted((OUT/'visualizations').glob('*.png'))),
    '预测原文件：predictions/greedy 与 predictions/beam 下各条件 predictions.jsonl；tokens/token_ids保留原始生成token，prediction为Moses反分词文本，prediction_text.csv并列展示。generation.json保存原始重复计时和输入/权重/protocol哈希，metrics.json保存五指标、逐句值和版本。metrics/test_metrics.json、CSV为整理后的汇总，result_provenance.json指向原始指标文件。',
    '## 11. 独立技术核验及异常',
    f'final_technical_audit.json为PASS：12条件均核对1000句顺序/参考/词表，独立重算语料BLEU和逐句ROUGE，核验BERTScore实际backbone、版本、默认参数、逐句F1与均值，检查协议和checkpoint身份；{audit["protected_files_checked"]}个原有受保护文件无变化。BERTScore没有重复跑完整评分，核验范围是实际调用证据及结果聚合。生成仅接收源token与长度，参考文本在生成后进入评分。',
    sleep_text,
    '旧验证G1 Beam3随后按用户批准停止并采用等价优化重新执行，其睡眠时间不进入正式测试表。正式测试通过独立心跳与同步边界定位受中断影响的重复，只重新测量这些重复；补测使用相同权重、数据顺序、解码实现和预热，逐句核对token及EOS完全一致。原始metrics.json、generation.json和预测保留，补测存为timing_recovery.json，汇总表由三个有效重复取中位数，不从墙钟时间猜测扣除睡眠。',
    recovery_text,
    '旧条件日志及停止/采用事件均保留；没有删除已完成结果。优化验证中的1个旧轨迹断言失败是预期差异，详见等价验证报告，不隐藏为原测试全部通过。其他执行异常与恢复记录见logs/events.jsonl及各条件日志。',
    review.get('remaining_items','本次请求的评价、图表、案例和数值核验已完成。最终课程报告模板填写与PDF生成不在本轮执行范围。'),
    '## 12. 可复现命令',
    '从项目根目录使用已有.venv-gpu。队列入口自设离线缓存，验证完整条件后自动跳过，已保存预测可单独评分。不得在已有队列运行时启动第二个进程。\n\n```powershell\n$env:PYTHONDONTWRITEBYTECODE=\'1\'\n& ./.venv-gpu/Scripts/python.exe -u outputs/final_evaluation/run_evaluation.py\n& ./.venv-gpu/Scripts/python.exe outputs/final_evaluation/recover_timing.py\n& ./.venv-gpu/Scripts/python.exe outputs/final_evaluation/build_materials.py\n& ./.venv-gpu/Scripts/python.exe outputs/final_evaluation/audit_final.py\n& ./.venv-gpu/Scripts/python.exe outputs/final_evaluation/build_report.py\n```',
    '8页写作建议：1页任务/环境，2页模型/数据/预算，3页训练与评价协议，4页训练曲线/调参，5页Greedy五指标/种子，6页Attention/句长/成功失败热图，7页Beam质量速度/案例，8页讨论、局限和总结。无需新增训练，也不将验证成绩冒充测试成绩。']
    (OUT/'FINAL_EVALUATION_REPORT.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    (OUT/'REPORT_READY_SUMMARY.md').write_text('# 可直接用于8页报告的结果摘要\n\n'+review['summary_markdown']+'\n',encoding='utf-8')
    print('Final report and report-ready summary generated.')
if __name__=='__main__':main()
