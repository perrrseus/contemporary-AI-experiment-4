"""Prepare report material from saved artifacts only; never execute inference."""
from pathlib import Path
import csv,json,statistics,hashlib
P=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
def table(rows,cols):
 def fmt(x):return f'{x:.4f}' if isinstance(x,float) else str(x).replace('|','\\|').replace('\n',' ')
 return '\n'.join(['| '+' | '.join(v for k,v in cols)+' |','|'+'|'.join('---' for _ in cols)+'|']+['| '+' | '.join(fmt(r[k]) for k,v in cols)+' |' for r in rows])
def csvread(name):return list(csv.DictReader((P/name).open(encoding='utf-8-sig')))
def write_new(name,text):
 with (P/name).open('x',encoding='utf-8') as f:f.write(text+'\n')
notes={
25:('语义错误','GRU改变动作和物体；Attention保留擦桌子但将海绵译为microphone；Transformer完整保留。'),
27:('语义/语序','Attention的waiting for sale to see meat关系不通；Transformer添加being walked up；三者均未准确表达等待肉烤熟。'),
30:('遗漏/重复','GRU漏山地车且出现UNK；Attention把丛林改成雪地；Transformer重复riding并丢失丛林。'),
32:('成功','三者均准确表达孩子玩水，kid/child和时态差异不是实质错误。'),
89:('语义/遗漏','鳄鱼被GRU译为toy hammer、Transformer译为mop，Attention用UNK；三者均未准确保留该物体。'),
95:('模型差异','GRU凭空加入踢足球；Attention与Transformer正确保留空手道训练动作。'),
104:('语义','GRU未保留寒冷天气；Attention生成rocky weather；Transformer准确表达。'),
114:('模型差异','GRU把参加仪式变成农场工作；其余两者正确保留Indian和ceremony。'),
142:('成功','三者译文相同，正确表达一家人在公园散步。'),
203:('成功/模型差异','GRU把白绳与晴天改成狗和牵引绳；Attention及Transformer准确保留全部信息。'),
223:('语义/遗漏','Attention把火误解为消防栓并漏衣着；Transformer加入bird且丢失男孩；三个模型均有明显错误。'),
228:('模型差异','GRU把帐篷译成桌子；其余两者正确。'),
238:('UNK/表达','GRU连续UNK；Attention仍有UNK，Transformer的via nose生硬；后两者也未准确表达互相嗅闻。'),
250:('语义','绿色昆虫分别变成Elmo、cleaner和price sticker；注意力与更高平均分都不能保证实体正确。'),
281:('成功','三者保留狗跳起接球及另一只狗观看；源文Ball较泛，未用参考中的softball不应判作错误。'),
432:('词汇','GRU将泳衣改成jacket；Attention及Transformer正确。'),
517:('语序/时态','GRU改变场景；Attention的falling about to come down堆叠不自然；Transformer把即将跌落弱化为正在跌落。'),
558:('语义/UNK','GRU改为做饭；Attention保留卖水果但市场为UNK；Transformer把水果市场错成cement truck。'),
574:('遗漏/增译','GRU漏砖墙与室内并加入报纸；其余两者保留原意。'),
604:('重复/语义','GRU重复sun且改变语义；Attention重复bag并漏狗；Transformer的as her dogs缺谓语，漏看狗的动作。'),
616:('语法','GRU改为公交车和绘画；Attention保留信息但and clap主谓不一致；Transformer的clapping存在修饰歧义。'),
654:('遗漏/语序','GRU大幅改变场景；Attention漏马拉车关系且UNK；Transformer基本保留内容但pulled from a horse介词不当。'),
665:('遗漏/重复','Attention重复看向远处并漏项链和日落；GRU也改写环境；Transformer保留日落但项链为UNK。'),
692:('重复/语法','GRU错误加入three和table；Attention重复on benches且漏户外；Transformer保留主要内容。'),
718:('成功','三个模型与参考一致。'),
733:('语义','GRU增加张嘴并漏转身；Attention无据加入volleyball；Transformer较接近但catch与追球有细微差异。'),
754:('遗漏/语义','三者均未保留上山目的；Transformer加入clean up the stairs，不能因句子更流畅判为正确。'),
758:('数量','GRU把三个女孩改成两个；其余两者正确。'),
759:('遗漏/重复/关系','GRU重复shaving并改变情景；Attention丢失举拳动作并混淆眼镜归属；Transformer丢失男孩眼镜信息并重复hands。'),
913:('语义','GRU改成萨克斯演奏者；Attention把比赛改成守门员被举起；Transformer准确保留比赛及观众。')}
rows=csvread('examples/translation_cases.csv');selected={25,32,89,203,517,558,604,665,758}
for r in rows:
 n=int(r['id'].split(':')[1]);r['error_types'],r['analysis']=notes[n];r['assessment']='reviewed';r['display_in_report']=n in selected
 r['selection_reason']='预先固定30句中的'+('共同成功例' if n==32 else 'Attention成功热图例' if n==203 else 'Attention失败热图例' if n==25 else 'Transformer也失败的实体例' if n in (89,558) else '语序与时态例' if n==517 else '重复及遗漏例' if n in (604,665) else '数量错误例' if n==758 else '完整抽样保留，避免仅展示有利案例')
with (P/'translation_cases.csv').open('x',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
cols=[('id','ID'),('source','德语原文'),('reference','参考'),('GRU','GRU'),('GRU + Attention','GRU+Attention'),('Transformer','Transformer'),('analysis','分析'),('selection_reason','选择理由')]
cases=table([r for r in rows if r['display_in_report']],cols)
findings='''1. **两个种子排序一致，但不是显著性检验。** Greedy BLEU-4均值为GRU 19.2664、GRU+Attention 33.0718、Transformer 37.3166；范围分别18.3961–20.1367、32.8259–33.3178、37.0900–37.5432。Transformer在五指标上均领先，但学习率和结构共同变化，不能声称纯架构因果。
2. **Attention对长句保留信息有较大观测收益。** seed42长句BLEU从14.7744提高到31.5212（+16.7468），短句从21.8733到35.0672（+13.1939）；seed2026长句从16.6901到30.9253（+14.2353）。与源端上下文缓解固定向量瓶颈的解释相符，但不是对机制的因果证明；参数增加1.69%，句长组内容也不同。
3. **更宽Beam收益递减。** 宽度3→5的BLEU增量仅GRU +0.0370、Attention +0.4222、Transformer +0.1126；Transformer Greedy→Beam5仅+0.4866。三者BERTScore均提高，但更宽搜索不会修复全部词义与实体错误。解码设置预先冻结，不据此改选提交模型。
4. **平均质量与单句正确性不同。** test:89、558、754中Transformer仍有物体替换或无依据增译；test:25的Attention把Schwamm译为microphone，注意力集中也不保证词义正确。'''
attention='''热图直接来自A1 Greedy已保存的真实自回归权重，未补跑模型。横轴源token保留BOS/EOS，纵轴为实际生成token并保留生成EOS，排除PAD；每行概率和约为1。原始可读源token与模型输入位置对应，OOV位置可能在模型中为UNK，不能把可读标签误认为模型拥有该词词向量。成功test:203保留white rope/sunny day；失败test:25把sponge错译为microphone。词级最大权重和完整矩阵用于观察对齐，不解释为因果证据。'''
review={'status':'reviewed','analysis_markdown':cases+'\n\n'+attention,'findings_markdown':findings,'summary_markdown':findings,'selected_case_ids':[r['id'] for r in rows if r['display_in_report']]}
write_new('examples/case_review.json',json.dumps(review,ensure_ascii=False,indent=2))
M=read(P/'metrics/test_metrics.json');plan=read(P/'frozen_plan.json');suite=read(P.parent/'suite/suite_summary.json');ds=read(P/'metrics/dataset_summary.json')
labels={'gru':'GRU','gru_attention':'GRU+Attention','transformer':'Transformer'}
for m in M:m['label']=labels[m['model']]
five=[('bleu1','BLEU-1'),('bleu2','BLEU-2'),('bleu4','BLEU-4'),('rougeL','ROUGE-L'),('bertscore_f1','BERTScore F1')]
greedy=[m for m in M if m['beam_width']==1];beam=[m for m in M if m['seed']==42]
for m in beam:m['ratio']=m['generation_seconds']/next(x['generation_seconds'] for x in greedy if x['model']==m['model'] and x['seed']==42)
timings=[{'model':m['label'],'seed':m['seed'],'width':m['beam_width'],'repeats':', '.join(f'{x:.3f}' for x in m['generation_seconds_repeats']),'median':m['generation_seconds'],'spread':max(m['generation_seconds_repeats'])/min(m['generation_seconds_repeats'])} for m in M]
write_new('metrics/materials_timing_review.json',json.dumps(timings,ensure_ascii=False,indent=2))
text=['# P4 实验报告素材包（供不超过8页报告取材）','整理日期：2026-12-08。此文件是证据、数据表和写作提纲，不是最终课程报告。全部复用已有测试结果；本轮没有训练、全量推理或BERTScore重算。MEASURED指保存的测量/评分，DERIVED指差值和均值，INFERRED指机制解释。',
'## 1. 背景与目标','在Multi30k德英翻译上比较普通Seq2Seq GRU、加入源端Attention的GRU和自建Transformer；观察超参、随机种子、解码宽度与句长对翻译质量及观测推理耗时的影响。',
'## 2. 数据与预处理','固定train/validation/test=29000/1014/1000。NFC与空白规范化、Moses分词、保留大小写和标点；只用训练集构建min_freq=2词表，德语8025、英语6225，PAD/UNK/BOS/EOS=0/1/2/3。英文参考保留原文，避免词表还原损失。测试源OOV=3.9167%，目标OOV=1.9818%。句长阈值仅来自训练集：≤10、11–14、>14；测试397/373/230句。数据revision及指纹见metrics/dataset_summary.json。',
'## 3. 架构与实现','GRU：单层encoder/decoder，embedding256、hidden512。GRU+Attention在每步decoder输出与encoder全部输出间做缩放点积注意力，mask PAD，拼接context后投影；新增131072参数。Transformer：d_model256、4头、encoder/decoder各2层、FFN512、正弦位置编码、post-LN和最终LN；包含encoder self-attention、decoder masked self-attention和cross-attention。推理重算前缀，无KV cache，因此速度结论仅适用于当前实现。总参数GRU 7744593、Attention 7875665、Transformer 7884625，预算接近但不完全等参。',
'## 4. 实验设计与训练配置','10次训练已验收。batch64、Adam(0.9,0.999)、eps1e-8、weight_decay0、FP32、clip1.0、teacher forcing1.0，无scheduler；最多30轮，最少10轮，patience5。验证BLEU选最佳checkpoint，loss只用于BLEU平局。seed42调参后冻结G1/A1/T1，seed2026为G4/A2/T4复验；测试不参与选参。最终dropout均0.2，GRU/Attention lr0.001，Transformer lr0.0003。原调参GRU另试lr0.0003或dropout0.3，Transformer另试lr0.0001或dropout0.3；它们在当前预算内均未超越基线。不同架构搜索预算和学习率不完全相同。',
table([{'id':r['id'],'lr':r['config']['training']['lr'],'drop':r['config']['model']['dropout'],'seed':r['seed'],'epoch':r['best_epoch'],'bleu':r['best_validation_bleu4'],'seconds':r['training_time_seconds']} for r in suite['runs']],[('id','ID'),('lr','LR'),('drop','Dropout'),('seed','Seed'),('epoch','最佳Epoch'),('bleu','验证BLEU-4'),('seconds','累计训练器elapsed秒')]),
'训练elapsed包含验证与工程开销，不能称纯GPU计算时间。T2包含2786.10秒历史睡眠，保留原记录并单独标注；代表曲线使用G1/A1/T1，不用T2污染时间进行速度结论。完整训练计时分解见metrics/training_times.csv；原始十项验收见../engineering/final_acceptance.md。',
'## 5. 定量评价','所有条件为同一test:0–999，源端自回归、不使用参考长度，上限80、EOS终止、禁PAD/BOS、允许UNK。BLEU为SacreBLEU 2.6.0语料累计1/2/4阶、13a、大小写敏感、exp平滑、effective_order=False（0–100）。ROUGE-L为rouge_score无stemming的逐句F1算术平均（0–1）。BERTScore为microsoft/deberta-large-mnli，lang=en，默认18层、batch64、idf=False、rescale=False，报告F1.mean，未乘100。实际版本/模型revision/设备见各metrics及scoring_timing记录；12条件未EOS比例均为0。',
table(greedy,[('label','模型'),('seed','Seed')]+five),
'两种子是同一测试集上的两次训练观测，不是两个独立测试集。均值、范围与总体SD（ddof=0）见metrics/seed_comparison.csv；仅有两次观测，不作统计显著性结论。',
'## 6. Beam对照与计时', 'seed42固定各自同一checkpoint，宽度1/3/5；score=sum(logp)/((5+L)/6)^0.6，L含EOS、不含BOS。已完成候选不再展开；采用已批准的严格上界提前停止副本，详见BEAM_EQUIVALENCE_REVIEW.md（72真实模型对照严格一致、815边界/随机对照；原测试1个访问轨迹断言不适用于提前剪枝，已披露）。',
table(beam,[('label','模型'),('beam_width','Beam')]+five+[('milliseconds_per_sentence','ms/句'),('ratio','对自身Greedy倍率'),('generated_reference_length_ratio','生成/参考长度比')]),
'测速batch1、5句预热、GPU同步、三次全量1000句中位数；排除加载/分词/指标/额外Attention导出。以下秒数是1000句总耗时，数值也恰好等于ms/句。',
table(timings,[('model','模型'),('seed','Seed'),('width','Beam'),('repeats','有效三次秒数'),('median','中位秒数'),('spread','最大/最小')]),
'G1 Beam3原第0次37090.714秒含睡眠，已由独立补测756.215秒替代；另两次714.747/791.594秒保留，最终中位756.215秒。补测1000句token/EOS与缓存一致，未重新评分，原记录未覆盖。来源predictions/beam/G1_b3/timing_recovery.json。',
'**速度解释限制：A1 Greedy为40.183/63.556/64.428秒，A1 Beam3为221.385/239.055/706.055秒，最大/最小约3.19倍。没有记录到这些区间的睡眠，但没有足够的频率/功耗/负载证据解释波动。A1 Beam5的23.53倍是本次实测比值，不能作为稳定的算法成本倍率；也不能据此声称Attention比普通GRU更快。保留全部有效重复，不挑选快值；按本轮边界不补跑。**',
'## 7. Attention、句长与翻译案例',attention,
'test:203成功热图与test:25失败热图见visualizations/attention_heatmap_success.png、attention_heatmap_failure.png。完整30句及分析见translation_cases.csv；以下9句覆盖共同成功、语义失败、重复、遗漏、语序和数量差异，均来自预测前固定的30句随机样本，不用于估计总体错误率。',cases,
'句长结果（源token OOV按组内未知token总数/组内源token总数）：',
table(csvread('metrics/length_group_metrics.csv'),[('id','ID'),('group','长度组'),('count','N'),('source_token_oov_rate','源OOV'),('bleu4','组内语料BLEU-4'),('bertscore_f1','BERTScore')]),
'## 8. 讨论、核心结论与8页取舍',findings,
'8页建议：背景0.5页；数据/协议1页；模型1页；训练设计与曲线1页；Greedy五指标与种子1页；Beam质量/时间1页；Attention/句长/成功失败例1.5页；讨论与局限1页。正文优先展示3–4个案例，30句完整表作为素材留存；不要将本素材所有大表塞入正文。无需新增Transformer+Attention：现有Transformer已含三类注意力。',
'## 9. 文件索引与可追溯来源', '\n'.join(f'1. [{p.name}](visualizations/{p.name})' for p in sorted((P/'visualizations').glob('*.png'))),
'数值原表：metrics/greedy_comparison.csv、seed_comparison.csv、beam_comparison.csv、length_group_metrics.csv、training_times.csv。完整值：metrics/test_metrics.json；来源哈希：metrics/result_provenance.json。六个checkpoint绝对路径、SHA256、配置与数据身份：frozen_plan.json。原始预测/指标/重复计时/调用证据：predictions/各条件目录。最终核验见FINAL_TECHNICAL_AUDIT.md，报告案例见translation_cases.csv。']
write_new('REPORT_MATERIALS.md','\n\n'.join(text))
print('Created report materials and reviewed 30-case CSV; audit remains.')
