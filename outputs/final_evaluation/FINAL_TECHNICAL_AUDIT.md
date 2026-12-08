# P4 最终技术审计

日期：2026-12-08。结论：**PASS WITH MINOR ISSUES（报告素材可用，速度结论须限定）**。12个正式测试条件、两种子Greedy、三模型Beam1/3/5、18组句长结果及图表来源核对通过。未发现推翻翻译质量结论的严重问题。数值核验PASS不代表运行环境稳定性也得到证明。

## 1. 严重问题、轻微问题与无问题

| 分类 | 发现及证据 | 处理与适用边界 |
|---|---|---|
| 严重问题 | 未发现指标口径错误、错误checkpoint、参考泄漏、未恢复睡眠计时混入最终统计或原始文件被改写 | 没有启动任何补充实验 |
| 轻微问题／性能解释限制 | A1 Beam3三次221.385、239.055、706.055秒，跨度3.19倍；A1 Greedy为40.183、63.556、64.428秒 | 记录无心跳睡眠缺口不等于稳定负载；缺频率、功耗和并发负载证据。不能据此声称Attention更快或23.53倍是稳定算法倍率。全部重复保留，报告已限制结论，新增带三次散点的图 |
| 轻微问题／旧图注信息不足 | 原beam_comparison.png只显示中位数，容易掩盖上述波动 | 原图保留；正文优先使用beam_comparison_audited.png，并保留计时限制说明 |
| 轻微问题／统计范围 | 两个种子不足以支持显著性或普适稳定性推断；模型学习率、结构和搜索预算不完全等同 | 用配对种子、范围和描述性均值；不把模型优势解释为纯架构因果 |
| 无问题 | 五指标、顺序/参考/词表、协议身份、18组句长、种子汇总、10条训练历程和222个受保护文件 | 独立审计通过，详见结构化证据 |

## 2. 要求覆盖与独立证据

| 要求 | 核验与来源 | 结果 |
|---|---|---|
| 同一测试集 | 12份predictions.jsonl逐句核对原始prepared test:0–999、source/reference/token序列及数据指纹 | VERIFIED，均1000句且顺序一致 |
| 防止数据泄漏 | code/data.py只从train构建词表/长度阈值；evaluate.py只向generate传src与src_lengths，参考在生成后评分；frozen_plan与protocol锁定验证选模 | 未发现测试参考输入或测试选模；train-test及validation-test完全相同源参考对交集均0。未做语义近重复检索，不声称排除所有近重复 |
| BLEU | 独立重算12份语料级1/2/4阶BLEU并核对signature | 与保存结果一致；13a/cased/exp/effective_order=False |
| ROUGE | 独立重算每句rougeL F1及1000句算术平均 | 与保存结果一致，无stemming，非Lsum |
| BERTScore | 核对实际loader配置、revision、18层、默认batch64/idfFalse/rescaleFalse、逐句有限值和F1均值、缓存SHA | 指定microsoft/deberta-large-mnli；本轮没有重新执行BERT模型评分，核验实际调用证据与聚合 |
| Beam | 审读decode_equivalent_candidate.py长度归一化、完成/活动队列、EOS与禁用token、严格上界停止；核对所有条件实际实现SHA | L含EOS不含BOS，alpha0.6，max80；保留历史72+815对照证据，未重复执行 |
| 三次有效计时 | 原始execution_trace有9个同步边界和3005次调用（A1额外1000次注意力）；原/恢复计时经effective_metrics核对，与test_metrics.json逐字段一致 | G1 Beam3仅第0次被替代，所有条件最终均3个有效重复 |
| 两种子与句长 | 重算两种子均值、min/max、总体SD；重算各组语料BLEU、BERT均值和token加权OOV | 不是两个独立测试集；训练阈值10/14固定，组样本397/373/230 |
| 原始曲线与表格 | training_curve_data逐行对10份metrics.csv；累计elapsed核对suite；T2睡眠2786.1004894秒单独注释 | 不把总elapsed叫纯计算时间；代表曲线排除T2 |
| 翻译案例与热图 | 新CSV30句译文逐字段对原CSV；两个热图读取A1原始矩阵，核对轴token/shape/有限性/非负/行和/图片SHA | 无重新推理；成功test:203、失败test:25；保留EOS、排除PAD |
| 图表展示 | 人工查看全部10张图，数值来源对照CSV/JSON与绘图代码 | 标题、单位、种子、组别、热图标签可读。质量折线局部纵轴刻度清楚；两种子柱状图从0起；不从不同子图纵轴高度直接比较loss |

## 3. 计时恢复的独立追溯

G1 Beam3原始三次为37090.713796、714.746923、791.594090秒。首轮跨系统睡眠，不能参与最终中位数。timing_recovery.json记录相同checkpoint、数据、解码SHA、5句预热与1000句逐token/EOS一致；补测756.215252秒且无心跳缺口。因此有效序列为756.215252、714.746923、791.594090秒，中位756.215252秒，对1000句为756.215252毫秒/句。补测值不是从墙钟时间估计减掉睡眠所得。原metrics.json仍保留旧值，最终汇总通过明确恢复记录派生，不是篡改原始证据。

A1耗时波动没有等同于已证实睡眠，未擅自剔除较慢重复或替换结果。对速度机制的解释为UNVERIFIED；报告只保留本次观测时间，不作稳定架构速度结论。

## 4. 核心结论的反向检查

1. Transformer质量更高是否来自错用测试集或种子挑选？六条件同一顺序/参考，两个种子均在五指标领先；checkpoint身份由验证冻结。结论仅限本配置预算，VERIFIED。
2. Attention长句收益是否来自组间样本不同？同seed同组原始ID、阈值与OOV一致；两种子方向相同。数值差VERIFIED，瓶颈解释仅INFERRED。
3. Beam收益是否来自换权重或长度惩罚调参？同模型checkpoint SHA一致，宽度及alpha预先冻结。数值收益VERIFIED；更宽Beam必然更好不能外推。
4. 注意力集中是否就证明翻译正确？失败test:25中microphone对Schwamm权重约0.899，直接反驳该说法。成功test:203中rope对Seil约0.913；热图只描述行为。

## 5. 保护、范围与可复核文件

222个原有训练/代码/数据等受保护文件哈希均未变化；本轮开始时记录的220个final_evaluation既有文件也均未变化。新增案例另存根目录translation_cases.csv，旧examples/translation_cases.csv保留。没有训练、微调、完整测试/Beam重跑、BERTScore重评、checkpoint覆盖或PDF制作。

数值核验：metrics/final_technical_audit.json；控制台记录：logs/materials_audit_console.txt；本轮保护核验：metrics/materials_protection_check.json；输入哈希：materials_input_hashes.json；有效三重复表：metrics/materials_timing_review.json；热图来源：examples/attention_heatmaps.json；案例审阅：examples/case_review.json。

执行过的核验入口为现有.venv-gpu中的outputs/final_evaluation/audit_final.py；只读缓存预测重算BLEU/ROUGE及聚合，不生成新翻译。其PASS表示数值/身份校验通过；本Markdown另外披露性能可比性限制，二者范围不同。

本轮所需素材已齐备。最终8页报告排版、课程模板填写及PDF生成不在本轮范围。
