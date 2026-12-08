# P4 实验报告素材包（供不超过8页报告取材）

整理日期：2026-12-08。此文件是证据、数据表和写作提纲，不是最终课程报告。全部复用已有测试结果；本轮没有训练、全量推理或BERTScore重算。MEASURED指保存的测量/评分，DERIVED指差值和均值，INFERRED指机制解释。

## 1. 背景与目标

在Multi30k德英翻译上比较普通Seq2Seq GRU、加入源端Attention的GRU和自建Transformer；观察超参、随机种子、解码宽度与句长对翻译质量及观测推理耗时的影响。

## 2. 数据与预处理

固定train/validation/test=29000/1014/1000。NFC与空白规范化、Moses分词、保留大小写和标点；只用训练集构建min_freq=2词表，德语8025、英语6225，PAD/UNK/BOS/EOS=0/1/2/3。英文参考保留原文，避免词表还原损失。测试源OOV=3.9167%，目标OOV=1.9818%。句长阈值仅来自训练集：≤10、11–14、>14；测试397/373/230句。数据revision及指纹见metrics/dataset_summary.json。

## 3. 架构与实现

GRU：单层encoder/decoder，embedding256、hidden512。GRU+Attention在每步decoder输出与encoder全部输出间做缩放点积注意力，mask PAD，拼接context后投影；新增131072参数。Transformer：d_model256、4头、encoder/decoder各2层、FFN512、正弦位置编码、post-LN和最终LN；包含encoder self-attention、decoder masked self-attention和cross-attention。推理重算前缀，无KV cache，因此速度结论仅适用于当前实现。总参数GRU 7744593、Attention 7875665、Transformer 7884625，预算接近但不完全等参。

## 4. 实验设计与训练配置

10次训练已验收。batch64、Adam(0.9,0.999)、eps1e-8、weight_decay0、FP32、clip1.0、teacher forcing1.0，无scheduler；最多30轮，最少10轮，patience5。验证BLEU选最佳checkpoint，loss只用于BLEU平局。seed42调参后冻结G1/A1/T1，seed2026为G4/A2/T4复验；测试不参与选参。最终dropout均0.2，GRU/Attention lr0.001，Transformer lr0.0003。原调参GRU另试lr0.0003或dropout0.3，Transformer另试lr0.0001或dropout0.3；它们在当前预算内均未超越基线。不同架构搜索预算和学习率不完全相同。

| ID | LR | Dropout | Seed | 最佳Epoch | 验证BLEU-4 | 累计训练器elapsed秒 |
|---|---|---|---|---|---|---|
| G1 | 0.0010 | 0.2000 | 42 | 19 | 18.2243 | 3905.2881 |
| G2 | 0.0003 | 0.2000 | 42 | 29 | 17.2715 | 9619.9190 |
| G3 | 0.0010 | 0.3000 | 42 | 10 | 17.4001 | 4097.8963 |
| T1 | 0.0003 | 0.2000 | 42 | 25 | 37.2991 | 15877.0491 |
| T2 | 0.0001 | 0.2000 | 42 | 30 | 35.9460 | 11998.0866 |
| T3 | 0.0003 | 0.3000 | 42 | 30 | 36.3763 | 15537.7477 |
| A1 | 0.0010 | 0.2000 | 42 | 13 | 32.6723 | 5469.2430 |
| G4 | 0.0010 | 0.2000 | 2026 | 22 | 19.4465 | 7891.6403 |
| T4 | 0.0003 | 0.2000 | 2026 | 17 | 36.7877 | 11556.7515 |
| A2 | 0.0010 | 0.2000 | 2026 | 13 | 32.6248 | 5919.0500 |

训练elapsed包含验证与工程开销，不能称纯GPU计算时间。T2包含2786.10秒历史睡眠，保留原记录并单独标注；代表曲线使用G1/A1/T1，不用T2污染时间进行速度结论。完整训练计时分解见metrics/training_times.csv；原始十项验收见../engineering/final_acceptance.md。

## 5. 定量评价

所有条件为同一test:0–999，源端自回归、不使用参考长度，上限80、EOS终止、禁PAD/BOS、允许UNK。BLEU为SacreBLEU 2.6.0语料累计1/2/4阶、13a、大小写敏感、exp平滑、effective_order=False（0–100）。ROUGE-L为rouge_score无stemming的逐句F1算术平均（0–1）。BERTScore为microsoft/deberta-large-mnli，lang=en，默认18层、batch64、idf=False、rescale=False，报告F1.mean，未乘100。实际版本/模型revision/设备见各metrics及scoring_timing记录；12条件未EOS比例均为0。

| 模型 | Seed | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-L | BERTScore F1 |
|---|---|---|---|---|---|---|
| GRU | 42 | 50.3321 | 34.5099 | 18.3961 | 0.4752 | 0.7347 |
| GRU+Attention | 42 | 63.6127 | 50.7416 | 33.3178 | 0.6321 | 0.8123 |
| Transformer | 42 | 67.7631 | 55.2682 | 37.5432 | 0.6615 | 0.8429 |
| GRU | 2026 | 52.6010 | 36.4991 | 20.1367 | 0.4939 | 0.7428 |
| GRU+Attention | 2026 | 62.9190 | 50.1191 | 32.8259 | 0.6270 | 0.8074 |
| Transformer | 2026 | 67.7338 | 55.0765 | 37.0900 | 0.6602 | 0.8389 |

两种子是同一测试集上的两次训练观测，不是两个独立测试集。均值、范围与总体SD（ddof=0）见metrics/seed_comparison.csv；仅有两次观测，不作统计显著性结论。

## 6. Beam对照与计时

seed42固定各自同一checkpoint，宽度1/3/5；score=sum(logp)/((5+L)/6)^0.6，L含EOS、不含BOS。已完成候选不再展开；采用已批准的严格上界提前停止副本，详见BEAM_EQUIVALENCE_REVIEW.md（72真实模型对照严格一致、815边界/随机对照；原测试1个访问轨迹断言不适用于提前剪枝，已披露）。

| 模型 | Beam | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-L | BERTScore F1 | ms/句 | 对自身Greedy倍率 | 生成/参考长度比 |
|---|---|---|---|---|---|---|---|---|---|
| GRU | 1 | 50.3321 | 34.5099 | 18.3961 | 0.4752 | 0.7347 | 191.0659 | 1.0000 | 1.0084 |
| GRU | 3 | 52.6408 | 36.6905 | 20.2157 | 0.4891 | 0.7481 | 756.2153 | 3.9579 | 0.9788 |
| GRU | 5 | 52.8897 | 36.8813 | 20.2527 | 0.4899 | 0.7500 | 1208.5996 | 6.3256 | 0.9626 |
| GRU+Attention | 1 | 63.6127 | 50.7416 | 33.3178 | 0.6321 | 0.8123 | 63.5560 | 1.0000 | 0.9831 |
| GRU+Attention | 3 | 65.6741 | 52.6582 | 34.9022 | 0.6437 | 0.8209 | 239.0550 | 3.7613 | 0.9614 |
| GRU+Attention | 5 | 66.1309 | 53.1120 | 35.3244 | 0.6445 | 0.8216 | 1495.4612 | 23.5298 | 0.9570 |
| Transformer | 1 | 67.7631 | 55.2682 | 37.5432 | 0.6615 | 0.8429 | 363.0551 | 1.0000 | 0.9581 |
| Transformer | 3 | 67.9223 | 55.5382 | 37.9172 | 0.6669 | 0.8480 | 1237.8232 | 3.4095 | 0.9449 |
| Transformer | 5 | 67.8504 | 55.5448 | 38.0298 | 0.6678 | 0.8494 | 2232.6311 | 6.1496 | 0.9408 |

测速batch1、5句预热、GPU同步、三次全量1000句中位数；排除加载/分词/指标/额外Attention导出。以下秒数是1000句总耗时，数值也恰好等于ms/句。

| 模型 | Seed | Beam | 有效三次秒数 | 中位秒数 | 最大/最小 |
|---|---|---|---|---|---|
| GRU | 42 | 1 | 183.037, 191.066, 195.774 | 191.0659 | 1.0696 |
| GRU | 42 | 3 | 756.215, 714.747, 791.594 | 756.2153 | 1.1075 |
| GRU | 42 | 5 | 1160.184, 1208.600, 1209.278 | 1208.5996 | 1.0423 |
| GRU+Attention | 42 | 1 | 40.183, 63.556, 64.428 | 63.5560 | 1.6033 |
| GRU+Attention | 42 | 3 | 221.385, 239.055, 706.055 | 239.0550 | 3.1893 |
| GRU+Attention | 42 | 5 | 1491.340, 1495.461, 1504.731 | 1495.4612 | 1.0090 |
| Transformer | 42 | 1 | 363.055, 367.779, 298.147 | 363.0551 | 1.2335 |
| Transformer | 42 | 3 | 1237.823, 1198.156, 1246.569 | 1237.8232 | 1.0404 |
| Transformer | 42 | 5 | 2180.243, 2235.491, 2232.631 | 2232.6311 | 1.0253 |
| GRU | 2026 | 1 | 185.664, 193.380, 193.387 | 193.3799 | 1.0416 |
| GRU+Attention | 2026 | 1 | 200.181, 213.931, 211.654 | 211.6538 | 1.0687 |
| Transformer | 2026 | 1 | 345.283, 352.663, 362.033 | 352.6635 | 1.0485 |

G1 Beam3原第0次37090.714秒含睡眠，已由独立补测756.215秒替代；另两次714.747/791.594秒保留，最终中位756.215秒。补测1000句token/EOS与缓存一致，未重新评分，原记录未覆盖。来源predictions/beam/G1_b3/timing_recovery.json。

**速度解释限制：A1 Greedy为40.183/63.556/64.428秒，A1 Beam3为221.385/239.055/706.055秒，最大/最小约3.19倍。没有记录到这些区间的睡眠，但没有足够的频率/功耗/负载证据解释波动。A1 Beam5的23.53倍是本次实测比值，不能作为稳定的算法成本倍率；也不能据此声称Attention比普通GRU更快。保留全部有效重复，不挑选快值；按本轮边界不补跑。**

## 7. Attention、句长与翻译案例

热图直接来自A1 Greedy已保存的真实自回归权重，未补跑模型。横轴源token保留BOS/EOS，纵轴为实际生成token并保留生成EOS，排除PAD；每行概率和约为1。原始可读源token与模型输入位置对应，OOV位置可能在模型中为UNK，不能把可读标签误认为模型拥有该词词向量。成功test:203保留white rope/sunny day；失败test:25把sponge错译为microphone。词级最大权重和完整矩阵用于观察对齐，不解释为因果证据。

test:203成功热图与test:25失败热图见visualizations/attention_heatmap_success.png、attention_heatmap_failure.png。完整30句及分析见translation_cases.csv；以下9句覆盖共同成功、语义失败、重复、遗漏、语序和数量差异，均来自预测前固定的30句随机样本，不用于估计总体错误率。

| ID | 德语原文 | 参考 | GRU | GRU+Attention | Transformer | 分析 | 选择理由 |
|---|---|---|---|---|---|---|---|
| test:25 | Eine Frau in einem pinken Pulli und einer Schürze putzt einen Tisch mit einem Schwamm. | A woman in a pink sweater and an apron, cleaning a table with a sponge. | A woman in a tank top is drinking a cup of liquid and a cup of art. | A woman in a pink sweater and an apron cleans a table with a microphone. | A woman in a pink sweater and apron cleans a table with a sponge. | GRU改变动作和物体；Attention保留擦桌子但将海绵译为microphone；Transformer完整保留。 | 预先固定30句中的Attention失败热图例 |
| test:32 | Ein Kind planscht im Wasser. | A child is splashing in the water | A child splashes in water. | A child splashing in the water. | A kid splashes in the water. | 三者均准确表达孩子玩水，kid/child和时态差异不是实质错误。 | 预先固定30句中的共同成功例 |
| test:89 | Ein kleines Kind in einem blau-weißen T-Shirt hält glücklich einen gelben Plastik-Alligator. | A small child wearing a blue and white t-shirt happily holding a yellow plastic alligator. | A small child in a blue shirt is holding a yellow toy hammer. | A small child in a blue and white shirt is holding onto a yellow <unk>. | A young child in a blue and white t-shirt holds a yellow mop that's attention. | 鳄鱼被GRU译为toy hammer、Transformer译为mop，Attention用UNK；三者均未准确保留该物体。 | 预先固定30句中的Transformer也失败的实体例 |
| test:203 | Eine junge blonde Frau hält ein weißes Seil an einem sonnigen Tag. | A young blond woman holds a white rope on a sunny day. | A young blond woman holds a small dog on a leash. | A young blond woman holds a white rope on a sunny day. | A young blond woman holds a white rope on a sunny day. | GRU把白绳与晴天改成狗和牵引绳；Attention及Transformer准确保留全部信息。 | 预先固定30句中的Attention成功热图例 |
| test:517 | Ein Mann steht am Rand einer Mauer und fällt gleich runter. | A man on the edge of a wall about to fall off. | A man is standing on the sidewalk talking to something on a cellphone. | A man is standing on the edge of a wall falling about to come down. | A man is standing on the edge of a wall and falling down. | GRU改变场景；Attention的falling about to come down堆叠不自然；Transformer把即将跌落弱化为正在跌落。 | 预先固定30句中的语序与时态例 |
| test:558 | Zwei Männer verkaufen Obst auf einem Obstmarkt. | Two men selling fruit at a fruit market. | Two men are cooking food on a kitchen counter. | Two men selling fruit on a <unk>. | Two men selling fruit on a cement truck. | GRU改为做饭；Attention保留卖水果但市场为UNK；Transformer把水果市场错成cement truck。 | 预先固定30句中的Transformer也失败的实体例 |
| test:604 | Eine Frau sitzt neben ihrer Tasche und sieht Hunden im Park zu. | A woman sitting next to her purse watching dogs at the park. | A woman sits outside the sun near the sun and her hair. | A woman sits next to her bag while looking at her bag in a park. | A woman sits next to her bag as her dogs in the park. | GRU重复sun且改变语义；Attention重复bag并漏狗；Transformer的as her dogs缺谓语，漏看狗的动作。 | 预先固定30句中的重复及遗漏例 |
| test:665 | Eine Frau in einem schwarzen Tank-Top mit einem Kreuz-Halsband blickt kurz vor Sonnenuntergang in die Ferne. | A woman wearing a black tank top and a cross necklace stares off into the distance near sunset. | A woman in a black tank top with her hair in the distance at a local city park. | A woman in a black tank top looks to the distance while she looks in the distance. | A woman in a black tank top with a <unk> glancing off into the distance at sunset. | Attention重复看向远处并漏项链和日落；GRU也改写环境；Transformer保留日落但项链为UNK。 | 预先固定30句中的重复及遗漏例 |
| test:758 | Ein Junge steht mit drei Mädchen. | A boy stands with three girls. | A young boy is standing with two girls. | A boy stands with three girls. | A boy stands with three girls. | GRU把三个女孩改成两个；其余两者正确。 | 预先固定30句中的数量错误例 |

句长结果（源token OOV按组内未知token总数/组内源token总数）：

| ID | 长度组 | N | 源OOV | 组内语料BLEU-4 | BERTScore |
|---|---|---|---|---|---|
| G1 | short | 397 | 0.043478260869565216 | 21.87329552183032 | 0.7593909038104099 |
| G1 | medium | 373 | 0.03572206490960575 | 18.78674197835564 | 0.7344038492073642 |
| G1 | long | 230 | 0.039444850255661065 | 14.774388665637852 | 0.6926397488169048 |
| A1 | short | 397 | 0.043478260869565216 | 35.067209193017135 | 0.8259341308391965 |
| A1 | medium | 373 | 0.03572206490960575 | 33.56228630881381 | 0.819999706010077 |
| A1 | long | 230 | 0.039444850255661065 | 31.521189823437904 | 0.77636431792508 |
| T1 | short | 397 | 0.043478260869565216 | 39.066977924513495 | 0.8530681544647409 |
| T1 | medium | 373 | 0.03572206490960575 | 38.5862051554877 | 0.8532588172693994 |
| T1 | long | 230 | 0.039444850255661065 | 34.99539087871581 | 0.8087607391502546 |
| G4 | short | 397 | 0.043478260869565216 | 24.522897180096965 | 0.7675868591073178 |
| G4 | medium | 373 | 0.03572206490960575 | 19.634915702881646 | 0.7463490664958954 |
| G4 | long | 230 | 0.039444850255661065 | 16.690057224228294 | 0.6942184484523276 |
| A2 | short | 397 | 0.043478260869565216 | 34.52141467309458 | 0.8175266138852694 |
| A2 | medium | 373 | 0.03572206490960575 | 33.182837295762354 | 0.8163127508463872 |
| A2 | long | 230 | 0.039444850255661065 | 30.92534300801426 | 0.7755926510562068 |
| T4 | short | 397 | 0.043478260869565216 | 37.191984179033305 | 0.8465643290158182 |
| T4 | medium | 373 | 0.03572206490960575 | 37.7565292911826 | 0.8481855435601509 |
| T4 | long | 230 | 0.039444850255661065 | 35.94940441343912 | 0.810824284216632 |

## 8. 讨论、核心结论与8页取舍

1. **两个种子排序一致，但不是显著性检验。** Greedy BLEU-4均值为GRU 19.2664、GRU+Attention 33.0718、Transformer 37.3166；范围分别18.3961–20.1367、32.8259–33.3178、37.0900–37.5432。Transformer在五指标上均领先，但学习率和结构共同变化，不能声称纯架构因果。
2. **Attention对长句保留信息有较大观测收益。** seed42长句BLEU从14.7744提高到31.5212（+16.7468），短句从21.8733到35.0672（+13.1939）；seed2026长句从16.6901到30.9253（+14.2353）。与源端上下文缓解固定向量瓶颈的解释相符，但不是对机制的因果证明；参数增加1.69%，句长组内容也不同。
3. **更宽Beam收益递减。** 宽度3→5的BLEU增量仅GRU +0.0370、Attention +0.4222、Transformer +0.1126；Transformer Greedy→Beam5仅+0.4866。三者BERTScore均提高，但更宽搜索不会修复全部词义与实体错误。解码设置预先冻结，不据此改选提交模型。
4. **平均质量与单句正确性不同。** test:89、558、754中Transformer仍有物体替换或无依据增译；test:25的Attention把Schwamm译为microphone，注意力集中也不保证词义正确。

8页建议：背景0.5页；数据/协议1页；模型1页；训练设计与曲线1页；Greedy五指标与种子1页；Beam质量/时间1页；Attention/句长/成功失败例1.5页；讨论与局限1页。正文优先展示3–4个案例，30句完整表作为素材留存；不要将本素材所有大表塞入正文。无需新增Transformer+Attention：现有Transformer已含三类注意力。

## 9. 文件索引与可追溯来源

1. [attention_heatmap_failure.png](visualizations/attention_heatmap_failure.png)
1. [attention_heatmap_success.png](visualizations/attention_heatmap_success.png)
1. [beam_comparison.png](visualizations/beam_comparison.png)
1. [length_group_comparison.png](visualizations/length_group_comparison.png)
1. [model_comparison.png](visualizations/model_comparison.png)
1. [parameter_comparison.png](visualizations/parameter_comparison.png)
1. [training_curves.png](visualizations/training_curves.png)
1. [validation_bleu.png](visualizations/validation_bleu.png)
1. [validation_bleu_time.png](visualizations/validation_bleu_time.png)

数值原表：metrics/greedy_comparison.csv、seed_comparison.csv、beam_comparison.csv、length_group_metrics.csv、training_times.csv。完整值：metrics/test_metrics.json；来源哈希：metrics/result_provenance.json。六个checkpoint绝对路径、SHA256、配置与数据身份：frozen_plan.json。原始预测/指标/重复计时/调用证据：predictions/各条件目录。最终核验见FINAL_TECHNICAL_AUDIT.md，报告案例见translation_cases.csv。


## 10. 最终审计及优先使用图

审计结论：PASS WITH MINOR ISSUES；12条件数值一致，睡眠计时已正确替换。A1存在较大计时波动，正文优先使用[含三次有效重复的Beam图](visualizations/beam_comparison_audited.png)，不要把时间倍率作为稳定架构结论。详见[最终审计](FINAL_TECHNICAL_AUDIT.md)。

热图细节：test:203中rope→Seil权重约0.913、sunny→sonnigen约0.902；test:25错误生成microphone时对Schwamm权重仍约0.899。注意力能定位源位置，却不能保证词义选择正确。
