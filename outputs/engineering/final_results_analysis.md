# 十项实验结果分析

日期：2026-12-06（Asia/Shanghai）。**在当前 Multi30k 验证集、现有训练预算和配置下，Transformer 的 BLEU-4 最高，GRU + Attention 次之，普通 GRU 最低；第二个种子未改变这一排序。** 以下均为验证集结果，不是测试集成绩，也不构成统计显著性结论。

## 1. 数据来源、指标与计时口径

本报告逐项读取正式运行目录中的 `config.yaml`、`parameters.json`、`metrics.csv`、`train.log`，与 `outputs/suite/suite_summary.json`、CSV 交叉核对。最佳轮次由每轮指标独立重选：BLEU-4 较高优先，完全相同时取验证损失较低者，再相同时保留较早轮次。十项均与汇总和日志一致，未从历史对话填数。Checkpoint 与数据文件校验见配套工程验收报告。

原始文件记录的分数、损失和时间标记为 **MEASURED**；均值、标准差和分数差为 **DERIVED**；机制解释为 **INFERRED**，未当作已证明因果。

1. BLEU-4 为完整 1,014 句 validation 上的 Greedy 生成结果；SacreBLEU 语料级累计 4 阶、13a、保留大小写、exp 平滑、effective_order=False，范围 0–100。差值使用“BLEU 点”，不是百分比。
2. 表中 Validation Loss 是 **Best BLEU 对应轮次**的 teacher-forced token 平均交叉熵，不一定是整个训练过程的最低 loss。EOS 计入，PAD 排除；不是逐 batch loss 的简单平均。
3. “训练耗时”保留 suite 的 `training_time_seconds`，工程核验已确认等于最终 `latest.pt.active_seconds`。这是训练器累计 elapsed 秒，含训练、验证及已计入的保存等开销；不等于纯训练计算秒数，也不是从首次启动到最终完成的全部日历时间。最后 CSV 的 `cumulative_seconds` 在最终 `save()` 前采样，允许比该值略小。
4. T2 第 29 轮计时包含已记录的系统睡眠异常；T1 经中断恢复。所有表格保留原始秒数，不静默扣除停顿。此处没有重新生成预测、重新计算完整验证 BLEU 或运行测试集评价；本次验证的是保存证据的一致性。

## 2. 十项实验完整汇总（MEASURED）

| ID | 模型 | 学习率 | Dropout | Seed | Best Epoch | Best BLEU-4 | Validation Loss | 训练耗时（秒 / 分钟） | 已完成 Epoch | 状态 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| G1 | GRU | 0.001 | 0.2 | 42 | 19 | 18.2243 | 2.515519 | 3905.29 / 65.09 | 24 | early_stopped |
| G2 | GRU | 0.0003 | 0.2 | 42 | 29 | 17.2715 | 2.477836 | 9619.92 / 160.33 | 30 | completed |
| G3 | GRU | 0.001 | 0.3 | 42 | 10 | 17.4001 | 2.391795 | 4097.90 / 68.30 | 15 | early_stopped |
| T1 | Transformer | 0.0003 | 0.2 | 42 | 25 | 37.2991 | 1.789186 | 15877.05 / 264.62 | 30 | early_stopped |
| T2 | Transformer | 0.0001 | 0.2 | 42 | 30 | 35.9460 | 1.633208 | 11998.09 / 199.97 | 30 | completed |
| T3 | Transformer | 0.0003 | 0.3 | 42 | 30 | 36.3763 | 1.788118 | 15537.75 / 258.96 | 30 | completed |
| A1 | GRU + Attention | 0.001 | 0.2 | 42 | 13 | 32.6723 | 1.785999 | 5469.24 / 91.15 | 18 | early_stopped |
| G4 | GRU | 0.001 | 0.2 | 2026 | 22 | 19.4465 | 2.516460 | 7891.64 / 131.53 | 27 | early_stopped |
| T4 | Transformer | 0.0003 | 0.2 | 2026 | 17 | 36.7877 | 1.647338 | 11556.75 / 192.61 | 22 | early_stopped |
| A2 | GRU + Attention | 0.001 | 0.2 | 2026 | 13 | 32.6248 | 1.788201 | 5919.05 / 98.65 | 18 | early_stopped |

7 项 early_stopped、3 项 completed，均为正常终态。T1 在第 30 轮同时达到 epoch 上限和 patience 条件，代码优先标记 early_stopped，不能误判为未完成。G4 高于 G1 是第二种子复现结果；seed42 的超参数选择仍以 G1 为 GRU 基线，不跨种子重新挑最好成绩代替配对比较。

### 原始运行目录索引

每个链接目录包含本表对应的 `metrics.csv`、`config.yaml`、`parameters.json` 和 `train.log`；最佳行分别为表中 Best Epoch。

| ID | 原始运行目录 |
|---|---|
| G1 | [runs\gru\lr1e-3_drop0.2_seed42](../../runs/gru/lr1e-3_drop0.2_seed42) |
| G2 | [runs\gru\lr3e-4_drop0.2_seed42](../../runs/gru/lr3e-4_drop0.2_seed42) |
| G3 | [runs\gru\selected_lr_drop0.3_seed42](../../runs/gru/selected_lr_drop0.3_seed42) |
| T1 | [runs\transformer\lr3e-4_drop0.2_seed42](../../runs/transformer/lr3e-4_drop0.2_seed42) |
| T2 | [runs\transformer\lr1e-4_drop0.2_seed42](../../runs/transformer/lr1e-4_drop0.2_seed42) |
| T3 | [runs\transformer\selected_lr_drop0.3_seed42](../../runs/transformer/selected_lr_drop0.3_seed42) |
| A1 | [runs\gru_attention\best_gru_seed42](../../runs/gru_attention/best_gru_seed42) |
| G4 | [runs\gru\best_seed2026](../../runs/gru/best_seed2026) |
| T4 | [runs\transformer\best_seed2026](../../runs/transformer/best_seed2026) |
| A2 | [runs\gru_attention\best_seed2026](../../runs/gru_attention/best_seed2026) |

## 3. 按模型类别汇总（DERIVED）

| 模型 | n | 最佳 BLEU-4 | 最差 BLEU-4 | 平均 BLEU-4 | 总体标准差 | 平均训练耗时（秒 / 分钟） | Best-BLEU 权重中最低验证 Loss | 全历程最低验证 Loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GRU | 4 | 19.4465 | 17.2715 | 18.0856 | 0.8666 | 6378.69 / 106.31 | 2.391795 | 2.361645 |
| Transformer | 4 | 37.2991 | 35.9460 | 36.6023 | 0.5004 | 13742.41 / 229.04 | 1.633208 | 1.610009 |
| GRU + Attention | 2 | 32.6723 | 32.6248 | 32.6486 | 0.0238 | 5694.15 / 94.90 | 1.785999 | 1.733714 |

计算使用未四舍五入的原值：均值 = Σx/n；总体标准差 = √[Σ(x−均值)²/n]（ddof=0），仅描述这批运行的离散程度，不估计总体置信区间。全历程最低 loss 分别为 G3 epoch15、T4 epoch11、A2 epoch7；Best-BLEU 权重中最低 loss 分别来自 G3、T2、A1。

GRU 与 Transformer 的四项混合了学习率、dropout 和 seed；Attention 的两项仅改变 seed。因此不能把上述均值解释为架构的纯效果，也不能根据 Attention 较小的标准差断言其普遍更稳定。平均耗时还混合了实际 epoch 数、验证成本、恢复和系统睡眠。

## 4. 配置一致性与有意变化

| 项目 | 实际核对结果 | 比较含义 |
|---|---|---|
| 数据 | 十项均为 `data/processed`，bentrevett/multi30k，revision `4589883f3d09d4ef6361784e03f0ead219836469`；train/validation/test=29,000/1,014/1,000 | 共同数据与固定划分；test 只核验文件，未用于本报告评分或选参 |
| 数据指纹 | `e80b8576db014ecfa21dd501d600050ab73fadff7defea2016964fb99ce2d0c7`，工程核验与全部 checkpoint 一致 | 防止同路径指向不同数据版本 |
| 词表与预处理 | 德语 8,025、英语 6,225；训练集建词表，min_freq=2；NFC、空白规范化、Moses、保留大小写和标点；PAD/UNK/BOS/EOS=0/1/2/3 | 三类模型共享；英文参考保持原文，未先转成词表再还原 |
| 结构和维度 | GRU/Attention：单层 encoder/decoder，embedding256、hidden512；Transformer：d_model256，4 heads，encoder2层、decoder2层，FFN512，正弦位置编码、post-LN及最终LN | 结构是有意实验变量；跨架构不强求 hidden_dim 数值相等，核查参数规模 |
| Batch、精度与梯度 | batch64、num_workers0、FP32、clip1.0；每完整 epoch454步 | 相同；末批不丢弃 |
| 优化器 | Adam，betas=(0.9,0.999)，eps=1e-8，weight_decay=0；无scheduler | 算法相同；学习率是有意变化，不应强行改成同一值 |
| 学习率 | GRU 1e-3 / 3e-4；Transformer 3e-4 / 1e-4；Attention继承GRU选定的1e-3 | 各类搜索范围不同；Attention没有独立同等搜索预算 |
| Dropout | 基准0.2，G3/T3为0.3；GRU显式作用于embedding/输出；Transformer还作用于attention权重、FFN和残差路径 | 同架构可隔离概率变化；跨架构同为0.2不等于正则作用完全相同 |
| 训练上限与早停 | max_epochs30、min_epochs10、patience5；按BLEU优先/loss平局比较计数，没有min_delta；保存间隔100 update | 规则一致，实际训练轮数按结果不同；不是同样更新步数或GPU小时预算 |
| Teacher Forcing | 全部1.0，decoder输入右移；训练与验证loss使用参考前缀 | Greedy BLEU 使用生成前缀，两个指标评价条件不同 |
| Beam/长度 | alpha0.6、config.max_length=null，因此解析为manifest80；训练验证固定beam_width=1 | 本报告没有Beam3/5成绩；既有代码支持宽度1/3/5，不应将计划中的Beam结果写成已完成 |
| BLEU-4 | 同一 `bleu_scores` 函数与上述SacreBLEU口径 | 同一验证集与解码口径可比较；不是test BLEU |
| Seed与选择过程 | 初始搜索seed42；选定GRU/Transformer超参后复现seed2026；A1继承G1配置，A2复现A1 | 选择记录均为validation_only，seed2026不是新一轮调参 |

参数统计来源为每次运行的 `parameters.json`（同模型各运行相同），并经工程验收重新实例化核对：

| 模型 | Embedding | 主体 | 输出部分 | 总参数 | 相对GRU增量 |
|---|---:|---:|---:|---:|---:|
| GRU | 3,648,000 | 2,365,440 | 1,731,153 | 7,744,593 | 0.0000% |
| Transformer | 3,648,000 | 2,636,800 | 1,599,825 | 7,884,625 | 1.8081% |
| GRU + Attention | 3,648,000 | 2,365,440 | 1,862,225 | 7,875,665 | 1.6924% |

Attention 的新增 131,072 参数来自输出投影由 512→256 改为 1,024→256。它保留 GRU 编码器/解码器并引入源端上下文，但并非严格等参数量的消融；三者总参数接近，也不能认为表示结构与计算成本相同。

## 5. 超参数影响

| 对照 | 保持一致的条件 | 单一变化 | BLEU-4变化（后者−前者） | 可支持的结论 |
|---|---|---|---:|---|
| G2 → G1 | GRU、dropout0.2、seed42 | lr 3e-4→1e-3 | +0.9528 | 在现有30轮/早停预算下，较高学习率得分更好 |
| G1 → G3 | GRU、lr1e-3、seed42 | dropout0.2→0.3 | -0.8242 | 本次较强dropout未提升生成BLEU |
| T2 → T1 | Transformer、dropout0.2、seed42 | lr 1e-4→3e-4 | +1.3530 | 当前预算内3e-4较好；1e-4最佳轮次仍在上限 |
| T1 → T3 | Transformer、lr3e-4、seed42 | dropout0.2→0.3 | -0.9227 | 0.3本次较差，不能推出对所有学习率都较差 |
| G1 → A1 | lr1e-3、dropout0.2、seed42、相同GRU骨干 | 源端Attention及相应投影 | +14.4480 | Attention扩展带来较大观测收益 |
| G4 → A2 | lr1e-3、dropout0.2、seed2026、相同GRU骨干 | 同上 | +13.1784 | 第二seed仍保留明显数值优势 |

学习率可能影响固定轮数内的优化进度：G2最佳epoch29，T2最佳epoch30，较低学习率尚不能据此认定已达充分收敛。Dropout可能减慢拟合或改变泛化；但 G3 的最佳BLEU低于G1，而该点loss更低（2.391795 vs 2.515519），说明“loss更低”并不直接等同于“自由生成更好”。这些是与观察相容的解释，尚没有多seed全网格验证。

GRU + Attention 对同配置普通GRU的改善，与解码时直接读取各源词状态、减轻单一末端隐状态信息压缩的机制相符。不能把全部差值严格归为一个无参数开关：输出投影变大、初始化耗用的随机数不同，实际早停轮数也不同。Transformer同时改变多头注意力、层堆叠、FFN、残差及位置表示等，T1−G1不构成仅“有无Attention”的消融。

## 6. 随机种子复现

这里只比较已选定配置的对应运行，避免将G2/G3或T2/T3纳入seed方差。

| 模型与配对 | seed42 BLEU | seed2026 BLEU | 变化 | 两seed均值 | 两seed总体SD |
|---|---:|---:|---:|---:|---:|
| GRU（G1/G4） | 18.2243 | 19.4465 | +1.2222 | 18.8354 | 0.6111 |
| Transformer（T1/T4） | 37.2991 | 36.7877 | -0.5114 | 37.0434 | 0.2557 |
| GRU + Attention（A1/A2） | 32.6723 | 32.6248 | -0.0475 | 32.6486 | 0.0238 |

种子42的排序为 T1 37.2991 > A1 32.6723 > G1 18.2243；种子2026为 T4 36.7877 > A2 32.6248 > G4 19.4465。Transformer相对Attention的差距分别为 4.6267 和 4.1629 BLEU点。

GRU 的 +1.2222 点 seed 变化大于本轮 +0.9528 点学习率差与0.8242点dropout差的绝对值，提示超参数结论的外推应克制。Attention 两个seed仅差0.0475点，是当前两次观测接近，不是稳定性已被充分证明。n=2，且seed42参与过选参；不进行显著性检验或宣称总体排序必然不变。

## 7. 计时的解释范围

`train_seconds`覆盖batch整理、传输、前向/反向、Adam与同步，`validation_seconds`覆盖teacher-forced loss及逐句自回归生成。共享解码器未做跨句batch，Transformer又在每个生成步重新计算完整前缀、没有KV cache，因此完整训练器耗时包含较多实现层面的验证成本。以 T1 为例，Σtrain_seconds=1,914.26秒，Σvalidation_seconds=13,618.53秒；不能把15,877.05秒全部写成模型训练计算。

已有 `T2_post_training_diagnosis.md` 记录epoch29 train_seconds=2,813.6151454秒，系统睡眠时长约2,786.1004894秒；两者相减约27.514656秒，与相邻epoch28/30的26.541657/28.706034秒相近。这支持睡眠是异常时长的主要原因；相减只是诊断估计，不能替换原始计时，也不证明其余运行完全没有系统扰动。T1故障后恢复还意味着active_seconds不覆盖所有停机时间或未提交工作。当前只报告真实记录的耗时，不据此给出架构本征速度排名。

## 8. 可用于课堂报告的五个核心发现

1. **在本任务及本轮预算下，Transformer 的生成质量领先。** seed42/2026分别达到37.2991/36.7877，均高于Attention的32.6723/32.6248及GRU的18.2243/19.4465。多层源端表示与目标端交互可能有帮助，但本实验同时改变多个结构，不能把差值只归因于单个注意力模块。
2. **源端Attention能明显改善当前GRU基线的数值表现。** 同lr、dropout和seed下，两组增益为14.4480与13.1784 BLEU点，而总参数仅增加131,072（约1.69%）。这与读取逐词编码状态、缓解信息压缩的机制相符；没有等参数消融，因此不声称已排除全部容量因素。
3. **这轮较高学习率、较低dropout得到较好BLEU，但证据限于当前预算和种子。** GRU/Transformer的较高学习率分别提升0.9528/1.3530点；dropout增至0.3分别降低0.8242/0.9227点。较低学习率或较强正则可能需要更多优化步骤，T2/T3最佳都在epoch30，不能将其低分简单解释为机制无效。
4. **第二个种子保持架构排序，却改变小幅超参数差异的解读。** GRU的seed变化为+1.2222点，大于本轮部分超参数差值；所以较大的架构差距在两次观测中重复出现，而不足1点左右的调参差距仍需谨慎。两个seed不能支撑统计显著或普遍稳定的结论。
5. **验证loss与Greedy BLEU不必同步，应该按预先约定的生成指标选权重。** T1最低loss在epoch12（1.619568），最高BLEU在epoch25（37.2991，此时loss1.789186）；T2的best-epoch loss低于T1（1.633208 vs 1.789186）但BLEU也较低（35.9460 vs 37.2991）。参考前缀条件下的token预测与自由生成不同，故不能用更低loss替换既定BLEU选优规则。

## 9. 实验设计的局限与报告措辞

| 局限 | 对结论的影响 | 本阶段合理处理 |
|---|---|---|
| 学习率两点后只在胜出lr上试dropout0.3，不是完整2×2网格 | 无法估计lr×dropout交互，不能声称找到全局最优 | 明确称“预算内顺序选参”；不因表面统一而改配置 |
| 只有选定配置复现第二seed，且seed42用于选参 | 超参数比较是单seed，跨seed稳定性证据有限，有验证集选择偏差 | 描述差值与两次排序，不宣称显著性；test尚不能被验证集替代 |
| Attention继承GRU超参，没有独立调参 | GRU/Attention对照较清楚，但可能低估Attention自身最优水平；三类搜索预算不同 | 把比较称为当前已实现配置的表现 |
| T2/T3最佳在30轮边界；其他运行按相同规则早停 | 不能证明所有配置充分收敛，也不是固定计算预算比较 | 报告上限与实际轮数，不追加训练解释现有结果 |
| 参数量接近但结构、初始化和计算图不同 | 不能当成纯Attention因果消融；跨架构相同dropout概率语义不同 | 给出精确参数及结构差异 |
| 时间受逐句验证、无KV cache、恢复和睡眠影响 | 不支持把现有总耗时直接写成训练吞吐或架构速度 | 保留原始时长并限定用途 |
| 当前正式产物没有完整预测、Beam3/5及测试集五指标结果 | 本报告只完成训练阶段结果验收，尚不能宣称最终课程评价完成 | 后续按原评价协议、另行授权完成评价；本轮没有运行 |

### 对核心结论的反向核对

| 可能的替代解释或错误 | 本次证据核对 | 判定 |
|---|---|---|
| 表格误引用别的运行目录、混入test或Beam结果 | 路径由suite的模型/run_name与checkpoint路径相互核对；config/log/CSV最佳行一致；train.validate固定validation与beam1 | 未发现错引，保存证据一致性 VERIFIED |
| Attention优势只是不同lr/dropout/seed造成 | G1/A1及G4/A2对应配置一致，仅机制及其投影扩展不同 | 配对差值 VERIFIED；纯因果归因仍有限 |
| Transformer领先只来自一个幸运种子 | 两组已选定配置均为T>A>G | 两次观测 VERIFIED；总体稳定性 UNVERIFIED |
| 更低loss必然表示更好翻译，最佳权重选择错了 | T1/T2和G1/G3给出loss与BLEU方向不同的真实反例；选择规则以BLEU优先 | 选择与规则一致 VERIFIED |
| 原始耗时证明Transformer计算速度较慢 | 计时混合训练与验证，T2有睡眠证据，Transformer前缀重算 | 该速度因果主张 UNVERIFIED；不写入结论 |

## 10. 可追溯证据

1. [独立重算脚本](final_results_audit.py) 与 [完整精度重算结果](final_results_evidence.json)：每项最佳/最低loss行、训练/验证累计秒数、类别统计及配置。脚本只读取正式产物并写本报告及其证据，不启动训练或评价。
2. [Checkpoint及数据核验结果](final_acceptance_evidence.json)：最终active_seconds、严格模型加载、历史与文件一致性。
3. [训练与验证实现](../../code/train.py)（validate:40起；Adam:90；计时:220–276；选优/早停:261–286），[BLEU口径](../../code/metrics.py)（17起），[共同解码器](../../code/decode.py)，[选参规则](../../code/select_config.py)。
4. [数据清单](../../data/processed/manifest.json)、[预处理与词表实现](../../code/data.py)（train-only词表:213–214），[T2历史计时诊断](T2_post_training_diagnosis.md)。
