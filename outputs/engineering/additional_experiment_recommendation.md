# P4 补充实验建议：Transformer 是否还需要额外 Attention

审查日期：2026-12-06（Asia/Shanghai）。本报告只读核对代码、正式训练产物和课程要求，未训练、未修改模型或配置、未运行测试集评价。

**最终结论：A. 不建议增加，现有十项实验已经足够。** 这里的“足够”指正式训练的模型与有限超参数对照已经足以支撑本课程的主要研究问题，不代表测试集统一评价、可视化和最终报告已经完成。建议把后续工作用于原计划中的评价与结果解释，不增加名为“Transformer + Attention”的第十一项训练。

## 1. 依据与结论范围

课程原题第 5 页要求实现 RNN 和 Transformer、参数量接近、记录训练与验证情况、统一测试集五项指标并进行超参数调整；第 7 页将“在 RNN 模型中加入 Attention”和自建 Transformer 列为加分方向。原题没有要求再建立一个“Transformer + Attention”模型。第 2 页规定报告不超过 8 页。当前 GRU、GRU + Attention、自建 Transformer 已形成清晰主线。项目 `code/preflight.py` 采用的 10% 参数差上限是项目自行明确的工程约束，原题文字只要求参数量接近。

证据标记：`MEASURED` 表示正式日志/指标/参数文件中的观测值；`DERIVED` 表示由这些文件或代码公式重算；`INFERRED` 表示解释或建议，不能当作新增模型的实测结果。下文所有 BLEU 均是完整 validation 集 Greedy corpus BLEU-4，0–100 分制，不是 test 成绩。

以下从各运行目录 `metrics.csv` 按 BLEU 优先、同分时验证 loss 较低、再较早 epoch 的规则提取，并与 suite 对照：

| 配置配对 | GRU | GRU + Attention | Transformer | Attention − GRU | Transformer − Attention |
|---|---:|---:|---:|---:|---:|
| seed 42：G1 / A1 / T1 | 18.2243 | 32.6723 | 37.2991 | +14.4480 | +4.6267 |
| seed 2026：G4 / A2 / T4 | 19.4465 | 32.6248 | 36.7877 | +13.1784 | +4.1629 |

分数是 `MEASURED`，差值是 `DERIVED`。GRU 与 Attention 配对使用 lr=0.001、dropout=0.2，Transformer 使用其被选中的 lr=0.0003、dropout=0.2。两种子中的排序相同，说明当前结果不只是 seed 42 一次排序的偶然现象；只有两个种子，不能声称统计显著，更不能把各模型最佳配置的差异全部归因于某一个注意力模块。

实际可训练参数来自正式运行的 `parameters.json`，且本轮工程验收通过实例化核对：GRU 7,744,593；Transformer 7,884,625；GRU + Attention 7,875,665。相对 GRU，Transformer 增加 140,032（1.8081%），Attention GRU 增加 131,072（1.6924%）。这支持“参数接近条件下比较”的表述，但并非严格等参数消融。

## 2. 现有 Transformer 已经有哪些 Attention

| 机制 | 实际实现位置 | 输入与作用 | 正式配置中的数量 |
|---|---|---|---|
| Encoder Multi-Head Self-Attention | [transformer.py:47](../../code/models/transformer.py#L47) | Q/K/V 都来自源序列表示；屏蔽源 PAD，建立源词间联系 | 2 层，每层 4 heads |
| Decoder Masked Multi-Head Self-Attention | [transformer.py:63](../../code/models/transformer.py#L63) | Q/K/V 都来自目标前缀；同时使用目标 PAD mask 和因果 mask，禁止看未来目标位置 | 2 层，每层 4 heads |
| Encoder–Decoder Cross-Attention | [transformer.py:81](../../code/models/transformer.py#L81) | Q 来自 decoder，K/V 来自 encoder memory；屏蔽源 PAD，每步按内容读取源信息 | 2 层，每层 4 heads |

三类注意力共同调用 [attention.py:41](../../code/models/attention.py#L41) 的自建 `MultiHeadAttention`：显式 Q/K/V 线性投影、拆分多头、缩放点积、mask、softmax、注意力 dropout、拼接和输出投影。正式配置 d_model=256、heads=4，因此每头维度 64。模型还实现正弦位置编码、FFN、残差、Post-LN 和 encoder/decoder 最终 LayerNorm。这与标准 Transformer 的三种注意力用途一致；原论文 §3.1–3.2 给出了同样的结构区分。[Attention Is All You Need](https://arxiv.org/html/1706.03762v7)

普通 GRU 只用 encoder 最终隐藏状态初始化 decoder，输出时没有动态读取各源位置。GRU + Attention 在 [gru_attention.py:21](../../code/models/gru_attention.py#L21) 中使用 decoder hidden 与所有有效 encoder outputs 的缩放点积，得到 context，再将 hidden/context 拼接投影。这一新增信息通路与普通 GRU 有明确差异；不能照搬这个命名逻辑，认为 Transformer 也缺少对源端的注意力。

当前 Transformer **没有显式 coverage 累积状态，也没有局部窗口限制**。`decode_step` 每步重算目标前缀，不使用 KV cache；注意力权重在层内被丢弃，返回接口中的 attention 为 `None`。这表示目前没有对外导出 Transformer 注意力热图，**不表示模型没有计算注意力**。相关行为已有 `test_masks.py` 覆盖，包括未来目标扰动不影响更早输出、源 PAD 扰动无效、有效 memory 扰动会影响输出；测试执行结果见本轮工程验收报告。

## 3. “再加一个 Attention”实际改变什么

若再接一个以 decoder 表示为 Q、encoder memory 为 K/V 的模块，它仍在执行已有 cross-attention 的源端读取。新增层可以学习不同的变换，并非数学上完全相同；但主要研究变量变成额外深度、参数量及重复源端读取，不能称为“有无 Attention”的对比。没有明确错误模式或假设时，其解释价值有限。

参数增加也不能笼统判为“一定很大”或“一定超限”。按当前带 bias 的实现，单个额外 MHA 增加 `4 × (256 × 256 + 256) = 263,168` 参数；若配套一个 LayerNorm，再增加 512，共 263,680（相对现有 Transformer +3.3442%）。若两个 decoder 层各增加一套，共增加 527,360（+6.6885%）。相对 GRU 的总参数差分别为 5.2128% 和 8.6175%，仍在项目 10% 阈值内。这是按明确插入方式的 `DERIVED` 计算，不是实际实现或训练结果；再加 FFN、门控或其他层必须重新计算。

因此，否定机械堆叠的主要理由是研究问题含混和成本收益不足，并非参数预算必然不允许。若真要研究“额外深度是否有效”，还应与同参数的 FFN/层数调整作容量对照，一项新增训练不足以分离这些因素。

## 4. 有独立作用的候选方案

### 4.1 Coverage：机制有意义，但当前证据不足以优先实施

明确的问题是：“显式记录已关注的源位置，是否减少重复翻译和漏译？”Coverage 记录历史 attention，并反馈到后续注意力决策；原始研究在循环式 NMT 中讨论了这一动机。本项目若用于 Transformer 属于新的适配，不能照搬原论文提升作为预期结果。[Modeling Coverage for Neural Machine Translation](https://aclanthology.org/P16-1008/)

一个可解释的候选定义是：在每层每头 cross-attention 中维护 `c[t,j]=Σ(u<t) a[u,j]`，以 `score[t,j] = q[t]·k[j]/sqrt(d_head) − λ[layer,head]·c[t,j]` 调整源位置得分。只累积过去目标步、使用 dropout 前概率；源 PAD 不参加，BOS/EOS 的处理规则应预先固定。若每层每头只增加一个非负可学习系数，两层四头仅增加 8 个参数。其变量是“历史覆盖反馈”，不是多一套普通 cross-attention。这是候选设计，不是对 Tu 等方法的原样复现，也未实现。

实现代价主要不在参数：当前训练一次并行计算所有目标位置，反馈式 coverage 却让当前 attention 依赖前面已经修正的 attention。需要逐目标步处理相应计算、处理梯度与 padding，并保证训练和自回归解码一致；beam 分支也必须各自保存/复制 coverage。用一次普通 attention 的累积和近似替代，得到的是另一种机制；只添加 coverage loss 又属于训练目标变化，不能混称同一实验。多头注意力也不等同于逐词翻译覆盖，简单抑制重复关注可能损害一个源词对应多个目标词的正常翻译。

目前仅有整体 BLEU 和 CE，没有缓存预测证明重复/漏译是 Transformer 的主要错误。它可以作为未来有针对性的研究，但不足以成为本轮立即增加训练的理由。

### 4.2 局部注意力：变量清楚，任务契合度偏低

局部注意力通过限制可关注的源位置引入局部性假设。原始局部对齐方法使用一个窗口，并可预测窗口中心；与全局读取具有明确功能差异。[Effective Approaches to Attention-based Neural Machine Translation](https://aclanthology.org/D15-1166/)

对当前代码改动较小的候选是只限制 encoder self-attention：固定半径 w=4，屏蔽 `|i−j|>4`，decoder self-attention 和 cross-attention 保持原样，参数量不变。它测试“源端局部性约束”，而非宣称复现 Luong 的局部 cross-attention。若改为局部 cross-attention，则不能直接把源位置 j 与目标位置 t 相等视为对齐，需要处理德英词序及词数差异，并引入窗口中心预测或其他明确规则。

本任务是短图像描述。当前 manifest 的 train 源内容长度均值 12.4404、最大 44；validation 均值 12.6331、最大 33（不含 BOS/EOS/PAD）。没有长文档 attention 内存瓶颈证据，局部约束却可能损害句内非局部联系。此外，现有实现先构造完整 QK 矩阵再 mask；仅增加窗口 mask **不会减少其稠密矩阵乘法的渐近成本**，不能直接声称节省显存或加速。真正窗口计算还需要额外实现和计时验证。

### 4.3 改变头数：更干净的消融，但仍非当前必需

固定 d_model=256、其余结构相同，把 heads=4 改为 1，可测试当前多头划分是否有价值。现有 Q/K/V/out 投影尺寸不变，参数量完全不变；变量比“随意再加 Attention”清晰，现有模型也支持这一配置。但它仍需要独立运行、种子重复和原计划外的篇幅。它不能回答“Transformer 是否有 Attention”，当前课程重点也不要求此消融，所以本轮同样不推荐启动。

## 5. 按六个维度评价

| 维度 | 重复追加普通 cross-attention | Coverage 反馈 | Encoder 局部窗口 | 4 heads → 1 head |
|---|---|---|---|---|
| 理论合理性 | 只能解释为更深的源信息读取，需容量对照 | 明确针对重复/漏译，但本项目尚缺错误诊断 | 明确局部性问题，短句任务动机弱 | 明确多头划分的消融问题 |
| 与现有模型差异 | 功能同类，主要增加深度/容量 | 新增历史覆盖状态及反馈 | 新增访问范围限制 | 改变子空间划分，不新增 attention 类型 |
| 实现复杂度 | 中等，需新增残差/LN及兼容检查 | 高，涉及并行训练、状态、解码一致性 | 仅 mask 较低；真正稀疏计算较高 | 低，可使用现有构造器 |
| 参数量变化 | 单处 +263,680；两处 +527,360，所述方案仍在10%内 | 所述标量方案 +8；其他 coverage 设计需另算 | 固定窗口 +0 | +0 |
| 实验可比性 | 深度与容量混杂，需要更多对照 | 可冻结其他配置，但训练计算量变化且需诊断指标 | 可公平比较质量，速度结论必须实测 | 参数一致，需相同训练预算和种子 |
| 8页报告价值 | 低，易占用篇幅而解释不清 | 若先证实主要错误则高；当前投入偏大 | 当前偏低 | 中等，但现有主线更优先 |

即使未来实施，最低限度也应冻结 T1/T4 的数据、词表、d_model=256、2+2 层、FFN=512、lr=0.0003、dropout=0.2、Adam、batch64、FP32、teacher forcing=1、30轮上限/min_epochs10/patience5、Greedy 和长度规则；采用 seed42/2026 配对，避免只用一次新运行比较基线最优种子。评价至少包含同口径 validation BLEU-4、token CE、训练与验证分项时间、参数量；coverage 还需固定样本的重复/漏译人工核查与长度比，局部注意力还需句长分组及显存/速度。这个可比性条件说明一项新结构的可靠结论通常需要不止一项训练；本报告没有据此创建配置或安排运行。

## 6. 实现与训练成本

正式 T1/T2/T3/T4 的 suite `training_time_seconds` 分别为 4.4103、3.3328、4.3160、3.2102 小时，来自保存的累计活动计时，包含训练、完整逐句 Greedy validation 及部分工程开销，不能当成纯 GPU 训练时间。T2 已有诊断记录指出 epoch29 受到系统睡眠污染；T1 还有恢复历史。因此这些数值只能作为实际占用成本的参考范围，不能精确预测新增模型耗时。

例如 T4 的 22 轮中，`metrics.csv` 累计训练 batch 时间为 1,263.6620 秒，validation 为 9,599.6827 秒；当前不带 KV cache 的逐句生成是该记录中耗时的大项。Coverage 若迫使训练计算串行，可能额外增加时间；窗口 mask 不改变稠密计算时也不能承诺更快。两种子新实验还要复用/增加 correctness 测试及诊断分析，成本不仅是一轮运行。

当前 T2/T3 最佳 epoch 都在第 30 轮，说明固定预算下尚不能断言它们已经充分收敛。这是现有结果的解释边界，不足以推导应该添加 Attention，也不授权延长已有训练。现有搜索是有限的顺序学习率/dropout 对照，Attention 继承 GRU 配置，没有独立调参；这比“少一个 Transformer + Attention 名字”更值得在报告中如实说明。

## 7. 反向核查与最终建议

| 关键结论 | 最可能的错误前提 | 核查结果 |
|---|---|---|
| Transformer 已有三类 attention | 代码只定义了模块却未调用 | encoder/decoder forward 均实际调用；source memory 进入 cross-attention；mask 行为已有测试覆盖 |
| 不必补一个同名新模型 | 课程硬性要求 Transformer 再加 attention | 原题只明确要求在 RNN 中加入 Attention 作为加分项，没有这一额外要求 |
| 当前 coverage 优先级低 | 已有预测证明大部分错误是重复/漏译 | 当前 outputs 仅见 engineering/suite，缺少该类缓存预测诊断，不能把推测当作已证实问题 |
| 局部 attention 未必带来速度收益 | 加 mask 就等于稀疏计算 | 当前代码先计算完整 score 矩阵，窗口 mask 本身不改变这一事实 |

**唯一最终建议仍是 A：不增加新的正式训练。** 现有十项已经覆盖基础架构、GRU 注意力、有限学习率/dropout 对照和第二随机种子，足以组织一份有数据支撑的 8 页报告。最有价值的下一阶段是完成原计划的统一评价、Beam 对照、曲线、长度分组及真实翻译案例，解释已经观察到的差距。这些属于原实验计划的完成工作，不是本报告推荐的 C 类新增实验；本轮没有执行它们，也没有擅自进行 test 评价。

本结论不声称 attention 改进永远无效。若后续按原计划取得了稳定的重复/漏译证据，可以再讨论 coverage 研究；在当前证据和篇幅约束下，不应为了增加实验数量机械堆叠模块。
