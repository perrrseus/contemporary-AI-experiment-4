# P4 实验设计与 8 页报告规划

本文件记录升级后的工程设计，不包含训练结果。原始 `实验报告模板.docx` 与课程 PDF 保持不变；正式报告在用户完成实验后，填入真实数据并沿用原模板章节、样式和版式。暂不生成含虚构结果的 report.pdf。

## 研究主线

在参数接近时比较 GRU 与自建 Transformer 的生成质量、收敛和成本；再比较 GRU 加入 Attention 的变化，以及同一模型采用 Greedy/Beam 3/Beam 5 的变化。热图、源句长度分组与错误案例解释观测结果，不当作额外训练项目。

## 已冻结的设计

- 数据：bentrevett/multi30k，德译英，原始 train 29000 / validation 1014 / test 1000。
- 预处理：NFC、空白规范化、Moses 分词、保留大小写，仅 train 建词表，最低词频 2。参考英文保留原文。
- GRU：Embedding 256；单层单向 Encoder/Decoder hidden 512；512→256→Vt 输出。
- Transformer：手写正弦 PE、Q/K/V、多头缩放点积注意力、2 层 Encoder、2 层 Decoder、交叉注意力、FFN 512、Post-LN；d_model 256，4 heads，两端 final LN。未使用 nn.Transformer 或 nn.MultiheadAttention。
- Attention GRU：scaled dot product 读取所有有效源位置，拼接 decoder hidden 与 context，以1024→256融合；比 GRU 多131072个参数。
- 两基础模型可训练参数相差140032；实际数值由 preflight 在准备真实词表后统计并核对10%限制。
- 训练：Adam、FP32、batch64、teacher forcing1、dropout0.2、clip1、30 epochs上限、最早10 epochs停止、patience5。按有效目标token汇总CE。
- 验证：每epoch完整validation CE与Greedy corpus BLEU-4；BLEU优先、loss打破平局，选择checkpoint。
- 搜索：基础模型各两个学习率，再以胜出学习率比较dropout0.3；Attention继承GRU最佳设置。预算7次或统一追加第二seed至10次，必须在测试前确定。
- 解码：三个模型均比较1/3/5宽度，alpha0.6；上限由train目标长度决定；EOS停止，禁BOS/PAD；不做KV cache。
- 评价：SacreBLEU累计1/2/4阶（13a、exp、不lower、effective_order=False）；ROUGE-L逐句F1宏平均；BERTScore指定deberta-large-mnli默认评分参数和F1.mean。
- 长度组：只按train源句长度三分位点冻结；测试组内重算语料BLEU4、平均逐句BERTScore，并报N与OOV。

## 公平性与结论范围

保持数据、词表、参数预算、搜索次数、种子集合、停止规则、生成与评价入口一致。最优学习率可以不同；参数相近不意味着FLOPs或时间相同。主表使用三个模型的Greedy结果，Beam单列同权重对照。Attention额外参数及训练时间必须报告。

两种子仅供初步稳定性判断，不宣称统计显著。CPU位级断点恢复测试通过不等于已证明跨GPU、跨软件版本位级一致。热图来自实际生成轨迹，只展示模型对齐现象，不作因果证明。成功和失败案例须同样呈现。

## 模板内篇幅

| 页 | 模板位置与主要内容 |
|---|---|
| 1 | 实验目的、真实环境、任务定义 |
| 2 | 原理/方法：数据、三模型、自建结构、参数量 |
| 3 | 方法：训练、有限搜索、checkpoint选择、指标口径 |
| 4 | 定量结果：调参表、loss/验证BLEU曲线、训练与验证时间 |
| 5 | 定量结果：三个Greedy模型五项指标、种子稳定性 |
| 6 | 可视化分析：Attention对照、句长分组、成功/失败热图 |
| 7 | 可视化分析：Beam质量速度、长度变化和错误案例 |
| 8 | 讨论、总结、局限、参考文献 |

每张图表都要回答一个问题；参考文献也计入8页。先删重复表格和泛化理论，不缩小模板字体挤页。不得保留模板中的A100、Ubuntu、Accuracy或示例提升数字作为事实。

## 后续正式验收

1. 数据版本/数量/词表/OOV统计齐全，真实参数量差异<=10%。
2. 最多10个用户逐个启动的正式实验，搜索结果仅由validation选择。
3. 日志包含每epoch loss、验证BLEU、时间和best epoch，训练中断可恢复。
4. 三模型Greedy五项指标完整，九种推理条件均以冻结协议评价。
5. Attention热图真实自回归、分组阈值来自train、错误样例可追溯。
6. 原模板导出的report.pdf<=8页；zip只包含code/、report.pdf、README.md、requirements.txt，不含数据/模型/缓存。

## 技术依据

- [课程指定数据卡](https://huggingface.co/datasets/bentrevett/multi30k)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [SacreBLEU](https://github.com/mjpost/sacrebleu)
- [BERTScore](https://github.com/Tiiiger/bert_score)
- [PyTorch 2.11 安装版本](https://pytorch.org/get-started/previous-versions/)
