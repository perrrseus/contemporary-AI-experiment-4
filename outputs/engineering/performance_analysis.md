# Transformer验证性能分析

与checkpoint内存修复分开处理，本轮未修改decode.py、模型、train.py或指标。

现有validation执行全量1014条，teacher-forced CE按batch64计算，然后逐句greedy生成（beam_width=1，不是Beam3/5）。每句encoder仅执行一次并缓存memory；decoder每步重算完整已生成前缀，无KV cache。逐步stable argsort全词表、isnan/isinf布尔转换、indices.tolist和概率item都有GPU/CPU同步；每步创建token、前缀、mask及复制decode state也增加开销。没有反复加载数据或重新分词输入；最后按原流程反分词计算BLEU。

T1常规验证约425–518秒，第5轮2027.86秒，第6轮210.21秒。上述算法开销解释整体耗时高；第5轮异常尖峰也可能受系统内存压力、分页或外部负载影响，没有当时性能轨迹，不能断言唯一原因。

可研究greedy特化argmax（需维持相同tie-breaking）、减少重复同步/状态复制；须先逐token及分数验证等价。批量生成、KV cache可能改变浮点计算次序，未证明逐位等价前不应用于正式实验。本次优先修复确定的内存故障，保留完整验证、max_length80、FP32、长度惩罚及BLEU口径。没有通过少评估样本或跳过验证提速。
