# 统一实验调度实现与验收

- 入口：`python scripts/run_all_experiments.py --resume`，自动选择项目GPU虚拟环境。
- 实现：`code/experiment_suite.py`，复用原Trainer、checkpoint和select_config；未修改模型、训练算法、正式配置、验证口径或原报告模板。
- 固定次序：G1、G2、G3、T1、T2、T3、A1、G4、T4、A2。学习率/dropout只用实际validation BLEU-4选择；平局按loss、best_epoch和稳定候选顺序。
- G1真实核验：latest状态early_stopped，完成24轮，最佳19轮，BLEU-4=18.224298794703746；active_seconds=3905.288051499985。latest/best权重、配置和metrics.csv一致，直接复用。
- 原子JSON/CSV状态写入outputs/suite。进程独占suite锁和run锁；每个实验开始前保存running状态，结束后保存指标、耗时、权重路径。失败保留错误和traceback，停止后续实验；正常早停继续。
- 恢复重新核验checkpoint，而非只相信suite状态或日志。拒绝配置、数据、PyTorch及训练源码版本变化。损坏的完成结果不会当作成功跳过。
- Ctrl+C使用原安全边界暂停机制，不会自动启动下一项。后台可用outputs/suite/STOP请求暂停；恢复前须删除STOP。
- 集成测试使用小型CPU合成数据、真实Trainer和checkpoint，不产生正式实验指标。覆盖全部10项、第二学习率胜出、早停成功、重复启动无训练、暂停恢复、异常停止后续跑、指标损坏、配置/数据变化。
- 测试输出：suite_tests.txt。正式实验实时状态：../suite/suite_summary.json及suite_summary.csv。训练耗时为Trainer的active_seconds，包含验证及运行内开销；不会把进程离线时间记入训练耗时。

## 正式启动确认

最终回归：44 passed（suite_tests.txt），包含调度集成、现有配置选择及精确断点续训测试。

已于2026-12-04 19:06（Asia/Shanghai）后台启动，启动PID=223868；详细启动信息见outputs/suite/launcher.json。G1已校验并跳过，G2已实际完成首轮训练和全量验证：validation BLEU-4=3.7770169820630124，随后自动进入第2轮，global step已达900。启动核验时错误日志为空。该数值只是G2第1轮结果，不是最终最优值。

后台队列持续运行；本启动验收记录不声称全部10项已完成。最终完成状态、选优配置、最佳checkpoint和异常列表以suite_summary.json为准。
