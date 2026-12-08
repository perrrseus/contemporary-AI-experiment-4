# 最终评价执行与恢复说明

本轮只进行推理和评价，不调用训练器或优化器。六个模型、配置、种子、checkpoint SHA256、数据指纹、解码条件和固定30句案例集合在 frozen_plan.json 中预先固定。

1. 验证准备：seed42 的 G1/A1/T1 各执行 Greedy/Beam3/Beam5；seed2026 的 G4/A2/T4 执行 Greedy。复用 code/evaluate.py，验证可跳过 BERTScore，每个条件计时一次，仅为冻结协议提供证据，不作为测试速度表。
2. 协议冻结：调用原 freeze_protocol，生成 protocol_seed42.json 与 protocol_seed2026.json。报告所有既定测试解码条件；不依据 test 更改模型、宽度或 alpha。
3. 正式 test：共12个条件。每个条件预热5句、完整原顺序测试集重复3次，记录同步后的耗时中位数。batch1、max_length80、alpha0.6；指标使用原 metrics.py。A1 Greedy 额外非计时导出真实自回归注意力。
4. 评分：指定 deberta-large-mnli 固定缓存离线加载，默认 batch64/idf=False/rescale=False，lang=en。CUDA OOM 时只用已保存预测在 CPU 重试评分，不改参数。scoring_timing_*.json 记录模型/分词器加载和评分阶段；指标总时间在 metrics.json，均排除于翻译计时。
5. 恢复：run_evaluation.py 具有队列锁，后续 worker 具有条件锁；完整指标校验后跳过，已生成预测直接执行 score。异常写入 logs/events.jsonl，保留所有已完成文件。若进程仍在执行，不应再启动第二个队列。
6. 结果整理：build_materials.py 从真实日志、完整预测及指标生成表格图；最终仍需定性检查案例、查看图像及执行独立核验。

从项目根目录执行/恢复：

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
& ./.venv-gpu/Scripts/python.exe -u outputs/final_evaluation/run_evaluation.py
& ./.venv-gpu/Scripts/python.exe outputs/final_evaluation/build_materials.py
```

入口脚本内设置离线环境和项目HF缓存。status.json 是阶段状态，logs 中各条件日志保存异常及评分进度。生成阶段现有评价函数在完成该条件所有重复后才写出预测，因此没有逐句持久化进度；已完成条件不会因恢复而重复。若中断发生于一个尚未完成的条件，该条件需重新生成，完整预测已存在时只重试评分。

训练时间图分为累计 batch elapsed 与累计 active elapsed；前者仍包括传输/同步等，不能称为纯 GPU kernel 时间。T2系统睡眠保留在原始数值中并独立注释，不静默扣除。代表性训练曲线使用seed42 G1/A1/T1，额外BLEU曲线展示对应第二种子。

本文件是执行设计，不是已完成结果报告。最终总结待12项测试全部结束、独立核验与案例审阅后写入 FINAL_EVALUATION_REPORT.md。

## 已批准的实现更新

2026-12-06用户明确同意采用经过上界证明、72组真实checkpoint精确对照及815组输出契约对照验证的 Beam 等价提前停止副本。原 code/decode.py 保持不变；所有正式test条件统一通过evaluation_worker调用该副本，记录decoding_implementation.json中的SHA256。max_length、alpha、宽度及所有模型参数均不变。已完成的G1 Greedy validation复用；尚未完成的旧G1 Beam3进程在保留日志后停止并重做。详情见BEAM_EQUIVALENCE_REVIEW.md。
