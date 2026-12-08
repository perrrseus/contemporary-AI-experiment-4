# 正式恢复执行记录

2026-12-05 13:33:51 +08:00启动后台队列（launcher PID15088，实际训练PID40928），详细见recovery_launcher.json。启动前确认无旧训练/调度进程，没有STOP文件；suite锁和run锁有效。

G1/G2/G3已完整校验并跳过。T1使用原latest.pt：epoch26,next_batch454,global_step11804；重做第26轮完整验证，不重复该轮训练更新。

正式恢复后第26轮验证成功提交，并完成第27轮训练。新latest经过CRC、schema及实际加载校验：epoch27,next_batch454,global_step12258,history26。证据见recovery_first_new_checkpoint.json。原故障发生的epoch末保存路径已在真实运行中成功通过。

实时日志：outputs/suite/recovery_20261205_133351.log；错误日志同名前缀.err.log。内存时间序列：recovery_memory_timeline.jsonl。进程初始化/验证约3.46GB，进入训练后约4.43GB提交内存，后续持续采样。记录不将尚未完成的实验标成完成；最终状态见suite_summary.json。
