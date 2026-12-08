# 内存与可靠性修复

仅修改code/checkpoint.py与code/experiment_suite.py。模型、train.py、配置、数据、解码和指标代码哈希不变；原始文件保存在recovery_backup。

checkpoint：使用兼容pickle格式的专用Unpickler，finally清除persistent_load回调和memo，解除C层保留的存储引用；不修改PyTorch安装，不丢弃任何返回的Tensor/Adam/RNG/sampler。普通加载后执行GC。新保存先在同目录临时文件序列化并fsync，再逐记录CRC校验与mmap模式schema加载；同样采用有界Unpickler并关闭映射后替换。旧版本验证使用mmap，避免再申请完整CPU副本。全部成功才发布新latest；旧latest有效时先原子备份为latest.prev。latest/best各自独立备份。失败清理临时文件，旧版本不被覆盖。仅内存异常最多重试一次，先GC/empty_cache；磁盘等错误不会被当作成功。

调度：仅在最新完整训练checkpoint无法读取时检查latest.prev，确认配置/数据/runtime、模型/Adam形状、非空Adam、RNG和有限值，保存损坏文件到独立recovery目录，校验复制文件后恢复latest；保留previous，记录恢复事件。配置不匹配不会用回退绕过。有效latest始终优先。suite锁与run锁、STOP和失败停止机制保留。

验证：25项checkpoint/精确续训/调度回归通过；最终7项重试/坏临时文件/回退及调度回归通过（两组含重叠用例，不将其宣称32个独立测试）。T1副本完整往返、CUDA非空Adam、下一训练样本前向反向有限值通过；从latest.prev的11700开始，连续两步和1+暂停恢复+1的模型、Adam、RNG、sampler、loss累计严格相等，到11702。latest本身处于26轮验证前，CUDA预检使用其权重及独立样本batch，不向原文件提交更新。

20次真实126MB级checkpoint保存+加载压力检查Private Bytes稳定约3.468–3.477GB；异常压力通过注入MemoryError、写入失败、坏文件和替换失败验证，不耗尽整台机器。证据为recovery_validation/results.json、recovery_tests.txt、recovery_final_tests.txt。

严格迁移见recovery_source_migration.json：保留旧/新哈希、原suite备份、改变范围和测试证据。仅checkpoint源指纹迁移，scheduler旧新单独记录；其余源哈希和data_fingerprint仍严格检查。原错误历史保留，未删除套件状态以绕过检查。G1/G2/G3文件哈希保存在recovery_completed_hashes.json。
