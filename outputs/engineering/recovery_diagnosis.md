# 故障诊断

Windows事件2004证明训练PID 30248提交内存在02:58达46.57 GB，03:07达47.32 GB，03:12达47.75 GB，系统报告虚拟内存不足。03:14在torch.save的storage.cpu申请8,217,600字节失败。失败位置是CPU分配，不是CUDA OOM。

当前物理内存约15.71 GiB，可用约4.64 GiB；系统报告虚拟内存总量约41.99 GiB、可用约21.42 GiB（诊断时采样，不是故障瞬间的Commit Limit）。页面文件系统自动管理，已分配26900 MiB，当前使用1068 MiB、峰值23769 MiB；C盘空闲约69.84 GiB。未修改页面文件或关闭其他应用。故障历史精确Commit Limit未被日志保留，不能由当前值反推。

根因证据：本机PyTorch 2.11.0反序列化的C Unpickler保留persistent_load回调及memo引用，关联load_tensor/loaded_storages。旧保存流程每次检查旧checkpoint都会完整反序列化约126MB的Tensor。重复12次load/del后进程Private Bytes从1.715 GB升到3.602 GB；gc.collect未释放，继续逐次GC仍线性增长，mmap也未解决。专用Unpickler在load完成的finally清理回调和memo后，16次加载稳定在1.862–1.876 GB。证据见recovery_memory_probe.json及recovery_bounded_probe.json。这与长时间跨实验运行不断累积、最终连8MB都无法提交相符。

T1参数7,884,625个，模型FP32约31.54 MB，Adam两组动量约63.08 MB，CPU最佳权重约31.54 MB。最新checkpoint全部Tensor约126.16 MB；原保存时另加载旧完整checkpoint，增加CPU峰值并反复触发上述累积。torch.save本身按storage逐项转CPU，未对全部GPU状态显式deepcopy。本次证据未发现Transformer计算图长期保留；验证在no_grad下运行，GPU峰值约652MB相对稳定。不能把历史进程全部内存逐字节归因，但反序列化路径的确定性累积已单独复现。

T1四文件均实际加载、形状/配置/有限值验证成功；latest与previous还检查非空Adam、step、sampler及RNG。latest=epoch26,next_batch454,global_step11804,history25；latest.prev=epoch26,next_batch350,global_step11700。best=epoch25 BLEU4 37.299050903016635；best.prev=epoch22 BLEU4 37.14842665332951。第26轮训练更新全部保留，只需重做未提交的第26轮验证。最新权重优先，无需回退。

T1全部原文件已复制至recovery_backup，备份前核查磁盘空间，manifest记录大小/mtime/SHA256并逐文件比对。G1/G2/G3通过checkpoint与CSV交叉核验，最佳BLEU4分别18.224298794703746、17.27151822366538、17.400069641931694。均不重训。

恢复后13:36通过GetPerformanceInfo直接采样：CommitTotal=25,905,201,152 B，CommitLimit=45,081,128,960 B，CommitPeak=68,413,153,280 B，当前可用物理内存4,404,785,152 B。CommitPeak为本次系统运行历史峰值，不是故障瞬间Limit。原始值见recovery_commit.json。
