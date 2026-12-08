# T2训练完成后的队列状态诊断（只读）

诊断采样：2026-12-05 19:28–19:31，Asia/Shanghai。

## 结论与八项回答

1. **T2已完成全部30轮训练及第30轮验证。** 实际CPU加载latest.pt得到status=completed、epoch=31、next_batch=0、global_step=13620、history长度30；最佳轮次30，BLEU-4=35.94601192217952。epoch31表示下一轮游标，实际没有训练第31轮。
2. **当前队列正在运行T3，不是T2。** suite中T3状态running，started_at=2026-12-05T17:21:19+0800，配置lr=0.0003、dropout=0.3、seed=42；学习率来自T1的实际验证优势。T3 latest实际加载结果：epoch15、next_batch454、global_step6810、history14，best_epoch14、BLEU-4=33.48641373661917。
3. **“尚未进入T3”的前提不成立。** T2在17:21:15写出最终日志，调度器约4秒后已记录T3开始。T3的日志、指标和checkpoint此后持续产生，最近已到第15轮。
4. **不是T2的post-training evaluation。** 正常的是T3每轮训练后的完整validation。根据T3前置checkpoint及日志，采样时定位在第15轮训练完成后的验证/提交区间，主要预期调用validate→generate→BLEU。没有暂停目标或注入栈采样，不能将该阶段定位冒称为某个瞬间C/CUDA函数的直接栈证据。
5. **没有队列卡在T2或等待T3启动的证据。** 活进程、T3多轮产物、CPU增量和当前checkpoint互相印证。此诊断不等于对未来所有时刻作无死锁保证。
6. **Epoch29异常耗时主要来自电池触发的系统睡眠。** 睡眠时段约2786.10秒，几乎完全解释该轮train_seconds的异常增量，详见下文。
7. **当前无需停止、重启或修复队列。** 应继续观察T3自己的运行目录，而不是已完成T2的目录或只看suite文件更新时间。
8. **不建议为此次“停滞”修改训练逻辑。** 若以后改进可观测性，可另行增加当前run/epoch/batch/phase心跳；若做训练速度报告，应标记睡眠污染的计时，不能将2813秒当作纯计算耗时。本轮未实施任何修改或电源设置调整。

## 进程与资源

PID30248不存在，是历史故障进程。PID15088仍在，父PID37404，启动于13:33:51.396；PID40928仍在，父PID15088，启动于13:33:51.516。两者命令均为项目.venv-gpu\Scripts\python.exe -u scripts/run_all_experiments.py --resume。15088符合Windows虚拟环境启动器父进程的表现，实际执行队列的是suite.pid=40928的子进程。

|项目|PID15088|PID40928|
|---|---:|---:|
|线程数|1|50|
|Private Bytes|831488|4624084992|
|Working Set（19:28采样）|61440|560111616|
|10.01756秒内CPU秒数增量|0|9.90625|
|单核口径CPU利用率|0%|98.89%|

机器24逻辑处理器，40928按整机容量折算CPU约4.12%。首次CPU采样因读取旧Process对象时计数继续变化得到无效负差值，已舍弃；上表使用采样开始时立即保存的数值与结束数值相减。

没有发现40928派生的其他Python训练子进程。另有PID32124/6848/24600，为另一个课程的Jupyter服务/内核，不属于当前套件的父子链。

19:28 NVIDIA-SMI：RTX4060 Laptop、1263/8188MiB、GPU-Util39%；40928为唯一列出的计算型Python进程，另有QQ/Steam/Epic等图形进程。GPU占用是辅助证据，不单独用于判断运行状态。当前可用物理内存4039080KiB，可用虚拟内存16614268KiB；页面文件当前1484MiB、历史峰值23769MiB。没有依据把历史页面文件峰值当作此刻内存耗尽。

## 实际调用链

- scripts/run_all_experiments.py选择项目解释器后调用experiment_suite.main；没有另外启动评价服务。
- code/train.py:207起执行训练循环。每轮训练后，248保存验证前状态，252附近调用原validate；validate（40–75）对完整validation计算CE，再逐句调用generate，beam_width固定1，最终调用bleu_scores。
- code/decode.py生成每句时只编码一次，随后逐token解码，max_length及beam循环均有界；会有Tensor→Python及GPU同步开销，但这属于每轮validation。
- code/metrics.py:17的bleu_scores计算SacreBLEU；BERTScore在另一个score_texts函数内（30、52行），训练调用链没有调用它。
- 最后一轮验证结束后，train.py:281–294推进sampler、设置completed/early_stopped、保存latest、按需best、metrics.csv和train.log，然后返回。不存在额外的最终Greedy/Beam3/Beam5、BERTScore、完整test评价。
- 返回后experiment_suite.py:215–219释放trainer、gc.collect、torch.cuda.empty_cache，再inspect_run重新加载latest/best，核对配置、指纹、历史、最佳权重和形状。随后220–221写入统一状态，下一项通过config_for/select_config依据验证BLEU确定配置并启动。
- 重载checkpoint、GC和CUDA缓存清理可能花费时间，但T3已启动并推进14轮，说明T2已通过这些步骤。没有未返回的训练子进程链。suite和run锁均timeout=0，竞争时应报错，不会无限等待锁。实验矩阵、epoch/batch和解码长度均有限。

## 输出文件核对

suite_summary.json：status=running，pid=40928，updated_at=2026-12-05T17:21:19+0800；T2=completed、T3=running，A1/G4/T4/A2=pending。errors只包含此前T1的CPUAllocator历史错误，没有新增T2/T3异常。

**suite仅在实验开始/结束/异常等阶段更新，不是每batch或每epoch心跳。** 因此17:21以来没有修改时间变化与T3正常运行完全相容。已完成T2文件不再更新也是正常行为。旧recovery launcher日志最后更新时间13:38，不能将其当作当前唯一进度源；本次使用各run日志和checkpoint交叉检查，没有为修复该旧日志而干预进程。

T2目录全部文件（2026-12-05，本地时间）：

|文件|字节|最后写入时间|
|---|---:|---|
|config.yaml|406|14:01:11|
|parameters.json|87|14:01:11|
|latest.pt|126402211|17:21:08|
|latest.prev.pt|126402083|17:21:11|
|best.pt|31568143|17:21:13|
|best.prev.pt|31568143|17:21:14|
|metrics.csv|4709|17:21:15|
|train.log|19744|17:21:15|

T3 config.yaml创建于17:21:20；metrics.csv和第14轮日志更新于19:26:47，best.pt约19:26:45，latest.pt约19:28:06。最后训练batch日志为Epoch15、Batch444/454、GlobalStep6800；checkpoint包含随后完成的454/454、GlobalStep6810。两份checkpoint读取前后mtime/size均一致。

outputs下仅engineering和suite目录，没有正式test/validation评分输出目录正在生成。训练内validation只写入各run的metrics/history，不另写完整预测文件。

## Epoch29耗时证据

系统日志：

- 16:25:28.077，Kernel-Power事件524：Critical电池触发器条件满足。
- 16:25:29.055，Kernel-Power事件42：进入睡眠，原因Battery。
- 17:11:54.599，Power-Troubleshooter事件1明确给出睡眠UTC08:25:28.0781475、唤醒UTC09:11:54.1786369，即本地16:25:28至17:11:54，持续2786.1004894秒。
- 17:11:51.500，Kernel-General事件1记录从硬件时钟同步，时间跨度2780409ms；不能把事件列表中16:25:31的107事件单独当作真实完整唤醒时刻，应结合上述Troubleshooter时间对。

数值对应：2813.6151454 − 2786.1004894 = **27.514656秒**。相邻Epoch28训练26.541657秒、Epoch30训练28.706034秒。扣除睡眠后的剩余区间与正常轮次吻合，但它仍包含正常数据整理/传输/同步等开销，不是精确GPU kernel时间。

train.py:220先同步GPU，再于221开始perf_counter计时，区间覆盖batch整理、传输、前后向、Adam及末尾CUDA同步，234累加。checkpoint保存位于计时累加之后（242），故保存耗时不直接计入train_seconds。程序睡眠/等待若跨越该区间，会被计入墙钟式elapsed计时；它不是CPU time或CUDA事件计时。

16:00–17:25查询范围未发现Resource-Exhaustion或Display/nvlddmkm错误事件。没有逐batch历史采样可排除毫秒级争用、分页等所有影响，但不需要假设数据加载阻塞或新checkpoint故障来解释2786秒异常。数据已预处理且num_workers=0，未发现此阶段等待数据加载子进程。系统睡眠证据及数值差足以确定主要原因。

## 只读边界与建议

本轮仅查询进程/资源/事件、读取源码/日志/状态，并在独立诊断Python中CPU map_location读取checkpoint；设置PYTHONDONTWRITEBYTECODE以避免生成pycache。未实例化训练器、未启动调度器、未执行任何评价或训练、未附加会暂停目标的调试器，未向目标发送信号。没有修改或删除锁、suite状态、checkpoint和正式配置。唯一新增交付文件是本报告。

当前建议是不干预队列。长实验使用稳定电源并留意电池/睡眠状态；本轮不修改Windows全局电源策略。未来若授权改进心跳日志，仅改变可观测性；如调整计时展示，应保留原始耗时并附睡眠标记，不重写历史实验指标或改变评价口径。
