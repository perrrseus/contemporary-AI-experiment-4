# P4 十项正式训练最终工程验收

验收日期：2026-12-06，Asia/Shanghai。范围：G1、G2、G3、T1、T2、T3、A1、G4、T4、A2 的训练产物与工程机制。

**结论：PASS WITH MINOR ISSUES。十项训练正常结束，20 个正式 checkpoint 可在 CPU 上加载，指标、日志、配置、模型结构及早停一致，未发现使训练结果失效的实质问题。保留事项主要是 T2 的睡眠污染计时和历史文档的阶段性描述。此结论只覆盖训练阶段，不代表完整课程报告、测试集评价及提交包已经验收。**

本次没有启动正式训练、恢复正式队列或运行测试集评价，没有修改模型、正式配置、checkpoint、原日志及原实验汇总。测试使用临时目录中的微型合成数据或 mock。核验脚本仅实例化 CPU 模型、加载已有状态并比较；没有对正式模型执行训练更新。

## 1. 队列完成情况

`outputs/suite/suite_summary.json` 与 CSV 的十项记录完全一致。队列最终 `status=completed`，`updated_at=2026-12-06T06:15:24+0800`。当前记录中 running=0、pending=0、failed=0，completed=3、early_stopped=7，十项 `error` 均为 null。`early_stopped` 是正常终态。

| ID | 状态 | Best Epoch | 最后完成 Epoch | latest 下一轮游标 | Global Step | 未改善计数 | 六件产物／两份 checkpoint |
|---|---|---:|---:|---:|---:|---:|---|
| G1 | early_stopped | 19 | 24 | 25 | 10896 | 5 | 完整／通过 |
| G2 | completed | 29 | 30 | 31 | 13620 | 1 | 完整／通过 |
| G3 | early_stopped | 10 | 15 | 16 | 6810 | 5 | 完整／通过 |
| T1 | early_stopped | 25 | 30 | 31 | 13620 | 5 | 完整／通过 |
| T2 | completed | 30 | 30 | 31 | 13620 | 0 | 完整／通过 |
| T3 | completed | 30 | 30 | 31 | 13620 | 0 | 完整／通过 |
| A1 | early_stopped | 13 | 18 | 19 | 8172 | 5 | 完整／通过 |
| G4 | early_stopped | 22 | 27 | 28 | 12258 | 5 | 完整／通过 |
| T4 | early_stopped | 17 | 22 | 23 | 9988 | 5 | 完整／通过 |
| A2 | early_stopped | 13 | 18 | 19 | 8172 | 5 | 完整／通过 |

六件产物指 `train.log`、`metrics.csv`、`config.yaml`、`parameters.json`、`best.pt`、`latest.pt`，均存在且非空。各运行路径和逐项结果见 [结果分析](final_results_analysis.md)；底层核验项及 SHA256 见 [机器可读验收证据](final_acceptance_evidence.json)。所有 latest 的 `next_batch=0`，下一轮游标 31 不表示训练过第 31 轮。

### 历史异常与当前问题的区分

`errors` 保留一条 T1 的 `DefaultCPUAllocator: not enough memory` 历史错误。不能用 `errors` 非空判定当前失败，也无需清空它。

恢复证据链为：`recovery_diagnosis.md` 定位 CPU 内存问题；`recovery_fix.md` 记录有界反序列化和原子保存验证等修复；`recovery_source_migration.json` 记录源码迁移；`recovery_execution.md` 记载从 T1 epoch26、next_batch454、global_step11804 恢复，重做该轮验证；`recovery_first_new_checkpoint.json` 记录随后推进到 global_step12258；当前 T1 已完成到 epoch30、global_step13620。此次独立加载最终 checkpoint，证实恢复后继续推进并达到正常终态，而非仅依赖旧恢复报告的描述。

`T2_post_training_diagnosis.md` 中“T3 running、其他 pending”是 12 月 5 日的历史快照；当前终态以最终 suite 与本次检查点核验为准。没有发现尚未解决的队列失败记录。suite 保留 pid 只是运行元数据，不能单凭字段存在判断训练仍在运行。

恢复 stdout 最后一行明确为 `SUITE completed: all 10 experiments`，对应 stderr 为0字节，STOP 文件不存在。suite.selected 的三个路径实际存在，且分别与 G1/T1/A1 的路径、配置和 checkpoint 哈希对应。详见 [队列独立核验](final_queue_audit.json)。本次宿主 CIM 进程查询受权限限制，沙箱进程列表不足以证明宿主完全没有遗留进程；队列完成的判定依靠终态、结束日志和完整产物，不把受限的进程查询当作额外证明。

## 2. 工程正确性与 checkpoint 完整性

本次执行 `.venv-gpu/Scripts/python.exe outputs/engineering/final_acceptance_audit.py`，设置 `CUDA_VISIBLE_DEVICES=''`、离线和禁止写入 pycache，PyTorch 为 `2.11.0+cu128`。所有正式 checkpoint 使用 `torch.load(..., map_location='cpu', weights_only=False)` 读取本项目可信本地文件；检查前后 `torch.cuda.is_initialized()` 均为 false。

| 检查 | 方法 | 结果 |
|---|---|---|
| 最佳轮次与 BLEU | 从 CSV 按 BLEU 降序、同分 loss 升序、再取较早 epoch 独立重算 | 10/10 与 suite、best、latest 一致 |
| 日志与 CSV | 比较每个已完成 epoch 的全部字段 | 全部逐字段一致，epoch 连续且无重复 |
| latest 历史 | 与 CSV 全量历史逐字段比较 | 全部一致 |
| 模型结构 | 按各运行 config 与真实词表实例化，再 strict=True 加载 best/latest | 20/20，无缺失、多余 key 或形状不符 |
| 最佳权重备份 | 比较 best.model_state 与 latest.best_model_state | 全部逐张量严格相等 |
| 参数统计 | 对实例化模型重新按 embedding/body/output 统计 | 10/10 与 parameters.json 一致 |
| 非有限值 | 扫描指标、日志 JSON、checkpoint 浮点状态（含模型、Adam） | 未发现 NaN、Inf；日志无数值失败记录 |
| 优化器状态 | CPU Adam 加载已有状态，核对一二阶矩形状、步数 | 全部可加载，step 等于最终 global_step；未执行 optimizer.step |
| 进度与样本数 | 29000/64 向上取整=454 batch/epoch；含 EOS 的目标 token=406531/epoch | 所有 epoch 的 step/token 计数一致 |
| 早停 | 逐 epoch 重算 best/is_best、连续未改善计数与第一次允许停止时点 | 10/10 一致 |
| 配置及数据身份 | run config、suite config、best/latest config 和 fingerprint 交叉比较 | 全部一致 |
| 引用路径 | 从 ID/model/run_name 构造预期目录，对照 suite checkpoint/latest 路径 | 无跨目录误引用 |
| 耗时来源 | suite.training_time_seconds 与 latest.active_seconds 精确比较 | 全部相等；它不是纯 GPU 时间 |

早停规则来自 `code/train.py`：BLEU 严格变好，或 BLEU 完全相同但 CE 更低时更新最佳；否则累加未改善次数。达到 `min_epochs=10` 且未改善次数达到 `patience=5` 时停止。T1 在 epoch30 同时达到最大轮数和早停条件，代码先判断早停，故记录 `early_stopped` 正确。其余 6 项早停同样发生在 best epoch 后第 5 个未改善 epoch。G2、T2、T3 未先触发早停，正常跑到 max_epochs=30。

`latest.pt` 含模型、非空 Adam、Python/NumPy/torch CPU/CUDA RNG、采样器、epoch/batch/global_step、最佳权重、最佳指标、早停计数、完整 history、当前 epoch 累计量和 runtime。scheduler/scaler 为 None 与固定学习率、FP32 实现一致。CPU 加载验证证明文件及结构可用；本轮未在正式 CUDA 状态上实际续训，因此不把本轮核验称为“重新验证完整正式续训轨迹”。精确续训正确性由本轮合成测试及已有真实 T1 恢复证据共同支持。

需要区分“记录一致”与“重新生成 BLEU”：训练未保存每轮完整预测，本轮没有重新执行完整验证生成，因此 BLEU 数值验收是原始记录与权重元数据的一致性核验，结合指标代码和测试确认口径；没有声称从逐句预测独立重算了十项 BLEU。

## 3. 数据、配置与实验变量

重新调用只读 `load_prepared(..., verify=True)`，验证 manifest 自身指纹、全部五个数据／词表文件 SHA256、划分计数、样本 ID 顺序、token ID 与词表编码的一致性。此操作读取测试数据以校验存储完整性，不生成测试集预测、不计算测试集指标。

数据统一为 `bentrevett/multi30k`，固定 revision `4589883f3d09d4ef6361784e03f0ead219836469`；train/validation/test=29000/1014/1000；德语词表 8025，英语词表 6225。全部 checkpoint 数据指纹为 `e80b8576db014ecfa21dd501d600050ab73fadff7defea2016964fb99ce2d0c7`。词表只从训练集生成，min_freq=2，NFC、Moses 分词、保留大小写和标点，PAD/UNK/BOS/EOS=0/1/2/3。

| 项目 | 应保持一致的设置／有意变化 |
|---|---|
| 数据与词表 | 上述划分、指纹、词表及预处理统一 |
| 结构 | GRU 与 GRU+Attention：embedding256、hidden512、1层；Transformer：d_model256、4 heads、encoder2层、decoder2层、FF512；跨架构维度不同属有意设计 |
| 参数量 | GRU 7,744,593；Transformer 7,884,625；GRU+Attention 7,875,665 |
| Batch / optimizer | batch64；Adam β=(0.9,0.999)、eps=1e-8、weight_decay=0；固定 LR，无 scheduler |
| 学习率 | G1/G3/G4/A1/A2=1e-3，G2/T1/T3/T4=3e-4，T2=1e-4；是有意超参数对照 |
| Dropout | G3/T3=0.3，其余0.2；只在各基础模型胜出学习率上改变 dropout |
| 轮数与早停 | max30、min10、patience5，统一验证 BLEU 优先选择；实际停止轮数可以不同 |
| Teacher Forcing | 全部1.0；训练／验证 CE 输入右移，包含 EOS，忽略 PAD；num_workers=0、FP32、clip=1 |
| 随机种子 | 首轮搜索和 A1 用42；G4/T4/A2用2026，仅重跑各自选定配置 |
| 解码 | 训练内验证均为 Greedy/beam_width1，max_length 从 manifest 取80，alpha0.6；Beam3/5属于后续统一评价方案，未用于本轮选优 |
| BLEU-4 | 语料级 SacreBLEU，13a、exp smoothing、case-sensitive、effective_order=False、4阶、0–100；原始英文参考；不是逐句 BLEU 平均 |

基础模型参数差 `(7,884,625−7,744,593)/7,744,593=1.8081%`，低于工程自定10%阈值。GRU+Attention 相对 GRU 增加131,072参数，即1.6924%。作业原文要求参数量“接近”，并未规定10%；报告中不能将工程阈值写成教师给定值。

配置选择顺序符合原设计：G1 胜出 G1/G2 学习率比较，供 G3 改 dropout；T1 胜出 T1/T2，供 T3 改 dropout；G1、T1 分别在三次搜索中胜出，A1继承 G1超参，G4/T4分别复现 G1/T1，A2复现 A1。选择由 validation 完成，没有将 seed2026 的结果倒用于首轮超参数选择。模型、超参数和种子影响的解释限制见结果分析报告。

## 4. 训练与恢复机制验收

实现读审覆盖 `code/train.py`、`checkpoint.py`、`sampler.py`、`experiment_suite.py` 及相关测试。训练以完整 optimizer update 为安全提交点，采样器在更新成功后推进；验证前保存，验证被打断时重做验证；latest 中 history 与最佳权重先提交，再派生 CSV 与 best 文件，避免恢复后的重复记账。

checkpoint 修复后的保存机制包括临时文件、flush/fsync、CRC/schema 校验、原子替换、上一份有效状态备份、有界反序列化；调度持有 suite/run 文件锁，损坏 latest 的受控回退要求检查备份兼容性并保留恢复记录。数据、配置、PyTorch runtime 不匹配不得静默从头训练。历史恢复只迁移 checkpoint 和 scheduler 工程逻辑，模型／训练算法／数据／解码／指标口径未随故障改变。

本次实际重算 suite 记录的17项当前源码 SHA256，全部匹配；对照恢复前汇总，16项模型／训练／数据／解码／评分／配置源码保持不变，仅 checkpoint.py 变化并与迁移记录吻合，experiment_suite.py 的旧新哈希也分别对应备份与当前文件。恢复前已经完成的 G1/G2/G3 共25份受保护文件，现有哈希仍与历史清单相同。因此“恢复修复没有改变已完成实验”有直接文件证据支持。

本次复用 `code/tests` 全套测试，使用 `.venv-gpu` 解释器、CPU、离线环境，禁用 pycache 与 pytest cache。结果为 **143 passed、27 subtests passed，耗时265.47秒（4分25秒）**；JUnit 统计170个测试项，errors=0、failures=0、skipped=0，不能把143和170当作两批独立测试相加。开始时间为2026-12-06 10:04:37（+08:00），结果文件于10:09落盘；对话额度中断未导致这次测试失败，也没有为收尾重复执行测试。

原始结果见 [本轮测试日志](final_acceptance_pytest.txt) 与 [JUnit 记录](final_acceptance_pytest.xml)。测试覆盖 masks、模型前向和梯度、解码、指标、数据、checkpoint、精确恢复、调度、配置选择及评价协议的合成／mock 路径。它们是工程正确性测试，不是正式训练或正式测试集评价。

## 5. 问题、限制与最小处理建议

| 严重程度／状态 | 位置 | 发现与影响 | 最小处理 |
|---|---|---|---|
| MINOR，已说明 | T2 metrics epoch29；T2_post_training_diagnosis.md | train_seconds=2813.6151454，其中历史系统睡眠事件对应2786.1004894秒；会污染平均时长和速度解释，不是训练失败 | 保留原始值，在结果表注明；不把该时长当作纯计算时间 |
| MINOR，历史描述 | README、旧工程／恢复报告 | 有些文字描述“尚未正式训练”或中间队列状态，阅读时容易误认为当前状态 | 用本次报告和最终 suite 标明已完成训练；本轮不改旧证据 |
| 已恢复历史异常 | suite.errors 的 T1 CPU 内存错误 | 当前产物、连续历史与最终状态证实恢复成功 | 保留审计轨迹，不清空 errors，不重训 |
| 范围外待完成，不是本轮失败 | outputs 当前无正式 validation/test 解码评价目录 | 十项训练内验证结果不能替代课程要求的最终五指标、Beam 对照、可视化与8页报告 | 后续单独授权并执行原计划评价；本轮未运行 |
| UNVERIFIED，本轮边界 | 每轮原始预测未持久化 | 无法从历史逐句预测独立复算每个验证 BLEU | 本次只声明一致性与实现口径验收；不虚称重新评分 |

T2 睡眠扣除后的27.514656秒与相邻轮次26.541657、28.706034秒吻合，是已有系统事件支持的解释；不据此覆写原时长或声称获得精确 GPU kernel 时间。其余运行也包含逐句验证、checkpoint 与机器运行条件影响，不适合用全程耗时直接推断架构并行计算速度。

## 6. 要求覆盖与反向验证

| 要求 | 证据与位置 | 状态 |
|---|---|---|
| 十项终态、历史异常区分 | 第1节，suite及恢复记录 | VERIFIED |
| 六类文件、20 checkpoint、参数结构、finite、早停、路径 | 第2节，final_acceptance_evidence.json | VERIFIED |
| 统一配置与有意变量 | 第3节，全部run config与实际代码 | VERIFIED |
| 轻量正确性测试 | 第4节，本轮pytest日志/XML | VERIFIED：143项及27子测试通过 |
| 十项结果／模型统计／超参及种子／核心发现 | final_results_analysis.md | 独立重算、描述性解释 |
| Transformer注意力与唯一补充建议 | additional_experiment_recommendation.md | 实码审查；建议A |
| 原作业：GRU与Transformer、近似参数预算、RNN Attention加分 | 原作业第5–7页，模型及参数文件 | 本次训练与实现范围已覆盖 |
| 原作业：五指标、Greedy/Beam、错误与注意力分析、≤8页报告 | 原作业第2、5–7页 | 不属于本轮已完成项，不能宣称整份作业可提交 |

对关键结论进行了反证检查：若“全部完成”误用了旧状态，则最终 latest 与历史终点应不匹配，实际一致；若“历史错误已恢复”只靠删除错误，则原错误不应仍在，实际保留且 T1 继续到13620步；若“最佳成绩”引用错目录，则配置、指纹、路径或最佳权重备份应冲突，实际均一致；若“早停失败”来自达到最大轮数时标记歧义，则需按实际判断顺序解释，T1 的 early_stopped 正好符合代码；若“时长差异是架构速度”成立则应排除睡眠与验证开销，现有证据不支持该解释，已在分析中限制。

数值类型：日志、metrics及checkpoint中的成绩和时间为 MEASURED；最佳轮次重选、平均值、标准差、差值与参数差比例为 DERIVED；对架构和超参影响原因的解释为 INFERRED。所有成绩均为 validation，不是 test。

本次保护性 SHA256 清单在 [审计前清单](final_acceptance_protected_before.json)，测试结束及报告收尾后的比较结果在 [审计后校验](final_acceptance_protected_check.json)，覆盖正式 runs、代码、处理后数据、suite 与原工程证据（排除缓存、锁和本轮新增文件）：222个原有文件全部保持一致，changed=[]。以该证据确认本次审计没有改写原实验材料。

**最终验收：十项正式训练通过本轮轻量工程验收，可以据此继续撰写训练结果分析；不需要因历史 T1 错误或正常早停重训。新增 Transformer 注意力训练的结论为 A：不建议增加，现有十项训练足够支撑当前模型与超参数比较；后续应优先完成原计划评价与报告。**
