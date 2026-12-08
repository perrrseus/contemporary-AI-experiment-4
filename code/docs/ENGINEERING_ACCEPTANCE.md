# P4 工程实现验收记录

验收范围：三种模型、可暂停恢复的训练工程、生成/评价/分析、CLI与文档。**不包含Multi30k正式训练、完整超参数实验或正式测试评价。** 原作业PDF和报告模板保持原样。

## 1. 结论

工程实现与Windows CPU正确性测试已完成。最终回归为 **136 passed, 27 subtests passed**，用时110.16秒；该时间是测试套件时间，不能作为正式模型训练耗时。PowerShell两份脚本语法检查、七个Python CLI帮助入口和直接依赖版本核验通过。

当前可以运行CPU单元测试；正式GPU训练前，用户还须准备CUDA虚拟环境、显式获取指定数据、核对真实词表参数表，然后逐项启动训练。尚无正式训练结果、真实BERTScore或8页结果报告。

## 2. 交付模块

| 模块 | 已实现内容 |
|---|---|
| data.py | 固定数据源与三划分、NFC/Moses、train-only词表、特殊标记、OOV、动态PAD、原始reference、revision/SHA256/长度统计 |
| models/gru.py | 单层单向GRU、Packed Sequence、512→256输出、完整/逐步接口 |
| models/attention.py、transformer.py | 自建PE、QKV、缩放点积、多头、FFN、Encoder/Decoder、cross attention、Post-LN、残差和全部mask |
| models/gru_attention.py | 缩放点积Attention、源PAD屏蔽、1024→256融合、实际生成注意力 |
| train.py | 统一CE/验证/早停/best选择/计时/日志、单次CLI、运行目录写锁、正式参数量检查 |
| checkpoint.py、sampler.py | 完整训练状态、确定性排列、epoch内游标、原子保存/上一有效版本、SIGINT安全停止 |
| decode.py | 三模型统一Greedy/Beam1/3/5、log概率+长度惩罚、已完成候选保留、EOS/BOS/PAD规则 |
| metrics.py、evaluate.py | 五项指标统一口径、缓存SHA、九条件验证冻结、测试限制、分离计时、第二seed Greedy协议 |
| analyze.py | loss/验证曲线、训练阈值分组、真实attention热图、固定错误检查集合、质量/速度对比表 |
| select_config.py | 有限搜索布局校验、validation选配置、Attention继承、第二seed；只生成配置不训练 |
| scripts/、preflight.py、progress.py | Windows/WSL单次启动、可选GPU环境准备、手动评分权重准备、环境与参数检查、进度查看 |

AST扫描没有发现调用 `nn.Transformer`、`nn.TransformerEncoder`、`nn.TransformerDecoder`、`nn.MultiheadAttention`。LayerNorm、Linear、Embedding等基础组件按允许范围使用。

## 3. 实际参数计数

以下数字来自实际实例化后的可训练参数统计，**词表尺寸是显式核算fixture：德语8000、英语6000，包含特殊标记。它们不是尚未下载的Multi30k的实际词表大小。**

| 模型 | Embedding | 主体 | 输出投影与词表层 | 总量 |
|---|---:|---:|---:|---:|
| GRU | 3,584,000 | 2,365,440 | 1,673,328 | 7,622,768 |
| 自建Transformer | 3,584,000 | 2,636,800 | 1,542,000 | 7,762,800 |
| GRU+Attention | 3,584,000 | 2,365,440 | 1,804,400 | 7,753,840 |

两基础模型差140032，按较小者为分母相差1.8370%，低于10%。Attention增加131072。实际数据准备后运行 `preflight.py --data data/processed` 获得真实总量；正式训练入口再次检查，并把当前配置统计写入运行目录，超限会拒绝训练。

## 4. 测试证据

最终命令：

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m pytest -q --junitxml=outputs/engineering/pytest.xml
```

覆盖以下真实风险，不以代码阅读替代测试：

- 数据：train-only词表、原reference、原划分计数、特殊标记、OOV、动态PAD、篡改拒绝、正式入口拒绝synthetic。
- 模型：整序列与逐步输出一致、Packed Sequence、维度、Attention归一化、PAD权重为零、finite梯度、实际参数统计。
- Transformer：修改未来目标词不影响当前位置输出，源/目标尾部加PAD不影响有效位置，cross-attention与其梯度，完全遮挡的注意力不产生NaN。
- 解码：非贪婪候选、Greedy与beam1一致、EOS不继续扩展、完成候选不丢失、禁PAD/BOS、最大长度、三模型接口。
- 评价：实际SacreBLEU/ROUGE小型文本计算；mock BERTScore验证精确kwargs和F1.mean；实际依赖导入验证默认参数及自动层18；没有载入DeBERTa权重。
- 冻结与分析：九组/第二seed协议、不同权重/seed/数据拒绝、缓存指纹、真实生成trace独立计时、句长组语料BLEU、样本对齐、热图标签、Greedy时间倍率。
- 选择与入口：仅完成的validation结果可选配置、拒绝额外搜索布局/不同控制变量、参数量超限拒绝、CLI可解析。
- 联调：三种小模型实际训练/验证/Greedy/指标的短小合成流程，token加权CE与直接计算一致。

### 断点续训专项

三个模型分别使用dropout0.2、小型合成数据、总计8次optimizer更新：

1. 完整连续运行8次；
2. 另一条相同seed运行在step2使用真实 `signal.raise_signal(SIGINT)`；
3. 安全保存后重新构造Trainer，从step3继续到step8；
4. 逐项比较所有模型张量、Adam状态、Python/NumPy/PyTorch RNG、sampler排列和游标、global step、非时间history，结果精确相等。

另通过：validation中暂停不会重复训练batch；改变配置/数据指纹拒绝恢复；best不能当latest；异常序列化/替换不破坏旧有效checkpoint；latest.prev保留；CSV/best可从latest修复；已完成运行恢复执行零更新；无变化恢复不重写best文件，冻结SHA保持稳定。

这些是当前Windows CPU上的确定性证明，不能外推为跨设备或跨软件版本的位级一致。强制结束/断电仍只能恢复到最近成功保存点。

## 5. 环境与依赖

- Windows 11，Python 3.13.2；PyTorch 2.11.0+cpu，CUDA build=None，cuda.is_available=False。
- nvidia-smi识别NVIDIA GeForce RTX4060 Laptop GPU，8188MiB，驱动616.56。
- `.venv`只读继承现有CPU包，项目新增依赖安装在虚拟环境内；没有修改全局Python。
- requirements中的15个直接依赖版本已与实际环境逐项核对；bert_score、datasets及transformers.DebertaModel导入通过，指定评分模型自动层为18。
- 已提供全新隔离`.venv-gpu`的CUDA12.8准备脚本，未执行GPU包安装，GPU实际运行和显存峰值仍待用户环境检查。
- 全环境 `pip check` 显示两项继承自全局的无关冲突：weasyprint/tinycss2、zhipuai/PyJWT。没有为消除它们修改全局依赖；它们不属于本项目依赖链，项目直接依赖检查和全部测试通过。正式GPU环境应使用提供的全新虚拟环境。

## 6. 证据文件

工作区 `outputs/engineering/` 保存：

- `pytest.xml`：最终完整测试结果。
- `preflight.json`：真实环境和上述fixture参数统计。
- `cli_dependency_checks.json`：CLI、依赖版本、禁止模块扫描和原文件SHA256。
- `environment_versions.json`：验收时环境版本快照。

这些属于工程验收，不是课程正式实验结果。正式每次运行的配置/metrics/checkpoint独立保存在README列出的10个目录，当前均未启动。

## 7. 待用户启动的工作

1. 使用`setup_gpu.ps1`准备并验证GPU环境，或明确选择CPU。
2. 使用`data.py prepare`显式准备指定数据版本，运行真实词表参数检查。
3. 逐项开始最多10次训练，Ctrl+C暂停，以相同run的`--mode resume`恢复。
4. 获取指定BERTScore权重，完成validation解码冻结及最终test五项评价；测量实际资源成本。
5. 基于真实结果生成热图/错误案例和8页原模板报告，最后排除数据/模型/缓存打包提交。

**当前状态：工程与CPU正确性验收完成；正式GPU训练的环境和数据前置条件尚未完成，不能直接声称已具备开箱即用的GPU训练条件。** 训练命令、运行目录和所有恢复步骤已在README完整列出，没有自动执行全部实验的脚本。
