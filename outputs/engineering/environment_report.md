# 第二阶段环境验收报告

本轮仅环境、数据和人工/合成冒烟；正式训练、optimizer更新、完整验证/测试集生成评价均未执行。

## 环境

- 系统：Windows-11-10.0.26200-SP0
- Python：3.13.2 (tags/v3.13.2:4f8bb39, Feb  4 2025, 15:23:48) [MSC v.1942 64 bit (AMD64)]
- PyTorch：2.11.0+cu128；CUDA Runtime：12.8；cuDNN：91900（可用）
- NVIDIA驱动与显卡：NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 7949 MiB, 616.56
- CUDA上下文建立后可用显存：7106.00 MiB（采样值）
- 独立.venv-gpu，不继承系统包；pip check通过；原CPU环境保持不变。
- 直接依赖见requirements.txt，完整精确GPU环境见requirements-lock.txt。

## 数据

- bentrevett/multi30k revision：`4589883f3d09d4ef6361784e03f0ead219836469`
- train/validation/test：29000/1014/1000；词表德语8025、英语6225。
- 原始文件哈希、下载时间见data/source_manifest.json；统计和逐行审计见dataset_report.md、dataset_statistics.json。
- train-only重建词表、逐行token/ID与原始配对行序审计通过；3组原始重复对保留；未删改split。

## 真实参数量与GPU冒烟

|模型|Embedding|主体|输出|总参数|峰值allocated MiB|峰值reserved MiB|
|---|---:|---:|---:|---:|---:|---:|
|gru|3648000|2365440|1731153|7744593|426.49|510.00|
|transformer|3648000|2636800|1599825|7884625|565.62|636.00|
|gru_attention|3648000|2365440|1862225|7875665|438.33|528.00|

基础参数相对差异：1.8081%，满足10%限制。

以上为batch64、FP32、随机合成token，长度32/32和训练最大完整长度46/42（Decoder输入41）的前向/反向峰值。未执行Adam更新或分配动量，不能冒充完整训练峰值。矩阵计算、自动求导、六组模型检查均通过，梯度均有限。

冷启动首次cuBLAS/cuDNN创建约65 MiB持久工作区；预热后重测释放返回稳定基线，无持续增长。cold_start原始观测和重测均保存在gpu_checks.json，未修改正式配置。

## checkpoint

三种模型GPU checkpoint保存、CPU映射加载、恢复到CUDA、sampler/RNG恢复通过；Dropout输出和梯度重放逐位一致。路径为outputs/engineering/gpu_checkpoint_smoke，不是正式runs。无optimizer更新，未验证非空Adam动量的多步CUDA续训；CPU旧checkpoint改设备会被拒绝。正式新训练从GPU环境开始，后续同环境恢复。

## BERTScore

模型：microsoft/deberta-large-mnli；revision：`7296194b9009373def4f7c5dad292651e4b5cf4e`。
全部8个文件与Hub大小、Git blob/LFS SHA校验相符，refs/main固定到此SHA。离线加载及GPU评分已通过；3对人工英文句子的Average F1=0.919827282，P/R/F1全部有限。峰值allocated=1224.97 MiB，reserved=1236.00 MiB；未发生OOM。默认batch_size参数仍是64，但本轮只有3对句子，不代表已测试完整64句或最长句批次。评分结果仅为环境冒烟，不是Multi30k模型性能。

## 依赖版本

- numpy==2.4.0
- torch==2.11.0+cu128
- PyYAML==6.0.3
- pytest==9.1.1
- matplotlib==3.10.8
- sacremoses==0.2.0
- sacrebleu==2.6.0
- rouge-score==0.1.2
- bert-score==0.3.13
- transformers==4.57.6
- datasets==5.0.1
- huggingface-hub==0.36.2
- filelock==3.25.2

模型实现、正式配置、训练算法、原报告模板与课程PDF的SHA256均未变化。

## 最终结论与执行命令

**环境准备完成，具备正式训练条件。** 没有需要修改模型结构或batch size的已发现阻碍。三模型训练峰值/吞吐、非空Adam状态的CUDA多步恢复，以及完整64句BERTScore显存仍需后续实际实验观察；本轮不执行这些实验。

后续评分应设置HF_HOME为项目.cache/huggingface、HF_HUB_OFFLINE=1及TRANSFORMERS_OFFLINE=1，以维持已校验模型revision。当前环境和数据都已就绪，无需重新创建或下载。

```powershell
$Py = '.\.venv-gpu\Scripts\python.exe'
& $Py code/preflight.py --data data/processed --require-cuda
# 以下正式训练命令仅供用户自行执行，本轮没有执行。
& $Py code/train.py --model gru --run-name lr1e-3_drop0.2_seed42 --mode new
# Ctrl+C后等Checkpoint saved successfully，再使用下行恢复。
& $Py code/train.py --model gru --run-name lr1e-3_drop0.2_seed42 --mode resume
```

运行目录：runs/gru/lr1e-3_drop0.2_seed42。全部实验目录和有限搜索顺序仍见README。环境冒烟checkpoint位于outputs/engineering，严禁将其作为正式训练的初始/恢复权重。
