# S4000 上的两阶段 DARTS 搜索

第一阶段在选定数据集上从头训练单路径权重共享超网。第二阶段固定超网，让 LLM-PSO 生成离散的普通单元和降采样单元，从超网取出对应权重，直接用验证集比较子网。沿用 CoLLM-NAS 第 4.1 节复用同一超网和整份验证集的评估思路。DARTS 在这里定义搜索空间，粒子群负责搜索。整个过程无需架构性能表或精度预测器。

## 在单张摩尔线程 S4000 上运行

使用已配好匹配版本的 PyTorch、torch_musa、驱动及 MUSA SDK 的环境，建议 Python 3.10 以上。参考[摩尔线程安装说明](https://github.com/MooreThreads/torch_musa)并用 `musaInfo` 检查设备。请保留厂商版 torch。依赖清单只补充 NumPy 和 OpenAI 兼容客户端。

在 `darts_twostage/` 的上一级目录执行下方命令。若用独立压缩包，先执行 `tar -xzf s4000.tar.gz && cd llmpso-darts`。只需保留 `darts_twostage/` 目录即可训练、搜索、测试和重新打包。

搜索空间编码在 [space.py](space.py)，网络算子和 Zen-Score 在 [network.py](network.py)，粒子群优化器在 [optimizer.py](optimizer.py)，模型提议和回放在 [proposals.py](proposals.py)。[search.py](search.py) 仍是第二阶段入口。

```bash
python3 -m pip install -r darts_twostage/requirements.txt
bash darts_twostage/s4000.sh check
```

入口默认 `DEVICE=musa:0`，不会自动切换 CPU。检查命令在实际设备上逐一执行 7 种算子的前向、反向、更新、子网权重继承和 BN 校准。默认使用 FP32 和单卡。可用 `PYTHON_BIN`、`DEVICE`、`DATA`、`OUT` 指定解释器、设备、数据和实验根目录。多次调用时需要使用相同的目录设置。

训练本身无需密钥。在运行搜索的终端设置 `DEEPSEEK_API_KEY`。以下示例以隐藏输入方式读取，不在命令行中放入密钥。

```bash
read -rsp 'DeepSeek API key ' DEEPSEEK_API_KEY
export DEEPSEEK_API_KEY
```

搜索默认调用 [DeepSeek](https://api-docs.deepseek.com/) 的 `deepseek-flash`，请求会产生接口费用。可以用 `LLM_MODEL` 选择模型。使用其他 OpenAI 兼容端点时，指定 `search --api-base URL --model MODEL` 并设置 `LLM_API_KEY`。仅向模型发送候选编码、分数和搜索状态。接口解析连续失败会停止并保留已完成的提议和测量，重跑同一命令即可续跑。已完成的结果会直接复用。

## CIFAR-100 和 ImageNet16-120

以下命令使用 Bash，在 `darts_twostage/` 的上一级目录运行。两个数据集各自训练 200 轮超网。搜索默认使用 10 个粒子，最多迭代 20 轮，每次搜索最多验证 100 个不同的子网，含初始化的 10 个。每个示例在子 shell 内设置环境变量，结束后不会改变当前终端的配置。

### CIFAR-100

训练脚本会自动下载[官方二进制包](https://www.cs.toronto.edu/~kriz/cifar.html)，使用 100 个细分类别标签。离线运行时，将 `cifar-100-binary.tar.gz` 放到 `darts_twostage/data/`。也可用匹配的 torchvision 读取已有的 `cifar-100-python/` 目录。训练集按类别划分为 45,000 张超网训练图像和 5,000 张搜索验证图像。

```bash
(
  set -e
  export DATASET=cifar100 METHOD=api
  export DATA=darts_twostage/data
  bash darts_twostage/s4000.sh train --epochs 200 --valid-size 5000
  bash darts_twostage/s4000.sh search --particles 10 --iterations 20 --budget 100
  bash darts_twostage/s4000.sh test
)
```

### ImageNet16-120

请提前准备符合[参考实现](https://github.com/D-X-Y/AutoDL-Projects/blob/main/xautodl/datasets/DownsampledImageNet.py)的 ImageNet16 原始批次。脚本校验文件 MD5，筛选原标签 1 到 120 的图像。训练时每类留出 50 张，共 6,000 张用于搜索。`val_data` 仅用于最终测试。输入、随机裁剪和 Zen-Score 均使用 16×16 分辨率。

```text
darts_twostage/data/ImageNet16/
├── train_data_batch_1
├── train_data_batch_2
├── ...
├── train_data_batch_10
└── val_data
```

若文件已放在其他位置，将下面的 `DATA` 改成直接包含这 11 个文件的目录。

```bash
(
  set -e
  export DATASET=imagenet16-120 METHOD=api
  export DATA=darts_twostage/data/ImageNet16
  bash darts_twostage/s4000.sh train --epochs 200 --valid-size 6000
  bash darts_twostage/s4000.sh search --particles 10 --iterations 20 --budget 100
  bash darts_twostage/s4000.sh test
)
```

### 顺序运行两个数据集

若按上面的默认目录放置数据，可以直接运行以下脚本。`all` 依次执行训练和搜索，发现已完成的 `supernet.pt` 时自动跳过训练。单独执行 `train` 遇到已完成的超网会停止。要自定义训练轮数，请使用上面的分阶段命令，`all` 的附加参数只传给搜索。

```bash
(
  set -e
  export DATA=darts_twostage/data METHOD=api
  for dataset in cifar100 imagenet16-120; do
    DATASET="$dataset" bash darts_twostage/s4000.sh all
    DATASET="$dataset" bash darts_twostage/s4000.sh test
  done
)
```

### 查看结果

默认情况下，两个数据集分别写入 `darts_twostage/runs/cifar100/` 和 `darts_twostage/runs/imagenet16-120/`。如果设置过 `SEARCH_DIR`，运行示例前请用 `unset SEARCH_DIR` 恢复按数据集分目录保存。

| 相对路径 | 内容 |
| --- | --- |
| `train/supernet.pt` | 训练完成的超网权重和数据划分 |
| `api/42/result.json` | 默认种子 42 的最优架构、每轮搜索记录和候选验证结果 |
| `api/inherited_test.json` | 最优子网继承超网权重后的测试集 Top-1 准确率 |

## CIFAR-10 和对照实验

默认数据集为 CIFAR-10，沿用原有检查点目录。

```bash
bash darts_twostage/s4000.sh train
RUNS=1 bash darts_twostage/s4000.sh search
bash darts_twostage/s4000.sh test
```

要连续执行训练与搜索可用 `bash darts_twostage/s4000.sh all`。它在训练完成后调用模型，测试仍需单独执行。已有超网时可运行以下对照，训练权重、数据划分和每个种子的初始架构保持一致。

```bash
for method in random pso api; do
    METHOD=$method RUNS=10 SEARCH_DIR="darts_twostage/runs/paired/$method" \
        bash darts_twostage/s4000.sh search --max-architectures 100
done
for method in random pso api; do
    SEARCH_DIR="darts_twostage/runs/paired/$method" bash darts_twostage/s4000.sh test
done
```

`RUNS=10` 表示同一超网上的 10 个搜索种子，默认 42–51。要衡量超网训练波动，应更换训练种子和输出根目录重新训练。比较方法前固定所有搜索设置，使用独立的搜索目录。不要用测试分数选择超网、调整搜索参数或挑选种子。

## 先跑小规模检查

以下命令在真实图像上执行缩小规模的训练和离散 PSO 对照，无需 LLM 账号。小规模分数仅用来验证流程。

```bash
export OUT=darts_twostage/runs/check_small
bash darts_twostage/s4000.sh train --train-limit 4096 --valid-size 500 \
    --epochs 4 --channels 4 --layers 5 --batch-size 32 --lr 0.025
METHOD=pso bash darts_twostage/s4000.sh search --particles 4 --budget 8 \
    --llm-batch 4 --bn-samples 128 --batch-size 64 --zen-channels 4 \
    --zen-layers 5 --zen-batch 4 --zen-repeats 1
METHOD=pso bash darts_twostage/s4000.sh test
unset OUT
```

## 数据、算法和实验记录

- 数据来自[多伦多大学 CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)。脚本下载二进制版并验证官方 MD5。离线时可将 `cifar-10-binary.tar.gz` 放入 `$DATA`（默认 `darts_twostage/data`），或复用现有 `cifar-10-batches-bin` 文件夹。已有 `cifar-10-batches-py` 时可使用与本机 torch 匹配的 torchvision。
- CIFAR-10 和 CIFAR-100 训练阶段默认从 50,000 张训练图像中按类别分层留出 5,000 张验证，其余 45,000 张训练。按训练集随机排列固定 BN 校准样本。官方 10,000 张测试图像只由 `test` 评估。检查点保存划分索引和训练数据摘要。
- 采用 [DARTS CIFAR 网络](https://github.com/quark0/darts/tree/master/cnn) 的两类单元。每个单元 4 个中间节点，每个节点 2 条入边、7 种非零操作。每个训练批随机抽取一对离散单元，整网同类单元复用拓扑，各层、各边和算子的可训练权重独立。未选分支的梯度为 None，优化器跳过其更新。
- 训练默认 8 层、初始 16 通道、200 轮、批量 128、SGD、初始学习率 0.05、余弦衰减、动量 0.9、权重衰减 0.0003、梯度裁剪 5。随机裁剪和水平翻转只用于训练。可用 `train --workers 4` 设置加载进程数。显存不足可以更换输出目录并调小批量。
- 每轮保存 `$OUT/train/last.pt` 和 `train.json`。原命令重启后从最后一轮继续。完整训练结束才写出 `supernet.pt`。搜索时只把选中的子网搬到加速卡，先用相同的 1,024 张训练图像重置和校准 BN，再在完整验证集计算 Top-1。权重全程冻结，每个候选有独立的 BN 缓冲区。
- 搜索默认 10 粒子、每次 2 个提议、最多 20 轮、最多 100 次唯一验证查询。保留双档案、Zen-Score、个体与全局最优、预算退火、去重和早停补查。Zen 在单独的随机初始化网络上计算，默认 CPU、8 层、初始 16 通道、批量 32、重复 8 次。可用 `--zen-device musa:0` 选择目标设备。Zen 只决定是否验证以及同分时的顺序。加 `--max-architectures 100` 会把仅计算 Zen 的不同架构也计入上限。
- `METHOD=api` 为在线 LLM-PSO，`METHOD=pso` 为无 LLM 的离散交叉变异对照，`METHOD=random` 为随机搜索。另有 `METHOD=interactive`，按提示输入每个粒子的 24 位编码或编辑简写。所有方法最终均按真实验证精度选择。
- 每个搜索目录保存配置、汇总、各个种子的测量缓存、搜索过程、最终基因型和 `winner.pt`。模型提议保存在 `proposals.jsonl`。中断续跑通过回放已保存的提议和分数重建状态。`invocation_search_seconds` 仅计当前进程的搜索阶段。训练用时另见 `train.json`。
- `test` 只加载已选子网并写出 `inherited_test.json`。这是直接继承超网权重的测试精度。报告中应将它与从头独立训练最终架构得到的精度分开。

执行 `python3 -m unittest darts_twostage.test_twostage` 可在 CPU 测试训练恢复、离线权重继承、缓存和数据隔离。执行 `python3 -m darts_twostage.package` 重新生成可传输的源码包。
