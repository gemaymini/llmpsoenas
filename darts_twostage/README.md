# S4000 上的两阶段 DARTS 搜索

第一阶段在 CIFAR-10 上从头训练单路径权重共享超网。第二阶段固定超网，让 LLM-PSO 生成离散的普通单元和降采样单元，从超网取出对应权重，直接用验证集比较子网。沿用 CoLLM-NAS 第 4.1 节复用同一超网和整份验证集的评估思路。DARTS 在这里定义搜索空间，粒子群负责搜索。整个过程无需架构性能表或精度预测器。

## 在单张摩尔线程 S4000 上运行

使用已配好匹配版本的 PyTorch、torch_musa、驱动及 MUSA SDK 的环境，建议 Python 3.10 以上。参考[摩尔线程安装说明](https://github.com/MooreThreads/torch_musa)并用 `musaInfo` 检查设备。请保留厂商版 torch。依赖清单只补充 NumPy 和 OpenAI 兼容客户端。

在 `darts_twostage/` 的上一级目录执行下方命令。若用独立压缩包，先执行 `tar -xzf s4000.tar.gz && cd llmpso-darts`。只需保留 `darts_twostage/` 目录即可训练、搜索、测试和重新打包。

搜索空间编码在 [space.py](space.py)，网络算子和 Zen-Score 在 [network.py](network.py)，粒子群优化器在 [optimizer.py](optimizer.py)，模型提议和回放在 [proposals.py](proposals.py)。[search.py](search.py) 仍是第二阶段入口。

```bash
python3 -m pip install -r darts_twostage/requirements.txt
bash darts_twostage/s4000.sh check
bash darts_twostage/s4000.sh train
```

入口默认 `DEVICE=musa:0`，不会自动切换 CPU。检查命令在实际设备上逐一执行 7 种算子的前向、反向、更新、子网权重继承和 BN 校准。默认使用 FP32 和单卡。可用 `PYTHON_BIN`、`DEVICE`、`DATA`、`OUT` 指定解释器、设备、数据和实验根目录。多次调用时需要使用相同的目录设置。

训练本身无需密钥。训练完成后，在运行搜索的终端设置 `DEEPSEEK_API_KEY`。以下示例以隐藏输入方式读取，不在命令行中放入密钥。

```bash
read -rsp 'DeepSeek API key ' DEEPSEEK_API_KEY
export DEEPSEEK_API_KEY
RUNS=1 bash darts_twostage/s4000.sh search
bash darts_twostage/s4000.sh test
```

搜索默认调用 [DeepSeek](https://api-docs.deepseek.com/) 的 `deepseek-flash`，请求会产生接口费用。可以用 `LLM_MODEL` 选择模型。使用其他 OpenAI 兼容端点时，指定 `search --api-base URL --model MODEL` 并设置 `LLM_API_KEY`。仅向模型发送候选编码、分数和搜索状态。接口解析连续失败会停止并保留已完成的提议和测量，重跑同一命令即可续跑。已完成的结果会直接复用。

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
- 训练阶段默认从 50,000 张训练图像中按类别分层留出 5,000 张验证，其余 45,000 张训练。按训练集随机排列固定 BN 校准样本。官方 10,000 张测试图像只由 `test` 评估。检查点保存划分索引和训练数据摘要。
- 采用 [DARTS CIFAR 网络](https://github.com/quark0/darts/tree/master/cnn) 的两类单元。每个单元 4 个中间节点，每个节点 2 条入边、7 种非零操作。每个训练批随机抽取一对离散单元，整网同类单元复用拓扑，各层、各边和算子的可训练权重独立。未选分支的梯度为 None，优化器跳过其更新。
- 训练默认 8 层、初始 16 通道、200 轮、批量 128、SGD、初始学习率 0.05、余弦衰减、动量 0.9、权重衰减 0.0003、梯度裁剪 5。随机裁剪和水平翻转只用于训练。可用 `train --workers 4` 设置加载进程数。显存不足可以更换输出目录并调小批量。
- 每轮保存 `$OUT/train/last.pt` 和 `train.json`。原命令重启后从最后一轮继续。完整训练结束才写出 `supernet.pt`。搜索时只把选中的子网搬到加速卡，先用相同的 1,024 张训练图像重置和校准 BN，再在完整验证集计算 Top-1。权重全程冻结，每个候选有独立的 BN 缓冲区。
- 搜索默认 10 粒子、每次 2 个提议、最多 20 轮、最多 100 次唯一验证查询。保留双档案、Zen-Score、个体与全局最优、预算退火、去重和早停补查。Zen 在单独的随机初始化网络上计算，默认 CPU、8 层、初始 16 通道、批量 32、重复 8 次。可用 `--zen-device musa:0` 选择目标设备。Zen 只决定是否验证以及同分时的顺序。加 `--max-architectures 100` 会把仅计算 Zen 的不同架构也计入上限。
- `METHOD=api` 为在线 LLM-PSO，`METHOD=pso` 为无 LLM 的离散交叉变异对照，`METHOD=random` 为随机搜索。另有 `METHOD=interactive`，按提示输入每个粒子的 24 位编码或编辑简写。所有方法最终均按真实验证精度选择。
- 每个搜索目录保存配置、汇总、各个种子的测量缓存、搜索过程、最终基因型和 `winner.pt`。模型提议保存在 `proposals.jsonl`。中断续跑通过回放已保存的提议和分数重建状态。`invocation_search_seconds` 仅计当前进程的搜索阶段。训练用时另见 `train.json`。
- `test` 只加载已选子网并写出 `inherited_test.json`。这是直接继承超网权重的测试精度。报告中应将它与从头独立训练最终架构得到的精度分开。

执行 `python3 -m unittest darts_twostage.test_twostage` 可在 CPU 测试训练恢复、离线权重继承、缓存和数据隔离。执行 `python3 -m darts_twostage.package` 重新生成可传输的源码包。
