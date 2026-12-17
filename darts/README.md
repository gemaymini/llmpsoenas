# LLM-PSO-NAS 在 DARTS 搜索空间上的 CIFAR-10 实验

**主要发现**　在有训练记录的架构中，每次允许 100 次验证查询时，LLM-PSO 选出架构的测试精度为 **94.425% ± 0.053%**。比随机搜索高 0.144 个百分点，比无 LLM 的离散 PSO 高 0.0815 个百分点。把仅计算 Zen-Score 的候选也计入 100 个架构上限后，与离散 PSO 的测试差距只剩 **0.0035 个百分点**，10 个配对种子中 4 胜、2 平、4 负。现有结果不足以说明 LLM 在相同候选总量下能稳定提高测试精度。

## 实验边界

Li 等的 CoLLM-NAS 第 4.1 节和表 4 在 NAS-Bench-201 上比较微观搜索方法，DARTS 是其中一个对照。这里借用每轮实验最多 100 个架构、10 次运行和随机搜索对照的思路，改在 [DARTS 离散空间](https://github.com/quark0/darts) 中运行本项目的 LLM-PSO。指标不能与论文表 4 直接相减。

使用 [NAS-Bench-301](https://github.com/automl/nasbench301) 的两组独立评估口径。每组各跑 3 种方法 × 10 个种子（42–51），同一组、同一种子共用完全相同的前 10 个初始架构。下表为均值 ± 样本标准差。每次只用验证精度选最优，恰好同分时 PSO 用 Zen-Score 破平。

- **完整空间（gin）** 使用 [官方 v1.0 的 10 个 GIN 权重](https://figshare.com/articles/software/nasbench301_models_v1_0_zip/13061510) 取无噪声平均，得到预测验证精度。没有训练这些新架构，也没有它们的真实测试精度。
- **实测子集（records）** 使用 [官方 v1.0 数据集](https://figshare.com/articles/dataset/NAS-Bench-301_Dataset_v1_0/13246952) 中 59,328 条训练记录，按规范化双单元编码合并为 53,558 个架构，重复测量取均值。验证字段为 `info[0].val_accuracy`，选定架构后读 `test_accuracy`。超出表范围的提议按拓扑距离映射到允许的最近架构，同距时按种子随机选择。映射只看连接与算子。子集有既有优化器的采样偏好，不能外推为全空间测试结果。
- **LLM 条件** 本轮由同一个 Codex 会话按轮读取各个种子的简化反馈，给每批 10 个粒子生成基于当前位置、个体最优或全局最优的节点编辑。部分批次采用相同的编辑模板，各种子的随机数和档案独立，但模型上下文共享。结果是探索性测量，标准差描述这批种子的波动。没有调用付费 API，也没有验证特定 DeepSeek 或 Qwen 模型的表现。

## 每次 100 次不同架构的验证查询

| 搜索空间 | 方法 | 验证精度（%） | 测试精度（%） | 平均不同候选数 |
|---|---|---:|---:|---:|
| 完整空间，预测 | 随机搜索 | 94.262 ± 0.102 | — | 100.0 |
| 完整空间，预测 | 离散 PSO | 94.623 ± 0.062 | — | 151.4 |
| 完整空间，预测 | LLM-PSO | **94.965 ± 0.016** | — | 109.4 |
| 实测子集 | 随机搜索 | 94.728 ± 0.138 | 94.281 ± 0.142 | 100.0 |
| 实测子集 | 离散 PSO | 94.8965 ± 0.116 | 94.3435 ± 0.160 | 143.5 |
| 实测子集 | LLM-PSO | **94.983 ± 0.057** | **94.425 ± 0.053** | 128.4 |

![横轴为唯一验证查询次数，纵轴为各次搜索截至该查询的最佳验证精度均值。左图为完整空间预测，右图为实测子集。](experiment/curves.svg)

曲线从初始化结束的第 10 次查询开始。左图预测值和右图实测值分别采用不同纵轴范围。完整空间下选择的 8 种不同架构均采用全为 5×5 可分离卷积的降采样单元，可能受代理模型偏好影响。实测子集上，LLM-PSO 相对离散 PSO 有 6 胜、1 平、3 负，相对随机搜索有 9 胜、1 负。

实测子集里仅有两个不同的最终架构。8 个种子选中 `022233033144044242145765`，验证 95.01%，测试 94.40%（`bananas/results_2050.json`）。种子 46、49 选中 `032234143834044000034334`，验证 94.875%，测试 94.525%（`local_search/results_1963.json` 和 `local_search/results_2566.json` 的均值）。测试精度较高的架构验证排名较低，因此用验证集挑选不能保证测试收益。

## 把所有不同候选限制到 100 个

从相同轨迹截取第 100 个不同落点完成时的前缀，重新按该时点已知的验证分数选择架构，再关联测试记录。未把后续查询结果回填到前缀。随机搜索两种口径一致。这项检查衡量搜索效率，不能作为另一组独立重复。

| 方法 | 全空间预测验证（%） | 实测子集验证（%） | 实测子集测试（%） | 子集平均查询次数 |
|---|---:|---:|---:|---:|
| 随机搜索 | 94.262 ± 0.102 | 94.728 ± 0.138 | 94.281 ± 0.142 | 100.0 |
| 离散 PSO | 94.513 ± 0.125 | 94.8685 ± 0.132 | 94.4045 ± 0.133 | 71.7 |
| LLM-PSO | 94.953 ± 0.020 | 94.9795 ± 0.059 | 94.408 ± 0.046 | 82.6 |

## 代码和参数

- [space.py](space.py) 用 24 位数字表示普通单元和降采样单元。每个单元的节点 2–5 各用一个三元组，依次为按字典序排列的前驱对下标、较小前驱的算子和较大前驱的算子。每个节点从两个不同的前驱取输入。距离按 16 条活动边中未匹配的条数计算，连接和算子都要相同才匹配。
- [network.py](network.py) 实现七种算子、降采样和前向传播。Zen 采用 8 层、8 初始通道、32×32 输入、批量 4、重复 1 次、扰动 0.01、固定随机种子 42。只在 Zen 网络里平均并行的无 BN 分支。这是为了 CPU 实验缩小的配置。原仓库 Zen 的通道数、批量和重复次数可用 `--channels 16 --zen-batch 32 --repeats 8` 设置。
- [search.py](search.py) 实现双档案、惯性记录、个体与全局最优、去重、双锚点退火查询、早停与按代理排名乘最近距离的补查。10 粒子，最多 20 轮，预热 12 轮，耐心 3 轮。去重的逐边变异率随活动边数调整为 1/16。先按批生成提议，再按粒子顺序立即更新全局最优。上限只计不同架构，达到最大轮数时报告实际查询量。
- [proposals.py](proposals.py) 支持交互、OpenAI 兼容接口、回放和离散 PSO。离散 PSO 随机按节点组合 current、pbest、gbest 并变异，保留同一门控和档案。API 输出错误会重试，持续失败会停止，防止用随机结果代替 LLM。每批提议会即时保存。
- [benchmark.py](benchmark.py) 在 PyTorch 中向量化计算 GIN，保留[官方图编码](https://github.com/automl/nasbench301/blob/master/nasbench301/surrogate_models/gnn/gnn_utils.py)的邻接和属性顺序。本机随机抽取 32 个架构，逐一比对 10 个官方 PyG 模型，最大绝对差为 0.0000153 个百分点。

## 复现

在仓库根目录运行。当前机器已有数据和依赖。实验使用 Python 3.12.13、PyTorch 2.15.0、NumPy 2.5.5，CPU 单线程回放。数据和逐步运行目录由本子目录的 `.gitignore` 忽略，归档文件在 [experiment](experiment/)。

```bash
.venv/bin/python -m unittest darts.test_darts
./darts/reproduce.sh
```

脚本重新进行全部对照搜索，用归档提议回放 LLM-PSO，输出到 `darts/runs/reproduction`。末尾逐字节核对逐种子表、汇总和架构。不同硬件或库版本可能带来浮点差异。回放不会发出模型请求，复现的是这次的提议轨迹。

如在新机器上运行，先安装根目录环境或 `darts/requirements.txt`。用以下命令准备官方数据。第二个链接只取模型包中包含所有 GIN 权重及 ZIP 目录的尾段，也可改用完整官方 ZIP。准备程序会验证数据和全部权重的 SHA-256。

```bash
mkdir -p darts/data
curl -fL --retry 3 https://ndownloader.figshare.com/files/25509518 -o darts/data/nb301_data.zip
curl -fL --retry 3 --range 1791590000-1848669011 https://ndownloader.figshare.com/files/24992018 -o darts/data/gin.zip
.venv/bin/python -m darts.prepare --records darts/data/nb301_data.zip --models darts/data/gin.zip
```

### 发起新搜索

以下示例使用离散 PSO，限制不同架构总数为 100。将 `records` 换为 `gin` 即可搜索完整空间。省略 `--max-architectures` 时只限制验证查询。

```bash
.venv/bin/python -m darts.run --backend records --method pso --runs 10 \
    --budget 100 --max-architectures 100 --batch-size 10 --out darts/runs/pso_cap
```

自动调用模型需要在环境中设置 `LLM_API_KEY`、`LLM_BASE_URL` 和 `LLM_MODEL`，接口须支持 Chat Completions 的 JSON 模式。API 示例采用原项目常用的每批 2 个粒子。实验归档使用每批 10 个。密钥只从环境变量读取。换模型或接口时使用新的输出目录。

```bash
.venv/bin/python -m darts.run --backend gin --method api --base-url "$LLM_BASE_URL" \
    --model "$LLM_MODEL" --batch-size 2 --runs 10 --out darts/runs/api_gin
```

交互模式用 `--method interactive`，按提示中的粒子顺序输入空格分隔的完整编码或编辑简写。例子 `g0033` 从 gbest 出发，把第 0 个节点的三元组改成 033。前缀 p、c 分别取 pbest、current。重跑同一命令会复用同一目录中已保存的提议并核对上下文。

[每个种子的结果](experiment/by_seed.csv) · [统计汇总](experiment/summary.json) · [DARTS 最终基因型](experiment/genotypes.json) · [完整提议](experiment/proposals/)
