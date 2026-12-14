# LLM-PSO-NAS: LLM 辅助粒子群神经网络架构搜索基线

基于 **NAS-Bench-201** 搜索空间与 **Zen-Score** 零成本代理指标的大语言模型改进粒子群（LLM-assisted PSO）神经架构搜索基线代码实现。

## 核心特性

1. **NAS-Bench-201 原文对齐**（`llm_pso_nas/search_space/`）：
   - 完整实现 4 节点 6 有向边 Cell DAG 编码解析、连通性检测、逐边拓扑差异对比与去重随机变异；
   - 内置与官方 `xautodl` 完全一致的 `TinyNetwork`（含 `forward_pre_GAP`），无需依赖旧版 `xautodl` 包即可直接构建网络计算零成本代理指标。
2. **可扩展零成本代理评估框架**（`llm_pso_nas/proxies/`）：
   - 抽象基类 `BaseProxyEvaluator` + `@register_proxy` 注册器，内置评估缓存与指标方向感知（`higher_is_better`）；
   - `ZenScoreEvaluator` 在 Zen-NAS 的扰动与 BN 缩放公式上增加了两项修正。构建代理网络前，按 `get_active_edges` 将不在输入到输出路径上的边置为 `none`，仅统计有效边和固定骨干中的 BN。对同一节点的多条无 BN 入边（`skip_connect` 和 `avg_pool_3x3`）取平均，再与卷积分支相加，避免重复叠加相同信号。原始架构编码和基准网络保持不变。
   - 新版 Zen-Score 的 `proxy_score_version` 为 2。续搜旧版检查点时会重新计算已归档的代理分，复用原有验证集查询结果。首次恢复可能较慢。
3. **动态提示词映射 PSO 三要素**（`llm_pso_nas/llm/` & `llm_pso_nas/optimizer/`）：
   - **惯性（Inertia）** 对比上一轮实际评估的新编码与上一轮原编码，列出逐边算子差异、两者的代理分及差值（新分减原分）和可用验证精度。若发生去重变异，以变异后实际评估的编码为准。上一轮的 LLM 原始提议、修改理由和系统变异日志均不进入惯性提示。
   - **认知（Cognitive）**：当前编码与 `pbest` 的逐边算子差异及代理/真实性能对比；
   - **社会（Social）**：当前编码与 `gbest` 的逐边算子差异及代理/真实性能对比；
   - 默认调用 `model="deepseek-v4.1-flash"`，`api_base="https://token0001.com/v1"`，开启低强度思考模式 `thinking={"type": "enabled"}` + `reasoning_effort="low"`（也可传 `--no-thinking` 切换为非思考极速模式）。
4. **分粒子去重、每轮保底查询与早停补查**
   - `queried_val_archive` 保存已查验证集精度的架构，`evaluated_proxy_archive` 保存本次搜索的全部代理分。两者的差集构成 `proxy_only_archive`。同一架构未通过某个粒子的门槛时，其他粒子仍可复用代理分，只要优于自己的 `pbest` 就能触发真实查询。随机变异会跳过已真实查询的架构和已知无法通过当前粒子门槛的邻居，保留从 1 跳扩展到 2 跳的能力。
   - 总预算默认是 100 个不同架构的验证集查询（`--max-true-queries 100`，含初始化）。每轮按剩余预算与剩余轮数计算参考值 `budget_per_iter`。通过门槛的候选在总预算内全部查询，数量不足时按代理分从当轮未查询候选中补足。
   - 预热轮次不计入早停耐心轮数。触发早停后停止调用 LLM，从仅有代理分的候选中无放回抽样，用完剩余预算。抽样权重为**代理分排名 × 最小汉明距离**。排名从最差的 1 开始，同分同排名。距离按 6 条边中算子不同的数量计算，参照集合包含已真实查询和本次已抽中的架构。候选不足时，随机生成未见过的架构并先计算代理分。预算设为 0 或负数时关闭总量限制和早停补查。
   - 补查次数记入最后一轮的 `num_archive_queries_this_iter` 和该轮查询总数，早停判定保留补查前的状态。所有验证查询结束后，只对验证集最优架构查询一次测试集精度。

## 快速使用

### 1. 安装依赖

```bash
pip install -r requirements.txt
# 如直接传入预提取的 .acc_cache.pkl 或 .json 精度表，无需额外安装 benchmark 包；
# 如需直接读取 4.7GB 原始 .pth / NATS-Bench 权重表文件，选装其一：
pip install nats_bench   # 或 pip install nas-bench-201
```

### 2. 离线全流程干跑验证（无需 API Key 和 `.pth` 文件）

```bash
# 若当前环境已安装 PyTorch（使用真实 Zen-Score）：
python main.py --mock --num-particles 6 --llm-batch-size 3 --max-iters 8 --warmup-iters 2 --patience 3

# 若在无 PyTorch 极简环境下仅验证 PSO 与提示词逻辑：
python main.py --mock --proxy param_count --num-particles 6 --llm-batch-size 3 --max-iters 8
```

### 3. 正式实验运行

```bash
export DEEPSEEK_API_KEY="your-api-key"   # 也兼容 OPENAI_API_KEY / LLM_API_KEY 或当前目录 .env
python main.py \
  --model "deepseek-v4.1-flash" \
  --api-base "https://token0001.com/v1" \
  --reasoning-effort None \
  --benchmark-path ~/nas/NAS-Bench-201-v1_1-096897.acc_cache.pkl \
  --dataset cifar10 \
  --proxy zenscore \
  --num-particles 10 \
  --llm-batch-size 2 \
  --max-iters 20 \
  --warmup-iters 10 \
  --patience 3 \
  --seed 42 \
  --num-runs 5 \
  --output-dir outputs/cifar10_baseline
```
> - `--num-runs N`（或 `--seeds 42,43,44` / `--seeds 42-46`）：单进程连续执行多个随机种子实验（复用 `.acc_cache.pkl` 与确定性 `Zen-Score` 缓存，同时严格隔离每个 seed 的真实查询归档），每个种子保存在 `<output-dir>/seed_<seed>/`，并在 `<output-dir>/multi_seed_summary.json` 中实时汇总各次实验的 `Mean ± Std` 与最佳结果。
> - `--resume [PATH]` / `--resume-if-exists`：支持基于之前的日志进行断点续搜（详见下节）。
> - `--no-thinking`（或 `--reasoning-effort none`）：对 `deepseek-v4.1-flash` 显式发送 `thinking={"type": "disabled"}` 关闭思考链。
> - `--show-nasbench201`（别名 `--show-search-space-name`）：在提示词中显式声明搜索空间为 `NAS-Bench-201`（默认关闭/已删除显式说明，避免基准名称先验泄漏）。
> - `--benchmark-path` 支持直接传入 `.acc_cache.pkl`（推荐，毫秒级加载且自动将 `[0, 1]` 精度转换为百分比 `%`）、原始 `.pth` 文件、NATS-Bench 目录或预导出的 `.json` 查找表。

### 4. 断点续搜（Resume）与实时落盘机制

搜索过程中，优化器会在**种群初始化完成后、每个 LLM mini-batch 完成后以及每轮迭代结束后**原子更新 `<output-dir>/checkpoint.json`，并将每次 LLM 交互实时流式追加到 `<output-dir>/llm_traces.jsonl`。同时兼容从旧版已完成的 `search_result.json` 加载状态继续增加轮数：

```bash
# 1) 单次或多随机种子实验中途断网/中断后，原地无缝恢复（自动继承原实验配置，在多 seed 模式下自动跳过已完成的 seed 并从中断的 mini-batch 继续）：
python main.py --resume outputs/cifar10_baseline

# 2) 已用完原预算时，调大预算和轮数或耐心值继续搜索（可用 --output-dir 指定新目录）：
python main.py --resume outputs/cifar10_run1 --max-iters 30 --patience 6 --max-true-queries 150

# 3) 集群/脚本无人值守模式（若目录已有日志则自动恢复，否则从头开始新搜索）：
python main.py ... --output-dir outputs/cifar10_baseline --resume-if-exists
```

### 5. 拓展新的代理评估指标

只需继承 `BaseProxyEvaluator` 并注册：

```python
from llm_pso_nas.proxies import BaseProxyEvaluator, register_proxy

@register_proxy("my_proxy")
class MyProxyEvaluator(BaseProxyEvaluator):
    @property
    def name(self) -> str:
        return "My-Proxy"

    @property
    def higher_is_better(self) -> bool:
        return True

    def _compute_score(self, arch_str: str) -> float:
        ...
```
