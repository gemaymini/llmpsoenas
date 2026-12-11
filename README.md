# LLM-PSO-NAS: LLM 辅助粒子群神经网络架构搜索基线

基于 **NAS-Bench-201** 搜索空间与 **Zen-Score** 零成本代理指标的大语言模型改进粒子群（LLM-assisted PSO）神经架构搜索基线代码实现。

## 核心特性

1. **NAS-Bench-201 原文对齐**（`llm_pso_nas/search_space/`）：
   - 完整实现 4 节点 6 有向边 Cell DAG 编码解析、连通性检测、逐边拓扑差异对比与去重随机变异；
   - 内置与官方 `xautodl` 完全一致的 `TinyNetwork`（含 `forward_pre_GAP`），无需依赖旧版 `xautodl` 包即可直接构建网络计算零成本代理指标。
2. **可扩展零成本代理评估框架**（`llm_pso_nas/proxies/`）：
   - 抽象基类 `BaseProxyEvaluator` + `@register_proxy` 注册器，内置评估缓存与指标方向感知（`higher_is_better`）；
   - 默认实现与 Zen-NAS（ICCV 2021）原文及官方 `compute_zen_score.py` 一致的 `ZenScoreEvaluator`。
3. **动态提示词映射 PSO 三要素**（`llm_pso_nas/llm/` & `llm_pso_nas/optimizer/`）：
   - **惯性（Inertia）**：上一轮原编码、代理/真实性能、新编码、代理/真实性能、完整不截断的 LLM 改动原因（若触发去重随机变异，自动拼接随机变异算子变化）；
   - **认知（Cognitive）**：当前编码与 `pbest` 的逐边算子差异及代理/真实性能对比；
   - **社会（Social）**：当前编码与 `gbest` 的逐边算子差异及代理/真实性能对比；
   - 默认调用 `model="deepseek-v4.1-flash"`，`api_base="https://token0001.com/v1"`，开启低强度思考模式 `thinking={"type": "enabled"}` + `reasoning_effort="low"`（也可传 `--no-thinking` 切换为非思考极速模式）。
4. **代理归档去重、预算感知保底查询与带 Warmup 的早停**：
   - 维护 `evaluated_proxy_archive` 对所有已计算过代理指标的编码去重随机变异，避免局部平台处对低分 1-hop 邻居重复空转并自动解锁 2-hop 跨谷变异；
   - 默认总真实查询预算 `--max-true-queries 100`（`--budget 100`），每轮按剩余预算与剩余轮数动态计算参考值 `budget_per_iter`：若通过 `pbest` 代理门控的粒子数 `k < budget_per_iter`，自动对当轮未查询候选中代理指标排名前 `budget_per_iter - k` 的个体保底查询真实精度（若 `k > budget_per_iter` 则仍查询全部 `k` 个通过门控个体；早停时无需强行用完预算）；
   - 搜索过程仅查询验证集真实精度（严防测试集泄漏），搜索结束后对最佳验证集个体查询一次测试集真实精度作为最终结果；
   - 前 `k` 轮 `warmup` 不计入早停耐心轮数。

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
  --num-particles 16 \
  --llm-batch-size 4 \
  --max-iters 15 \
  --warmup-iters 6 \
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

# 2) 基于已跑完的日志调大最大轮数或早停耐心值继续搜索（也可通过 --output-dir 输出到新目录而不覆盖原目录）：
python main.py --resume outputs/cifar10_run1 --max-iters 30 --patience 6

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
