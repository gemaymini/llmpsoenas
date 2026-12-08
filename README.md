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
   - 默认调用 `model="gpt-6.1-sol"`，`api_base="https://token0001.com/v1"`，开启思考模式 `reasoning_effort="low"`。
4. **代理门控真实查询、去重变异与带 Warmup 的早停**：
   - 搜索过程仅查询验证集真实精度（严防测试集泄漏），搜索结束后对最佳验证集个体查询一次测试集真实精度作为最终结果；
   - 前 `k` 轮 `warmup` 不计入早停耐心轮数。

## 快速使用

### 1. 安装依赖

```bash
pip install -r requirements.txt
# 如使用官方 NAS-Bench-201 / NATS-Bench 权重表文件，选装其一：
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
export OPENAI_API_KEY="your-api-key"
python main.py \
  --model "gpt-6.1-sol" \
  --api-base "https://token0001.com/v1" \
  --reasoning-effort low \
  --benchmark-path /Users/gemaymini/Project/LLM-NAS/data/NAS-Bench-201-v1_1-096897.pth \
  --dataset cifar10 \
  --proxy zenscore \
  --num-particles 12 \
  --llm-batch-size 4 \
  --max-iters 30 \
  --warmup-iters 5 \
  --patience 8 \
  --output-dir outputs/cifar10_baseline
```

### 4. 拓展新的代理评估指标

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
