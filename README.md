# LLM-PSO-NAS 算法设计逻辑

LLM-PSO-NAS 是一种融合**大语言模型（LLM）拓扑推理**、**粒子群优化（PSO）群体动力学**与**零成本代理指标（Zen-Score）预算退火门控**的神经架构搜索算法。

## S4000 上的两阶段 DARTS 实验

先按[实验说明](darts_twostage/README.md)配置环境、准备 ImageNet16 数据并设置 `DEEPSEEK_API_KEY`。在项目根目录执行以下命令。每个数据集独立训练超网，随后用 LLM-PSO 搜索并测试最优子网。

```bash
# CIFAR-100
DATASET=cifar100 bash darts_twostage/s4000.sh all &&
  DATASET=cifar100 bash darts_twostage/s4000.sh test

# ImageNet16-120
DATASET=imagenet16-120 bash darts_twostage/s4000.sh all &&
  DATASET=imagenet16-120 bash darts_twostage/s4000.sh test
```

[分阶段命令和结果路径](darts_twostage/README.md#cifar-100-和-imagenet16-120)适用于 DARTS 搜索空间。下文介绍 NAS-Bench-201 版本的算法设计。

---

## 1. 搜索空间与网络表示

1. **Cell 有向无环图（DAG）拓扑**
   - 每个搜索单元（Cell）为包含 4 个节点（`0, 1, 2, 3`）和 6 条有向边的稠密有向无环图。
   - 节点 `0` 为单元输入特征图 $X_0$，节点 `3` 为单元输出特征图 $X_3$；每个后继节点 $j \in \{1, 2, 3\}$ 对所有前驱边的变换结果按元素求和：
     $$X_j = \sum_{i < j} \operatorname{op}_{i \to j}(X_i)$$

2. **编码语法与候选算子**
   - 6 条有向边按固定顺序 `(0->1), (0->2), (1->2), (0->3), (1->3), (2->3)` 唯一编码为字符串：
     `|op_0_1~0|+|op_0_2~0|op_1_2~1|+|op_0_3~0|op_1_3~1|op_2_3~2|`
   - 每条边从 5 种候选算子中取值：`none`（零张量通路）、`skip_connect`（恒等残差捷径）、`nor_conv_1x1`（`ReLU -> 1x1 Conv -> BN`）、`nor_conv_3x3`（`ReLU -> 3x3 Conv -> BN`）、`avg_pool_3x3`（`3x3` 平均池化），全空间共 $5^6 = 15625$ 种架构编码。

3. **宏观骨干网络**
   - 输入 RGB 图像（`cifar10` / `cifar100` 为 `32x32`，`ImageNet16-120` 为 `16x16`）首先经过固定 `3x3 Conv + BN` Stem 层映射为 `16` 通道。
   - 骨干由 3 个顺序阶段组成，每个阶段堆叠 $N_{\text{cell}} = 5$ 个结构相同的搜索 Cell（共 15 个搜索 Cell），三个阶段的通道宽度依次为 `16`、`32`、`64`；相邻阶段之间通过步长为 `2` 的固定 `ResNetBasicblock` 完成空间分辨率减半与通道数翻倍。
   - 末端依次通过 `BatchNorm2d(64) -> ReLU -> GlobalAvgPool -> Linear` 输出目标类别预测。

---

## 2. 双档案管理与零成本代理指标（Zen-Score）

### 2.1 双档案状态管理

算法在单次搜索生命周期内维护两个归档字典：
- **真实查询档案（`queried_val_archive`）**：保存已执行过真实验证集评估的架构编码及其真实验证集精度（`%`），总容量受唯一真实查询预算上限 $B_{\max}$（默认 `100`）管理。
- **代理评估档案（`evaluated_proxy_archive`）**：保存本次搜索已计算过零成本代理分数的全部架构编码及其代理分数。
- **仅代理评估池（`proxy_only_archive`）**：由 `evaluated_proxy_archive` 与 `queried_val_archive` 的键集合差集（$\mathcal{A}_{\text{proxy}} \setminus \mathcal{A}_{\text{true}}$）动态导出。

### 2.2 Zen-Score 零成本代理评估

1. **活跃连通子图提取**：解析编码中位于节点 `0 -> 3` 有效有向路径上的活跃边集合保留原算子，其余边在代理评估模型中置为 `none`。若节点 `0` 至节点 `3` 之间缺乏有效算子路径（断连图），直接赋予固定低分哨兵值 `-1e9`。
2. **并行直通/池化分支归一化**：当同一目标节点同时汇入 $k \ge 2$ 条 `skip_connect` 或 `avg_pool_3x3` 入边时，在代理模型前向钩子中将这 $k$ 条入边的输出各自除以 $k$ 取平均后再与卷积分支相加。
3. **扰动敏感度与 BN 尺度对数聚合**：在隔离的确定性随机种子下重复 $R$ 次（默认 $R = 8$，批大小 `32`，扰动强度 $\gamma = 10^{-2}$）。每次对网络卷积与线性层权重按标准正态分布 $\mathcal{N}(0, 1)$ 初始化，输入高斯随机张量 $x$ 与微扰张量 $x + \gamma \epsilon$，取全局平均池化前特征差值的 $L_1$ 范数均值 $\Delta$，叠加全部活跃 `BatchNorm2d` 层运行方差标准差的对数和，并对 $R$ 次采样取均值：
   $$\text{Zen-Score} = \frac{1}{R} \sum_{r=1}^{R} \left( \log \Delta^{(r)} + \sum_{m \in \mathcal{B}_{\text{active}}} \log \sqrt{\operatorname{mean}\!\big(\sigma_{m,(r)}^2\big)} \right)$$

---

## 3. 粒子状态结构与群体初始化

1. **粒子与群体状态**
   - 每个粒子 `Particle` 由四部分组成：
     - `particle_id`：粒子编号；
     - `current`：当前位置快照 `ArchSnapshot`（包含编码字符串、代理分数、可选真实验证集精度）；
     - `pbest`：个体历史最优快照 `ArchSnapshot`（包含编码字符串、代理分数、已查询的真实验证集精度）；
     - `inertia`：惯性轨迹记录 `InertiaRecord`（包含上一轮原位置、上一轮实际落点位置以及触发去重变异时 LLM 原始提议编码的代理分数与可用验证集精度，同时在本地保存 LLM 修改推理解释与去重标记）。
   - 群体共享全局最优快照 `gbest`。两个已真实查询快照之间的优劣比较以**真实验证集精度为主键**，精度完全相等时以**代理指标为次键**。

2. **初始化步骤**
   - 随机采样 $N$ 个（默认 $N = 10$）互异初始架构编码。
   - 对全部 $N$ 个初始架构依次计算代理指标写入 `evaluated_proxy_archive`，并查询真实验证集精度写入 `queried_val_archive`。
   - 将每个粒子的 `current` 与 `pbest` 同时初始化为各自初始评估快照（初始轮 `inertia = None`），并从中选出初始 `gbest`。

---

## 4. 六段式动态提示词与 LLM 批次演化

每轮迭代将 $N$ 个粒子按 `llm_batch_size`（默认 `2`）切分为若干 mini-batch。在构建每个 mini-batch 的提示词前，先用 `queried_val_archive` 同步刷新该批粒子的已知真实精度与 `pbest`。

每次 LLM 调用采用统一的**六段式英文动态提示词框架**：
1. **角色定义（Role Definition）**：定义深度学习架构设计与粒子群拓扑优化专家职责。
2. **搜索空间定义（Search Space Definition）**：给出目标数据集分辨率、类别数、编码格式、5 种算子定义、Cell DAG 路径拓扑规律以及三阶段宏观骨干特征图尺寸。
3. **思维链工作流（Chain-of-Thought Workflow）**：给出当前搜索进度 `iteration/max_iters`，指导 LLM 对每个粒子依次执行四步推理：
   - **惯性回顾（Inertia Review）**：当上一轮触发过去重变异时，解耦分析预期修改（`previous -> llm_duplicate`）与随机扰动（`llm_duplicate -> current`）的性能影响，并避免回退到已评估的 `llm_duplicate`；
   - **认知反思（Cognitive Reflection）与 `$k - 1$` 定量采纳法则**：若当前编码与 `pbest` 存在 $k \ge 1$ 条差异边，最多采纳其中 $k - 1$ 条差异边算子（若采纳全部 $k$ 条，则必须同时修改其余 $6 - k$ 条相同边中的至少 1 条）；
   - **社会学习（Social Learning）、`$k - 1$` 定量采纳法则与 1-hop 禁忌避让**：同样按 `$k - 1$` 法则部分采纳 `gbest` 的优势拓扑算子，并避开 `gbest` 周围已探明的 1-hop 禁忌邻居；
   - **最终决策、前置边草稿与差异见证（Pre-Commit Edge Draft & Novelty Witness）**：先输出完整修改理由，再显式写出 6 条边算子并逐项核验差异见证边，最后序列化新编码。
4. **输出格式与新颖性约束（Output Format Constraints）**：约束严格输出 JSON 对象，每个粒子条目按 `particle_id -> reason -> draft_edges -> novelty_witness -> new_encoding` 字段顺序排列（先完成修改推理解释，再显式落盘 6 条目标边算子 `draft_edges`，在 `novelty_witness` 中对每个禁重参考编码指明至少 1 条算子不等的见证边 `(i->j) my_op!=ref_op`，最后提交 `new_encoding`），硬性禁止重复该粒子的 `current`、上一轮原编码、上一轮触发去重的 `LLM-Proposed Duplicate Encoding`、`pbest`、`gbest`、`[Social]` 中列出的 `gbest` 1-hop 禁忌邻居以及同批次其余粒子的新编码。
5. **粒子批次状态（Particle Mini-Batch）**：逐个展示批次内粒子的当前编码、逐边算子拆解、当前代理分数与当前验证集精度（仅代理评估位置记为 `Not queried`），并附上三组结构化对比块：
   - **[Inertia]**：未触发去重变异时，展示上一轮原编码与当前落点编码的逐边差异及双指标对比；当上一轮触发去重变异时，精简展示**上一轮原编码（`Previous Original Encoding`）**、**LLM 提出的重复编码（`LLM-Proposed Duplicate Encoding (Forbidden)`）**与**随机变异后的当前编码（`Randomly Mutated Current Encoding`）**三个编码、两段单行边转移（`previous -> llm_duplicate` 与 `llm_duplicate -> current`）以及三组代理指标与可用真实精度对比（不拼接上轮长篇 `reason` 或冗余文字说明）；
   - **[Cognitive]**：当前编码与个体最优 `pbest` 的逐边算子差异、代理分数差值及验证集精度对比；
   - **[Social]**：当前编码与全局最优 `gbest` 的逐边算子差异、代理分数差值、验证集精度对比，以及按边聚合的 **`gbest` 已探明 1-hop 邻域局部禁忌表**（列出每个单边邻居的禁忌算子、已测指标与剩余未探索 1-hop 算子）。
6. **任务指令（Task）**：指令 LLM 为批次内全部粒子依次输出 `reason`、`draft_edges`、`novelty_witness` 与 `new_encoding`。响应解析器内置 JSON 提取清理、单算子近似拼写修复、`draft_edges` 结构化回退恢复，以及多次解析异常后的单边随机变异兜底机制。

---

## 5. 编码去重与逐边随机邻域变异

对每个粒子获得的提议编码 $x_{\text{llm}}$，按以下流程执行去重与代理指标获取：

1. **去重检查与逐边随机邻域变异**
   - **变异触发条件**：当满足以下任一无效重复条件时，进入循环随机邻域变异：
     1. $x_{\text{llm}}$ 已存在于真实查询档案 `queried_val_archive` 中；
     2. $x_{\text{llm}}$ 与该粒子当前位置编码 `current.arch_str` 相同；
     3. $x_{\text{llm}}$ 已存在于仅代理评估池 `proxy_only_archive` 中，且其已缓存代理分**不足以触发该粒子的 `(pbest, gbest)` 查询门控**（即不优于个体 `pbest` 且未进入社会纠偏带或全局容忍近邻带）。
   - **重复编码指标保底记录**：触发变异前，确保 $x_{\text{llm}}$ 的代理分数已写入 `evaluated_proxy_archive`（若已在 `queried_val_archive` 中则同时记录其真实验证集精度），供下一轮三编码 `[Inertia]` 提示词对比使用。
   - **条件二项逐边变异机制**：每次迭代对 6 条有向边独立以小概率 $p_m$（默认 $p_m = 1/6$）判定是否变异（限定单步至少选中 1 条边），被选中的边从其余 4 种候选算子中等概率随机替换，从而在单步内按二项分布自然覆盖 1-hop、2-hop 及多跳协同邻域。
   - **连通保持与循环终止**：每次变异生成的候选需满足节点 `0 -> 3` 存在有效连通路径；禁止集合由 `queried_val_archive`、`{current.arch_str, x_llm}` 以及 `proxy_only_archive` 中所有不足以触发该粒子查询门控的低代理分编码共同组成。若某步连通候选仍位于禁止集合内，则以该候选为新锚点继续下一轮变异向外扩展邻域，直至获得位于禁止集合之外的连通编码（循环达 `1000` 步上限时由全空间随机合法采样兜底）。
   - **直接保留路径**：若初始 $x_{\text{llm}}$ 为首次出现的新编码，或虽在 `proxy_only_archive` 中但仍满足当前粒子的查询门控阈值，则直接保留该编码进入下一步。

2. **代理指标复用与计算**
   - 若去重后的编码已存在于 `evaluated_proxy_archive`（仅做过代理评估的架构），直接读取复用已缓存的代理指标 $s_{\text{new}}$；
   - 若去重后的编码为首次出现的新架构，则调用代理评估器计算 $s_{\text{new}}$ 并写入 `evaluated_proxy_archive`。

---

## 6. 双真值锚点（`pbest`, `gbest`）接受与预算退火查询机制

经去重与代理评估得到的候选编码**始终被接受为粒子的新当前位置 `current`**，并记录进该粒子的新 `inertia`。由于 `current` 往往缺乏真实验证集精度背书，算法不以 `current` 作为查询门控边界，而是完全由均已经过真实验证集检验的**个体历史最优代理分 $s_{\text{pbest}}$**、**全局历史最优代理分 $s_{\text{gbest}}$**、**新编码代理分 $s_{\text{new}}$** 及**剩余真实查询预算 $B_{\text{rem}} = B_{\max} - |\text{queried\_val\_archive}|$** 共同决定是否执行真实验证集查询。

### 6.1 双真值锚点三段式查询判据

记双真值标杆代理分下界与全局最优相对容忍下界为（以代理指标越大越好为例；越小越好型指标按优劣方向严格镜像映射）：
$$s_{\text{low}}^* = \min(s_{\text{pbest}},\; s_{\text{gbest}}), \qquad s_{\text{floor}}^g = s_{\text{gbest}} - \delta \cdot \max(|s_{\text{gbest}}|,\; 1)$$

在剩余真实查询预算 $B_{\text{rem}} > 0$（且 $s_{\text{new}}$ 非断连负无穷哨兵值）时，按 $s_{\text{new}}$ 与 $(s_{\text{pbest}}, s_{\text{gbest}})$ 的关系执行三分支决策：
1. **个体认知突破（$s_{\text{new}} > s_{\text{pbest}}$）**：优于个体已验证最优代理分，接受该编码并**确定性执行真实验证集查询**（不受未验证或失败的高代理 `current` 干扰）；
2. **社会纠偏精英带（$s_{\text{gbest}} \le s_{\text{new}} \le s_{\text{pbest}}$）** 或 **全局容忍近邻带（$s_{\text{floor}}^g < s_{\text{new}} \le s_{\text{low}}^*$，当 $s_{\text{new}} < s_{\text{gbest}}$ 时）**：计算预算退火概率 $p$，**以概率 $p$ 接受并执行真实验证集查询，以概率 $1 - p$ 仅接受该编码**；
3. **低于双真值有效下界（其余情形，即 $s_{\text{new}} \le s_{\text{pbest}}$ 且 $s_{\text{new}} \le s_{\text{floor}}^g$）**：**仅接受该编码**作为粒子新 `current`（不执行真实查询）。

### 6.2 预算退火查询概率 $p$ 计算公式

当 $s_{\text{new}} \le s_{\text{pbest}}$ 落入上述概率查询区且 $B_{\text{rem}} > 0$ 时：

1. **归一化剩余搜索预算比例 $r_B \in (0, 1]$**（扣除初始化消耗的 $N$ 次查询后的搜索预算基数 $\max(1, B_{\max} - N)$；无限预算配置下取 $r_B = 1$）与**退火温度 $T(r_B)$**：
   $$r_B = \operatorname{clip}\!\left(\frac{B_{\text{rem}}}{\max(1,\; B_{\max} - N)},\; 0,\; 1\right), \qquad T(r_B) = \tau_{\min} + (\tau_{\max} - \tau_{\min}) \cdot r_B$$

2. **连续分域退火概率 $p \in [0, 1]$**：
   - **当 $s_{\text{gbest}} \le s_{\text{new}} \le s_{\text{pbest}}$（社会纠偏精英带：全局真优解代理分低于个体虚高 `pbest`，而候选已达到或超越 `gbest` 代理水平）时**：
     $$p = r_B^{\kappa}$$
   - **当 $s_{\text{floor}}^g < s_{\text{new}} \le s_{\text{low}}^*$ 且 $s_{\text{new}} < s_{\text{gbest}}$（全局容忍近邻带，要求 $s_{\text{low}}^* > s_{\text{floor}}^g$）时**：
     记尾区相对位置 $u_{\text{tail}} = \dfrac{s_{\text{new}} - s_{\text{floor}}^g}{s_{\text{low}}^* - s_{\text{floor}}^g} \in (0, 1]$，距双锚点下界与 `gbest` 的相对差距分别为 $d_{\text{low}} = \dfrac{s_{\text{low}}^* - s_{\text{new}}}{|s_{\text{low}}^*| + 10^{-8}}$、$d_g = \dfrac{s_{\text{gbest}} - s_{\text{new}}}{|s_{\text{gbest}}| + 10^{-8}}$，则
     $$p = r_B^{\kappa} \cdot u_{\text{tail}}^{\alpha} \cdot \exp\!\left(-\frac{d_{\text{low}} + d_g}{T(r_B)}\right)$$
     （当 $s_{\text{low}}^* = s_{\text{gbest}}$ 时，在连接点 $s_{\text{new}} \to s_{\text{gbest}}^{-}$ 处满足 $u_{\text{tail}} \to 1, d_{\text{low}} \to 0, d_g \to 0$，极限恰为 $r_B^{\kappa}$，与社会纠偏精英带严格连续衔接；在容忍边界 $s_{\text{new}} \to s_{\text{floor}}^{g+}$ 处平滑衰减至 $0$。）
   - 默认超参数为：$\delta = 0.15$，$\alpha = 0.5$，$\kappa = 0.35$，$\tau_{\min} = 0.08$，$\tau_{\max} = 0.35$。

### 6.3 最优快照更新与跨粒子状态同步

- **即时最优更新**：每当候选编码执行真实验证集查询后，若其优于该粒子的 `pbest` 则刷新 `pbest`；`gbest` 支持 `per_batch`（每个 mini-batch 内即时异步刷新，默认模式）与 `per_iteration`（每轮全部 mini-batch 完成后统一刷新）两种更新时机。
- **跨粒子共享同步**：在每个 mini-batch 启动前、单个粒子演化前及每轮迭代收尾时，扫描群体所有粒子并与 `queried_val_archive` 对齐——若某粒子此前“仅接受”的架构在后续被其他粒子触发了真实查询，则自动补全该粒子 `current` 与 `inertia` 中的真实验证集精度，并在满足条件时同步刷新其 `pbest`。

---

## 7. 预热早停、剩余预算采样与最终评估

1. **带预热的早停与终止条件**
   - 前 `warmup_iters` 轮（默认 `12` 轮）为预热阶段，耐心计数器 `no_improve_counter` 固定归零。
   - 预热期满后（第 `warmup_iters + 1` 轮起），若当轮 `gbest` 真实验证集精度较上一轮提升超过 `early_stop_min_delta`（$10^{-6}$），计数器重置为 `0`；其余情形计数器加 `1`，当 `no_improve_counter >= early_stop_patience`（默认 `3` 轮）时触发早停。
   - 搜索在满足“用满总查询预算 $B_{\max}$”、“触发早停”或“达到最大迭代轮数 `max_iters`（默认 `20` 轮）”任一条件时结束主循环。

2. **早停剩余预算多样性补查**
   - 当主循环因早停结束且仍有剩余真实查询预算 $B_{\text{rem}} = B_{\max} - |\text{queried\_val\_archive}| > 0$ 时，从 `proxy_only_archive` 中执行 $B_{\text{rem}}$ 次加权抽样以充分用完验证预算。
   - 候选池内所有分值按从低到高赋秩 $\operatorname{rank}(x) \in \{1, 2, \dots\}$（同分同秩），同时计算每个候选与“已真实查询集合 $\cup$ 本阶段已抽中集合”之间在 6 条边上的最小汉明距离 $d_H^{\min}(x) \in \{1, \dots, 6\}$，按权重
     $$w(x) = \operatorname{rank}(x) \times d_H^{\min}(x)$$
     逐个抽样并动态更新最小汉明距离（若 `proxy_only_archive` 数量少于 $B_{\text{rem}}$，则补充随机生成新架构并计算代理指标直至凑足 $B_{\text{rem}}$ 个）。
   - 对抽中的全部架构执行真实验证集查询，同步刷新 `gbest` 与各粒子状态。

3. **最终测试集评估**
   - 全部验证集查询完成后，在 `queried_val_archive` 与 `gbest` 中定位真实验证集精度最高的唯一最优架构，对该架构执行一次真实测试集精度查询，作为最终搜索结果输出并持久化保存。
