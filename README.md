# LLM-PSO-NAS 算法设计逻辑

LLM-PSO-NAS 是一种融合**大语言模型（LLM）拓扑推理**、**粒子群优化（PSO）群体动力学**与**零成本代理指标（Zen-Score）预算退火门控**的神经架构搜索算法。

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

## 4. 六段式动态提示词与单粒子 LLM 演化

每轮迭代对群体中的 $N$ 个粒子**逐个单独发起一次 LLM 请求**（不分小批次）。在构建每个粒子的提示词前，先用 `queried_val_archive` 同步刷新该粒子的已知真实精度与 `pbest`。

### 4.1 由模型调用本地检索工具

每次单粒子请求开始时，程序把三个只读函数的定义放进 API 请求的 `tools` 字段，设置 `tool_choice=auto`。初始提示词的 `[Social]` 只展示 `gbest` 的真实验证精度、代理分和相对当前粒子的代理分差。样本目录、已验证编码表和全局最优结构均不预填。粒子自身的 `current`、`pbest` 和惯性记录仍按原有方式展示，即使它们恰好等于全局最优结构。

1. **`query_social(particle_id, high_count, low_count, order)`** 由模型决定该粒子的高低性能样本数，任一组可取 0。程序从本次搜索的 `queried_val_archive` 按验证精度划分高低两组，选择靠近中位数且不拆分同分项的分界。精度无差异时返回空组。按 `performance` 从两端选取，或按与 `current` 的汉明距离选择 `nearest`、`farthest`。返回编码、验证精度、缓存代理分和相对当前位置的边变化。跳过该粒子当前位置及已取过的样本，可在下一轮换条件继续查。
2. **`get_gbest(particle_id)`** 按需读取全局最优编码及其单边禁忌修改。禁忌项包括已真实验证的邻居，以及缓存代理分无法通过该粒子查询门槛的邻居。
3. **`check_encodings(particle_id, encodings)`** 一次检查 1 至 8 个完整草稿编码（提示词鼓励每次批量传入 2–4 个备选编码，而非一次只查 1 个）。工具在完整档案中精确查重，标明重复、低于代理门槛、当前位置或断连等原因。模型可直接选用未阻塞备选或改写后再次检查。仅做过代理评估且仍符合门控的其他候选可以复用。

例如，模型可以先对当前粒子调用 `query_social`，参数为 `{"particle_id":0,"high_count":3,"low_count":1,"order":"nearest"}`。读到工具结果后，它可以继续查询反例、批量检查 2–4 个备选草稿，或直接提交。程序只响应模型实际发出的调用，不自动补样。常规提案阶段最多 **8 轮**工具交互，每轮可处理多个调用。当到达工具轮数上限进入最后一轮生成时，最后一条工具返回末尾自动附带收尾提示 `"Tool round limit reached. Output the final JSON immediately using your verified candidates."`，且对 DeepSeek 接口不再传 `tools` 字段以彻底消除 `<｜DSML｜...>` 裸标签泄漏。进入解析重试（`attempt=2`）或重复修复（`social_repair`）时，清理任何残留的 DSML 脏回复并额外补充 **3 轮**独立工具配额。整个过程只查阅本次运行的两份档案及粒子状态，不接触测试集，不执行额外的代理评估或真实验证。

Chat Completions 使用 `assistant.tool_calls` 和带匹配 `tool_call_id` 的 `role=tool` 消息。Responses 使用 `function_call` 与 `function_call_output`。远程运行时，模型端点会收到实际请求的工具结果。每次粒子请求独立维护消息历史，续跑沿用检查点中的真实查询与代理档案。启用追踪后，`llm_traces.jsonl` 按 `phase` 记录提案和重写，`tool_rounds` 记录各轮的调用编号、参数、返回值、用量和耗时。顶层 `usage` 和 `latency_sec` 对应最后一轮模型输出。

默认 `--social-max-per-group 4` 限制每次会话高低两组各累计读取 4 个样本。可设为 0 至 64。设为 0 时不发送工具定义，关闭重复重写和拥挤替换，保留全局最优指标、原有去重变异和双锚点查询门控。使用不支持原生工具调用的模型端点时，可显式关闭工具。

### 4.2 每个粒子选择一种搜索策略

每个粒子在单次请求中选择一种允许的 `strategy`。提案按 `particle_id → strategy → direction → reason → draft_edges → novelty_witness → new_encoding` 给出。`direction` 是下一步可延续的宏观目标，`reason` 说明这次为何选择该策略以及哪些边要改。

- **惯性 `inertia`** 沿已有方向继续探索，例如增加输入附近的 3×3 卷积并在输出附近保留捷径。初次搜索时由模型建立方向。下一轮会展示宏观方向、实际 3×3 卷积数量变化、输入端和输出端的算子。上次提案与实际落点不一致时，另列去重变异前后的差异和测量结果。
- **认知 `cognitive`** 仅在 `current != pbest` 且模型判断当前方向有误时允许选择（当 `current == pbest` 时在提示词和校验器中明确禁用 `cognitive`，防止无差异边报错或原地踏步死锁）。局部学习时，至少将一条与 `pbest` 不同的边恢复为 `pbest` 的算子，其他边可以继续调整。完整恢复时（要求 `current != pbest` 且提交完整 `pbest` 编码），粒子直接回到 `pbest`，将 `old_current -> pbest` 写入惯性轨迹，并将 `direction` 写成“从 `old_current -> pbest` 对比中提炼出的保留原则 + 下一步从 `pbest` 重新出发的探索方向”；程序复用已验证快照，紧接着在当轮携带该惯性立即发起一次 `after_restore` 独立搜索（此时 `Current` 为 `pbest`、`Previous` 为失败的 `old_current` 且禁用 `cognitive`，只允许选 `inertia` 或 `social`）。追加候选照常查重并经过门控。
- **社会 `social`** 由模型调用 `query_social`，自行决定数量、排序与是否追加读取，再对照高低性能样本改进 `current`。每个可用组至少读取一个样本，可分多次读取。程序核对本粒子实际获得的工具结果。若没有可用样本，模型应改选其他策略。关闭工具后不提供社会策略。

解析器校验策略和宏观方向，保留编码格式修复功能。格式或策略无效时会提示模型修正一次（并补充工具配额）。若仍无效，则使用随机单边变异并记录为 `fallback`。完整恢复后的追加搜索 `after_restore` 不再递归恢复。`llm_traces.jsonl` 中的 `after_restore` 对应这次追加搜索。

### 4.3 轮盘赌选择拥挤粒子，LLM 搜索高潜力空白区域

每轮结束时，以每个 `current` 为中心，按六条边中算子不同的条数计算汉明距离。默认 `--crowding-radius 1`，半径可设为 0 至 5。默认 `--crowding-capacity 3`，计入中心粒子，设为 0 可关闭替换。

程序合并成员相同的邻域。粒子的抽取权重等于其所在各拥挤邻域超额人数之和。轮盘赌无放回地选择需要换位置的粒子。每成功换入一个候选，就从所有重叠邻域移除该编号、重算权重，并刷新下一次检索所用的种群和档案。

每个选中的粒子单独发起一次 `social` 搜索。初始请求包含该粒子的 `current`、`pbest`、全局最优指标和工具定义。模型通过原生工具读取分布、样本及候选。

- `query_distribution(particle_id)` 返回全体粒子的邻域人数、可用空白中心数，以及各条边上不同算子的当前占用数、历史覆盖数、验证次数和平均验证精度。`lift_pp` 为该算子验证均值与全局验证均值之差乘以 `n/(n+3)`，其中 `n` 是该算子的真实验证数。只计算过代理分的编码计入覆盖范围，不参与精度统计。
- `query_social` 供模型读取高低性能对照。程序核对模型是否读取了本粒子的分布和每个可用的验证组。验证精度全部相同时，模型可依据种群分布与结构先验做选择。
- `find_unexplored(particle_id, edge, operator, count)` 可按指定边和算子寻找 1 至 8 个空白区域的中心，`operator=any` 表示不限算子。工具优先展示六条边平均 `lift_pp` 较高、当前种群中算子组合较少见的候选。同一次返回的多个中心间距大于邻域半径。该统计只供参考，不能当作候选的预测精度。
- 模型可以选择工具建议，也可以自行设计编码，调用 `check_encodings` 检查草稿，并在 `reason` 中说明种群分布和结构先验如何支持此次选择。例如，比较尚未充分覆盖的输入卷积、深层分支与直接捷径组合。

空白区域要求候选连通，且与所有在群编码、历史真实验证编码、仅代理评估编码及本轮已换入编码的距离均大于邻域半径。最终提交时程序再次检查。模型提交不合格时允许一次修正，仍不合格则保留该粒子并尝试其他超额成员。没有空白区域、关闭原生工具、查询预算耗尽或无可抽取成员时停止。拥挤替换没有随机编码回退。

换入后清空旧惯性，保留粒子编号和原 `pbest`，按第 6 节的同一门控判断是否执行真实验证。仅有代理分时不会更新最优记录。`llm_traces.jsonl` 的 `phase=relocate` 记录本次工具调用。每轮 `strategy_counts` 统计常规搜索和认知恢复后的追加搜索，`replacements` 单独记录换入前后的编码、方向、理由、距离最近已访问位置的边数、查询与 `pbest` 更新情况。

---

## 5. 编码去重与逐边随机邻域变异

模型可以在提交前调用 `check_encodings`。提交后，本地程序始终用规范化编码核对完整真实档案。启用工具时，若提案命中 `queried_val_archive` 重复，程序将冲突反馈给同一粒子对话并补充工具配额，允许一次重写（`social_repair`）。重写无效或仍重复时，原提案进入下述变异流程。完整认知恢复点按第 4.2 节处理。逐粒子更新时实时核对最新档案，覆盖前序粒子刚完成的真实查询。所有候选仍由第 6 节的门控决定是否执行真实验证。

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

## 6. 双真值锚点（`pbest`, `gbest`）接受与剩余轮次预算速率门控机制

经去重与代理评估得到的候选编码**始终被接受为粒子的新当前位置 `current`**，并记录进该粒子的新 `inertia`。由于 `current` 往往缺乏真实验证集精度背书，算法不以 `current` 作为查询门控边界，而是完全由均已经过真实验证集检验的**个体历史最优代理分 $s_{\text{pbest}}$**、**全局历史最优代理分 $s_{\text{gbest}}$**、**新编码代理分 $s_{\text{new}}$** 以及**“剩余真实查询预算 / 预估剩余轮数”单轮预算速率** $q_{\text{rem}} = B_{\text{rem}} / R_{\text{rem}}$（其中 $B_{\text{rem}} = B_{\max} - |\text{queried\_val\_archive}|$）共同决定是否执行真实验证集查询，从而在主搜索循环早停前尽可能高效用完真实评估预算。

### 6.1 双真值锚点三段式查询判据

记双真值标杆代理分下界与全局最优相对容忍下界为（以代理指标越大越好为例；越小越好型指标按优劣方向严格镜像映射）：
$$s_{\text{low}}^* = \min(s_{\text{pbest}},\; s_{\text{gbest}}), \qquad s_{\text{floor}}^g = s_{\text{gbest}} - \delta \cdot \max(|s_{\text{gbest}}|,\; 1)$$

在剩余真实查询预算 $B_{\text{rem}} > 0$（且 $s_{\text{new}}$ 非断连负无穷哨兵值）时，按 $s_{\text{new}}$ 与 $(s_{\text{pbest}}, s_{\text{gbest}})$ 的关系执行三分支决策：
1. **个体认知突破（$s_{\text{new}} > s_{\text{pbest}}$）**：优于个体已验证最优代理分，接受该编码并**确定性执行真实验证集查询**（不受未验证或失败的高代理 `current` 干扰）；
2. **社会纠偏精英带（$s_{\text{gbest}} \le s_{\text{new}} \le s_{\text{pbest}}$）** 或 **全局容忍近邻带（$s_{\text{floor}}^g < s_{\text{new}} \le s_{\text{low}}^*$，当 $s_{\text{new}} < s_{\text{gbest}}$ 时）**：计算预算速率自适应概率 $p$，**以概率 $p$ 接受并执行真实验证集查询，以概率 $1 - p$ 仅接受该编码**；
3. **低于双真值有效下界（其余情形，即 $s_{\text{new}} \le s_{\text{pbest}}$ 且 $s_{\text{new}} \le s_{\text{floor}}^g$）**：**仅接受该编码**作为粒子新 `current`（不执行真实查询）。

### 6.2 基于“剩余预算 / 剩余轮数”的查询概率 $p$ 计算公式

当 $s_{\text{new}} \le s_{\text{pbest}}$ 落入上述概率查询区且 $B_{\text{rem}} > 0$ 时：

1. **预估剩余搜索轮数 $R_{\text{rem}} \ge 1$**（含当前第 $t \in \{1, \dots, T_{\max}\}$ 轮，其中 $W = \text{warmup\_iters}$，$P = \text{early\_stop\_patience}$，$c_{\text{stag}}$ 为当前连续停滞轮数；若当轮前序粒子已刷新 `gbest`，有效停滞轮数即时置 `0`）：
   - 启用早停时：
     $$R_{\text{es}} = \begin{cases} W + P - (t - 1), & t \le W \quad (\text{warmup 结束前}) \\[4pt] P - c_{\text{stag}}, & t > W \quad (\text{warmup 结束后}) \end{cases}, \qquad R_{\text{rem}} = \max\!\big(1,\; \min(R_{\text{es}},\; T_{\max} - t + 1)\big)$$
   - 关闭早停时：$R_{\text{rem}} = \max(1,\; T_{\max} - t + 1)$。

2. **单轮剩余预算速率比 $r_B \ge 0$**（以半群体单轮门内基准容量 $0.5\, N$ 归一化；无限预算配置下取 $r_B = 1$）与**动态温度 $T(r_B)$**：
   $$q_{\text{rem}} = \frac{B_{\text{rem}}}{R_{\text{rem}}}, \qquad r_B = \frac{q_{\text{rem}}}{0.5\, N} = \frac{2\, B_{\text{rem}}}{N \cdot R_{\text{rem}}}, \qquad T(r_B) = \tau_{\min} + (\tau_{\max} - \tau_{\min}) \cdot r_B$$
   （当实际查询消耗慢于早停倒计时进度时，$R_{\text{rem}}$ 迅速收缩使 $q_{\text{rem}}$ 与 $r_B$ 自动抬升，升温放宽尾区概率以在早停前充分利用预算；若预算消耗过快或 `gbest` 突破重置停滞轮数，$r_B$ 自动回落以精细分配剩余预算。）

3. **连续分域自适应概率 $p \in [0, 1]$**：
   - **当 $s_{\text{gbest}} \le s_{\text{new}} \le s_{\text{pbest}}$（社会纠偏精英带：全局真优解代理分低于个体虚高 `pbest`，而候选已达到或超越 `gbest` 代理水平）时**：
     $$p = \min\!\big(1,\; r_B^{\kappa}\big)$$
   - **当 $s_{\text{floor}}^g < s_{\text{new}} \le s_{\text{low}}^*$ 且 $s_{\text{new}} < s_{\text{gbest}}$（全局容忍近邻带，要求 $s_{\text{low}}^* > s_{\text{floor}}^g$）时**：
     记尾区相对位置 $u_{\text{tail}} = \dfrac{s_{\text{new}} - s_{\text{floor}}^g}{s_{\text{low}}^* - s_{\text{floor}}^g} \in (0, 1]$，距双锚点下界与 `gbest` 的相对差距分别为 $d_{\text{low}} = \dfrac{s_{\text{low}}^* - s_{\text{new}}}{|s_{\text{low}}^*| + 10^{-8}}$、$d_g = \dfrac{s_{\text{gbest}} - s_{\text{new}}}{|s_{\text{gbest}}| + 10^{-8}}$，则
     $$p = \min\!\left(1,\; r_B^{\kappa} \cdot u_{\text{tail}}^{\alpha} \cdot \exp\!\left(-\frac{d_{\text{low}} + d_g}{T(r_B)}\right)\right)$$
     （当 $s_{\text{low}}^* = s_{\text{gbest}}$ 时，在连接点 $s_{\text{new}} \to s_{\text{gbest}}^{-}$ 处满足 $u_{\text{tail}} \to 1, d_{\text{low}} \to 0, d_g \to 0$，极限恰为 $\min(1, r_B^{\kappa})$，与社会纠偏精英带严格连续衔接；在容忍边界 $s_{\text{new}} \to s_{\text{floor}}^{g+}$ 处平滑衰减至 $0$。）
   - 默认超参数为：$\delta = 0.30$，$\alpha = 0.30$，$\kappa = 0.80$，$\tau_{\min} = 0.08$，$\tau_{\max} = 0.60$。

### 6.3 最优快照更新与跨粒子状态同步

- **即时最优更新**：每当候选编码执行真实验证集查询后，若其优于该粒子的 `pbest` 则刷新 `pbest`，若其优于群体 `gbest` 则即时刷新 `gbest`。
- **跨粒子共享同步**：在每个粒子发起请求前及每轮迭代收尾时，将粒子状态与 `queried_val_archive` 对齐——若某粒子此前“仅接受”的架构在后续被其他粒子触发了真实查询，则自动补全该粒子 `current` 与 `inertia` 中的真实验证集精度，并在满足条件时同步刷新其 `pbest`。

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
