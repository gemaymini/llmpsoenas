"""6-part LLM optimization prompt builder and resilient JSON output parser.

Implements the exact prompt structure required by the LLM-assisted PSO algorithm:
1. 角色定义 (Role Definition)
2. 搜索空间定义 (Search Space Definition: encoding, candidate ops, cell DAG, macro network)
3. 链式思考流程 (Chain-of-Thought Workflow)
4. 输出格式约束 (Output Format Constraints)
5. 一小批粒子【粒子编码、惯性、认知、社会】 (Mini-batch of Particles)
6. 任务 (Task)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

from ..particle import (
    ArchSnapshot,
    InertiaRecord,
    Particle,
    format_optional_acc,
    format_proxy_score,
)
from ..search_space.nasbench201 import (
    NASBench201Space,
    extract_arch_str_from_text,
    format_comparison_diff,
    normalize_arch_str,
)


@dataclass
class ParticleProposal:
    """Parsed optimization proposal from the LLM for a single particle."""

    particle_id: int
    new_arch: str
    reason: str


def _format_inertia_block(inertia: InertiaRecord | None, proxy_name: str) -> str:
    if inertia is None:
        return "  无（当前为初代初始化粒子，尚无上一轮改动日志）。"

    return (
        f"  - 上一轮原编码: `{inertia.prev_arch}`\n"
        f"  - 原编码的代理指标性能 ({proxy_name}): {format_proxy_score(inertia.prev_proxy_score)}\n"
        f"  - 原编码的真实性能（验证集精度）: {format_optional_acc(inertia.prev_true_val_acc)}\n"
        f"  - 改动后的新编码: `{inertia.new_arch}`\n"
        f"  - 新编码的代理指标性能 ({proxy_name}): {format_proxy_score(inertia.new_proxy_score)}\n"
        f"  - 新编码的真实性能（验证集精度）: {format_optional_acc(inertia.new_true_val_acc)}\n"
        f"  - 上一轮改动原因（完整记录）:\n"
        + "\n".join(f"    {line}" for line in inertia.modification_reason.splitlines())
    )


def _format_cognitive_block(particle: Particle, proxy_name: str) -> str:
    curr = particle.current
    pbest = particle.pbest
    diff_str = format_comparison_diff(curr.arch_str, pbest.arch_str, ref_name="pbest")
    proxy_delta = curr.proxy_score - pbest.proxy_score
    return (
        f"  - pbest 编码: `{pbest.arch_str}`\n"
        f"  - 当前编码与 pbest 的编码差异:\n"
        + "\n".join(f"    {line}" for line in diff_str.splitlines())
        + "\n"
        f"  - 代理指标性能 ({proxy_name}) 对比: pbest = {format_proxy_score(pbest.proxy_score)}，"
        f"当前编码 = {format_proxy_score(curr.proxy_score)}（当前 - pbest = {proxy_delta:+.6f}）\n"
        f"  - 真实性能（验证集精度）对比: pbest = {format_optional_acc(pbest.true_val_acc)}，"
        f"当前编码 = {format_optional_acc(curr.true_val_acc)}"
    )


def _format_social_block(particle: Particle, gbest: ArchSnapshot, proxy_name: str) -> str:
    curr = particle.current
    diff_str = format_comparison_diff(curr.arch_str, gbest.arch_str, ref_name="gbest")
    proxy_delta = curr.proxy_score - gbest.proxy_score
    return (
        f"  - gbest 编码: `{gbest.arch_str}`\n"
        f"  - 当前编码与 gbest 的编码差异:\n"
        + "\n".join(f"    {line}" for line in diff_str.splitlines())
        + "\n"
        f"  - 代理指标性能 ({proxy_name}) 对比: gbest = {format_proxy_score(gbest.proxy_score)}，"
        f"当前编码 = {format_proxy_score(curr.proxy_score)}（当前 - gbest = {proxy_delta:+.6f}）\n"
        f"  - 真实性能（验证集精度）对比: gbest = {format_optional_acc(gbest.true_val_acc)}，"
        f"当前编码 = {format_optional_acc(curr.true_val_acc)}"
    )


def build_pso_batch_prompt(
    batch_particles: Sequence[Particle],
    gbest: ArchSnapshot,
    proxy_name: str = "Zen-Score",
    proxy_higher_is_better: bool = True,
    dataset: str = "cifar10",
    iteration: int = 1,
    max_iters: int = 30,
) -> str:
    """Build the 6-section dynamic PSO prompt for a mini-batch of particles."""
    proxy_direction = "数值越大代表网络表达能力与预期性能越优" if proxy_higher_is_better else "数值越小代表性能越优"

    section_1_role = (
        "## 1. 角色定义\n"
        "你是一位精通神经网络架构搜索（Neural Architecture Search, NAS）、卷积神经网络拓扑设计以及"
        "粒子群优化（PSO）算法的资深深度学习架构专家。你擅长在细胞级（Cell-based）有向无环图搜索空间中，"
        "结合每个粒子的历史演进轨迹（惯性）、个体历史最优经验（认知 pbest）和种群全局最优经验（社会 gbest），"
        "精准诊断网络特征流与梯度传播瓶颈，对架构编码进行高收益的结构改进。"
    )

    section_2_space = (
        "## 2. 搜索空间定义（NAS-Bench-201）\n"
        f"当前目标数据集为 `{dataset}`，性能评估结合零成本代理指标 `{proxy_name}`（{proxy_direction}）"
        "与真实性能（验证集分类准确率 `%，越大越优`）。搜索空间严格遵循 NAS-Bench-201 原文规范：\n\n"
        "1. **编码方式**：\n"
        "   每个单元（Cell）架构由如下固定格式的字符串唯一表示：\n"
        "   `|op_0_1~0|+|op_0_2~0|op_1_2~1|+|op_0_3~0|op_1_3~1|op_2_3~2|`\n"
        "   - `+` 将编码划分为 3 段，依次对应节点 1、节点 2、节点 3 的所有输入边；\n"
        "   - `op~k` 表示从前驱节点 `k` 指向当前目标节点的有向边所采用的算子 `op`；\n"
        "   - 6 条有向边按顺序依次为：`(0->1)`、`(0->2)`、`(1->2)`、`(0->3)`、`(1->3)`、`(2->3)`。\n\n"
        "2. **可选算子（严格限定以下 5 种算子名称，区分大小写）**：\n"
        "   - `none`：零操作（断开该有向边连接，输出全零特征张量）；\n"
        "   - `skip_connect`：恒等跳跃连接（Identity Shortcut，无参数直传特征并缓解梯度退化）；\n"
        "   - `nor_conv_1x1`：`ReLU -> 1x1 Conv2d -> BatchNorm2d`（跨通道线性组合与非线性变换）；\n"
        "   - `nor_conv_3x3`：`ReLU -> 3x3 Conv2d(padding=1) -> BatchNorm2d`（核心空间局部感受野特征提取）；\n"
        "   - `avg_pool_3x3`：`3x3 AvgPool2d(stride=1, padding=1)`（无参数局部空间平滑聚合）。\n\n"
        "3. **单元级网络拓扑结构（Cell DAG）**：\n"
        "   - 每个 Cell 是一个包含 `V = 4` 个节点的密集连接有向无环图（节点 `0, 1, 2, 3`）；\n"
        "   - 节点 `0` 为该 Cell 的输入特征图 `X_0`，节点 `3` 为该 Cell 的输出特征图 `X_3`；\n"
        "   - 每个后继节点 `j (j ∈ {1, 2, 3})` 将所有前驱节点 `i < j` 经对应边算子变换后的特征逐元素相加：\n"
        "     `X_j = sum_{i < j} op_(i->j)(X_i)`；\n"
        "   - 拓扑要点：边 `(0->3)` 是Cell输入直达输出的最短残差主干边；路径 `0->1->2->3` 是单Cell内最深3层串联变换路径，"
        "`0->1->3` 与 `0->2->3` 为2层中继分支。必须保证节点 `0` 到节点 `3` 至少存在一条非 `none` 的连通路径，避免产生断路网络或无效悬空分支。\n\n"
        "4. **整体网络构建方式（Macro Network）**：\n"
        "   - 输入图像先经过固定 Stem 层：`3x3 Conv2d(3 -> 16) + BatchNorm2d(16)`；\n"
        "   - 主干由 3 个 Stage 串联构成，每个 Stage 重复堆叠 `N = 5` 个结构完全相同的上述搜索 Cell（全网共 15 个搜索 Cell），"
        "3 个 Stage 的通道数依次为 `16`、`32`、`64`；\n"
        "   - 相邻两个 Stage 之间各插入 1 个固定的残差下采样模块 `ResNetBasicblock(stride=2)`，将空间分辨率减半并将通道数翻倍（`16->32`、`32->64`）；\n"
        "   - 末端接 `BatchNorm2d(64) -> ReLU -> GlobalAvgPool(1x1) -> Linear(64, num_classes)` 输出分类预测。"
    )

    section_3_cot = (
        "## 3. 链式思考流程\n"
        f"当前处于第 `{iteration}/{max_iters}` 轮搜索。请对下方小批次中的**每一个粒子**依次按以下四步逻辑深入分析：\n"
        "1. **惯性复盘（Inertia Analysis）**：审视该粒子上一轮的改动日志，对比上一轮原编码与新编码在代理指标和真实性能（如有）上的升降，"
        "分析上一轮改动原因是否验证有效——若改动带来了显著增益则保持并顺势深化该拓扑演进方向；若导致退化则定位诱发退化的具体边改动。\n"
        "2. **认知反思（Cognitive / pbest Comparison）**：逐边检查当前编码与该粒子自身历史最优 `pbest` 的算子差异及性能差距。"
        "如果当前粒子性能劣于 `pbest`，识别并撤回那些相对 `pbest` 无益甚至有副作用的边改动（如误删关键跳跃连接、引入过多 `none` 或 `avg_pool_3x3` 导致特征模糊）。\n"
        "3. **社会学习（Social / gbest Learning）**：逐边对比当前编码与全局最优 `gbest` 的差异，提炼 `gbest` 中已被真实性能/高代理分验证的优秀子结构"
        "（例如 `0->3` 残差直连与多尺度 `nor_conv_3x3`/`nor_conv_1x1` 的协同配比），有针对性地迁移融合到当前粒子编码中；"
        "注意结合粒子自身特点做合理微调，避免所有粒子机械复制完全相同的编码导致种群多样性丧失。\n"
        "4. **综合决策与改进日志撰写**：确定该粒子改进后的 6 条边算子并拼装为合法 NAS-Bench-201 编码，核对算子拼写与连通性，"
        "完整撰写不截断的改进日志（必须明确写清哪些边的算子类型发生了什么变化：`边 (i->j): 旧算子 -> 新算子`，以及结合惯性、认知、社会的完整推理原因）。"
    )

    section_4_format = (
        "## 4. 输出格式约束\n"
        "请严格仅输出一个合法的 JSON 对象（不要在 JSON 前后附加无关散文），结构如下：\n"
        "```json\n"
        "{\n"
        '  "particles": [\n'
        "    {\n"
        '      "particle_id": 0,\n'
        '      "new_encoding": "|op_0_1~0|+|op_0_2~0|op_1_2~1|+|op_0_3~0|op_1_3~1|op_2_3~2|",\n'
        '      "reason": "明确列出所有发生变化的边（例如：将边 (0->3) 从 avg_pool_3x3 改为 skip_connect，将边 (1->2) 从 none 改为 nor_conv_3x3），并完整、不截断地阐述结合惯性、认知(pbest)与社会(gbest)做出该改动的具体原因。"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "```\n"
        "硬性约束：\n"
        "- `particles` 数组长度必须与本批次输入粒子数完全一致，`particle_id` 一一对应；\n"
        "- `new_encoding` 必须严格符合 `|...~0|+|...~0|...~1|+|...~0|...~1|...~2|` 格式，且只允许使用 "
        "`none`、`skip_connect`、`nor_conv_1x1`、`nor_conv_3x3`、`avg_pool_3x3` 五种算子；\n"
        "- 每个粒子应至少对当前编码进行有意义的优化调整（避免无意义原地不动），且 `reason` 必须详尽完整，严禁省略或截断。"
    )

    particle_blocks: List[str] = []
    for p in batch_particles:
        edge_desc = NASBench201Space.describe_edges(p.current.arch_str)
        block = (
            f"### 粒子 ID: {p.particle_id}\n"
            f"- **当前粒子编码**: `{p.current.arch_str}`\n"
            f"  - 各边算子展开: `{edge_desc}`\n"
            f"  - 当前代理指标性能 ({proxy_name}): {format_proxy_score(p.current.proxy_score)}\n"
            f"  - 当前真实性能（验证集精度）: {format_optional_acc(p.current.true_val_acc)}\n"
            f"- **【惯性】（上一轮该粒子的改动日志）**:\n"
            f"{_format_inertia_block(p.inertia, proxy_name=proxy_name)}\n"
            f"- **【认知】（当前编码与自身历史最优 pbest 对比）**:\n"
            f"{_format_cognitive_block(p, proxy_name=proxy_name)}\n"
            f"- **【社会】（当前编码与全局最优 gbest 对比）**:\n"
            f"{_format_social_block(p, gbest=gbest, proxy_name=proxy_name)}"
        )
        particle_blocks.append(block)

    section_5_batch = (
        f"## 5. 一小批粒子【粒子编码、惯性、认知、社会】（共 {len(batch_particles)} 个粒子）\n\n"
        + "\n\n".join(particle_blocks)
    )

    expected_ids = [p.particle_id for p in batch_particles]
    section_6_task = (
        "## 6. 任务\n"
        f"请针对上述小批次中的全部 {len(batch_particles)} 个粒子（`particle_id` 依次为 `{expected_ids}`），"
        "严格按照【3. 链式思考流程】与【4. 输出格式约束】，综合参考每个粒子的【惯性】、【认知】和【社会】信息，"
        "对每个粒子进行架构改进，并输出改进后的新编码及完整详尽的改进日志（明确指出哪些边的算子类型发生了变化，以及为什么这么变化）。"
    )

    return "\n\n".join(
        [
            section_1_role,
            section_2_space,
            section_3_cot,
            section_4_format,
            section_5_batch,
            section_6_task,
        ]
    )


_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)


def _extract_json_object(raw_text: str) -> Any:
    """Extract parsed JSON payload from raw LLM response text."""
    text = raw_text.strip()
    # 1. Direct JSON parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2. Markdown fenced JSON block
    for match in _FENCED_JSON_RE.finditer(text):
        candidate = match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue

    # 3. Balanced outermost `{...}` or `[...]` slice
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        try:
            return json.loads(text[first_brace : last_brace + 1])
        except json.JSONDecodeError:
            pass

    first_bracket = text.find("[")
    last_bracket = text.rfind("]")
    if first_bracket != -1 and last_bracket > first_bracket:
        try:
            return json.loads(text[first_bracket : last_bracket + 1])
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Unable to parse JSON object from LLM response:\n{raw_text[:1000]}")


def parse_llm_batch_proposals(
    raw_text: str,
    batch_particles: Sequence[Particle],
) -> Dict[int, ParticleProposal]:
    """Parse and validate LLM output into `{particle_id: ParticleProposal}` for the batch.

    Raises `ValueError` if JSON cannot be extracted; individual malformed encodings are
    repaired via regex extraction if present or raise descriptive validation errors.
    """
    parsed = _extract_json_object(raw_text)
    if isinstance(parsed, dict):
        items = parsed.get("particles")
        if items is None:
            # Handle case where single-particle dict was returned directly
            if "new_encoding" in parsed:
                items = [parsed]
            else:
                raise ValueError(f"JSON object missing 'particles' list: keys={list(parsed.keys())}")
    elif isinstance(parsed, list):
        items = parsed
    else:
        raise ValueError(f"Unexpected JSON root type: {type(parsed).__name__}")

    if not isinstance(items, list):
        raise ValueError("'particles' field in LLM output must be a JSON array.")

    expected_ids = [p.particle_id for p in batch_particles]
    proposals: Dict[int, ParticleProposal] = {}

    for idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            continue
        pid = entry.get("particle_id")
        if pid is None and idx < len(expected_ids):
            pid = expected_ids[idx]
        else:
            pid = int(pid)

        raw_enc = str(entry.get("new_encoding") or entry.get("encoding") or "").strip()
        try:
            norm_arch = normalize_arch_str(raw_enc)
        except ValueError:
            recovered = extract_arch_str_from_text(raw_enc) or extract_arch_str_from_text(
                json.dumps(entry, ensure_ascii=False)
            )
            if recovered is None:
                raise ValueError(
                    f"Invalid NAS-Bench-201 encoding for particle_id={pid}: '{raw_enc}'"
                )
            norm_arch = recovered

        reason_parts: List[str] = []
        changed_edges = entry.get("changed_edges")
        if isinstance(changed_edges, list) and changed_edges:
            reason_parts.append("声明改动边：" + "；".join(str(x) for x in changed_edges))
        elif isinstance(changed_edges, str) and changed_edges.strip():
            reason_parts.append("声明改动边：" + changed_edges.strip())

        main_reason = str(
            entry.get("reason")
            or entry.get("modification_log")
            or entry.get("improvement_log")
            or ""
        ).strip()
        if main_reason:
            reason_parts.append(main_reason)

        full_reason = "\n".join(reason_parts).strip() or "LLM未提供额外文字说明。"
        proposals[pid] = ParticleProposal(
            particle_id=pid,
            new_arch=norm_arch,
            reason=full_reason,
        )

    missing = [pid for pid in expected_ids if pid not in proposals]
    if missing:
        raise ValueError(
            f"LLM output missing proposals for particle_ids={missing}. Received={list(proposals.keys())}"
        )

    return proposals
