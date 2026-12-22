"""6-part English LLM optimization prompt builder and resilient JSON output parser.

Implements the exact 6-section dynamic PSO prompt framework in English:
1. Role Definition
2. Search Space Definition (encoding, candidate ops, cell DAG topology, macro network)
3. Search Strategy Selection
4. Output Format Constraints
5. Particle Mini-Batch [Particle Encoding, Inertia, Cognitive, Social]
6. Task
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from difflib import get_close_matches
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..config import DATASET_DEFAULT_RESOLUTION, DATASET_NUM_CLASSES
from ..particle import (
    ArchSnapshot,
    InertiaRecord,
    Particle,
    format_optional_acc,
    format_proxy_score,
)
from ..search_space.nasbench201 import (
    EDGE_NAMES,
    NAS_BENCH_201_OPS,
    NASBench201Space,
    arch_str_to_ops,
    extract_arch_str_from_text,
    format_comparison_diff,
    format_transition_diff,
    normalize_arch_str,
)
from .tool_calling import contains_dsml, strip_dsml

logger = logging.getLogger("llm_pso_nas")


@dataclass
class ParticleProposal:
    """Parsed optimization proposal from the LLM for a single particle."""

    particle_id: int
    new_arch: str
    reason: str
    is_fallback: bool = False
    strategy: str = ""
    direction: str = ""

    def restores(self, particle: Particle) -> bool:
        return (
            self.strategy == "cognitive"
            and particle.current.arch_str != particle.pbest.arch_str
            and self.new_arch == particle.pbest.arch_str
        )


def _format_comparison(
    curr: ArchSnapshot, ref: ArchSnapshot, ref_name: str, proxy_name: str
) -> str:
    """Compare the actual current position with the previous position or pbest."""
    diff_str = format_comparison_diff(curr.arch_str, ref.arch_str, ref_name=ref_name)
    proxy_delta = curr.proxy_score - ref.proxy_score
    return (
        f"  - Encoding Difference Between Current Particle and {ref_name}:\n"
        + "\n".join(f"    {line}" for line in diff_str.splitlines())
        + "\n"
        f"  - Proxy Performance ({proxy_name}) Comparison: {ref_name} = {format_proxy_score(ref.proxy_score)}, "
        f"current = {format_proxy_score(curr.proxy_score)} (current - {ref_name} = {proxy_delta:+.6f})\n"
        f"  - True Performance (Validation Accuracy) Comparison: {ref_name} = {format_optional_acc(ref.true_val_acc)}, "
        f"current = {format_optional_acc(curr.true_val_acc)}"
    )


def _macro_direction(particle: Particle) -> str:
    """Keep the intended direction separate from the realized structural trend."""
    ops = arch_str_to_ops(particle.current.arch_str)
    record = particle.inertia
    count = ops.count("nor_conv_3x3")
    trend = str(count)
    goal = "Choose an initial direction."
    if record is not None:
        previous = arch_str_to_ops(record.prev_arch)
        trend = f"{previous.count('nor_conv_3x3')} -> {count}"
        if record.direction:
            goal = " ".join(record.direction.split())[:400]
    return (
        f"  - Macro direction: {goal}\n"
        f"  - Actual 3x3 conv count: {trend}. "
        f"Cell input operators (0->1, 0->2, 0->3): {ops[0]}, {ops[1]}, {ops[3]}. "
        f"Output operators (0->3, 1->3, 2->3): {', '.join(ops[3:])}."
    )


def _format_inertia_block(inertia: InertiaRecord | None, proxy_name: str = "Zen-Score") -> str:
    if inertia is None:
        return "  None (initial generation)."

    if inertia.was_dedup_mutated and inertia.llm_raw_arch is not None:
        intended_diff = format_transition_diff(inertia.prev_arch, inertia.llm_raw_arch)
        mutation_diff = format_transition_diff(inertia.llm_raw_arch, inertia.new_arch)
        net_delta = inertia.new_proxy_score - inertia.prev_proxy_score
        if inertia.llm_raw_proxy_score is not None:
            dup_delta = inertia.llm_raw_proxy_score - inertia.prev_proxy_score
            mut_delta = inertia.new_proxy_score - inertia.llm_raw_proxy_score
            proxy_line = (
                f"  - Proxy Performance ({proxy_name}) Comparison: "
                f"previous = {format_proxy_score(inertia.prev_proxy_score)}, "
                f"llm_duplicate = {format_proxy_score(inertia.llm_raw_proxy_score)} "
                f"(llm_duplicate - previous = {dup_delta:+.6f}), "
                f"current = {format_proxy_score(inertia.new_proxy_score)} "
                f"(current - llm_duplicate = {mut_delta:+.6f}, current - previous = {net_delta:+.6f})"
            )
        else:
            proxy_line = (
                f"  - Proxy Performance ({proxy_name}) Comparison: "
                f"previous = {format_proxy_score(inertia.prev_proxy_score)}, "
                f"llm_duplicate = Not evaluated, "
                f"current = {format_proxy_score(inertia.new_proxy_score)} "
                f"(current - previous = {net_delta:+.6f})"
            )
        return (
            f"  - Previous Original Encoding: `{inertia.prev_arch}`\n"
            f"  - LLM-Proposed Duplicate Encoding (Forbidden): `{inertia.llm_raw_arch}`\n"
            f"  - Randomly Mutated Current Encoding: `{inertia.new_arch}`\n"
            f"  - Step Transitions:\n"
            f"    - Intended Edit (previous -> llm_duplicate): {intended_diff}\n"
            f"    - Random Mutation (llm_duplicate -> current): {mutation_diff}\n"
            f"{proxy_line}\n"
            f"  - True Performance (Validation Accuracy) Comparison: "
            f"previous = {format_optional_acc(inertia.prev_true_val_acc)}, "
            f"llm_duplicate = {format_optional_acc(inertia.llm_raw_true_val_acc)}, "
            f"current = {format_optional_acc(inertia.new_true_val_acc)}"
        )

    previous = ArchSnapshot(inertia.prev_arch, inertia.prev_proxy_score, inertia.prev_true_val_acc)
    current = ArchSnapshot(inertia.new_arch, inertia.new_proxy_score, inertia.new_true_val_acc)
    return (
        f"  - Previous Original Encoding: `{previous.arch_str}`\n"
        f"  - Evaluated New Encoding: `{current.arch_str}`\n"
        + _format_comparison(current, previous, "previous", proxy_name)
    )


def _format_cognitive_block(
    particle: Particle,
    proxy_name: str,
    social_tools: bool = True,
) -> str:
    base = (
        f"  - pbest Encoding: `{particle.pbest.arch_str}`\n"
        + _format_comparison(particle.current, particle.pbest, "pbest", proxy_name)
    )
    if particle.current.arch_str == particle.pbest.arch_str:
        allowed_here = "inertia or social" if social_tools else "inertia"
        base += (
            f"\n  - Strategy Constraint: `cognitive` is forbidden for Particle {particle.particle_id} "
            f"because current == pbest (choose {allowed_here} only)."
        )
    return base


def build_pso_batch_prompt(
    batch_particles: Sequence[Particle],
    gbest: ArchSnapshot,
    proxy_name: str = "Zen-Score",
    proxy_higher_is_better: bool = True,
    dataset: str = "cifar10",
    iteration: int = 1,
    max_iters: int = 20,
    show_nasbench201: bool = False,
    input_resolution: Optional[int] = None,
    social_tools: bool = True,
) -> str:
    """Build the 6-section dynamic English PSO prompt for a mini-batch of particles."""
    proxy_direction = (
        "higher values indicate greater network expressivity and expected performance"
        if proxy_higher_is_better
        else "lower values indicate better expected performance"
    )
    resolved_res = (
        int(input_resolution)
        if input_resolution is not None
        else DATASET_DEFAULT_RESOLUTION.get(dataset, 32)
    )
    num_classes = DATASET_NUM_CLASSES.get(dataset)
    s1_res = resolved_res
    s2_res = max(1, resolved_res // 2)
    s3_res = max(1, resolved_res // 4)
    class_desc = f", {num_classes} classes" if num_classes is not None else ""
    linear_out = str(num_classes) if num_classes is not None else "num_classes"

    section_1_role = (
        "## 1. Role Definition\n"
        "You are a senior Deep Learning Architect and Neural Architecture Search (NAS) expert "
        "specializing in cell-based convolutional network topology design, zero-cost proxy analysis, "
        "and Particle Swarm Optimization (PSO). Within a directed acyclic graph (DAG) cell search space, "
        "select a single search strategy for each particle to improve its current encoding."
    )

    space_heading = (
        "## 2. Search Space Definition (NAS-Bench-201)\n"
        if show_nasbench201
        else "## 2. Search Space Definition\n"
    )
    space_spec_intro = (
        "The search space strictly follows the original NAS-Bench-201 specification:\n\n"
        if show_nasbench201
        else "The search space strictly follows the cell-based network specification below:\n\n"
    )

    section_2_space = (
        space_heading
        + f"The target dataset is `{dataset}` (input RGB image resolution `{resolved_res}x{resolved_res}`, "
        f"tensor shape `3x{resolved_res}x{resolved_res}`{class_desc}). Architecture quality is evaluated using "
        f"both the zero-cost proxy metric `{proxy_name}` ({proxy_direction}) and true validation accuracy "
        f"(`%`, higher is better). "
        + space_spec_intro
        + "1. **Encoding Format**:\n"
        "   Every cell architecture is uniquely represented by a string of the exact form:\n"
        "   `|op_0_1~0|+|op_0_2~0|op_1_2~1|+|op_0_3~0|op_1_3~1|op_2_3~2|`\n"
        "   - `+` separates the incoming edge groups for Node 1, Node 2, and Node 3 respectively;\n"
        "   - `op~k` denotes applying operator `op` on the directed edge originating from predecessor Node `k`;\n"
        "   - The 6 directed edges in canonical order are: `(0->1)`, `(0->2)`, `(1->2)`, `(0->3)`, `(1->3)`, `(2->3)`.\n\n"
        "2. **Candidate Operators (strictly restricted to these 5 case-sensitive operator names)**:\n"
        "   - `none`: Zero operation (disconnects the directed edge and outputs an all-zero tensor);\n"
        "   - `skip_connect`: Identity shortcut connection (parameter-free feature forwarding and gradient highway);\n"
        "   - `nor_conv_1x1`: `ReLU -> 1x1 Conv2d -> BatchNorm2d` (cross-channel linear projection and non-linearity);\n"
        "   - `nor_conv_3x3`: `ReLU -> 3x3 Conv2d(padding=1) -> BatchNorm2d` (spatial local receptive-field feature extraction);\n"
        "   - `avg_pool_3x3`: `3x3 AvgPool2d(stride=1, padding=1)` (parameter-free local spatial smoothing).\n\n"
        "3. **Cell-Level Network Topology (Cell DAG)**:\n"
        "   - Each cell is a densely connected DAG with `V = 4` nodes (`0, 1, 2, 3`);\n"
        "   - Node `0` is the cell input feature map `X_0`, and Node `3` is the cell output feature map `X_3`;\n"
        "   - Each intermediate/output node `j in {1, 2, 3}` computes the element-wise sum of transformed features "
        "from all predecessors `i < j`: `X_j = sum_{i < j} op_(i->j)(X_i)`;\n"
        "   - Topological insights: Edge `(0->3)` is the shortest direct residual shortcut from cell input to output; "
        "path `0->1->2->3` is the deepest 3-hop cascaded transformation path inside a cell, while `0->1->3` and `0->2->3` "
        "are 2-hop multi-branch pathways. At least one active (non-`none`) directed path must connect Node `0` to Node `3` "
        "to avoid disconnected zero-output networks or dead-end branches.\n\n"
        "4. **Macro Network Construction & Spatial Feature-Map Scales**:\n"
        f"   - Input RGB images of spatial resolution `{resolved_res}x{resolved_res}` (`3x{resolved_res}x{resolved_res}`) "
        f"first pass through a fixed stride-1 Stem layer: `3x3 Conv2d(3 -> 16, padding=1) + BatchNorm2d(16)` "
        f"(preserving spatial size `{s1_res}x{s1_res}`);\n"
        "   - The backbone consists of 3 sequential stages, each stacking `N = 5` identical copies of the searched cell "
        f"(15 searched cells in total) with channel widths `16`, `32`, and `64` and spatial feature-map sizes "
        f"`{s1_res}x{s1_res}` (Stage 1), `{s2_res}x{s2_res}` (Stage 2), and `{s3_res}x{s3_res}` (Stage 3) respectively;\n"
        "   - Between adjacent stages, a fixed `ResNetBasicblock(stride=2)` downsamples spatial resolution by 2x "
        f"(`{s1_res}x{s1_res} -> {s2_res}x{s2_res}` and `{s2_res}x{s2_res} -> {s3_res}x{s3_res}`) "
        "and doubles channel dimensionality (`16 -> 32`, `32 -> 64`);\n"
        f"   - The network concludes with `BatchNorm2d(64) -> ReLU -> GlobalAvgPool({s3_res}x{s3_res} -> 1x1) -> Linear(64, {linear_out})`."
    )

    any_can_cognitive = any(
        p.current.arch_str != p.pbest.arch_str for p in batch_particles
    )
    strategies = ["inertia"]
    if any_can_cognitive:
        strategies.append("cognitive")
    instructions = [
        "## 3. Search Strategy Selection",
        f"Current search progress: Iteration `{iteration}/{max_iters}`. Choose exactly one strategy per particle.",
        "inertia: Continue or refine this particle's macro direction. For example, increase the number "
        "of 3x3 convolutions near the input while keeping shortcuts near the output. When there is no "
        "history, establish a direction. Use actual progress and distinguish a random mutation from the intended edit.",
        "cognitive: Forbidden for any particle whose current encoding is already identical to pbest (`current == pbest`; "
        "choose inertia or social instead). When `current` differs from `pbest`, choose cognitive only if the direction "
        "looks wrong: explain what went wrong, and either adopt at least one differing operator from pbest while "
        "improving the remaining structure, OR restore pbest exactly by returning its complete encoding (moving the "
        "particle directly back to pbest without an extra search). Only this exact restoration (`current != pbest` and "
        "`new_encoding == pbest`) is exempt from novelty checks. When restoring pbest exactly, write `direction` as the "
        "structural retention principle learned from comparing current vs pbest PLUS the next exploration direction "
        "starting from pbest in the following round (do not merely state the already-completed revert edit).",
    ]
    if social_tools:
        strategies.append("social")
        instructions.extend([
            "social: Use native tool calls. Call `query_social` for this particle ID. Choose how many high "
            "and low validation examples to read and in what order. You may read more in later calls. "
            "Read at least one sample per available group and explain which patterns to adopt or avoid "
            "in current. If no samples are returned, select another strategy. Optionally inspect `get_gbest` "
            "and its forbidden one-edge moves. Never copy an example.",
            "For every search strategy, use `check_encodings` on drafts (batch 2-4 candidate encodings per call "
            "instead of checking one by one) and revise blocked cells. You can issue parallel calls for different "
            "particle IDs. Only the final answer must be JSON.",
        ])
    instructions.append(
        "Use gbest metrics as a reference. Trust measured validation accuracy when proxy rankings disagree. "
        "Unqueried scores are unknown. State the reusable macro direction for the next move separately "
        "from the reason for the current edit."
    )
    section_3_strategy = "\n".join(instructions)
    section_4_format = (
        "## 4. Output Format Constraints\n"
        f"Allowed strategies: {', '.join(strategies)}.\n"
        "Return one JSON object. Replace the placeholders with your choices for each particle. "
        "Provide exactly one entry per input particle, in this field order:\n"
        '```json\n{"particles": [{\n'
        '  "particle_id": 0,\n'
        '  "strategy": "<one allowed strategy>",\n'
        '  "direction": "One concise structural goal for this particle, e.g. favor 3x3 input filters and output shortcuts.",\n'
        '  "reason": "Why this strategy and which operators change on which edges.",\n'
        '  "draft_edges": {"0->1":"op_0_1","0->2":"op_0_2","1->2":"op_1_2","0->3":"op_0_3","1->3":"op_1_3","2->3":"op_2_3"},\n'
        '  "novelty_witness": "Give one differing edge per known reference for a search move.",\n'
        '  "new_encoding": "|op_0_1~0|+|op_0_2~0|op_1_2~1|+|op_0_3~0|op_1_3~1|op_2_3~2|"\n'
        '}]}\n```\n'
        "Use six legal operators and keep an active path from input to output. Every search move must "
        "differ from current, previous, any LLM-Proposed Duplicate Encoding, pbest, gbest, retrieved cells, "
        "other drafts and previously validated cells. Avoid tabu moves."
    )

    particle_blocks: List[str] = []
    for p in batch_particles:
        edge_desc = NASBench201Space.describe_edges(p.current.arch_str)
        feedback = _format_inertia_block(p.inertia, proxy_name=proxy_name)
        if p.inertia is None and iteration > 1:
            feedback = "  None (direction reset)."
        block = (
            f"### Particle ID: {p.particle_id}\n"
            f"- **Current Encoding**: `{p.current.arch_str}`\n"
            f"  - Edge Operators Breakdown: `{edge_desc}`\n"
            f"  - Current Proxy Performance ({proxy_name}): {format_proxy_score(p.current.proxy_score)}\n"
            f"  - Current True Performance (Validation Accuracy): {format_optional_acc(p.current.true_val_acc)}\n"
            f"- **[Inertia] (Macro direction)**:\n"
            f"{_macro_direction(p)}\n"
            f"- **Previous move feedback**:\n"
            f"{feedback}\n"
            f"- **[Cognitive] (Comparison Between Current Encoding and Personal Best `pbest`)**:\n"
            f"{_format_cognitive_block(p, proxy_name=proxy_name, social_tools=social_tools)}\n"
            f"- **[Social] (Validated global best metrics)**:\n"
            f"  - gbest validation accuracy = {format_optional_acc(gbest.true_val_acc)}\n"
            f"  - gbest {proxy_name} = {format_proxy_score(gbest.proxy_score)} "
            f"(current - gbest = {p.current.proxy_score - gbest.proxy_score:+.6f})"
        )
        particle_blocks.append(block)

    section_5_batch = (
        f"## 5. Particle Mini-Batch [Particle Encoding, Inertia, Cognitive, Social] "
        f"({len(batch_particles)} Particle(s))\n\n"
        + "\n\n".join(particle_blocks)
    )

    expected_ids = [p.particle_id for p in batch_particles]
    section_6_task = (
        "## 6. Task\n"
        f"For all {len(batch_particles)} particle(s) in the mini-batch above (`particle_id` list: `{expected_ids}`), "
        "select one allowed `strategy` each and return the proposals following Section 4."
    )

    return "\n\n".join(
        [
            section_1_role,
            section_2_space,
            section_3_strategy,
            section_4_format,
            section_5_batch,
            section_6_task,
        ]
    )


_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)
# Consume entire quoted strings first so punctuation in explanations stays intact.
_JSON_CLEANUP_RE = re.compile(r'"(?:[^"\\]|\\.)*"|,\s*([}\]])', re.DOTALL)


def _clean_json_token(match: re.Match[str]) -> str:
    if match[1] is not None:
        return match[1]
    return match[0].replace("\r", r"\r").replace("\n", r"\n")


def _extract_json_object(raw_text: str) -> Any:
    """Extract parsed JSON payload from raw LLM response text (stripping any raw DSML markup first)."""
    text = strip_dsml(raw_text) if contains_dsml(raw_text) else raw_text.strip()
    if not text:
        raise ValueError(f"Unable to parse JSON object from DSML/empty LLM response:\n{raw_text[:1000]}")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    candidates = [text]
    candidates.extend(m[1].strip() for m in _FENCED_JSON_RE.finditer(text))
    for opening, closing in (("{", "}"), ("[", "]")):
        start, end = text.find(opening), text.rfind(closing)
        if 0 <= start < end:
            candidates.append(text[start : end + 1])

    for candidate in dict.fromkeys(candidates):
        try:
            return json.loads(_JSON_CLEANUP_RE.sub(_clean_json_token, candidate))
        except json.JSONDecodeError:
            continue

    raise ValueError(f"Unable to parse JSON object from LLM response:\n{raw_text[:1000]}")


def _repair_operator_typo(encoding: str, particle: Particle) -> Optional[str]:
    """Repair operator names while leaving all edge sources and delimiters intact."""
    text = re.sub(r"\s+", "", encoding)
    tokens = list(re.finditer(r"(?<=\|)[^|~]+(?=~[0-2]\|)", text))
    bad = [(i, m) for i, m in enumerate(tokens) if m[0] not in NAS_BENCH_201_OPS]
    if len(tokens) != 6 or not bad:
        return None

    changes = []
    # Work right to left so replacing a token never shifts the next match.
    for index, token in reversed(bad):
        name = token[0].lower().replace("-", "_").replace("×", "x")
        # One wrong character in the short operator "none" gives a ratio of 0.75.
        cutoff = 0.75 if len(name) <= 4 else 0.85
        matches = get_close_matches(name, NAS_BENCH_201_OPS, n=2, cutoff=cutoff)
        if len(matches) == 1:
            replacement = matches[0]
            action = "corrected"
        elif len(bad) == 1:
            # Never guess a kernel size for an ambiguous spelling such as 3x1.
            replacement = arch_str_to_ops(particle.current.arch_str)[index]
            action = "restored original"
        else:
            return None
        text = text[:token.start()] + replacement + text[token.end():]
        changes.append(f"edge {index} {action} {token[0]!r} -> {replacement}")
    try:
        arch = normalize_arch_str(text)
    except ValueError:
        return None
    logger.warning("Particle %d operator repair: %s", particle.particle_id, ", ".join(changes))
    return arch


def _recover_arch_from_draft_edges(
    draft_edges: Any,
    particle: Optional[Particle] = None,
) -> Optional[str]:
    """Recover a canonical 6-edge architecture encoding from `draft_edges` when `new_encoding` is malformed."""
    if not isinstance(draft_edges, dict):
        return None

    normalized_map: Dict[str, str] = {}
    for raw_k, raw_v in draft_edges.items():
        key = re.sub(r"(?i)^edge", "", str(raw_k)).strip().strip("()` ")
        key = re.sub(r"\s+", "", key)
        normalized_map[key] = str(raw_v).strip().strip("`'\" ")

    if not all(edge_name in normalized_map for edge_name in EDGE_NAMES):
        return None

    ops = [normalized_map[edge_name] for edge_name in EDGE_NAMES]
    candidate = (
        f"|{ops[0]}~0|+|{ops[1]}~0|{ops[2]}~1|+|{ops[3]}~0|{ops[4]}~1|{ops[5]}~2|"
    )
    try:
        return normalize_arch_str(candidate)
    except ValueError:
        if particle is not None:
            return _repair_operator_typo(candidate, particle)
        return None


def _validate_single_particle_entry(
    pid: int,
    entry: Dict[str, Any],
    particle: Particle,
    *,
    require_reason: bool = False,
) -> ParticleProposal:
    """Validate and construct a `ParticleProposal` for one particle entry."""
    strategy = entry.get("strategy")
    if strategy not in ("inertia", "cognitive", "social"):
        raise ValueError(f"Particle {pid} must select one strategy: inertia, cognitive, or social")
    direction = entry.get("direction")
    if not isinstance(direction, str) or not direction.strip():
        raise ValueError(f"Particle {pid} must provide a macro direction")
    raw_enc = str(entry.get("new_encoding") or entry.get("encoding") or "").strip()
    try:
        norm_arch = normalize_arch_str(raw_enc)
    except ValueError:
        recovered = extract_arch_str_from_text(raw_enc)
        if recovered is None:
            recovered = _repair_operator_typo(raw_enc, particle)
        if recovered is None:
            recovered = _recover_arch_from_draft_edges(entry.get("draft_edges"), particle)
        if recovered is None:
            recovered = extract_arch_str_from_text(json.dumps(entry, ensure_ascii=False))
        if recovered is None:
            raise ValueError(
                f"Invalid NAS-Bench-201 encoding for particle_id={pid}: '{raw_enc}'"
            )
        norm_arch = recovered

    if strategy == "cognitive":
        if particle.current.arch_str == particle.pbest.arch_str:
            raise ValueError(
                f"Cognitive strategy is forbidden for particle {pid} because current == pbest; "
                "choose inertia or social"
            )
        current = arch_str_to_ops(particle.current.arch_str)
        best = arch_str_to_ops(particle.pbest.arch_str)
        proposed = arch_str_to_ops(norm_arch)
        if proposed != best and not any(
            c != b and n == b for c, b, n in zip(current, best, proposed)
        ):
            raise ValueError(
                f"Cognitive move for particle {pid} must restore at least one differing pbest edge"
            )

    reason_parts: List[str] = []
    changed_edges = entry.get("changed_edges")
    if isinstance(changed_edges, list) and changed_edges:
        reason_parts.append("Declared changed edges: " + "; ".join(str(x) for x in changed_edges))
    elif isinstance(changed_edges, str) and changed_edges.strip():
        reason_parts.append("Declared changed edges: " + changed_edges.strip())

    main_reason = str(
        entry.get("reason")
        or entry.get("modification_log")
        or entry.get("improvement_log")
        or ""
    ).strip()
    if require_reason and not main_reason:
        raise ValueError(f"Particle {pid} must explain the evidence for its proposal")
    if main_reason:
        reason_parts.append(main_reason)

    full_reason = "\n".join(reason_parts).strip() or "No additional explanation provided by LLM."
    return ParticleProposal(
        particle_id=pid,
        new_arch=norm_arch,
        reason=full_reason,
        strategy=strategy,
        direction=direction.strip(),
    )


def parse_llm_batch_proposals_partial(
    raw_text: str,
    batch_particles: Sequence[Particle],
    *,
    require_reason: bool = False,
) -> Tuple[Dict[int, ParticleProposal], Dict[int, str]]:
    """Parse and validate LLM output per particle, preserving valid peer proposals when one particle fails.

    Returns:
        `(valid_proposals_by_pid, error_messages_by_pid)`
    """
    by_id = {p.particle_id: p for p in batch_particles}
    expected_ids = list(by_id)

    try:
        parsed = _extract_json_object(raw_text)
        if isinstance(parsed, dict):
            items = parsed.get("particles")
            if items is None:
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
    except (ValueError, TypeError) as err:
        return {}, {pid: str(err) for pid in expected_ids}

    proposals: Dict[int, ParticleProposal] = {}
    errors: Dict[int, str] = {}
    seen_ids: set[int] = set()

    for idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            continue
        raw_pid = entry.get("particle_id")
        try:
            if raw_pid is None and idx < len(expected_ids):
                pid = expected_ids[idx]
            else:
                pid = int(raw_pid)
        except (ValueError, TypeError) as err:
            continue

        if pid not in by_id:
            # A targeted rewrite may echo already-locked reserved peers. Never overwrite locked peers.
            continue
        if pid in seen_ids:
            proposals.pop(pid, None)
            errors[pid] = f"Unexpected or repeated particle_id={pid}"
            continue
        seen_ids.add(pid)

        try:
            proposals[pid] = _validate_single_particle_entry(
                pid, entry, by_id[pid], require_reason=require_reason
            )
        except (ValueError, TypeError, OverflowError) as err:
            errors[pid] = str(err)

    missing = [pid for pid in expected_ids if pid not in proposals and pid not in errors]
    if missing:
        received = sorted(seen_ids)
        msg = f"LLM output missing proposals for particle_ids={missing}. Received={received}"
        for pid in missing:
            errors[pid] = msg

    return proposals, errors


def parse_llm_batch_proposals(
    raw_text: str,
    batch_particles: Sequence[Particle],
    *,
    require_reason: bool = False,
) -> Dict[int, ParticleProposal]:
    """Strict whole-batch parser raising `ValueError` if any particle in `batch_particles` fails."""
    proposals, errors = parse_llm_batch_proposals_partial(
        raw_text, batch_particles, require_reason=require_reason
    )
    if errors:
        first_err = next(iter(errors.values()))
        raise ValueError(first_err)
    return proposals
