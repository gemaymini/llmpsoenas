"""6-part English LLM optimization prompt builder and resilient JSON output parser.

Implements the exact 6-section dynamic PSO prompt framework in English:
1. Role Definition
2. Search Space Definition (encoding, candidate ops, cell DAG topology, macro network)
3. Chain-of-Thought Workflow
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
from typing import Any, Dict, List, Optional, Sequence

from ..config import DATASET_DEFAULT_RESOLUTION, DATASET_NUM_CLASSES
from ..particle import (
    ArchSnapshot,
    InertiaRecord,
    Particle,
    format_optional_acc,
    format_proxy_score,
)
from ..search_space.nasbench201 import (
    NAS_BENCH_201_OPS,
    NASBench201Space,
    arch_str_to_ops,
    extract_arch_str_from_text,
    format_comparison_diff,
    normalize_arch_str,
)

logger = logging.getLogger("llm_pso_nas")


@dataclass
class ParticleProposal:
    """Parsed optimization proposal from the LLM for a single particle."""

    particle_id: int
    new_arch: str
    reason: str


def _format_inertia_block(inertia: InertiaRecord | None, proxy_name: str) -> str:
    if inertia is None:
        return "  None (initial generation particle; no modification log from a previous iteration)."

    return (
        f"  - Previous Original Encoding: `{inertia.prev_arch}`\n"
        f"  - Original Encoding Proxy Performance ({proxy_name}): {format_proxy_score(inertia.prev_proxy_score)}\n"
        f"  - Original Encoding True Performance (Validation Accuracy): {format_optional_acc(inertia.prev_true_val_acc)}\n"
        f"  - Modified New Encoding: `{inertia.new_arch}`\n"
        f"  - New Encoding Proxy Performance ({proxy_name}): {format_proxy_score(inertia.new_proxy_score)}\n"
        f"  - New Encoding True Performance (Validation Accuracy): {format_optional_acc(inertia.new_true_val_acc)}\n"
        f"  - Previous Iteration Modification Reason (Full Untruncated Log):\n"
        + "\n".join(f"    {line}" for line in inertia.modification_reason.splitlines())
    )


def _format_cognitive_block(particle: Particle, proxy_name: str) -> str:
    curr = particle.current
    pbest = particle.pbest
    diff_str = format_comparison_diff(curr.arch_str, pbest.arch_str, ref_name="pbest")
    proxy_delta = curr.proxy_score - pbest.proxy_score
    return (
        f"  - pbest Encoding: `{pbest.arch_str}`\n"
        f"  - Encoding Difference Between Current Particle and pbest:\n"
        + "\n".join(f"    {line}" for line in diff_str.splitlines())
        + "\n"
        f"  - Proxy Performance ({proxy_name}) Comparison: pbest = {format_proxy_score(pbest.proxy_score)}, "
        f"current = {format_proxy_score(curr.proxy_score)} (current - pbest = {proxy_delta:+.6f})\n"
        f"  - True Performance (Validation Accuracy) Comparison: pbest = {format_optional_acc(pbest.true_val_acc)}, "
        f"current = {format_optional_acc(curr.true_val_acc)}"
    )


def _format_social_block(particle: Particle, gbest: ArchSnapshot, proxy_name: str) -> str:
    curr = particle.current
    diff_str = format_comparison_diff(curr.arch_str, gbest.arch_str, ref_name="gbest")
    proxy_delta = curr.proxy_score - gbest.proxy_score
    return (
        f"  - gbest Encoding: `{gbest.arch_str}`\n"
        f"  - Encoding Difference Between Current Particle and gbest:\n"
        + "\n".join(f"    {line}" for line in diff_str.splitlines())
        + "\n"
        f"  - Proxy Performance ({proxy_name}) Comparison: gbest = {format_proxy_score(gbest.proxy_score)}, "
        f"current = {format_proxy_score(curr.proxy_score)} (current - gbest = {proxy_delta:+.6f})\n"
        f"  - True Performance (Validation Accuracy) Comparison: gbest = {format_optional_acc(gbest.true_val_acc)}, "
        f"current = {format_optional_acc(curr.true_val_acc)}"
    )


def build_pso_batch_prompt(
    batch_particles: Sequence[Particle],
    gbest: ArchSnapshot,
    proxy_name: str = "Zen-Score",
    proxy_higher_is_better: bool = True,
    dataset: str = "cifar10",
    iteration: int = 1,
    max_iters: int = 30,
    show_nasbench201: bool = False,
    input_resolution: Optional[int] = None,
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
        "you excel at synthesizing each particle's historical modification trajectory (Inertia), "
        "its personal historical best architecture (Cognitive / `pbest`), and the swarm's global best "
        "architecture (Social / `gbest`) to diagnose feature-flow and gradient-propagation bottlenecks "
        "and propose high-yield architectural refinements."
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

    section_3_cot = (
        "## 3. Chain-of-Thought Workflow\n"
        f"Current search progress: Iteration `{iteration}/{max_iters}`. For **every particle** in the mini-batch below, "
        "reason systematically through the following four steps:\n"
        "1. **Inertia Review (Previous Modification Log)**: Examine the particle's modification log from the last round. "
        "Compare the proxy score and true validation accuracy (if available) before and after the previous edit, and "
        "evaluate whether the stated rationale succeeded. Retain or build upon beneficial operator transitions, and "
        "flag edits that degraded performance.\n"
        "2. **Cognitive Reflection (`pbest` Comparison)**: Inspect the edge-by-edge differences and performance gap "
        "between the particle's current encoding and its personal best `pbest`. If the current architecture underperforms "
        "`pbest`, identify and revert counterproductive or harmful edits (e.g., removing critical residual shortcuts or "
        "introducing excessive `none` / `avg_pool_3x3` operations that weaken representation).\n"
        "3. **Social Learning (`gbest` Comparison)**: Compare the current encoding against the global best `gbest` edge by edge. "
        "Extract effective topological motifs validated by `gbest` (such as how `0->3` skip connections cooperate with "
        "deep `nor_conv_3x3` / `nor_conv_1x1` extraction paths) and adapt them into the current particle, while preserving "
        "constructive diversity rather than blindly cloning `gbest` verbatim across all particles.\n"
        "4. **Final Decision & Modification Log Synthesis**: Determine the refined 6 edge operators, verify syntactic validity "
        "and Node `0 -> 3` connectivity, and write a complete, untruncated modification log explicitly stating which edges "
        "changed operator types (`Edge (i->j): old_op -> new_op`) and why those changes were made based on Inertia, Cognitive, and Social cues."
    )

    section_4_format = (
        "## 4. Output Format Constraints\n"
        "Output strictly a single valid JSON object (with no extra prose outside the JSON) adhering to this exact schema:\n"
        "```json\n"
        "{\n"
        '  "particles": [\n'
        "    {\n"
        '      "particle_id": 0,\n'
        '      "new_encoding": "|op_0_1~0|+|op_0_2~0|op_1_2~1|+|op_0_3~0|op_1_3~1|op_2_3~2|",\n'
        '      "reason": "Explicitly list every modified edge (e.g., Edge (0->3): avg_pool_3x3 -> skip_connect; Edge (1->2): none -> nor_conv_3x3) and provide a complete, untruncated technical explanation of why these changes were chosen by referencing Inertia, Cognitive (pbest), and Social (gbest) evidence."\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "```\n"
        "Hard Constraints:\n"
        "- The `particles` array length must match the input mini-batch size exactly, with matching `particle_id` values;\n"
        "- `new_encoding` must strictly follow `|...~0|+|...~0|...~1|+|...~0|...~1|...~2|` and only use the 5 legal operators: "
        "`none`, `skip_connect`, `nor_conv_1x1`, `nor_conv_3x3`, `avg_pool_3x3`;\n"
        "- Apply meaningful architectural improvements for each particle (avoid leaving a particle unchanged), and write "
        "a thorough, untruncated `reason` without omissions or abbreviations."
    )

    particle_blocks: List[str] = []
    for p in batch_particles:
        edge_desc = NASBench201Space.describe_edges(p.current.arch_str)
        block = (
            f"### Particle ID: {p.particle_id}\n"
            f"- **Current Encoding**: `{p.current.arch_str}`\n"
            f"  - Edge Operators Breakdown: `{edge_desc}`\n"
            f"  - Current Proxy Performance ({proxy_name}): {format_proxy_score(p.current.proxy_score)}\n"
            f"  - Current True Performance (Validation Accuracy): {format_optional_acc(p.current.true_val_acc)}\n"
            f"- **[Inertia] (Previous Iteration Modification Log)**:\n"
            f"{_format_inertia_block(p.inertia, proxy_name=proxy_name)}\n"
            f"- **[Cognitive] (Comparison Between Current Encoding and Personal Best `pbest`)**:\n"
            f"{_format_cognitive_block(p, proxy_name=proxy_name)}\n"
            f"- **[Social] (Comparison Between Current Encoding and Global Best `gbest`)**:\n"
            f"{_format_social_block(p, gbest=gbest, proxy_name=proxy_name)}"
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
        "follow **Section 3 (Chain-of-Thought Workflow)** and **Section 4 (Output Format Constraints)**. "
        "Synthesize each particle's **[Inertia]**, **[Cognitive]**, and **[Social]** information to refine its "
        "architecture encoding, and generate a complete, untruncated modification log detailing which edge operators "
        "changed and why."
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
# Consume entire quoted strings first so punctuation in explanations stays intact.
_JSON_CLEANUP_RE = re.compile(r'"(?:[^"\\]|\\.)*"|,\s*([}\]])', re.DOTALL)


def _clean_json_token(match: re.Match[str]) -> str:
    if match[1] is not None:
        return match[1]
    return match[0].replace("\r", r"\r").replace("\n", r"\n")


def _extract_json_object(raw_text: str) -> Any:
    """Extract parsed JSON payload from raw LLM response text."""
    text = raw_text.strip()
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


def parse_llm_batch_proposals(
    raw_text: str,
    batch_particles: Sequence[Particle],
) -> Dict[int, ParticleProposal]:
    """Parse and validate LLM output into `{particle_id: ParticleProposal}` for the batch.

    Recover local formatting and operator errors before requesting a new batch.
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

    by_id = {p.particle_id: p for p in batch_particles}
    expected_ids = list(by_id)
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
            recovered = extract_arch_str_from_text(raw_enc)
            if recovered is None and pid in by_id:
                recovered = _repair_operator_typo(raw_enc, by_id[pid])
            if recovered is None:
                recovered = extract_arch_str_from_text(json.dumps(entry, ensure_ascii=False))
            if recovered is None:
                raise ValueError(
                    f"Invalid NAS-Bench-201 encoding for particle_id={pid}: '{raw_enc}'"
                )
            norm_arch = recovered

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
        if main_reason:
            reason_parts.append(main_reason)

        full_reason = "\n".join(reason_parts).strip() or "No additional explanation provided by LLM."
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
