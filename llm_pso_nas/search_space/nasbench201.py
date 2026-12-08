"""NAS-Bench-201 cell encoding, parsing, diffing, and mutation operations.

Reference:
    Dong & Yang, "NAS-Bench-201: Extending the Scope of Reproducible Neural
    Architecture Search", ICLR 2020.
"""

from __future__ import annotations

import itertools
import random
import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Set, Tuple

# Official 5 candidate operations in NAS-Bench-201
NAS_BENCH_201_OPS: Tuple[str, ...] = (
    "none",
    "skip_connect",
    "nor_conv_1x1",
    "nor_conv_3x3",
    "avg_pool_3x3",
)

VALID_OPS_SET = frozenset(NAS_BENCH_201_OPS)

# Official 6 directed edges ordered by destination node j in {1, 2, 3}, then source i < j
EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1),  # index 0: node 0 -> node 1
    (0, 2),  # index 1: node 0 -> node 2
    (1, 2),  # index 2: node 1 -> node 2
    (0, 3),  # index 3: node 0 -> node 3
    (1, 3),  # index 4: node 1 -> node 3
    (2, 3),  # index 5: node 2 -> node 3
)

EDGE_NAMES: Tuple[str, ...] = tuple(f"{u}->{v}" for u, v in EDGES)
TOTAL_ARCHITECTURES: int = len(NAS_BENCH_201_OPS) ** len(EDGES)  # 5^6 = 15625

# Regex utility to extract a NAS-Bench-201 string embedded inside free text
ARCH_EXTRACT_PATTERN = re.compile(
    r"\|[a-z0-9_]+~0\|\+\|[a-z0-9_]+~0\|[a-z0-9_]+~1\|\+\|[a-z0-9_]+~0\|[a-z0-9_]+~1\|[a-z0-9_]+~2\|"
)


@dataclass(frozen=True)
class EdgeDiff:
    """Difference on a single directed edge (src -> dst) between two architectures."""

    edge_idx: int
    src: int
    dst: int
    op_a: str
    op_b: str

    @property
    def edge_name(self) -> str:
        return f"{self.src}->{self.dst}"


def ops_to_arch_str(ops: Sequence[str]) -> str:
    """Convert a 6-tuple of operation names into canonical NAS-Bench-201 string format."""
    if len(ops) != 6:
        raise ValueError(f"Expected 6 operations for NAS-Bench-201 cell, got {len(ops)}: {ops}")
    for idx, op in enumerate(ops):
        if op not in VALID_OPS_SET:
            raise ValueError(
                f"Invalid operation '{op}' at edge {EDGE_NAMES[idx]}. "
                f"Allowed operations: {NAS_BENCH_201_OPS}"
            )
    return (
        f"|{ops[0]}~0|+"
        f"|{ops[1]}~0|{ops[2]}~1|+"
        f"|{ops[3]}~0|{ops[4]}~1|{ops[5]}~2|"
    )


def arch_str_to_ops(arch_str: str) -> Tuple[str, ...]:
    """Parse a NAS-Bench-201 architecture string into its 6 edge operations.

    Tolerates incidental whitespace around tokens while enforcing exact topology
    (`~0`, `~0|~1`, `~0|~1|~2`) and valid NAS-Bench-201 operation names.
    """
    if not isinstance(arch_str, str):
        raise ValueError(f"Architecture encoding must be a string, got {type(arch_str).__name__}")

    cleaned = re.sub(r"\s+", "", arch_str.strip())
    # If wrapped in backticks or quotes by LLM, strip them
    cleaned = cleaned.strip("`'\"")

    node_strs = cleaned.split("+")
    if len(node_strs) != 3:
        raise ValueError(
            f"Invalid NAS-Bench-201 encoding '{arch_str}': expected 3 node groups separated by '+'."
        )

    expected_sources_per_node = [(0,), (0, 1), (0, 1, 2)]
    ops: list[str] = []

    for node_offset, (node_group, expected_srcs) in enumerate(
        zip(node_strs, expected_sources_per_node), start=1
    ):
        if not (node_group.startswith("|") and node_group.endswith("|")):
            raise ValueError(
                f"Invalid node group '{node_group}' for node {node_offset} in '{arch_str}': "
                "must start and end with '|'."
            )
        tokens = node_group[1:-1].split("|")
        if len(tokens) != len(expected_srcs):
            raise ValueError(
                f"Invalid edge count for node {node_offset} in '{arch_str}': "
                f"expected {len(expected_srcs)} edges, got {len(tokens)}."
            )
        for token, expected_src in zip(tokens, expected_srcs):
            if "~" not in token:
                raise ValueError(f"Missing '~' separator in edge token '{token}' of '{arch_str}'.")
            op_name, src_str = token.rsplit("~", 1)
            if src_str != str(expected_src):
                raise ValueError(
                    f"Invalid predecessor index '~{src_str}' for node {node_offset} in '{arch_str}': "
                    f"expected '~{expected_src}'."
                )
            if op_name not in VALID_OPS_SET:
                raise ValueError(
                    f"Unknown operator '{op_name}' in '{arch_str}'. "
                    f"Valid operators: {NAS_BENCH_201_OPS}"
                )
            ops.append(op_name)

    return tuple(ops)


def normalize_arch_str(arch_str: str) -> str:
    """Validate and normalize an architecture string into canonical NAS-Bench-201 form."""
    return ops_to_arch_str(arch_str_to_ops(arch_str))


def extract_arch_str_from_text(text: str) -> Optional[str]:
    """Attempt to extract and validate a NAS-Bench-201 string from free-form text."""
    cleaned = re.sub(r"\s+", "", text)
    match = ARCH_EXTRACT_PATTERN.search(cleaned)
    if not match:
        return None
    candidate = match.group(0)
    try:
        return normalize_arch_str(candidate)
    except ValueError:
        return None


def is_valid_arch_str(arch_str: str) -> bool:
    """Return True if arch_str is a valid NAS-Bench-201 encoding."""
    try:
        arch_str_to_ops(arch_str)
        return True
    except ValueError:
        return False


def has_active_path(arch_str: str) -> bool:
    """Return True if at least one non-'none' directed path connects Node 0 to Node 3."""
    ops = arch_str_to_ops(arch_str)
    reachable = [True, False, False, False]
    for (src, dst), op in zip(EDGES, ops):
        if reachable[src] and op != "none":
            reachable[dst] = True
    return reachable[3]


def get_active_edges(arch_str: str) -> list[Tuple[int, int]]:
    """Return edges lying on at least one active (non-'none') path from Node 0 to Node 3."""
    ops = arch_str_to_ops(arch_str)
    fwd_reach = [True, False, False, False]
    for (src, dst), op in zip(EDGES, ops):
        if fwd_reach[src] and op != "none":
            fwd_reach[dst] = True

    bwd_reach = [False, False, False, True]
    for (src, dst), op in reversed(list(zip(EDGES, ops))):
        if bwd_reach[dst] and op != "none":
            bwd_reach[src] = True

    active: list[Tuple[int, int]] = []
    for (src, dst), op in zip(EDGES, ops):
        if op != "none" and fwd_reach[src] and bwd_reach[dst]:
            active.append((src, dst))
    return active


def diff_architectures(arch_a: str, arch_b: str) -> list[EdgeDiff]:
    """Compute edge-by-edge operator differences between arch_a and arch_b."""
    ops_a = arch_str_to_ops(arch_a)
    ops_b = arch_str_to_ops(arch_b)
    diffs: list[EdgeDiff] = []
    for idx, ((src, dst), op_a, op_b) in enumerate(zip(EDGES, ops_a, ops_b)):
        if op_a != op_b:
            diffs.append(EdgeDiff(edge_idx=idx, src=src, dst=dst, op_a=op_a, op_b=op_b))
    return diffs


def format_comparison_diff(curr_arch: str, ref_arch: str, ref_name: str) -> str:
    """Format differences between a particle's current encoding and a reference (pbest/gbest)."""
    diffs = diff_architectures(curr_arch, ref_arch)
    if not diffs:
        return f"Identical to {ref_name} (all 6 edges use the exact same operators; no difference)."
    lines = [f"{len(diffs)} edge(s) differ:"]
    for d in diffs:
        lines.append(
            f"  - Edge ({d.edge_name}): current encoding uses `{d.op_a}`, {ref_name} uses `{d.op_b}`"
        )
    return "\n".join(lines)


def format_transition_diff(old_arch: str, new_arch: str) -> str:
    """Format directional edge transitions `old_op -> new_op` from old_arch to new_arch."""
    diffs = diff_architectures(old_arch, new_arch)
    if not diffs:
        return "No operator changes"
    return "; ".join(f"Edge ({d.edge_name}): {d.op_a} -> {d.op_b}" for d in diffs)


def sample_random_arch(
    rng: random.Random,
    exclude: Optional[Set[str]] = None,
    avoid_disconnected: bool = False,
    max_attempts: int = 50000,
) -> str:
    """Sample a random valid NAS-Bench-201 architecture not in `exclude`."""
    exclude_set = exclude or set()
    if len(exclude_set) >= TOTAL_ARCHITECTURES:
        raise RuntimeError(
            f"Search space exhausted: all {TOTAL_ARCHITECTURES} architectures are excluded."
        )

    for _ in range(max_attempts):
        ops = tuple(rng.choice(NAS_BENCH_201_OPS) for _ in range(6))
        arch = ops_to_arch_str(ops)
        if arch in exclude_set:
            continue
        if avoid_disconnected and not has_active_path(arch):
            continue
        return arch

    # Deterministic fallback sweep over full 15,625 space if random rejection sampling gets tight
    all_candidates = [
        ops_to_arch_str(ops)
        for ops in itertools.product(NAS_BENCH_201_OPS, repeat=6)
    ]
    rng.shuffle(all_candidates)
    for arch in all_candidates:
        if arch not in exclude_set and (not avoid_disconnected or has_active_path(arch)):
            return arch

    raise RuntimeError("No valid architecture remains matching constraints.")


def sample_unique_population(
    num_particles: int,
    rng: random.Random,
    avoid_disconnected: bool = False,
) -> list[str]:
    """Sample `num_particles` pairwise-distinct initial architectures."""
    if num_particles <= 0 or num_particles > TOTAL_ARCHITECTURES:
        raise ValueError(f"num_particles must be in [1, {TOTAL_ARCHITECTURES}], got {num_particles}")

    selected: list[str] = []
    seen: Set[str] = set()
    for _ in range(num_particles):
        arch = sample_random_arch(rng=rng, exclude=seen, avoid_disconnected=avoid_disconnected)
        selected.append(arch)
        seen.add(arch)
    return selected


def mutate_until_unique(
    arch_str: str,
    forbidden: Set[str],
    rng: random.Random,
    avoid_disconnected: bool = False,
) -> Tuple[str, list[EdgeDiff]]:
    """Randomly mutate `arch_str` until it does not collide with `forbidden`.

    Strategy:
    1. If `arch_str` is not in `forbidden` (and satisfies connectivity if required), return as-is.
    2. First try all 24 single-edge random mutations in random order to minimally perturb
       the LLM's proposed topology.
    3. If all 1-hop neighbors are already in `forbidden`, try 2-edge random mutations in random order.
    4. If still colliding, perform multi-step random single-edge walk / full space fallback.

    Returns:
        (final_arch_str, diffs_from_original_arch_str_to_final_arch_str)
    """
    norm_arch = normalize_arch_str(arch_str)
    if norm_arch not in forbidden and (not avoid_disconnected or has_active_path(norm_arch)):
        return norm_arch, []

    if len(forbidden) >= TOTAL_ARCHITECTURES:
        raise RuntimeError(
            f"Cannot deduplicate: all {TOTAL_ARCHITECTURES} NAS-Bench-201 encodings have been queried."
        )

    base_ops = list(arch_str_to_ops(norm_arch))

    # Phase 1: Shuffled 1-edge mutations (6 * 4 = 24 neighbors)
    one_hop_choices = [
        (edge_idx, alt_op)
        for edge_idx in range(6)
        for alt_op in NAS_BENCH_201_OPS
        if alt_op != base_ops[edge_idx]
    ]
    rng.shuffle(one_hop_choices)
    for edge_idx, alt_op in one_hop_choices:
        cand_ops = list(base_ops)
        cand_ops[edge_idx] = alt_op
        cand_arch = ops_to_arch_str(cand_ops)
        if cand_arch not in forbidden and (not avoid_disconnected or has_active_path(cand_arch)):
            return cand_arch, diff_architectures(norm_arch, cand_arch)

    # Phase 2: Shuffled 2-edge mutations (C(6,2) * 4 * 4 = 240 neighbors)
    two_hop_choices = [
        (i, op_i, j, op_j)
        for i in range(6)
        for j in range(i + 1, 6)
        for op_i in NAS_BENCH_201_OPS
        if op_i != base_ops[i]
        for op_j in NAS_BENCH_201_OPS
        if op_j != base_ops[j]
    ]
    rng.shuffle(two_hop_choices)
    for i, op_i, j, op_j in two_hop_choices:
        cand_ops = list(base_ops)
        cand_ops[i] = op_i
        cand_ops[j] = op_j
        cand_arch = ops_to_arch_str(cand_ops)
        if cand_arch not in forbidden and (not avoid_disconnected or has_active_path(cand_arch)):
            return cand_arch, diff_architectures(norm_arch, cand_arch)

    # Phase 3: Cumulative random walk fallback
    walk_ops = list(base_ops)
    for _ in range(2000):
        edge_idx = rng.randrange(6)
        alt_choices = [op for op in NAS_BENCH_201_OPS if op != walk_ops[edge_idx]]
        walk_ops[edge_idx] = rng.choice(alt_choices)
        cand_arch = ops_to_arch_str(walk_ops)
        if cand_arch not in forbidden and (not avoid_disconnected or has_active_path(cand_arch)):
            return cand_arch, diff_architectures(norm_arch, cand_arch)

    # Phase 4: Guaranteed exhaustive fallback
    fallback_arch = sample_random_arch(
        rng=rng, exclude=forbidden, avoid_disconnected=avoid_disconnected
    )
    return fallback_arch, diff_architectures(norm_arch, fallback_arch)


class NASBench201Space:
    """Convenience object-oriented wrapper over the NAS-Bench-201 search space."""

    ops: Tuple[str, ...] = NAS_BENCH_201_OPS
    edges: Tuple[Tuple[int, int], ...] = EDGES
    edge_names: Tuple[str, ...] = EDGE_NAMES
    size: int = TOTAL_ARCHITECTURES

    @staticmethod
    def validate(arch_str: str) -> str:
        return normalize_arch_str(arch_str)

    @staticmethod
    def describe_edges(arch_str: str) -> str:
        ops = arch_str_to_ops(arch_str)
        return ", ".join(f"({name})={op}" for name, op in zip(EDGE_NAMES, ops))
