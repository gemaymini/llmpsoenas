"""Read-only swarm and unexplored-region tools for a roulette-selected particle."""

from __future__ import annotations

import itertools
import json
from collections import Counter
from functools import cached_property, lru_cache
from operator import itemgetter
from typing import Callable, Mapping, Optional, Sequence

from ..particle import ArchSnapshot, Particle, format_optional_acc
from ..search_space.nasbench201 import (
    EDGE_NAMES, NAS_BENCH_201_OPS, arch_str_to_ops, has_active_path, ops_to_arch_str,
)
from .prompt import ParticleProposal
from .social import SocialKnowledgeBase, _function


def hamming_distance(a: Sequence[str], b: Sequence[str]) -> int:
    return sum(x != y for x, y in zip(a, b))


@lru_cache(maxsize=1)
def _connected_cells() -> tuple[tuple[str, ...], ...]:
    # Cache only the static search space. No measurements cross runs or sessions.
    return tuple(
        ops for ops in itertools.product(NAS_BENCH_201_OPS, repeat=len(EDGE_NAMES))
        if has_active_path(ops_to_arch_str(ops))
    )


class RelocationKnowledgeBase(SocialKnowledgeBase):
    """One selected particle can read the distribution of the entire live swarm."""

    def __init__(
        self,
        queried: Mapping[str, float],
        scores: Mapping[str, float],
        swarm: Sequence[Particle],
        target: Particle,
        gbest: ArchSnapshot,
        limit: int,
        passes_gate: Optional[Callable[[float, float, float], bool]] = None,
        radius: int = 1,
    ) -> None:
        super().__init__(queried, scores, [target], gbest, limit, passes_gate)
        self.pid = target.particle_id
        self.radius = radius
        self.positions = {p.particle_id: arch_str_to_ops(p.current.arch_str) for p in swarm}
        self.visited = {arch_str_to_ops(a) for a in set(queried) | set(scores)}
        self.visited.update(self.positions.values())
        self.distribution_read = False
        pid = {"type": "integer", "enum": [self.pid]}
        self.functions.extend([
            _function(
                "query_distribution",
                "Read live population occupancy, neighborhood sizes and edge/operator statistics "
                "from the whole swarm and search history. Validation statistics exclude proxy-only cells.",
                particle_id=pid,
            ),
            _function(
                "find_unexplored",
                "Explore distinct empty neighborhoods. Filter by your preferred edge and operator "
                "or use operator=any. Ordered by smoothed validation evidence for edge operators. "
                "Suggestions are untested, not predicted accuracies. You can also design your own cell.",
                particle_id=pid, edge={"type": "string", "enum": list(EDGE_NAMES)},
                operator={"type": "string", "enum": ["any", *NAS_BENCH_201_OPS]},
                count={"type": "integer", "minimum": 1, "maximum": 8},
            ),
        ])

    @cached_property
    def unexplored(self) -> frozenset[tuple[str, ...]]:
        # Distance <= r iff the cells agree on some subset of 6-r edges.
        # Index these projections instead of comparing every cell with every past evaluation.
        projections = []
        for edges in itertools.combinations(range(len(EDGE_NAMES)), len(EDGE_NAMES) - self.radius):
            key = itemgetter(*edges)
            projections.append((key, {key(ops) for ops in self.visited}))
        return frozenset(
            ops for ops in _connected_cells()
            if all(key(ops) not in occupied for key, occupied in projections)
        )

    @cached_property
    def statistics(self) -> dict:
        swarm = Counter(pair for ops in self.positions.values() for pair in enumerate(ops))
        history = Counter(pair for ops in self.visited for pair in enumerate(ops))
        measured = Counter()
        sums = Counter()
        for arch, val in self.queried.items():
            for pair in enumerate(arch_str_to_ops(arch)):
                measured[pair] += 1
                sums[pair] += val
        mean = sum(self.queried.values()) / max(1, len(self.queried))
        rows = {}
        for i, edge in enumerate(EDGE_NAMES):
            rows[edge] = {}
            for op in NAS_BENCH_201_OPS:
                pair = i, op
                n = measured[pair]
                rows[edge][op] = {
                    "swarm": swarm[pair], "visited": history[pair], "validated": n,
                    "mean_val_pct": round(sums[pair] / n, 3) if n else None,
                    # Shrink small samples toward the global mean using three prior observations.
                    "lift_pp": round((sums[pair] - n * mean) / (n + 3), 4),
                }
        return rows

    def _distribution(self) -> dict:
        counts = {
            pid: sum(hamming_distance(ops, other) <= self.radius for other in self.positions.values())
            for pid, ops in self.positions.items()
        }
        return {
            "particle_id": self.pid, "radius": self.radius,
            "neighbors_including_self": counts, "swarm_size": len(self.positions),
            "visited": len(self.visited), "validated": len(self.queried),
            "unexplored_centers": len(self.unexplored), "edge_statistics": self.statistics,
            "note": "lift_pp is the edge's validation mean minus the overall mean, shrunk by n/(n+3). "
                    "Sparse or correlated observations are uncertain.",
        }

    def _suggest(self, edge: str, operator: str, count: int) -> dict:
        idx = EDGE_NAMES.index(edge)
        matching = (ops for ops in self.unexplored if operator == "any" or ops[idx] == operator)

        def rank(ops: tuple[str, ...]) -> tuple:
            stats = [self.statistics[e][op] for e, op in zip(EDGE_NAMES, ops)]
            return -sum(s["lift_pp"] for s in stats), sum(s["swarm"] for s in stats), ops

        chosen = []
        for ops in sorted(matching, key=rank):
            if all(hamming_distance(ops, prev) > self.radius for prev in chosen):
                chosen.append(ops)
                if len(chosen) == count:
                    break
        return {
            "particle_id": self.pid,
            "candidates": [
                {"encoding": ops_to_arch_str(ops),
                 "nearest_visited_distance": self.nearest_distance(ops),
                 "mean_edge_lift_pp": round(-rank(ops)[0] / len(ops), 4)}
                for ops in chosen
            ],
        }

    def nearest_distance(self, ops: Sequence[str]) -> int:
        return min(hamming_distance(ops, visited) for visited in self.visited)

    def _blocked(self, p: Particle, arch: str) -> str | None:
        if arch in self.queried:
            return "already_queried"
        if arch in self.scores:
            return "already_proxy_evaluated"
        if not has_active_path(arch):
            return "disconnected"
        if arch_str_to_ops(arch) not in self.unexplored:
            return "occupied_neighborhood"
        return None

    def execute(self, name: str, arguments: str) -> dict:
        if name not in ("query_distribution", "find_unexplored"):
            return super().execute(name, arguments)
        try:
            args = json.loads(arguments)
            required = {"particle_id"}
            if name == "find_unexplored":
                required.update(("edge", "operator", "count"))
            if not isinstance(args, dict) or set(args) != required:
                raise ValueError(f"Expected exactly {sorted(required)}")
            if type(args["particle_id"]) is not int or args["particle_id"] != self.pid:
                raise ValueError("Use the selected particle ID")
            if name == "query_distribution":
                result = self._distribution()
                self.distribution_read = True
                return result
            if args["edge"] not in EDGE_NAMES or args["operator"] not in ("any", *NAS_BENCH_201_OPS):
                raise ValueError("Invalid edge or operator")
            if type(args["count"]) is not int or not 1 <= args["count"] <= 8:
                raise ValueError("Choose 1..8 candidates")
            return self._suggest(args["edge"], args["operator"], args["count"])
        except (ValueError, TypeError, RecursionError) as exc:
            return {"error": str(exc)[:250]}

    def validate(self, move: ParticleProposal) -> None:
        if move.strategy != "social" or not self.distribution_read:
            raise ValueError("Use the social strategy and call query_distribution for this particle")
        if self.groups["high"] and not self.has_social_evidence(self.pid):
            raise ValueError("Call query_social for each available validation group")
        reason = self._blocked(self.particles[self.pid], move.new_arch)
        if reason:
            raise ValueError(f"Rejected cell: {reason}. Check a different unexplored region")


def relocation_prompt(p: Particle, gbest: ArchSnapshot, radius: int, dataset: str) -> str:
    """No reference examples or preselected candidates are included here."""
    template = {"particles": [{
        "particle_id": p.particle_id, "strategy": "social", "direction": "<macro goal>",
        "reason": "<brief evidence>", "new_encoding": "|op~0|+|op~0|op~1|+|op~0|op~1|op~2|",
    }]}
    return (
        f"Relocate particle {p.particle_id} selected by crowding roulette for {dataset}. "
        "This is a social search move into a promising, unexplored region of the cell space. "
        f"Current: {p.current.arch_str}. Personal best: {p.pbest.arch_str}. "
        f"Global best validation: {format_optional_acc(gbest.true_val_acc)}, proxy: {gbest.proxy_score:.6g}.\n"
        f"Cell edges in order: {', '.join(EDGE_NAMES)}. Operators: {', '.join(NAS_BENCH_201_OPS)}. "
        "Maintain an active input (0) to output (3) path. "
        f"The entire Hamming ball of radius {radius} around your new cell must be empty of current, "
        "previously validated and proxy-only cells, including earlier replacements.\n"
        "Call query_distribution to inspect the whole swarm and call query_social to contrast high and "
        "low validation examples for this ID. Choose the sample counts, reading each available group. "
        "Prefer validation to proxy rankings. Look for underrepresented motifs with validation support. "
        "Use your architecture priors on spatial filtering, complementary paths and shortcuts, especially "
        "if validation is sparse or tied. Lift is association, not a guarantee of accuracy. "
        "Use find_unexplored to explore motifs of your choice or design a new encoding yourself. "
        "Compare alternatives and batch 2-4 candidate encodings in check_encodings before committing. "
        "Explain why this region has potential using a distribution observation and a structural prior. "
        "Return only JSON with one proposal in this format:\n"
        + json.dumps(template)
    )
