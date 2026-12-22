"""Read-only function tools over the current search's validation and proxy caches."""

from __future__ import annotations

import json
import math
from functools import cached_property
from typing import Any, Callable, Mapping, Optional, Sequence

from ..particle import ArchSnapshot, Particle
from ..search_space.nasbench201 import (
    EDGE_NAMES, NAS_BENCH_201_OPS, arch_str_to_ops, diff_architectures,
    has_active_path, normalize_arch_str, ops_to_arch_str,
)


def _function(name: str, description: str, **properties: dict) -> dict:
    return {
        "name": name, "description": description,
        "parameters": {
            "type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False,
        },
    }


class SocialKnowledgeBase:
    """Batch-scoped capability. No benchmark, model, filesystem or evaluation access."""

    def __init__(
        self,
        queried: Mapping[str, float],
        scores: Mapping[str, float],
        particles: Sequence[Particle],
        gbest: ArchSnapshot,
        limit: int,
        passes_gate: Optional[Callable[[float, float, float], bool]] = None,
    ) -> None:
        self.queried = queried
        self.scores = scores
        self.particles = {p.particle_id: p for p in particles}
        self.gbest = gbest
        self.limit = limit
        self.passes_gate = passes_gate
        self.seen: dict[tuple[int, str], set[str]] = {}
        pid = {"type": "integer", "enum": list(self.particles)}
        count = {"type": "integer", "minimum": 0, "maximum": limit}
        self.functions = [
            _function(
                "query_social",
                "Read measured architectures for one particle. Choose either or both groups. "
                "High and low are split by validation accuracy, keeping ties together. "
                "Performance order starts at each extreme. Nearest/farthest use edge distance "
                "to current within each group. Repeated calls read more unseen examples "
                f"up to {limit} per group per particle across this batch.",
                particle_id=pid, high_count=count, low_count=count,
                order={"type": "string", "enum": ["performance", "nearest", "farthest"]},
            ),
            _function(
                "check_encodings",
                "Check draft cells against the full validation archive. "
                "Batch 2-4 candidate encodings per call instead of checking one by one. "
                "No evaluation occurs. Change blocked drafts before final submission.",
                particle_id=pid,
                encodings={"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 8},
            ),
            _function(
                "get_gbest",
                "Read the validated global best encoding and its forbidden single-edge substitutions "
                "that have already been validated.",
                particle_id=pid,
            ),
        ]

    @cached_property
    def groups(self) -> dict[str, list[str]]:
        # Build the index only when the model actually requests an example.
        ranked = sorted(self.queried, key=lambda a: (-self.queried[a], a))
        splits = [
            i for i in range(1, len(ranked))
            if self.queried[ranked[i - 1]] > self.queried[ranked[i]]
        ]
        if not splits:
            return {"high": [], "low": []}
        mid = min(splits, key=lambda i: abs(2 * i - len(ranked)))
        return {"high": ranked[:mid], "low": ranked[mid:][::-1]}

    def has_social_evidence(self, pid: int) -> bool:
        """A social move needs actual reads for this ID from each available side."""
        if not any(self.seen.get((pid, group)) for group in ("high", "low")):
            return False
        current = self.particles[pid].current.arch_str
        return all(
            self.seen.get((pid, group)) or not any(a != current for a in cells)
            for group, cells in self.groups.items()
        )

    def execute(self, name: str, arguments: str) -> dict[str, Any]:
        """Allow only declared lookups. Return errors to the model for correction."""
        schema = next((f["parameters"] for f in self.functions if f["name"] == name), None)
        if schema is None:
            return {"error": "Unknown tool"}
        try:
            args = json.loads(arguments)
            if not isinstance(args, dict) or set(args) != set(schema["required"]):
                raise ValueError(f"Expected exactly {schema['required']}")
            pid = args["particle_id"]
            if type(pid) is not int or pid not in self.particles:
                raise ValueError("Unknown particle_id in this batch")
            particle = self.particles[pid]
            if name == "query_social":
                counts = (args["high_count"], args["low_count"])
                if not any(counts) or any(type(n) is not int or not 0 <= n <= self.limit for n in counts):
                    raise ValueError(f"Choose 0..{self.limit} per group and at least one sample")
                order = args["order"]
                if order not in schema["properties"]["order"]["enum"]:
                    raise ValueError("Invalid order")
                return self._read(particle, counts, order)
            if name == "check_encodings":
                cells = args["encodings"]
                if not isinstance(cells, list) or not 1 <= len(cells) <= 8:
                    raise ValueError("Supply 1 to 8 encoding strings")
                checks = []
                for raw in cells:
                    arch = normalize_arch_str(raw)
                    reason = self._blocked(particle, arch)
                    if not reason and arch == particle.current.arch_str:
                        reason = "current"
                    if not reason and not has_active_path(arch):
                        reason = "disconnected"
                    checks.append({"encoding": arch, "blocked": bool(reason), "reason": reason,
                                   "already_queried": arch in self.queried})
                return {"particle_id": pid, "checks": checks}
            return {
                "particle_id": pid, "gbest_encoding": self.gbest.arch_str,
                "tabu": self._gbest_tabu(particle),
            }
        except (ValueError, TypeError, RecursionError) as exc:
            return {"error": str(exc)[:250]}

    def _read(self, p: Particle, counts: tuple[int, int], order: str) -> dict:
        result = {"particle_id": p.particle_id, "order": order}
        current = arch_str_to_ops(p.current.arch_str)

        def distance(arch: str) -> int:
            return sum(a != b for a, b in zip(current, arch_str_to_ops(arch)))

        for group, count in zip(("high", "low"), counts):
            seen = self.seen.setdefault((p.particle_id, group), set())
            remaining = min(count, self.limit - len(seen))
            rows = []
            if remaining:
                available = [a for a in self.groups[group] if a not in seen and a != p.current.arch_str]
                if order != "performance":
                    available.sort(key=distance, reverse=order == "farthest")
                for arch in available[:remaining]:
                    score = self.scores.get(arch)
                    rows.append({
                        "encoding": arch, "val_pct": self.queried[arch],
                        "proxy_score": score if score is not None and math.isfinite(score) else None,
                        "edits_from_current": {
                            d.edge_name: d.op_b for d in diff_architectures(p.current.arch_str, arch)
                        },
                    })
                    seen.add(arch)
            result[group] = rows
        if not self.groups["high"]:
            result["note"] = "Insufficient distinct validation accuracies to contrast groups."
        return result

    def _blocked(self, p: Particle, arch: str) -> str | None:
        if arch in self.queried:
            return "already_queried"
        if (
            self.passes_gate is not None
            and arch in self.scores
            and not self.passes_gate(
                self.scores[arch], p.pbest.proxy_score, self.gbest.proxy_score
            )
        ):
            return "below_proxy_gate"
        return None

    def _gbest_tabu(self, p: Particle) -> list[dict]:
        ops = list(arch_str_to_ops(self.gbest.arch_str))
        tabu = []
        for i, edge in enumerate(EDGE_NAMES):
            for op in NAS_BENCH_201_OPS:
                if op == ops[i]:
                    continue
                arch = ops_to_arch_str(ops[:i] + [op] + ops[i + 1:])
                reason = self._blocked(p, arch)
                if reason:
                    tabu.append({"edge": edge, "op": op, "reason": reason})
        return tabu
