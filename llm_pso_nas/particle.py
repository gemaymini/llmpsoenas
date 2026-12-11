"""Particle state, architecture snapshots, and inertia log structures for LLM-PSO."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

from .search_space.nasbench201 import format_transition_diff, normalize_arch_str


def format_optional_acc(acc: Optional[float]) -> str:
    """Format an optional true accuracy value clearly for prompts and logs."""
    if acc is None:
        return "Not queried"
    return f"{acc:.2f}%"


def format_proxy_score(score: float, disconnected_threshold: float = -1e8) -> str:
    """Format a proxy score value cleanly (annotating disconnected cells if applicable)."""
    if score <= disconnected_threshold:
        return f"{score:.4g} (disconnected input-to-output graph; no active feature path)"
    return f"{score:.6f}"


@dataclass
class ArchSnapshot:
    """Evaluated snapshot of an architecture encoding."""

    arch_str: str
    proxy_score: float
    true_val_acc: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ArchSnapshot":
        return cls(
            arch_str=normalize_arch_str(str(data["arch_str"])),
            proxy_score=float(data["proxy_score"]),
            true_val_acc=(
                float(data["true_val_acc"])
                if data.get("true_val_acc") is not None
                else None
            ),
        )


@dataclass
class InertiaRecord:
    """Modification log from the previous iteration (maps PSO inertia into dynamic prompt).

    Contains all 7 required fields without truncation:
    1. prev_arch: 上一轮原编码
    2. prev_proxy_score: 原编码的代理指标性能
    3. prev_true_val_acc: 原编码的真实性能（如果有）
    4. new_arch: 改动后的新编码（若经历去重随机变异，则为变异后的最终真实编码）
    5. new_proxy_score: 新编码的代理指标性能
    6. new_true_val_acc: 新编码的真实性能（如果有）
    7. modification_reason: 上一轮LLM给出的完整改动原因（不截断）+（如有）去重随机变异拼接日志
    """

    prev_arch: str
    prev_proxy_score: float
    prev_true_val_acc: Optional[float]
    new_arch: str
    new_proxy_score: float
    new_true_val_acc: Optional[float]
    modification_reason: str
    was_dedup_mutated: bool = False
    llm_raw_arch: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InertiaRecord":
        return cls(
            prev_arch=normalize_arch_str(str(data["prev_arch"])),
            prev_proxy_score=float(data["prev_proxy_score"]),
            prev_true_val_acc=(
                float(data["prev_true_val_acc"])
                if data.get("prev_true_val_acc") is not None
                else None
            ),
            new_arch=normalize_arch_str(str(data["new_arch"])),
            new_proxy_score=float(data["new_proxy_score"]),
            new_true_val_acc=(
                float(data["new_true_val_acc"])
                if data.get("new_true_val_acc") is not None
                else None
            ),
            modification_reason=str(data["modification_reason"]),
            was_dedup_mutated=bool(data.get("was_dedup_mutated", False)),
            llm_raw_arch=(
                normalize_arch_str(str(data["llm_raw_arch"]))
                if data.get("llm_raw_arch") is not None
                else None
            ),
        )


def build_spliced_modification_log(
    prev_arch: str,
    llm_arch: str,
    final_arch: str,
    llm_reason: str,
    was_dedup_mutated: bool,
) -> str:
    """Construct the complete untruncated inertia log, splicing random mutation diffs if triggered.

    Ensures next iteration's inertia text accurately matches `final_arch` while preserving
    100% of the LLM's original explanation without truncation.
    """
    llm_diff_text = format_transition_diff(prev_arch, llm_arch)
    full_reason = llm_reason.strip()

    base_log = (
        f"[LLM Operator Changes] {llm_diff_text}\n"
        f"[LLM Full Modification Reason] {full_reason}"
    )

    if not was_dedup_mutated:
        return base_log

    mutation_diff_text = format_transition_diff(llm_arch, final_arch)
    net_diff_text = format_transition_diff(prev_arch, final_arch)
    dedup_addon = (
        f"\n[System Deduplication Random Mutation Note] Because the LLM-proposed encoding "
        f"`{llm_arch}` duplicated an architecture encoding already evaluated in the search archive, "
        f"the system applied random mutation until unique, resulting in the actual new encoding "
        f"`{final_arch}`. Operator changes introduced by random mutation: {mutation_diff_text}; "
        f"net effective operator changes relative to the previous iteration's original encoding "
        f"`{prev_arch}`: {net_diff_text}."
    )
    return base_log + dedup_addon


@dataclass
class Particle:
    """A single particle in the LLM-assisted PSO swarm."""

    particle_id: int
    current: ArchSnapshot
    pbest: ArchSnapshot
    inertia: Optional[InertiaRecord] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "particle_id": self.particle_id,
            "current": self.current.to_dict(),
            "pbest": self.pbest.to_dict(),
            "inertia": self.inertia.to_dict() if self.inertia is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Particle":
        inertia_raw = data.get("inertia")
        return cls(
            particle_id=int(data["particle_id"]),
            current=ArchSnapshot.from_dict(data["current"]),
            pbest=ArchSnapshot.from_dict(data["pbest"]),
            inertia=(
                InertiaRecord.from_dict(inertia_raw)
                if inertia_raw is not None
                else None
            ),
        )
