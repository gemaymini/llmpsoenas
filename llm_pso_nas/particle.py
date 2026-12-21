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
    """Previous and actual evaluated positions with their scores for the inertia prompt.

    Proposal and mutation metadata are kept for local records only.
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
    llm_raw_proxy_score: Optional[float] = None
    llm_raw_true_val_acc: Optional[float] = None
    strategy: str = ""
    direction: str = ""
    restored_from_arch: Optional[str] = None
    restore_reason: Optional[str] = None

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
            strategy=str(data.get("strategy", "")),
            direction=str(data.get("direction", "")),
            restored_from_arch=data.get("restored_from_arch"),
            restore_reason=data.get("restore_reason"),
            was_dedup_mutated=bool(data.get("was_dedup_mutated", False)),
            llm_raw_arch=(
                normalize_arch_str(str(data["llm_raw_arch"]))
                if data.get("llm_raw_arch") is not None
                else None
            ),
            llm_raw_proxy_score=(
                float(data["llm_raw_proxy_score"])
                if data.get("llm_raw_proxy_score") is not None
                else None
            ),
            llm_raw_true_val_acc=(
                float(data["llm_raw_true_val_acc"])
                if data.get("llm_raw_true_val_acc") is not None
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
    """Keep the LLM's edits and explanation for local records, retaining the legacy signature."""
    llm_diff_text = format_transition_diff(prev_arch, llm_arch)
    full_reason = llm_reason.strip()

    return (
        f"[LLM Operator Changes] {llm_diff_text}\n"
        f"[LLM Full Modification Reason] {full_reason}"
    )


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
