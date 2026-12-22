"""Main LLM-assisted Particle Swarm Optimization (LLM-PSO) loop for NAS-Bench-201."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import random
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

from ..benchmark.evaluator import BaseBenchmarkEvaluator, FinalTestReport
from ..config import ExperimentConfig, PSOConfig
from ..llm.client import BaseLLMClient, MockLLMClient
from ..llm.prompt import (
    ParticleProposal,
    build_pso_batch_prompt,
    parse_llm_batch_proposals,
    parse_llm_batch_proposals_partial,
)
from ..llm.relocation import RelocationKnowledgeBase, hamming_distance, relocation_prompt
from ..llm.social import SocialKnowledgeBase
from ..llm.tool_calling import ToolSession
from ..proxies.base import BaseProxyEvaluator
from ..search_space.nasbench201 import (
    EDGES,
    NAS_BENCH_201_OPS,
    TOTAL_ARCHITECTURES,
    arch_str_to_ops,
    has_active_path,
    mutate_until_unique,
    normalize_arch_str,
    ops_to_arch_str,
    sample_random_arch,
    sample_unique_population,
)
from ..particle import (
    ArchSnapshot,
    InertiaRecord,
    Particle,
    build_spliced_modification_log,
)

logger = logging.getLogger("llm_pso_nas")

CHECKPOINT_FILENAME = "checkpoint.json"
RESULT_FILENAME = "search_result.json"
TRACES_FILENAME = "llm_traces.jsonl"
CHECKPOINT_SCHEMA_VERSION = 1


def _serialize_rng_state(rng: random.Random) -> List[Any]:
    version, internal, gauss_next = rng.getstate()
    return [int(version), [int(x) for x in internal], gauss_next]


def _restore_rng_state(rng: random.Random, raw_state: Sequence[Any]) -> None:
    version = int(raw_state[0])
    internal = tuple(int(x) for x in raw_state[1])
    gauss_next = float(raw_state[2]) if raw_state[2] is not None else None
    rng.setstate((version, internal, gauss_next))


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Atomically write JSON to `path` via a sibling temporary file + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def has_resumable_artifact(target: str | Path) -> bool:
    """Return True if `target` is an existing state file or a directory containing one."""
    p = Path(target)
    if p.is_file():
        return True
    if p.is_dir():
        return (p / CHECKPOINT_FILENAME).is_file() or (p / RESULT_FILENAME).is_file()
    return False


def resolve_resume_artifact_path(target: str | Path) -> Path:
    """Resolve `target` (file or directory) to the concrete checkpoint/result JSON path."""
    p = Path(target)
    if not p.exists():
        raise FileNotFoundError(
            f"Resume path does not exist: '{p}'. Expected a directory containing "
            f"'{CHECKPOINT_FILENAME}' or '{RESULT_FILENAME}', or a direct JSON file path."
        )
    if p.is_file():
        return p

    ckpt_path = p / CHECKPOINT_FILENAME
    res_path = p / RESULT_FILENAME
    if ckpt_path.is_file() and res_path.is_file():
        try:
            ckpt_data = json.loads(ckpt_path.read_text(encoding="utf-8"))
            res_data = json.loads(res_path.read_text(encoding="utf-8"))
            if ckpt_data.get("status") == "in_progress":
                return ckpt_path
            ckpt_iters = int(ckpt_data.get("completed_iterations", 0))
            res_iters = int(res_data.get("result", {}).get("total_iterations_run", 0))
            if res_iters > ckpt_iters:
                return res_path
        except Exception:  # noqa: BLE001
            pass
        return ckpt_path
    if ckpt_path.is_file():
        return ckpt_path
    if res_path.is_file():
        return res_path

    raise FileNotFoundError(
        f"No '{CHECKPOINT_FILENAME}' or '{RESULT_FILENAME}' found in directory '{p}' to resume from."
    )


def recompute_no_improve_counter(
    history: Sequence["IterationSummary"],
    warmup_iters: int,
) -> int:
    """Recompute early-stopping patience counter from iteration history and `warmup_iters`."""
    counter = 0
    for item in history:
        if item.iteration <= warmup_iters:
            counter = 0
        elif item.gbest_improved:
            counter = 0
        else:
            counter += 1
    return counter


def check_terminal_stop_reason(
    completed_iterations: int,
    active_iteration: Optional[int],
    num_unique_queries: int,
    history: Sequence["IterationSummary"],
    pso_cfg: PSOConfig,
    previous_stop_reason: Optional[str] = None,
) -> Optional[str]:
    """Return a non-None `stop_reason` if the saved state already satisfies a stop condition
    under `pso_cfg` (with no mid-iteration work pending); otherwise return None."""
    if active_iteration is not None:
        return None
    if (
        pso_cfg.max_true_queries is not None
        and num_unique_queries >= pso_cfg.max_true_queries
    ):
        if previous_stop_reason and previous_stop_reason.startswith("early_stopping"):
            return previous_stop_reason
        return f"reached_max_true_queries ({pso_cfg.max_true_queries})"

    no_improve = recompute_no_improve_counter(history, pso_cfg.warmup_iters)
    if (
        pso_cfg.enable_early_stopping
        and completed_iterations > pso_cfg.warmup_iters
        and no_improve >= pso_cfg.early_stop_patience
    ):
        return (
            f"early_stopping (warmup={pso_cfg.warmup_iters}, "
            f"patience={pso_cfg.early_stop_patience})"
        )

    if completed_iterations >= pso_cfg.max_iters:
        if previous_stop_reason and "reached_max_iters" not in previous_stop_reason:
            return previous_stop_reason
        return f"reached_max_iters ({pso_cfg.max_iters})"

    return None


@dataclass
class IterationSummary:
    """Per-iteration telemetry recorded during LLM-PSO search."""

    iteration: int
    is_warmup: bool
    num_true_queries_this_iter: int
    total_unique_true_queries: int
    num_dedup_mutations_this_iter: int
    num_pbest_updates_this_iter: int
    gbest_improved: bool
    no_improve_counter: int
    gbest_arch: str
    gbest_val_acc: float
    gbest_proxy_score: float
    elapsed_sec: float
    ref_budget_this_iter: int = 0
    num_fallback_queries_this_iter: int = 0
    num_archive_queries_this_iter: int = 0
    num_prob_queries_this_iter: int = 0
    strategy_counts: Dict[str, int] = field(default_factory=dict)
    replacements: List[Dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "IterationSummary":
        return cls(
            iteration=int(data["iteration"]),
            is_warmup=bool(data["is_warmup"]),
            num_true_queries_this_iter=int(data["num_true_queries_this_iter"]),
            total_unique_true_queries=int(data["total_unique_true_queries"]),
            num_dedup_mutations_this_iter=int(data["num_dedup_mutations_this_iter"]),
            num_pbest_updates_this_iter=int(data["num_pbest_updates_this_iter"]),
            gbest_improved=bool(data["gbest_improved"]),
            no_improve_counter=int(data["no_improve_counter"]),
            gbest_arch=normalize_arch_str(str(data["gbest_arch"])),
            gbest_val_acc=float(data["gbest_val_acc"]),
            gbest_proxy_score=float(data["gbest_proxy_score"]),
            elapsed_sec=float(data.get("elapsed_sec", 0.0)),
            ref_budget_this_iter=int(data.get("ref_budget_this_iter", 0)),
            num_fallback_queries_this_iter=int(
                data.get("num_fallback_queries_this_iter", 0)
            ),
            num_archive_queries_this_iter=int(data.get("num_archive_queries_this_iter", 0)),
            num_prob_queries_this_iter=int(data.get("num_prob_queries_this_iter", 0)),
            strategy_counts=dict(data.get("strategy_counts", {})),
            replacements=list(data.get("replacements", [])),
        )


@dataclass
class SearchResult:
    """Complete result object returned after Step 4 final test evaluation."""

    best_arch: str
    best_val_acc: float
    final_test_acc: float
    final_test_report: FinalTestReport
    gbest_snapshot: ArchSnapshot
    total_iterations_run: int
    total_unique_true_queries: int
    stop_reason: str
    history: List[IterationSummary] = field(default_factory=list)
    final_particles: List[Particle] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "best_arch": self.best_arch,
            "best_val_acc": self.best_val_acc,
            "final_test_acc": self.final_test_acc,
            "final_test_report": dataclasses.asdict(self.final_test_report),
            "gbest_snapshot": self.gbest_snapshot.to_dict(),
            "total_iterations_run": self.total_iterations_run,
            "total_unique_true_queries": self.total_unique_true_queries,
            "stop_reason": self.stop_reason,
            "history": [dataclasses.asdict(h) for h in self.history],
            "final_particles": [p.to_dict() for p in self.final_particles],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SearchResult":
        rep_raw = data["final_test_report"]
        report = FinalTestReport(
            arch_str=normalize_arch_str(str(rep_raw["arch_str"])),
            dataset=str(rep_raw["dataset"]),
            val_acc=float(rep_raw["val_acc"]),
            test_acc=float(rep_raw["test_acc"]),
            arch_index=(
                int(rep_raw["arch_index"])
                if rep_raw.get("arch_index") is not None
                else None
            ),
            extra_metrics={
                str(k): float(v)
                for k, v in (rep_raw.get("extra_metrics") or {}).items()
            },
        )
        return cls(
            best_arch=normalize_arch_str(str(data["best_arch"])),
            best_val_acc=float(data["best_val_acc"]),
            final_test_acc=float(data["final_test_acc"]),
            final_test_report=report,
            gbest_snapshot=ArchSnapshot.from_dict(data["gbest_snapshot"]),
            total_iterations_run=int(data["total_iterations_run"]),
            total_unique_true_queries=int(data["total_unique_true_queries"]),
            stop_reason=str(data["stop_reason"]),
            history=[IterationSummary.from_dict(h) for h in data.get("history", [])],
            final_particles=[
                Particle.from_dict(p) for p in data.get("final_particles", [])
            ],
        )


@dataclass
class _LoadedResumeState:
    """Internal container holding deserialized optimizer state for mid-run or post-run resume."""

    source_path: Path
    completed_iterations: int
    active_iteration: Optional[int] = None
    next_batch_idx: int = 0
    processed_particle_ids: Set[int] = field(default_factory=set)
    batch_size_at_checkpoint: Optional[int] = None
    prev_gbest_val: Optional[float] = None
    queries_before_iter: Optional[int] = None
    num_queries_iter: int = 0
    num_prob_queries_iter: int = 0
    num_dedup_iter: int = 0
    num_pbest_updates_iter: int = 0
    pending_gbest_candidates: List[ArchSnapshot] = field(default_factory=list)
    iter_elapsed_offset_sec: float = 0.0
    cumulative_elapsed_sec: float = 0.0
    previous_stop_reason: Optional[str] = None


class LLMPSONASOptimizer:
    """Implements the LLM-improved PSO NAS algorithm.

    Workflow:
      1. Randomly initialize N distinct particles.
      2. Compute proxy score (Zen-Score) and query true validation performance for all N
         initial particles. Initialize pbest and gbest. Set initial inertia to None (empty).
      3. Partition N particles into mini-batches for LLM optimization using the 6-part dynamic
         prompt framework:
         a) Per-particle validation & targeted retry: lock valid, novel peer proposals into
            `reserved` and regenerate/repair only failed or duplicate particles using independent
            extra tool rounds (with graceful no-tools finalization eliminating raw DSML leaks).
         b) Direct cognitive `pbest` restoration (`current != pbest` and `new_encoding == pbest`):
            return the particle directly to `pbest` without an extra independent search, recording
            the forward-looking retention & exploration direction from `old_current` to `pbest`.
         c) Deduplicate: if a non-restore proposed encoding has already been evaluated or collides
            with the particle's current position, apply per-edge small-probability neighborhood
            mutation until reaching a valid non-tabu connected encoding.
         d) Quota-based Top-K Query: at the end of each iteration (including crowding relocations),
            select up to `queries_per_iter` unqueried active candidates combining proxy rank and
            dynamic nearest Hamming distance diversity, query true validation accuracy, and sync
            particle `pbest` and `gbest`.
      4. Support early stopping with k-round warmup (first k rounds excluded from patience).
      5. After search terminates, select the final architecture using local neighborhood-smoothed
         validation accuracy among top validation candidates and query its true test set accuracy.
    """

    def __init__(
        self,
        cfg: ExperimentConfig,
        proxy_evaluator: BaseProxyEvaluator,
        benchmark_evaluator: BaseBenchmarkEvaluator,
        llm_client: BaseLLMClient,
        save_llm_traces: bool = True,
        save_checkpoints: bool = True,
    ) -> None:
        self.cfg = cfg
        self.proxy = proxy_evaluator
        self.benchmark = benchmark_evaluator
        self.llm = llm_client
        self.save_llm_traces = save_llm_traces
        self.save_checkpoints = save_checkpoints
        self.rng = random.Random(cfg.pso.seed)

        self.particles: List[Particle] = []
        self.gbest: Optional[ArchSnapshot] = None
        self.history: List[IterationSummary] = []
        self.llm_traces: List[Dict[str, Any]] = []
        # Per-run scores, including promoted candidates. The evaluator cache can span seeds.
        self.evaluated_proxy_archive: Dict[str, float] = {}
        self.cumulative_elapsed_sec: float = 0.0

    @property
    def proxy_only_archive(self) -> Dict[str, float]:
        """Derive the unqueried pool from the two persisted archives, including on resume."""
        return {
            arch: score for arch, score in self.evaluated_proxy_archive.items()
            if arch not in self.benchmark.queried_val_archive
        }

    def _resolve_proposal(
        self,
        arch: str,
        current_arch: str,
    ) -> tuple[str, float]:
        """Mutate when `arch` was already true-queried or equals `current_arch`;
        reuse cached proxy-only scores without mutation so unqueried cells remain eligible for Top-K quota."""
        norm_arch = normalize_arch_str(arch)
        norm_curr = normalize_arch_str(current_arch)
        queried = self.benchmark.queried_val_archive
        scores = self.evaluated_proxy_archive

        if (
            norm_arch in queried
            or norm_arch == norm_curr
            or (self.cfg.pso.avoid_disconnected and not has_active_path(norm_arch))
        ):
            # Ensure the duplicate proposal itself always has a cached proxy score for 3-encoding inertia feedback
            if norm_arch not in scores:
                scores[norm_arch] = self.proxy.evaluate(norm_arch)

            forbidden = set(queried) | {norm_curr, norm_arch}
            if len(forbidden) >= TOTAL_ARCHITECTURES:
                forbidden = set(queried) | {norm_curr, norm_arch}

            norm_arch, _ = mutate_until_unique(
                arch_str=norm_arch,
                forbidden=forbidden,
                rng=self.rng,
                avoid_disconnected=True,
                edge_mutation_prob=self.cfg.pso.dedup_mutation_prob,
            )
        if norm_arch not in scores:
            scores[norm_arch] = self.proxy.evaluate(norm_arch)
        return norm_arch, scores[norm_arch]

    def _select_diverse_top_k(
        self,
        candidates: Sequence[str],
        k: int,
    ) -> List[str]:
        """Select up to `k` distinct unqueried candidates combining proxy rank and structural Hamming diversity."""
        unique_cands = list(dict.fromkeys(candidates))
        if k <= 0 or not unique_cands:
            return []

        # Prioritize connected architectures with active input-to-output paths over disconnected sentinels
        connected = [a for a in unique_cands if has_active_path(a)]
        disconnected = [a for a in unique_cands if not has_active_path(a)]
        if len(connected) >= k:
            pool = connected
        else:
            selected_prefix = list(connected)
            rem = k - len(selected_prefix)
            return selected_prefix + disconnected[:rem]

        if len(pool) <= k:
            return pool

        scores = self.evaluated_proxy_archive
        for a in pool:
            if a not in scores:
                scores[a] = self.proxy.evaluate(a)

        ordered_scores = sorted(
            set(scores[a] for a in pool),
            reverse=not self.proxy.higher_is_better,
        )
        num_levels = max(1, len(ordered_scores))
        proxy_norm = {
            a: float(ordered_scores.index(scores[a]) + 1) / float(num_levels)
            for a in pool
        }

        ops_map = {a: arch_str_to_ops(a) for a in pool}
        max_edges = float(len(EDGES))
        nearest_archive = dict.fromkeys(pool, len(EDGES))
        for ref_arch in self.benchmark.queried_val_archive:
            ref_ops = arch_str_to_ops(ref_arch)
            for a in pool:
                d = hamming_distance(ops_map[a], ref_ops)
                if d < nearest_archive[a]:
                    nearest_archive[a] = d

        nearest_batch = dict.fromkeys(pool, len(EDGES))
        lam = self.cfg.pso.query_diversity_weight
        remaining = list(pool)
        selected: List[str] = []

        for _ in range(k):
            def acq_key(arch: str) -> tuple[float, float]:
                div_score = 0.5 * (nearest_archive[arch] / max_edges) + 0.5 * (
                    nearest_batch[arch] / max_edges
                )
                combined = (1.0 - lam) * proxy_norm[arch] + lam * div_score
                tie = scores[arch] if self.proxy.higher_is_better else -scores[arch]
                return (combined, tie)

            chosen = max(remaining, key=acq_key)
            selected.append(chosen)
            remaining.remove(chosen)
            chosen_ops = ops_map[chosen]
            for a in remaining:
                d = hamming_distance(ops_map[a], chosen_ops)
                if d < nearest_archive[a]:
                    nearest_archive[a] = d
                if d < nearest_batch[a]:
                    nearest_batch[a] = d

        return selected

    def _execute_iteration_quota_queries(
        self,
        replacements: List[Dict[str, Any]],
        pending_gbest: List[ArchSnapshot],
    ) -> tuple[int, int]:
        """Run Quota-based Top-K true validation queries across unqueried active swarm positions."""
        assert self.gbest is not None
        if self._budget_reached():
            return 0, 0

        queried = self.benchmark.queried_val_archive
        candidates = list(
            dict.fromkeys(
                p.current.arch_str
                for p in self.particles
                if p.current.arch_str not in queried
            )
        )
        if not candidates:
            return 0, 0

        max_q = self.cfg.pso.max_true_queries
        rem_budget = (
            max(0, max_q - self.benchmark.num_unique_queries)
            if max_q is not None
            else len(candidates)
        )
        iter_quota = (
            self.cfg.pso.queries_per_iter
            if self.cfg.pso.queries_per_iter is not None
            else len(candidates)
        )
        k = min(len(candidates), rem_budget, iter_quota)
        if k <= 0:
            return 0, 0

        selected = self._select_diverse_top_k(candidates, k)
        pre_pbests = {p.particle_id: p.pbest.arch_str for p in self.particles}

        for arch in selected:
            score = self.evaluated_proxy_archive.get(arch)
            if score is None:
                score = self.proxy.evaluate(arch)
                self.evaluated_proxy_archive[arch] = score
            val_acc = self.benchmark.query_validation(arch)
            snap = ArchSnapshot(arch, score, val_acc)
            if self.cfg.pso.gbest_update_mode == "per_iteration":
                pending_gbest.append(snap)
            elif self._is_true_better(snap, self.gbest):
                self.gbest = dataclasses.replace(snap)

        pbest_updates = self._sync_queried_particles(self.particles)
        for p in self.particles:
            if (
                self.cfg.pso.gbest_update_mode != "per_iteration"
                and p.pbest.true_val_acc is not None
                and self._is_true_better(p.pbest, self.gbest)
            ):
                self.gbest = dataclasses.replace(p.pbest)

        selected_set = set(selected)
        for rec in replacements:
            pid = rec["particle_id"]
            if rec["current"] in selected_set:
                rec["queried"] = True
                particle_obj = next(
                    (p for p in self.particles if p.particle_id == pid), None
                )
                if particle_obj is not None and particle_obj.pbest.arch_str != pre_pbests.get(pid):
                    rec["pbest_updated"] = True

        return len(selected), pbest_updates

    def _proxy_tiebreak_value(self, arch: str) -> float:
        score = self.evaluated_proxy_archive.get(arch)
        if score is None:
            score = self.proxy.evaluate(arch)
            self.evaluated_proxy_archive[arch] = score
        return score if self.proxy.higher_is_better else -score

    def _select_final_architecture(self) -> tuple[str, float]:
        """Select the final architecture using local neighborhood-smoothed validation accuracy."""
        assert self.gbest is not None and self.gbest.true_val_acc is not None
        queried = self.benchmark.queried_val_archive
        if not queried:
            return self.gbest.arch_str, self.gbest.true_val_acc

        if not self.cfg.pso.enable_neighborhood_selection:
            best_arch = max(
                queried,
                key=lambda a: (queried[a], self._proxy_tiebreak_value(a)),
            )
            return best_arch, queried[best_arch]

        max_val = max(queried.values())
        margin = self.cfg.pso.selection_val_margin
        alpha = self.cfg.pso.selection_self_weight
        radius = self.cfg.pso.selection_neighborhood_radius
        top_k = self.cfg.pso.selection_neighborhood_top_k

        candidates = [a for a, v in queried.items() if v >= max_val - margin - 1e-9]
        if len(candidates) == 1:
            only = candidates[0]
            return only, queried[only]

        v_prior = min(queried[a] for a in candidates)
        ops_cache = {a: arch_str_to_ops(a) for a in queried}

        def smoothed_key(arch: str) -> tuple[float, float, float]:
            a_ops = ops_cache[arch]
            nb_vals = sorted(
                (
                    v
                    for b, v in queried.items()
                    if b != arch and hamming_distance(a_ops, ops_cache[b]) <= radius
                ),
                reverse=True,
            )[:top_k]
            nb_mean = (sum(nb_vals) + (top_k - len(nb_vals)) * v_prior) / float(top_k)
            smoothed = alpha * queried[arch] + (1.0 - alpha) * nb_mean
            return (smoothed, queried[arch], self._proxy_tiebreak_value(arch))

        best_arch = max(candidates, key=smoothed_key)
        return best_arch, queried[best_arch]

    def _request_relocation(
        self, particle: Particle, knowledge: RelocationKnowledgeBase, iteration: int,
    ) -> Optional[ParticleProposal]:
        """Require a model-selected social move. Never substitute a random cell."""
        assert self.gbest is not None
        tools = ToolSession(knowledge, max_rounds=self.cfg.pso.propose_max_tool_rounds)
        prompt = relocation_prompt(particle, self.gbest, knowledge.radius, self.cfg.benchmark.dataset)
        for attempt in (1, 2):
            if attempt > 1:
                tools.scrub_last_assistant()
                tools.grant_extra_rounds(self.cfg.pso.repair_extra_tool_rounds)
            raw = self._call_llm(prompt, "relocate", [particle], iteration, -1, tools, attempt)
            try:
                move = parse_llm_batch_proposals(raw, [particle], require_reason=True)[particle.particle_id]
                knowledge.validate(move)
                return move
            except (ValueError, TypeError, OverflowError) as err:
                logger.warning("Relocation for P%d rejected (%d/2): %s", particle.particle_id, attempt, err)
                prompt = f"{err}. Correct this relocation using the original JSON format."
        return None

    def _relieve_crowding(
        self,
        pending_gbest: Optional[List[ArchSnapshot]] = None,
    ) -> List[Dict[str, Any]]:
        """Sample without replacement, weighting by excess membership in crowded neighborhoods."""
        capacity = self.cfg.pso.crowding_capacity
        radius = self.cfg.pso.crowding_radius
        if not capacity or len(self.particles) <= capacity or self._budget_reached():
            return []

        if not self.cfg.pso.social_max_per_group:
            # The user disabled native tools, so the distribution cannot be retrieved.
            return []

        positions = {p.particle_id: arch_str_to_ops(p.current.arch_str) for p in self.particles}
        # Fix the centers for this draw, even when the center particle itself moves.
        centers = set(positions.values())
        crowded = set()
        for center in centers:
            members = frozenset(
                pid for pid, ops in positions.items() if hamming_distance(center, ops) <= radius
            )
            if len(members) > capacity:
                crowded.add(members)
        if not crowded:
            return []

        assert self.gbest is not None
        records = []
        attempted = set()
        while crowded and not self._budget_reached():
            weights = [
                0 if p.particle_id in attempted else
                sum(len(group) - capacity for group in crowded if p.particle_id in group)
                for p in self.particles
            ]
            if not any(weights):
                break
            particle = self.rng.choices(self.particles, weights=weights, k=1)[0]
            pid = particle.particle_id
            attempted.add(pid)
            # Refresh after each accepted move so later particles cannot reuse its region.
            knowledge = RelocationKnowledgeBase(
                self.benchmark.queried_val_archive,
                self.evaluated_proxy_archive,
                self.particles,
                particle,
                self.gbest,
                self.cfg.pso.social_max_per_group,
                None,
                radius,
            )
            if not knowledge.unexplored:
                logger.info("No unexplored connected neighborhood remains at radius %d", radius)
                break
            move = self._request_relocation(particle, knowledge, len(self.history) + 1)
            if move is None:
                continue
            arch = move.new_arch
            old = particle.current.arch_str
            score = self.proxy.evaluate(arch)
            self.evaluated_proxy_archive[arch] = score
            particle.current = ArchSnapshot(arch, score, None)
            particle.inertia = None
            records.append({
                "particle_id": pid, "previous": old, "current": arch,
                "strategy": move.strategy, "direction": move.direction, "reason": move.reason,
                "nearest_visited_distance": knowledge.nearest_distance(arch_str_to_ops(arch)),
                "queried": False, "probabilistic": False,
                "pbest_updated": False,
            })
            remaining = (group - {pid} for group in crowded)
            crowded = {group for group in remaining if len(group) > capacity}
        return records

    def _is_true_better(self, cand: ArchSnapshot, ref: ArchSnapshot) -> bool:
        """Compare two true-evaluated snapshots primarily by true validation accuracy,
        breaking exact ties using the proxy metric."""
        assert cand.true_val_acc is not None and ref.true_val_acc is not None
        if cand.true_val_acc > ref.true_val_acc:
            return True
        if cand.true_val_acc < ref.true_val_acc:
            return False
        return self.proxy.is_better(cand.proxy_score, ref.proxy_score)

    def _initialize_swarm(self) -> None:
        """Steps 1 & 2: Randomly initialize N particles, evaluate proxy & true performance."""
        n = self.cfg.pso.num_particles
        logger.info("Step 1/2: Initializing %d random particles...", n)
        init_archs = sample_unique_population(
            num_particles=n,
            rng=self.rng,
            avoid_disconnected=self.cfg.pso.avoid_disconnected,
        )

        self.particles = []
        self.gbest = None
        self.evaluated_proxy_archive = {}

        for pid, arch in enumerate(init_archs):
            proxy_score = self.proxy.evaluate(arch)
            self.evaluated_proxy_archive[arch] = proxy_score
            val_acc = self.benchmark.query_validation(arch)
            curr_snap = ArchSnapshot(
                arch_str=arch,
                proxy_score=proxy_score,
                true_val_acc=val_acc,
            )
            pbest_snap = ArchSnapshot(
                arch_str=arch,
                proxy_score=proxy_score,
                true_val_acc=val_acc,
            )
            # Initial generation particles have empty inertia (None)
            particle = Particle(
                particle_id=pid,
                current=curr_snap,
                pbest=pbest_snap,
                inertia=None,
            )
            self.particles.append(particle)

            if self.gbest is None or self._is_true_better(pbest_snap, self.gbest):
                self.gbest = ArchSnapshot(
                    arch_str=arch,
                    proxy_score=proxy_score,
                    true_val_acc=val_acc,
                )

        assert self.gbest is not None
        logger.info(
            "Initialization complete | unique_queries=%d | gbest_val_acc=%.2f%% | gbest_%s=%.4f | gbest=%s",
            self.benchmark.num_unique_queries,
            self.gbest.true_val_acc,
            self.proxy.name,
            self.gbest.proxy_score,
            self.gbest.arch_str,
        )

    def _call_llm(
        self, prompt: str, phase: str, particles: Sequence[Particle], iteration: int,
        batch_idx: int, tools: Optional[ToolSession], attempt: int = 1,
    ) -> str:
        start = len(tools.events) if tools else 0
        response = self.llm.generate(user_prompt=prompt, tools=tools)
        if self.save_llm_traces:
            self._record_llm_trace({
                "iteration": iteration,
                "batch_idx": batch_idx,
                "phase": phase,
                "tool_rounds": tools.events[start:] if tools else [],
                "attempt": attempt,
                "particle_ids": [p.particle_id for p in particles],
                "prompt": prompt,
                "response_content": response.content,
                "reasoning_content": response.reasoning_content,
                "usage": response.raw_usage,
                "latency_sec": round(response.latency_sec, 3),
            })
        return response.content

    def _request_batch_proposals(
        self,
        mini_batch: List[Particle],
        iteration: int,
        batch_idx: int,
        max_parse_attempts: int = 2,
    ) -> Dict[int, ParticleProposal]:
        """Per-particle validation, locking valid novel peers into `reserved` while retrying only failed particles."""
        gbest = self.gbest
        assert gbest is not None
        queried = self.benchmark.queried_val_archive
        tools: Optional[ToolSession] = None
        if self.cfg.pso.social_max_per_group:
            tools = ToolSession(
                SocialKnowledgeBase(
                    queried,
                    self.evaluated_proxy_archive,
                    mini_batch,
                    gbest,
                    self.cfg.pso.social_max_per_group,
                ),
                max_rounds=self.cfg.pso.propose_max_tool_rounds,
            )

        locked: Dict[int, ParticleProposal] = {}
        reserved: Set[str] = set()
        archive_hits_backup: Dict[int, ParticleProposal] = {}

        def evaluate_attempt_particles(
            raw: str,
            target_particles: Sequence[Particle],
        ) -> tuple[Dict[int, str], Dict[int, str]]:
            """Classify each particle in `target_particles` into locked, parse/strategy errors, or archive hits."""
            parsed_ok, parse_errs = parse_llm_batch_proposals_partial(raw, target_particles)
            dup_reasons: Dict[int, str] = {}
            by_pid = {p.particle_id: p for p in target_particles}

            for pid, move in list(parsed_ok.items()):
                particle = by_pid[pid]
                if move.strategy == "social" and (
                    tools is None or not tools.knowledge.has_social_evidence(pid)
                ):
                    parse_errs[pid] = (
                        f"Social for particle {pid} needs query_social results for each available "
                        "group. Read the missing samples or choose another allowed strategy."
                    )
                    continue

                if move.restores(particle):
                    locked[pid] = move
                    archive_hits_backup.pop(pid, None)
                    continue

                if tools is None:
                    locked[pid] = move
                    reserved.add(move.new_arch)
                    continue

                arch = move.new_arch
                if arch in queried:
                    archive_hits_backup[pid] = move
                    dup_reasons[pid] = "already has validation results"
                elif arch in reserved:
                    archive_hits_backup[pid] = move
                    dup_reasons[pid] = "collides with a reserved peer proposal in this batch"
                elif arch == particle.current.arch_str:
                    archive_hits_backup[pid] = move
                    dup_reasons[pid] = "is identical to current encoding"
                elif not has_active_path(arch):
                    archive_hits_backup[pid] = move
                    dup_reasons[pid] = "has no active path from input to output"
                else:
                    locked[pid] = move
                    reserved.add(arch)
                    archive_hits_backup.pop(pid, None)

            return parse_errs, dup_reasons

        full_prompt = build_pso_batch_prompt(
            batch_particles=mini_batch,
            gbest=gbest,
            proxy_name=self.proxy.name,
            proxy_higher_is_better=self.proxy.higher_is_better,
            dataset=self.cfg.benchmark.dataset,
            iteration=iteration,
            max_iters=self.cfg.pso.max_iters,
            show_nasbench201=self.cfg.pso.show_nasbench201,
            input_resolution=self.cfg.input_resolution,
            social_tools=tools is not None,
        )

        last_parse_errs: Dict[int, str] = {}
        last_dup_reasons: Dict[int, str] = {}
        last_raw_content = ""

        for attempt in range(1, max_parse_attempts + 1):
            pending = [p for p in mini_batch if p.particle_id not in locked]
            if not pending:
                break

            if attempt == 1:
                request = full_prompt
                target_for_call = mini_batch
            else:
                # If ONLY archive/collision hits remain (zero syntax/strategy failures), break to social_repair
                if not last_parse_errs:
                    break
                # Retry ONLY particles that failed syntax/strategy (plus any unlocked archive-hit peers if desired,
                # or strictly only syntax/strategy-failed particles while keeping archive_hits_backup for social_repair!)
                target_for_call = [
                    p for p in pending if p.particle_id in last_parse_errs
                ]
                if not target_for_call:
                    break
                if tools is not None:
                    tools.scrub_last_assistant()
                    tools.grant_extra_rounds(self.cfg.pso.repair_extra_tool_rounds)
                retry_ids = [p.particle_id for p in target_for_call]
                err_summary = "; ".join(
                    f"P{pid}: {last_parse_errs[pid]}" for pid in retry_ids
                )
                reserved_note = (
                    f" Keep reserved peer encodings {sorted(reserved)} unchanged."
                    if reserved
                    else ""
                )
                if tools is not None and tools.messages:
                    prefix = ""
                else:
                    sub_prompt = build_pso_batch_prompt(
                        batch_particles=target_for_call,
                        gbest=gbest,
                        proxy_name=self.proxy.name,
                        proxy_higher_is_better=self.proxy.higher_is_better,
                        dataset=self.cfg.benchmark.dataset,
                        iteration=iteration,
                        max_iters=self.cfg.pso.max_iters,
                        show_nasbench201=self.cfg.pso.show_nasbench201,
                        input_resolution=self.cfg.input_resolution,
                        social_tools=tools is not None,
                    )
                    prefix = sub_prompt + "\n"
                request = (
                    f"{prefix}Invalid proposal for particle IDs {retry_ids}: {err_summary}. "
                    f"Rewrite ONLY particle IDs {retry_ids}.{reserved_note} "
                    "Correct the JSON following Section 4."
                )

            last_raw_content = self._call_llm(
                request, "propose", target_for_call, iteration, batch_idx, tools, attempt,
            )
            p_errs, d_reasons = evaluate_attempt_particles(last_raw_content, target_for_call)
            # Merge with any previously seen dup_reasons for particles not re-requested in this call
            for pid_done in locked:
                last_dup_reasons.pop(pid_done, None)
            last_dup_reasons.update(d_reasons)
            last_parse_errs = p_errs

            if last_parse_errs:
                first_err = next(iter(last_parse_errs.values()))
                logger.warning(
                    "Iter %d batch %d LLM output validation failed for P%s (attempt %d/%d): %s",
                    iteration,
                    batch_idx,
                    sorted(last_parse_errs),
                    attempt,
                    max_parse_attempts,
                    first_err,
                )
            else:
                break

        # Targeted archive/collision repair for any unlocked particles that have a valid syntax/strategy draft
        hits = [
            p
            for p in mini_batch
            if p.particle_id not in locked and p.particle_id in archive_hits_backup
        ]
        if hits and tools is not None:
            tools.scrub_last_assistant()
            tools.grant_extra_rounds(self.cfg.pso.repair_extra_tool_rounds)
            rejected = [p.particle_id for p in hits]
            feedback = (
                f"Your proposals for particle IDs {rejected} already have validation results or collide. "
                f"Rewrite only those IDs. Keep the other proposals reserved. "
                "Use check_encodings (batch 2-4 candidates) if available and return the same final JSON schema."
            )
            raw = self._call_llm(feedback, "social_repair", hits, iteration, batch_idx, tools)
            rep_errs, rep_dups = evaluate_attempt_particles(raw, hits)
            if rep_errs:
                logger.warning("Invalid repair for P%s, retaining original hits for deduplication", sorted(rep_errs))
            repaired_count = sum(1 for p in hits if p.particle_id in locked)
            for p in hits:
                if p.particle_id not in locked:
                    locked[p.particle_id] = archive_hits_backup[p.particle_id]
            logger.info(
                "Iter %d batch %d social archive hits=%d repaired=%d",
                iteration,
                batch_idx,
                len(hits),
                repaired_count,
            )

        # Per-particle fallback ONLY for particles that still have no valid proposal (never polluting locked peers)
        still_missing = [p for p in mini_batch if p.particle_id not in locked]
        if still_missing:
            err_detail = "; ".join(
                f"P{p.particle_id}: {last_parse_errs.get(p.particle_id, 'invalid output')}"
                for p in still_missing
            )
            logger.error(
                "Iter %d batch %d falling back to single-edge exploratory mutation ONLY for P%s due to parse error: %s\nRaw excerpt: %s",
                iteration,
                batch_idx,
                [p.particle_id for p in still_missing],
                err_detail,
                last_raw_content[:300],
            )
            for p in still_missing:
                ops = list(arch_str_to_ops(p.current.arch_str))
                edge_idx = self.rng.randrange(6)
                alt_ops = [op for op in NAS_BENCH_201_OPS if op != ops[edge_idx]]
                ops[edge_idx] = self.rng.choice(alt_ops)
                cand_arch = ops_to_arch_str(ops)
                locked[p.particle_id] = ParticleProposal(
                    particle_id=p.particle_id,
                    new_arch=cand_arch,
                    reason="",
                    is_fallback=True,
                    strategy="fallback",
                )

        return locked

    def _budget_reached(self) -> bool:
        limit = self.cfg.pso.max_true_queries
        return limit is not None and self.benchmark.num_unique_queries >= limit

    def _sample_proxy_only(self, count: int) -> List[str]:
        """Sample without replacement by proxy rank times nearest Hamming distance."""
        pool = self.proxy_only_archive
        if len(pool) <= count:
            return list(pool)

        # Rank from worst to best to handle both loss and score metrics, ties and
        # extreme disconnected-cell scores without depending on their units.
        ordered = sorted(set(pool.values()), reverse=not self.proxy.higher_is_better)
        rank = {score: i for i, score in enumerate(ordered, start=1)}
        ops = {arch: arch_str_to_ops(arch) for arch in pool}
        nearest = dict.fromkeys(pool, len(EDGES))

        def add_reference(arch: str) -> None:
            ref = arch_str_to_ops(arch)
            for key, distance in nearest.items():
                diff = sum(a != b for a, b in zip(ops[key], ref))
                nearest[key] = min(distance, diff)

        for arch in self.benchmark.queried_val_archive:
            add_reference(arch)
        selected = []
        for _ in range(count):
            weights = [rank[pool[key]] * dist for key, dist in nearest.items()]
            chosen = self.rng.choices(list(nearest), weights=weights, k=1)[0]
            selected.append(chosen)
            del nearest[chosen]
            add_reference(chosen)
        return selected

    def _sync_queried_particles(self, particles: Sequence[Particle]) -> int:
        """Refresh validation scores from the archive and count personal best improvements."""
        updates = 0
        queried = self.benchmark.queried_val_archive
        for particle in particles:
            current = particle.current
            current.true_val_acc = queried.get(current.arch_str, current.true_val_acc)
            inertia = particle.inertia
            if inertia is not None:
                inertia.prev_true_val_acc = queried.get(inertia.prev_arch, inertia.prev_true_val_acc)
                inertia.new_true_val_acc = queried.get(inertia.new_arch, inertia.new_true_val_acc)
                if inertia.llm_raw_arch is not None:
                    inertia.llm_raw_true_val_acc = queried.get(
                        inertia.llm_raw_arch, inertia.llm_raw_true_val_acc
                    )
            if current.true_val_acc is not None and self._is_true_better(current, particle.pbest):
                particle.pbest = dataclasses.replace(current)
                updates += 1
        return updates

    def _fill_early_stop_budget(self) -> None:
        """Finish validation before selecting the single test architecture, without more LLM calls."""
        limit = self.cfg.pso.max_true_queries
        if limit is None or self._budget_reached():
            return
        assert self.gbest is not None
        started = time.monotonic()
        remaining = limit - self.benchmark.num_unique_queries
        selected = self._sample_proxy_only(remaining)
        archived_count = len(selected)

        # Very short runs may have seen fewer distinct cells than the budget.
        if archived_count < remaining:
            seen = set(self.evaluated_proxy_archive) | set(self.benchmark.queried_val_archive)
            while len(selected) < remaining:
                arch = sample_random_arch(
                    rng=self.rng, exclude=seen,
                    avoid_disconnected=self.cfg.pso.avoid_disconnected,
                )
                self.evaluated_proxy_archive[arch] = self.proxy.evaluate(arch)
                seen.add(arch)
                selected.append(arch)

        for arch in selected:
            val = self.benchmark.query_validation(arch)
            candidate = ArchSnapshot(arch, self.evaluated_proxy_archive[arch], val)
            if self._is_true_better(candidate, self.gbest):
                self.gbest = candidate

        # Attribute the extra queries to the final round without changing the
        # improvement flag or patience counter that triggered early stopping.
        updates = self._sync_queried_particles(self.particles)
        elapsed = time.monotonic() - started
        self.cumulative_elapsed_sec += elapsed
        if self.history:
            last = self.history[-1]
            last.num_archive_queries_this_iter += len(selected)
            last.num_true_queries_this_iter += len(selected)
            last.total_unique_true_queries = self.benchmark.num_unique_queries
            last.num_pbest_updates_this_iter += updates
            last.gbest_arch = self.gbest.arch_str
            assert self.gbest.true_val_acc is not None
            last.gbest_val_acc = self.gbest.true_val_acc
            last.gbest_proxy_score = self.gbest.proxy_score
            last.elapsed_sec = round(last.elapsed_sec + elapsed, 3)
        logger.info(
            "Early-stop validation | archived=%d | newly sampled=%d | total=%d",
            archived_count, len(selected) - archived_count, self.benchmark.num_unique_queries,
        )

    def _redacted_config_dict(self) -> Dict[str, Any]:
        cfg_dict = dataclasses.asdict(self.cfg)
        if cfg_dict["llm"].get("api_key"):
            cfg_dict["llm"]["api_key"] = "***REDACTED***"
        return cfg_dict

    def _prepare_trace_storage(self, resume: bool, source_dir: Optional[Path]) -> None:
        out_dir = Path(self.cfg.pso.output_dir)
        trace_path = out_dir / TRACES_FILENAME
        self.llm_traces = []

        if not resume:
            if self.save_llm_traces and trace_path.is_file():
                trace_path.unlink()
            return

        src_trace: Optional[Path] = None
        if source_dir is not None and source_dir.resolve() != out_dir.resolve():
            candidate = source_dir / TRACES_FILENAME
            if candidate.is_file():
                src_trace = candidate
                if self.save_llm_traces:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src_trace, trace_path)
        if src_trace is None and trace_path.is_file():
            src_trace = trace_path

        if src_trace is not None and src_trace.is_file():
            for raw_line in src_trace.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    self.llm_traces.append(json.loads(line))
                except json.JSONDecodeError:
                    logger.warning("Skipping malformed line in existing %s", src_trace)

    def _record_llm_trace(self, record: Dict[str, Any]) -> None:
        self.llm_traces.append(record)
        if not self.save_llm_traces:
            return
        out_dir = Path(self.cfg.pso.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        trace_path = out_dir / TRACES_FILENAME
        with trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()

    def _populate_evaluated_proxy_archive_from_state(self) -> None:
        """Ensure `self.evaluated_proxy_archive` includes all snapshots present in swarm state."""
        if self.gbest is not None:
            self.evaluated_proxy_archive.setdefault(
                self.gbest.arch_str, self.gbest.proxy_score
            )
        for p in self.particles:
            self.evaluated_proxy_archive.setdefault(
                p.current.arch_str, p.current.proxy_score
            )
            self.evaluated_proxy_archive.setdefault(
                p.pbest.arch_str, p.pbest.proxy_score
            )
            if p.inertia is not None:
                self.evaluated_proxy_archive.setdefault(
                    p.inertia.prev_arch, p.inertia.prev_proxy_score
                )
                self.evaluated_proxy_archive.setdefault(
                    p.inertia.new_arch, p.inertia.new_proxy_score
                )
                if (
                    p.inertia.llm_raw_arch is not None
                    and p.inertia.llm_raw_proxy_score is not None
                ):
                    self.evaluated_proxy_archive.setdefault(
                        p.inertia.llm_raw_arch, p.inertia.llm_raw_proxy_score
                    )

    def _refresh_proxy_scores(self, rstate: _LoadedResumeState) -> None:
        """Re-score old archives once without repeating any validation queries."""
        assert self.gbest is not None
        logger.info("Refreshing saved %s scores for version %d", self.proxy.name, self.proxy.score_version)
        self._populate_evaluated_proxy_archive_from_state()
        scores = self.evaluated_proxy_archive
        for arch in scores:
            scores[arch] = self.proxy.evaluate(arch)

        def score_for(arch: str) -> float:
            if arch not in scores:
                scores[arch] = self.proxy.evaluate(arch)
            return scores[arch]

        for snapshot in [self.gbest, *rstate.pending_gbest_candidates]:
            snapshot.proxy_score = score_for(snapshot.arch_str)
        for particle in self.particles:
            particle.current.proxy_score = score_for(particle.current.arch_str)
            particle.pbest.proxy_score = score_for(particle.pbest.arch_str)
            if particle.inertia is not None:
                inertia = particle.inertia
                inertia.prev_proxy_score = score_for(inertia.prev_arch)
                inertia.new_proxy_score = score_for(inertia.new_arch)
                if inertia.llm_raw_arch is not None:
                    inertia.llm_raw_proxy_score = score_for(inertia.llm_raw_arch)
        for entry in self.history:
            entry.gbest_proxy_score = score_for(entry.gbest_arch)

    def _validate_saved_config_compatibility(
        self,
        saved_cfg: Dict[str, Any],
        source_path: Path,
    ) -> None:
        saved_bench = saved_cfg.get("benchmark") or {}
        saved_dataset = saved_bench.get("dataset")
        if saved_dataset and saved_dataset != self.cfg.benchmark.dataset:
            raise ValueError(
                f"Cannot resume from '{source_path}': saved dataset is '{saved_dataset}', "
                f"but current config specifies dataset='{self.cfg.benchmark.dataset}'."
            )

        saved_proxy_cfg = saved_cfg.get("proxy") or {}
        saved_proxy = saved_proxy_cfg.get("proxy_name")
        if (
            saved_proxy
            and str(saved_proxy).strip().lower()
            != self.cfg.proxy.proxy_name.strip().lower()
        ):
            raise ValueError(
                f"Cannot resume from '{source_path}': saved proxy metric is '{saved_proxy}', "
                f"but current config specifies proxy='{self.cfg.proxy.proxy_name}'."
            )

    def _save_checkpoint(
        self,
        *,
        status: str,
        completed_iterations: int,
        no_improve_counter: int,
        active_iteration: Optional[int] = None,
        iter_state: Optional[Dict[str, Any]] = None,
        stop_reason: Optional[str] = None,
    ) -> None:
        if not self.save_checkpoints:
            return
        assert self.gbest is not None
        out_dir = Path(self.cfg.pso.output_dir)
        ckpt_path = out_dir / CHECKPOINT_FILENAME

        llm_rng = getattr(self.llm, "rng", None)
        payload: Dict[str, Any] = {
            "checkpoint_version": CHECKPOINT_SCHEMA_VERSION,
            "status": status,
            "use_mock_llm": isinstance(self.llm, MockLLMClient),
            "completed_iterations": completed_iterations,
            "active_iteration": active_iteration,
            "iter_state": iter_state,
            "no_improve_counter": no_improve_counter,
            "stop_reason": stop_reason,
            "cumulative_elapsed_sec": round(self.cumulative_elapsed_sec, 3),
            "config": self._redacted_config_dict(),
            "gbest": self.gbest.to_dict(),
            "particles": [p.to_dict() for p in self.particles],
            "history": [dataclasses.asdict(h) for h in self.history],
            "queried_val_archive": dict(self.benchmark.queried_val_archive),
            "proxy_score_version": self.proxy.score_version,
            "evaluated_proxy_archive": dict(self.evaluated_proxy_archive),
            "total_val_query_calls": self.benchmark.total_val_query_calls,
            "proxy_cache": dict(self.proxy._cache) if self.proxy.use_cache else {},
            "rng_state": _serialize_rng_state(self.rng),
            "llm_rng_state": (
                _serialize_rng_state(llm_rng)
                if isinstance(llm_rng, random.Random)
                else None
            ),
        }
        _atomic_write_json(ckpt_path, payload)

    def _load_resume_state(self, target: str | Path) -> _LoadedResumeState:
        source_path = resolve_resume_artifact_path(target)
        raw = json.loads(source_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid JSON structure in resume artifact: {source_path}")

        if isinstance(raw.get("config"), dict):
            self._validate_saved_config_compatibility(raw["config"], source_path)

        # Case 1: Checkpoint artifact (`checkpoint.json`)
        if "checkpoint_version" in raw or "particles" in raw:
            self.particles = [Particle.from_dict(p) for p in raw["particles"]]
            self.gbest = ArchSnapshot.from_dict(raw["gbest"])
            self.history = [
                IterationSummary.from_dict(h) for h in raw.get("history", [])
            ]

            saved_archive = raw.get("queried_val_archive") or {}
            self.benchmark.queried_val_archive = {
                normalize_arch_str(k): float(v) for k, v in saved_archive.items()
            }
            self.benchmark.total_val_query_calls = max(
                int(raw.get("total_val_query_calls", 0)),
                len(self.benchmark.queried_val_archive),
            )

            self.evaluated_proxy_archive = {}
            if isinstance(raw.get("evaluated_proxy_archive"), dict):
                for k, v in raw["evaluated_proxy_archive"].items():
                    self.evaluated_proxy_archive[normalize_arch_str(k)] = float(v)
            elif isinstance(raw.get("proxy_cache"), dict):
                # Backward-compatible fallback for legacy single-run checkpoints
                for k, v in raw["proxy_cache"].items():
                    self.evaluated_proxy_archive[normalize_arch_str(k)] = float(v)

            if raw.get("rng_state") is not None:
                _restore_rng_state(self.rng, raw["rng_state"])
            llm_rng = getattr(self.llm, "rng", None)
            if isinstance(llm_rng, random.Random) and raw.get("llm_rng_state") is not None:
                _restore_rng_state(llm_rng, raw["llm_rng_state"])

            completed_iters = int(raw.get("completed_iterations", len(self.history)))
            active_iter_raw = raw.get("active_iteration")
            active_iter = int(active_iter_raw) if active_iter_raw is not None else None
            iter_state = raw.get("iter_state") or {}
            cumulative_elapsed = float(
                raw.get(
                    "cumulative_elapsed_sec",
                    sum(h.elapsed_sec for h in self.history),
                )
            )
            rstate = _LoadedResumeState(
                source_path=source_path,
                completed_iterations=completed_iters,
                active_iteration=active_iter,
                next_batch_idx=int(iter_state.get("next_batch_idx", 0)),
                processed_particle_ids={
                    int(pid) for pid in iter_state.get("processed_particle_ids", [])
                },
                batch_size_at_checkpoint=(
                    int(iter_state["batch_size_at_checkpoint"])
                    if iter_state.get("batch_size_at_checkpoint") is not None
                    else None
                ),
                prev_gbest_val=(
                    float(iter_state["prev_gbest_val"])
                    if iter_state.get("prev_gbest_val") is not None
                    else None
                ),
                queries_before_iter=(
                    int(iter_state["queries_before_iter"])
                    if iter_state.get("queries_before_iter") is not None
                    else None
                ),
                num_queries_iter=int(iter_state.get("num_queries_iter", 0)),
                num_prob_queries_iter=int(iter_state.get("num_prob_queries_iter", 0)),
                num_dedup_iter=int(iter_state.get("num_dedup_iter", 0)),
                num_pbest_updates_iter=int(iter_state.get("num_pbest_updates_iter", 0)),
                pending_gbest_candidates=[
                    ArchSnapshot.from_dict(c)
                    for c in iter_state.get("pending_gbest_candidates", [])
                ],
                iter_elapsed_offset_sec=float(iter_state.get("elapsed_sec", 0.0)),
                cumulative_elapsed_sec=cumulative_elapsed,
                previous_stop_reason=raw.get("stop_reason"),
            )

        # Case 2: Completed / legacy `search_result.json` artifact
        elif "result" in raw and isinstance(raw["result"], dict):
            res = raw["result"]
            self.particles = [
                Particle.from_dict(p) for p in res.get("final_particles", [])
            ]
            self.gbest = ArchSnapshot.from_dict(res["gbest_snapshot"])
            self.history = [
                IterationSummary.from_dict(h) for h in res.get("history", [])
            ]

            saved_archive = raw.get("queried_val_archive") or {}
            self.benchmark.queried_val_archive = {
                normalize_arch_str(k): float(v) for k, v in saved_archive.items()
            }
            self.benchmark.total_val_query_calls = len(
                self.benchmark.queried_val_archive
            )
            self.evaluated_proxy_archive = {}
            if isinstance(raw.get("evaluated_proxy_archive"), dict):
                for k, v in raw["evaluated_proxy_archive"].items():
                    self.evaluated_proxy_archive[normalize_arch_str(k)] = float(v)
            completed_iters = int(res.get("total_iterations_run", len(self.history)))
            # Deterministic non-overlapping RNG continuation when resuming from legacy result file
            self.rng = random.Random(f"{self.cfg.pso.seed}:resume:{completed_iters}")
            cumulative_elapsed = sum(h.elapsed_sec for h in self.history)
            rstate = _LoadedResumeState(
                source_path=source_path,
                completed_iterations=completed_iters,
                active_iteration=None,
                cumulative_elapsed_sec=cumulative_elapsed,
                previous_stop_reason=res.get("stop_reason"),
            )
        else:
            raise ValueError(
                f"Unrecognized resume JSON schema in '{source_path}': expected keys from "
                f"'{CHECKPOINT_FILENAME}' or '{RESULT_FILENAME}'."
            )

        if not self.particles or self.gbest is None or self.gbest.true_val_acc is None:
            raise ValueError(
                f"Resume artifact '{source_path}' contains incomplete swarm or gbest state."
            )

        if raw.get("proxy_score_version", 1) != self.proxy.score_version:
            self._refresh_proxy_scores(rstate)
        else:
            self._populate_evaluated_proxy_archive_from_state()
            if self.proxy.use_cache:
                if isinstance(raw.get("proxy_cache"), dict):
                    for k, v in raw["proxy_cache"].items():
                        self.proxy._cache[normalize_arch_str(k)] = float(v)
                for arch, score in self.evaluated_proxy_archive.items():
                    self.proxy._cache.setdefault(arch, score)
        for arch in self.benchmark.queried_val_archive:
            if arch not in self.evaluated_proxy_archive:
                self.evaluated_proxy_archive[arch] = self.proxy.evaluate(arch)

        for p in self.particles:
            if p.inertia is not None and p.inertia.llm_raw_arch is not None:
                raw_arch = p.inertia.llm_raw_arch
                if p.inertia.llm_raw_proxy_score is None:
                    if raw_arch not in self.evaluated_proxy_archive:
                        self.evaluated_proxy_archive[raw_arch] = self.proxy.evaluate(raw_arch)
                    p.inertia.llm_raw_proxy_score = self.evaluated_proxy_archive[raw_arch]
                p.inertia.llm_raw_true_val_acc = self.benchmark.queried_val_archive.get(
                    raw_arch, p.inertia.llm_raw_true_val_acc
                )

        # Ensure archive contains all true-queried particle & gbest snapshots
        if self.gbest.true_val_acc is not None:
            self.benchmark.queried_val_archive.setdefault(
                self.gbest.arch_str, self.gbest.true_val_acc
            )
        for p in self.particles:
            if p.current.true_val_acc is not None:
                self.benchmark.queried_val_archive.setdefault(
                    p.current.arch_str, p.current.true_val_acc
                )
            if p.pbest.true_val_acc is not None:
                self.benchmark.queried_val_archive.setdefault(
                    p.pbest.arch_str, p.pbest.true_val_acc
                )

        if len(self.particles) != self.cfg.pso.num_particles:
            logger.warning(
                "Loaded swarm has %d particles (config num_particles=%d); preserving loaded %d particles.",
                len(self.particles),
                self.cfg.pso.num_particles,
                len(self.particles),
            )
            self.cfg.pso.num_particles = len(self.particles)

        self.cumulative_elapsed_sec = rstate.cumulative_elapsed_sec
        return rstate

    def run(
        self,
        resume: bool = False,
        resume_from: Optional[str | Path] = None,
    ) -> SearchResult:
        """Execute (or resume) the LLM-PSO search and return final test evaluation."""
        if resume_from is not None:
            resume = True

        batch_size = max(1, self.cfg.pso.llm_batch_size)
        rstate: Optional[_LoadedResumeState] = None

        if resume:
            target_path = resume_from if resume_from is not None else self.cfg.pso.output_dir
            rstate = self._load_resume_state(target_path)
            self._prepare_trace_storage(resume=True, source_dir=rstate.source_path.parent)
            assert self.gbest is not None and self.gbest.true_val_acc is not None

            no_improve_counter = recompute_no_improve_counter(
                self.history, self.cfg.pso.warmup_iters
            )
            iters_completed = rstate.completed_iterations

            if rstate.active_iteration is not None:
                start_iteration = rstate.active_iteration
                stop_reason = f"reached_max_iters ({self.cfg.pso.max_iters})"
                logger.info(
                    "Resuming mid-iteration from %s | iter=%d (next_batch=%d) | "
                    "unique_queries=%d | gbest_val_acc=%.2f%%",
                    rstate.source_path,
                    rstate.active_iteration,
                    rstate.next_batch_idx,
                    self.benchmark.num_unique_queries,
                    self.gbest.true_val_acc,
                )
            else:
                terminal_reason = check_terminal_stop_reason(
                    completed_iterations=iters_completed,
                    active_iteration=None,
                    num_unique_queries=self.benchmark.num_unique_queries,
                    history=self.history,
                    pso_cfg=self.cfg.pso,
                    previous_stop_reason=rstate.previous_stop_reason,
                )
                if terminal_reason is not None:
                    start_iteration = self.cfg.pso.max_iters + 1
                    stop_reason = terminal_reason
                    logger.info(
                        "Loaded state from %s is already terminal (%s at iter %d); skipping search loop.",
                        rstate.source_path,
                        stop_reason,
                        iters_completed,
                    )
                else:
                    start_iteration = iters_completed + 1
                    stop_reason = f"reached_max_iters ({self.cfg.pso.max_iters})"
                    logger.info(
                        "Resuming search from %s | completed_iters=%d -> target_max_iters=%d | "
                        "unique_queries=%d | gbest_val_acc=%.2f%% | patience=%d/%d",
                        rstate.source_path,
                        iters_completed,
                        self.cfg.pso.max_iters,
                        self.benchmark.num_unique_queries,
                        self.gbest.true_val_acc,
                        no_improve_counter,
                        self.cfg.pso.early_stop_patience,
                    )
                rstate = None
        else:
            self.history = []
            self.cumulative_elapsed_sec = 0.0
            self._prepare_trace_storage(resume=False, source_dir=None)
            init_t0 = time.monotonic()
            self._initialize_swarm()
            self.cumulative_elapsed_sec += time.monotonic() - init_t0
            assert self.gbest is not None
            no_improve_counter = 0
            stop_reason = f"reached_max_iters ({self.cfg.pso.max_iters})"
            iters_completed = 0
            start_iteration = 1
            self._save_checkpoint(
                status="in_progress",
                completed_iterations=0,
                no_improve_counter=0,
                active_iteration=None,
                iter_state=None,
            )

        for iteration in range(start_iteration, self.cfg.pso.max_iters + 1):
            if self._budget_reached():
                stop_reason = (
                    f"reached_max_true_queries ({self.cfg.pso.max_true_queries})"
                )
                break

            iter_t0 = time.monotonic()
            all_batches = [
                self.particles[idx : idx + batch_size]
                for idx in range(0, len(self.particles), batch_size)
            ]

            if rstate is not None and rstate.active_iteration == iteration:
                prev_gbest_val = (
                    rstate.prev_gbest_val
                    if rstate.prev_gbest_val is not None
                    else self.gbest.true_val_acc
                )
                assert prev_gbest_val is not None
                num_queries_iter = rstate.num_queries_iter
                num_prob_queries_iter = rstate.num_prob_queries_iter
                queries_before_iter = (
                    rstate.queries_before_iter
                    if rstate.queries_before_iter is not None
                    else max(0, self.benchmark.num_unique_queries - num_queries_iter)
                )
                num_dedup_iter = rstate.num_dedup_iter
                num_pbest_updates_iter = rstate.num_pbest_updates_iter
                pending_gbest_candidates = list(rstate.pending_gbest_candidates)
                iter_elapsed_offset = rstate.iter_elapsed_offset_sec
                base_cumulative_before_iter = max(
                    0.0, self.cumulative_elapsed_sec - iter_elapsed_offset
                )
                processed_ids: Set[int] = set(rstate.processed_particle_ids)

                if rstate.batch_size_at_checkpoint == batch_size:
                    indexed_batches = list(
                        enumerate(all_batches[rstate.next_batch_idx :], start=rstate.next_batch_idx)
                    )
                    total_batches_this_iter = len(all_batches)
                else:
                    rem_particles = [
                        p for p in self.particles if p.particle_id not in processed_ids
                    ]
                    rem_batches = [
                        rem_particles[idx : idx + batch_size]
                        for idx in range(0, len(rem_particles), batch_size)
                    ]
                    indexed_batches = list(
                        enumerate(rem_batches, start=rstate.next_batch_idx)
                    )
                    total_batches_this_iter = rstate.next_batch_idx + len(rem_batches)
                rstate = None
            else:
                prev_gbest_val = self.gbest.true_val_acc
                assert prev_gbest_val is not None
                queries_before_iter = self.benchmark.num_unique_queries
                num_queries_iter = 0
                num_prob_queries_iter = 0
                num_dedup_iter = 0
                num_pbest_updates_iter = 0
                pending_gbest_candidates = []
                iter_elapsed_offset = 0.0
                base_cumulative_before_iter = self.cumulative_elapsed_sec
                processed_ids = set()
                indexed_batches = list(enumerate(all_batches))
                total_batches_this_iter = len(all_batches)

            for batch_idx, mini_batch in indexed_batches:
                if self._budget_reached():
                    break

                num_pbest_updates_iter += self._sync_queried_particles(mini_batch)
                proposals = self._request_batch_proposals(
                    mini_batch=mini_batch,
                    iteration=iteration,
                    batch_idx=batch_idx,
                )

                # Resolve the intent against the pbest seen by the model. A prior
                # peer can validate a better personal best while executing the batch.
                restore_ids = {
                    p.particle_id for p in mini_batch if proposals[p.particle_id].restores(p)
                }
                for particle in mini_batch:
                    # An earlier particle in this batch may have validated the current position.
                    num_pbest_updates_iter += self._sync_queried_particles((particle,))
                    prev_snap = particle.current
                    proposal = proposals[particle.particle_id]
                    if particle.particle_id in restore_ids:
                        # Direct cognitive pbest restoration: move directly back to pbest without extra search,
                        # recording the macro improvement direction from old_current to pbest.
                        restored_snap = dataclasses.replace(particle.pbest)
                        proposal_log = build_spliced_modification_log(
                            prev_arch=prev_snap.arch_str,
                            llm_arch=restored_snap.arch_str,
                            final_arch=restored_snap.arch_str,
                            llm_reason=proposal.reason,
                            was_dedup_mutated=False,
                        )
                        particle.inertia = InertiaRecord(
                            prev_arch=prev_snap.arch_str,
                            prev_proxy_score=prev_snap.proxy_score,
                            prev_true_val_acc=prev_snap.true_val_acc,
                            new_arch=restored_snap.arch_str,
                            new_proxy_score=restored_snap.proxy_score,
                            new_true_val_acc=restored_snap.true_val_acc,
                            modification_reason=proposal_log,
                            strategy="cognitive",
                            direction=proposal.direction,
                            restored_from_arch=prev_snap.arch_str,
                            restore_reason=proposal.reason,
                            was_dedup_mutated=False,
                            llm_raw_arch=restored_snap.arch_str,
                            llm_raw_proxy_score=restored_snap.proxy_score,
                            llm_raw_true_val_acc=restored_snap.true_val_acc,
                        )
                        particle.current = restored_snap
                        processed_ids.add(particle.particle_id)
                        continue

                    llm_arch = proposal.new_arch
                    llm_reason = proposal.reason

                    assert self.gbest is not None
                    final_arch, new_proxy_score = self._resolve_proposal(
                        llm_arch,
                        prev_snap.arch_str,
                    )
                    was_dedup_mutated = final_arch != llm_arch
                    if was_dedup_mutated:
                        num_dedup_iter += 1

                    new_true_val_acc = self.benchmark.queried_val_archive.get(final_arch)
                    snap = ArchSnapshot(
                        arch_str=final_arch,
                        proxy_score=new_proxy_score,
                        true_val_acc=new_true_val_acc,
                    )

                    # Keep measured scores attached to the actual position only.
                    proposal_log = "" if proposal.is_fallback else build_spliced_modification_log(
                        prev_arch=prev_snap.arch_str,
                        llm_arch=llm_arch,
                        final_arch=final_arch,
                        llm_reason=llm_reason,
                        was_dedup_mutated=was_dedup_mutated,
                    )

                    llm_raw_arch_val = None if proposal.is_fallback else llm_arch
                    llm_raw_proxy_val = (
                        self.evaluated_proxy_archive.get(llm_arch)
                        if llm_raw_arch_val is not None
                        else None
                    )
                    llm_raw_true_val = (
                        self.benchmark.queried_val_archive.get(llm_arch)
                        if llm_raw_arch_val is not None
                        else None
                    )

                    particle.inertia = InertiaRecord(
                        prev_arch=prev_snap.arch_str,
                        prev_proxy_score=prev_snap.proxy_score,
                        prev_true_val_acc=prev_snap.true_val_acc,
                        new_arch=final_arch,
                        new_proxy_score=new_proxy_score,
                        new_true_val_acc=new_true_val_acc,
                        modification_reason=proposal_log,
                        strategy=proposal.strategy,
                        direction=proposal.direction,
                        restored_from_arch=None,
                        restore_reason=None,
                        was_dedup_mutated=was_dedup_mutated,
                        llm_raw_arch=llm_raw_arch_val,
                        llm_raw_proxy_score=llm_raw_proxy_val,
                        llm_raw_true_val_acc=llm_raw_true_val,
                    )
                    particle.current = snap
                    processed_ids.add(particle.particle_id)

                # Save mid-iteration checkpoint after each mini-batch if further batches remain
                if batch_idx + 1 < total_batches_this_iter and not self._budget_reached():
                    partial_elapsed = round(
                        iter_elapsed_offset + (time.monotonic() - iter_t0), 3
                    )
                    self.cumulative_elapsed_sec = (
                        base_cumulative_before_iter + partial_elapsed
                    )
                    self._save_checkpoint(
                        status="in_progress",
                        completed_iterations=iteration - 1,
                        no_improve_counter=no_improve_counter,
                        active_iteration=iteration,
                        iter_state={
                            "next_batch_idx": batch_idx + 1,
                            "batch_size_at_checkpoint": batch_size,
                            "processed_particle_ids": sorted(processed_ids),
                            "prev_gbest_val": prev_gbest_val,
                            "queries_before_iter": queries_before_iter,
                            "num_queries_iter": num_queries_iter,
                            "num_prob_queries_iter": num_prob_queries_iter,
                            "num_dedup_iter": num_dedup_iter,
                            "num_pbest_updates_iter": num_pbest_updates_iter,
                            "pending_gbest_candidates": [
                                c.to_dict() for c in pending_gbest_candidates
                            ],
                            "elapsed_sec": partial_elapsed,
                        },
                    )

            num_pbest_updates_iter += self._sync_queried_particles(self.particles)
            # Include moves saved by a mid-iteration checkpoint before clearing reset particles.
            strategy_counts = dict.fromkeys(("inertia", "cognitive", "social", "fallback"), 0)
            for particle in self.particles:
                move = particle.inertia
                if particle.particle_id not in processed_ids or move is None:
                    continue
                if move.strategy in strategy_counts:
                    strategy_counts[move.strategy] += 1
                if move.restored_from_arch is not None and move.strategy != "cognitive":
                    strategy_counts["cognitive"] += 1

            replacements = self._relieve_crowding()
            quota_q, quota_pbest_up = self._execute_iteration_quota_queries(
                replacements, pending_gbest_candidates
            )
            num_queries_iter += quota_q
            num_pbest_updates_iter += quota_pbest_up
            num_direct_queries_iter = num_queries_iter - num_prob_queries_iter
            logger.info("Iter %02d strategies=%s LLM relocations=%d", iteration, strategy_counts, len(replacements))

            # Synchronous gbest update option
            if self.cfg.pso.gbest_update_mode == "per_iteration":
                for cand in pending_gbest_candidates:
                    if self._is_true_better(cand, self.gbest):
                        self.gbest = ArchSnapshot(
                            arch_str=cand.arch_str,
                            proxy_score=cand.proxy_score,
                            true_val_acc=cand.true_val_acc,
                        )

            iters_completed = iteration
            assert self.gbest.true_val_acc is not None
            gbest_improved = (
                self.gbest.true_val_acc
                > prev_gbest_val + self.cfg.pso.early_stop_min_delta
            )
            is_warmup = iteration <= self.cfg.pso.warmup_iters

            # Early stopping counter: first k warmup iterations are excluded from patience count
            if is_warmup:
                no_improve_counter = 0
            else:
                if gbest_improved:
                    no_improve_counter = 0
                else:
                    no_improve_counter += 1

            total_iter_elapsed = round(
                iter_elapsed_offset + (time.monotonic() - iter_t0), 3
            )
            self.cumulative_elapsed_sec = (
                base_cumulative_before_iter + total_iter_elapsed
            )

            summary = IterationSummary(
                iteration=iteration,
                is_warmup=is_warmup,
                num_true_queries_this_iter=num_queries_iter,
                total_unique_true_queries=self.benchmark.num_unique_queries,
                num_dedup_mutations_this_iter=num_dedup_iter,
                num_pbest_updates_this_iter=num_pbest_updates_iter,
                gbest_improved=gbest_improved,
                no_improve_counter=no_improve_counter,
                gbest_arch=self.gbest.arch_str,
                gbest_val_acc=self.gbest.true_val_acc,
                gbest_proxy_score=self.gbest.proxy_score,
                elapsed_sec=total_iter_elapsed,
                num_prob_queries_this_iter=num_prob_queries_iter,
                strategy_counts=strategy_counts,
                replacements=replacements,
            )
            self.history.append(summary)

            self._save_checkpoint(
                status="in_progress",
                completed_iterations=iteration,
                no_improve_counter=no_improve_counter,
                active_iteration=None,
                iter_state=None,
            )

            logger.info(
                "Iter %02d/%02d %s | +queries=%d (direct=%d, prob=%d, total=%d) | "
                "dedup=%d | pbest_up=%d | gbest_val=%.2f%% | gbest_%s=%.4f | patience=%d/%d | %.2fs",
                iteration,
                self.cfg.pso.max_iters,
                "[WARMUP]" if is_warmup else "[SEARCH]",
                num_queries_iter,
                num_direct_queries_iter,
                num_prob_queries_iter,
                self.benchmark.num_unique_queries,
                num_dedup_iter,
                num_pbest_updates_iter,
                self.gbest.true_val_acc,
                self.proxy.name,
                self.gbest.proxy_score,
                no_improve_counter,
                self.cfg.pso.early_stop_patience,
                summary.elapsed_sec,
            )

            if (
                self.cfg.pso.enable_early_stopping
                and not is_warmup
                and no_improve_counter >= self.cfg.pso.early_stop_patience
            ):
                stop_reason = (
                    f"early_stopping (warmup={self.cfg.pso.warmup_iters}, "
                    f"patience={self.cfg.pso.early_stop_patience})"
                )
                logger.info("Early stopping triggered at iteration %d: %s", iteration, stop_reason)
                break

            if self._budget_reached():
                if iteration >= self.cfg.pso.max_iters:
                    stop_reason = f"reached_max_iters ({self.cfg.pso.max_iters})"
                else:
                    stop_reason = (
                        f"reached_max_true_queries ({self.cfg.pso.max_true_queries})"
                    )
                break

        if stop_reason.startswith("early_stopping"):
            self._fill_early_stop_budget()

        # Step 4: Select final architecture via local neighborhood-smoothed validation accuracy and query final test
        best_arch, best_val_acc = self._select_final_architecture()

        final_test_report = self.benchmark.query_final_test(best_arch)
        logger.info(
            "Step 4 Final Result | stop_reason=%s | total_true_queries=%d | "
            "best_val_acc=%.2f%% | final_test_acc=%.2f%% | arch=%s",
            stop_reason,
            self.benchmark.num_unique_queries,
            final_test_report.val_acc,
            final_test_report.test_acc,
            best_arch,
        )

        result = SearchResult(
            best_arch=best_arch,
            best_val_acc=final_test_report.val_acc,
            final_test_acc=final_test_report.test_acc,
            final_test_report=final_test_report,
            gbest_snapshot=self.gbest,
            total_iterations_run=iters_completed,
            total_unique_true_queries=self.benchmark.num_unique_queries,
            stop_reason=stop_reason,
            history=self.history,
            final_particles=self.particles,
        )
        self._save_checkpoint(
            status="completed",
            completed_iterations=iters_completed,
            no_improve_counter=no_improve_counter,
            active_iteration=None,
            iter_state=None,
            stop_reason=stop_reason,
        )
        self._save_outputs(result)
        return result

    def _save_outputs(self, result: SearchResult) -> None:
        """Persist structured search summary, queried archive, and optional LLM prompt traces."""
        out_dir = Path(self.cfg.pso.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        summary_path = out_dir / RESULT_FILENAME
        payload = {
            "config": self._redacted_config_dict(),
            "use_mock_llm": isinstance(self.llm, MockLLMClient),
            "result": result.to_dict(),
            "queried_val_archive": self.benchmark.queried_val_archive,
            "proxy_score_version": self.proxy.score_version,
            "evaluated_proxy_archive": self.evaluated_proxy_archive,
        }
        _atomic_write_json(summary_path, payload)

        if self.save_llm_traces and self.llm_traces:
            trace_path = out_dir / TRACES_FILENAME
            if not trace_path.is_file():
                with trace_path.open("w", encoding="utf-8") as f:
                    for record in self.llm_traces:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
