"""Main LLM-assisted Particle Swarm Optimization (LLM-PSO) loop for NAS-Bench-201."""

from __future__ import annotations

import dataclasses
import json
import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..benchmark.evaluator import BaseBenchmarkEvaluator, FinalTestReport
from ..config import ExperimentConfig
from ..llm.client import BaseLLMClient
from ..llm.prompt import (
    ParticleProposal,
    build_pso_batch_prompt,
    parse_llm_batch_proposals,
)
from ..proxies.base import BaseProxyEvaluator
from ..search_space.nasbench201 import (
    NAS_BENCH_201_OPS,
    arch_str_to_ops,
    mutate_until_unique,
    ops_to_arch_str,
    sample_unique_population,
)
from ..particle import (
    ArchSnapshot,
    InertiaRecord,
    Particle,
    build_spliced_modification_log,
)

logger = logging.getLogger("llm_pso_nas")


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


class LLMPSONASOptimizer:
    """Implements the LLM-improved PSO NAS baseline algorithm.

    Workflow:
      1. Randomly initialize N distinct particles.
      2. Compute proxy score (Zen-Score) and query true validation performance for all N
         initial particles. Initialize pbest and gbest. Set initial inertia to None (empty).
      3. Partition N particles into mini-batches for LLM optimization using the 6-part dynamic
         prompt framework:
         a) Obtain proposed new encodings and untruncated modification logs.
         b) Deduplicate: if a proposed encoding duplicates any encoding whose true performance
            has already been queried, randomly mutate until unique and splice the mutation
            changes into the inertia log.
         c) Compute proxy score of the new encoding; if strictly better than corresponding
            pbest's proxy score, query true validation performance and update pbest & gbest.
      4. Support early stopping with k-round warmup (first k rounds excluded from patience).
      5. After search terminates, select the architecture with highest true validation accuracy
         and query its true test set accuracy as the final reported result.
    """

    def __init__(
        self,
        cfg: ExperimentConfig,
        proxy_evaluator: BaseProxyEvaluator,
        benchmark_evaluator: BaseBenchmarkEvaluator,
        llm_client: BaseLLMClient,
        save_llm_traces: bool = True,
    ) -> None:
        self.cfg = cfg
        self.proxy = proxy_evaluator
        self.benchmark = benchmark_evaluator
        self.llm = llm_client
        self.save_llm_traces = save_llm_traces
        self.rng = random.Random(cfg.pso.seed)

        self.particles: List[Particle] = []
        self.gbest: Optional[ArchSnapshot] = None
        self.history: List[IterationSummary] = []
        self.llm_traces: List[Dict[str, Any]] = []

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

        for pid, arch in enumerate(init_archs):
            proxy_score = self.proxy.evaluate(arch)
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

    def _request_batch_proposals(
        self,
        mini_batch: List[Particle],
        iteration: int,
        batch_idx: int,
        max_parse_attempts: int = 2,
    ) -> Dict[int, ParticleProposal]:
        """Build dynamic prompt for `mini_batch`, call LLM, and parse proposals with fallback."""
        assert self.gbest is not None
        prompt = build_pso_batch_prompt(
            batch_particles=mini_batch,
            gbest=self.gbest,
            proxy_name=self.proxy.name,
            proxy_higher_is_better=self.proxy.higher_is_better,
            dataset=self.cfg.benchmark.dataset,
            iteration=iteration,
            max_iters=self.cfg.pso.max_iters,
        )

        last_parse_err: Optional[Exception] = None
        last_raw_content: str = ""
        for attempt in range(1, max_parse_attempts + 1):
            llm_resp = self.llm.generate(user_prompt=prompt)
            last_raw_content = llm_resp.content
            if self.save_llm_traces:
                self.llm_traces.append(
                    {
                        "iteration": iteration,
                        "batch_idx": batch_idx,
                        "attempt": attempt,
                        "particle_ids": [p.particle_id for p in mini_batch],
                        "prompt": prompt,
                        "response_content": llm_resp.content,
                        "reasoning_content": llm_resp.reasoning_content,
                        "usage": llm_resp.raw_usage,
                        "latency_sec": round(llm_resp.latency_sec, 3),
                    }
                )
            try:
                return parse_llm_batch_proposals(
                    raw_text=llm_resp.content,
                    batch_particles=mini_batch,
                )
            except ValueError as err:
                last_parse_err = err
                logger.warning(
                    "Iter %d batch %d LLM output parse failed (attempt %d/%d): %s",
                    iteration,
                    batch_idx,
                    attempt,
                    max_parse_attempts,
                    err,
                )

        # Graceful fallback if LLM still emitted malformed JSON after retries
        logger.error(
            "Iter %d batch %d falling back to single-edge exploratory mutation due to parse error: %s\nRaw excerpt: %s",
            iteration,
            batch_idx,
            last_parse_err,
            last_raw_content[:300],
        )
        fallback_proposals: Dict[int, ParticleProposal] = {}
        for p in mini_batch:
            ops = list(arch_str_to_ops(p.current.arch_str))
            edge_idx = self.rng.randrange(6)
            alt_ops = [op for op in NAS_BENCH_201_OPS if op != ops[edge_idx]]
            ops[edge_idx] = self.rng.choice(alt_ops)
            cand_arch = ops_to_arch_str(ops)
            fallback_proposals[p.particle_id] = ParticleProposal(
                particle_id=p.particle_id,
                new_arch=cand_arch,
                reason="[System Fallback] LLM output format parsing failed in this iteration; applied a single-edge random exploratory mutation to sustain swarm evolution.",
            )
        return fallback_proposals

    def _budget_reached(self) -> bool:
        limit = self.cfg.pso.max_true_queries
        return limit is not None and self.benchmark.num_unique_queries >= limit

    def run(self) -> SearchResult:
        """Execute the complete LLM-PSO search and return final test evaluation."""
        self._initialize_swarm()
        assert self.gbest is not None

        batch_size = max(1, self.cfg.pso.llm_batch_size)
        no_improve_counter = 0
        stop_reason = f"reached_max_iters ({self.cfg.pso.max_iters})"
        iters_completed = 0

        for iteration in range(1, self.cfg.pso.max_iters + 1):
            if self._budget_reached():
                stop_reason = (
                    f"reached_max_true_queries ({self.cfg.pso.max_true_queries})"
                )
                break

            iter_t0 = time.monotonic()
            prev_gbest_val = self.gbest.true_val_acc
            assert prev_gbest_val is not None

            num_queries_iter = 0
            num_dedup_iter = 0
            num_pbest_updates_iter = 0
            pending_gbest_candidates: List[ArchSnapshot] = []

            # Partition N particles into mini-batches
            mini_batches = [
                self.particles[idx : idx + batch_size]
                for idx in range(0, len(self.particles), batch_size)
            ]

            for batch_idx, mini_batch in enumerate(mini_batches):
                if self._budget_reached():
                    break

                proposals = self._request_batch_proposals(
                    mini_batch=mini_batch,
                    iteration=iteration,
                    batch_idx=batch_idx,
                )

                for particle in mini_batch:
                    prev_snap = particle.current
                    proposal = proposals[particle.particle_id]
                    llm_arch = proposal.new_arch
                    llm_reason = proposal.reason

                    # Deduplicate against all encodings whose true performance was already queried
                    queried_set = set(self.benchmark.queried_val_archive.keys())
                    if llm_arch in queried_set:
                        final_arch, _ = mutate_until_unique(
                            arch_str=llm_arch,
                            forbidden=queried_set,
                            rng=self.rng,
                            avoid_disconnected=self.cfg.pso.avoid_disconnected,
                        )
                        was_dedup_mutated = True
                        num_dedup_iter += 1
                    else:
                        final_arch = llm_arch
                        was_dedup_mutated = False

                    # Step 3.2: Evaluate proxy metric; gate true query by comparing against pbest proxy
                    new_proxy_score = self.proxy.evaluate(final_arch)
                    new_true_val_acc: Optional[float] = None

                    if self.proxy.is_better(new_proxy_score, particle.pbest.proxy_score):
                        if not self._budget_reached():
                            new_true_val_acc = self.benchmark.query_validation(final_arch)
                            num_queries_iter += 1
                            queried_snap = ArchSnapshot(
                                arch_str=final_arch,
                                proxy_score=new_proxy_score,
                                true_val_acc=new_true_val_acc,
                            )

                            # Update pbest and gbest according to true performance query result
                            if self._is_true_better(queried_snap, particle.pbest):
                                particle.pbest = ArchSnapshot(
                                    arch_str=final_arch,
                                    proxy_score=new_proxy_score,
                                    true_val_acc=new_true_val_acc,
                                )
                                num_pbest_updates_iter += 1

                            if self.cfg.pso.gbest_update_mode == "per_batch":
                                if self._is_true_better(queried_snap, self.gbest):
                                    self.gbest = ArchSnapshot(
                                        arch_str=final_arch,
                                        proxy_score=new_proxy_score,
                                        true_val_acc=new_true_val_acc,
                                    )
                            else:
                                pending_gbest_candidates.append(queried_snap)

                    # Build next round's inertia log (splicing random mutation changes if any)
                    spliced_reason = build_spliced_modification_log(
                        prev_arch=prev_snap.arch_str,
                        llm_arch=llm_arch,
                        final_arch=final_arch,
                        llm_reason=llm_reason,
                        was_dedup_mutated=was_dedup_mutated,
                    )

                    particle.inertia = InertiaRecord(
                        prev_arch=prev_snap.arch_str,
                        prev_proxy_score=prev_snap.proxy_score,
                        prev_true_val_acc=prev_snap.true_val_acc,
                        new_arch=final_arch,
                        new_proxy_score=new_proxy_score,
                        new_true_val_acc=new_true_val_acc,
                        modification_reason=spliced_reason,
                        was_dedup_mutated=was_dedup_mutated,
                        llm_raw_arch=llm_arch,
                    )
                    particle.current = ArchSnapshot(
                        arch_str=final_arch,
                        proxy_score=new_proxy_score,
                        true_val_acc=new_true_val_acc,
                    )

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
                elapsed_sec=round(time.monotonic() - iter_t0, 3),
            )
            self.history.append(summary)

            logger.info(
                "Iter %02d/%02d %s | +queries=%d (total=%d) | dedup=%d | pbest_up=%d | "
                "gbest_val=%.2f%% | gbest_%s=%.4f | patience=%d/%d | %.2fs",
                iteration,
                self.cfg.pso.max_iters,
                "[WARMUP]" if is_warmup else "[SEARCH]",
                num_queries_iter,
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

            if self._budget_reached():
                stop_reason = (
                    f"reached_max_true_queries ({self.cfg.pso.max_true_queries})"
                )
                break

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

        # Step 4: Select architecture with highest validation true accuracy and query final test accuracy
        best_arch = self.gbest.arch_str
        best_val_acc = self.gbest.true_val_acc
        assert best_val_acc is not None

        # Cross-verify against complete queried archive
        for arch_k, val_k in self.benchmark.queried_val_archive.items():
            if val_k > best_val_acc:
                best_arch = arch_k
                best_val_acc = val_k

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
        self._save_outputs(result)
        return result

    def _save_outputs(self, result: SearchResult) -> None:
        """Persist structured search summary, queried archive, and optional LLM prompt traces."""
        out_dir = Path(self.cfg.pso.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        summary_path = out_dir / "search_result.json"
        payload = {
            "config": dataclasses.asdict(self.cfg),
            "result": result.to_dict(),
            "queried_val_archive": self.benchmark.queried_val_archive,
        }
        # Mask raw API key before saving config to disk
        if payload["config"]["llm"].get("api_key"):
            payload["config"]["llm"]["api_key"] = "***REDACTED***"

        summary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if self.save_llm_traces and self.llm_traces:
            trace_path = out_dir / "llm_traces.jsonl"
            with trace_path.open("w", encoding="utf-8") as f:
                for record in self.llm_traces:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
