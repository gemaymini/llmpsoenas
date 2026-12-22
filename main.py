"""CLI entry point for running the LLM-assisted PSO NAS baseline on NAS-Bench-201."""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import re
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from llm_pso_nas.benchmark import build_benchmark_evaluator
from llm_pso_nas.config import (
    BenchmarkConfig,
    ExperimentConfig,
    LLMConfig,
    PSOConfig,
    ProxyConfig,
    resolve_llm_api_key,
)
from llm_pso_nas.llm import build_llm_client
from llm_pso_nas.optimizer import (
    CHECKPOINT_FILENAME,
    RESULT_FILENAME,
    TRACES_FILENAME,
    LLMPSONASOptimizer,
    SearchResult,
    check_terminal_stop_reason,
    has_resumable_artifact,
    resolve_resume_artifact_path,
)
from llm_pso_nas.optimizer.llm_pso import _atomic_write_json
from llm_pso_nas.proxies import ProxyRegistry, build_proxy_evaluator


def _build_arg_parser(suppress_defaults: bool = False) -> argparse.ArgumentParser:
    def _d(val: Any) -> Any:
        return argparse.SUPPRESS if suppress_defaults else val

    parser = argparse.ArgumentParser(
        description="LLM-assisted PSO Neural Architecture Search on NAS-Bench-201 with Zen-Score"
    )

    _raw_effort = (LLMConfig.reasoning_effort or "").strip().lower()
    _disable_aliases = {"none", "disabled", "off", "false"}
    if LLMConfig.thinking is False or _raw_effort in _disable_aliases:
        _default_no_thinking = LLMConfig.thinking is False
        _default_effort = "none"
    elif LLMConfig.thinking is True or bool(_raw_effort):
        _default_no_thinking = False
        _default_effort = (
            _raw_effort if _raw_effort in {"low", "medium", "high", "minimal"} else "low"
        )
    else:
        _default_no_thinking = False
        _default_effort = "none"

    _default_budget = (
        PSOConfig.max_true_queries if PSOConfig.max_true_queries is not None else 0
    )
    _default_queries_per_iter = (
        PSOConfig.queries_per_iter if PSOConfig.queries_per_iter is not None else 0
    )

    # LLM parameters
    parser.add_argument(
        "--model",
        type=str,
        default=_d(LLMConfig.model),
        help=f"LLM model name (default: {LLMConfig.model})",
    )
    parser.add_argument(
        "--api-base",
        type=str,
        default=_d(LLMConfig.api_base),
        help=f"OpenAI-compatible API base URL (default: {LLMConfig.api_base})",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=_d(LLMConfig.api_key),
        help="LLM API key (defaults to LLM_API_KEY / DEEPSEEK_API_KEY / OPENAI_API_KEY or .env)",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default=_d(_default_effort),
        choices=["low", "medium", "high", "minimal", "none"],
        help=f"Thinking/reasoning effort strength (default: {_default_effort}; pass 'none' to disable thinking)",
    )
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        default=_d(_default_no_thinking),
        help="Explicitly disable thinking mode (for DeepSeek V4 sends thinking={'type': 'disabled'})",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=_d(LLMConfig.max_completion_tokens),
        help="Optional max output tokens override (defaults to 8192 for DeepSeek models)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=_d(LLMConfig.temperature),
        help="Optional sampling temperature",
    )
    parser.add_argument(
        "--api-mode",
        type=str,
        default=_d(LLMConfig.api_mode),
        choices=["chat_completions", "responses"],
        help="OpenAI endpoint mode (/v1/chat/completions or /v1/responses)",
    )

    # Benchmark parameters
    parser.add_argument(
        "--benchmark-path",
        type=str,
        default=_d(None),
        help="Path to NAS-Bench-201 .acc_cache.pkl / .pth / NATS-tss directory / .json table",
    )
    parser.add_argument(
        "--benchmark-backend",
        type=str,
        default=_d(BenchmarkConfig.backend),
        choices=["auto", "nasbench201", "nats_bench", "pkl_cache", "json_table", "mock"],
        help="Benchmark lookup backend",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=_d(BenchmarkConfig.dataset),
        choices=["cifar10", "cifar10-valid", "cifar100", "ImageNet16-120"],
        help="Target NAS-Bench-201 dataset",
    )

    # Proxy parameters
    parser.add_argument(
        "--proxy",
        type=str,
        default=_d(ProxyConfig.proxy_name),
        choices=ProxyRegistry.available_proxies(),
        help=f"Zero-cost proxy metric name (default: {ProxyConfig.proxy_name})",
    )
    parser.add_argument(
        "--zen-batch-size",
        type=int,
        default=_d(ProxyConfig.batch_size),
        help="Zen-Score mini-batch size",
    )
    parser.add_argument(
        "--zen-repeat",
        type=int,
        default=_d(ProxyConfig.repeat),
        help="Zen-Score Monte Carlo repeats",
    )
    parser.add_argument(
        "--zen-gamma",
        type=float,
        default=_d(ProxyConfig.mixup_gamma),
        help="Zen-Score perturbation alpha",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=_d(ProxyConfig.device),
        help="PyTorch device (auto/cuda/mps/cpu)",
    )

    # PSO & early stopping parameters
    parser.add_argument(
        "--num-particles",
        type=int,
        default=_d(PSOConfig.num_particles),
        help="Swarm population size N",
    )
    parser.add_argument(
        "--llm-batch-size",
        type=int,
        default=_d(PSOConfig.llm_batch_size),
        help="Mini-batch size sent to LLM",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=_d(PSOConfig.max_iters),
        help="Maximum PSO iterations",
    )
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=_d(PSOConfig.warmup_iters),
        help="Warmup iterations k excluded from early-stopping patience count",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=_d(PSOConfig.early_stop_patience),
        help="Early-stopping patience rounds after warmup",
    )
    parser.add_argument(
        "--no-early-stop",
        action="store_true",
        default=_d(not PSOConfig.enable_early_stopping),
        help="Disable early stopping",
    )
    parser.add_argument(
        "--max-true-queries",
        "--budget",
        dest="max_true_queries",
        type=int,
        default=_d(_default_budget),
        help=(
            f"Total unique true validation query budget across initialization and search "
            f"(default: {_default_budget}; pass 0 or negative for unlimited). Early stopping spends the "
            "remaining budget on proxy-ranked, diverse candidates."
        ),
    )
    parser.add_argument(
        "--queries-per-iter",
        type=int,
        default=_d(_default_queries_per_iter),
        help=(
            f"Quota-based Top-K true validation queries per iteration selecting by diversity + proxy rank "
            f"(default: {_default_queries_per_iter}; pass 0 or negative to query all unqueried candidates each round)"
        ),
    )
    parser.add_argument(
        "--query-diversity-weight",
        type=float,
        default=_d(PSOConfig.query_diversity_weight),
        help=(
            f"Diversity weight in [0, 1] balancing Hamming diversity vs proxy rank in Top-K query selection "
            f"(default: {PSOConfig.query_diversity_weight})"
        ),
    )
    parser.add_argument(
        "--propose-max-tool-rounds",
        type=int,
        default=_d(PSOConfig.propose_max_tool_rounds),
        help=f"Maximum tool-calling rounds for batch proposal turns (default: {PSOConfig.propose_max_tool_rounds})",
    )
    parser.add_argument(
        "--repair-extra-tool-rounds",
        type=int,
        default=_d(PSOConfig.repair_extra_tool_rounds),
        help=f"Independent extra tool-calling rounds granted on retry or social_repair (default: {PSOConfig.repair_extra_tool_rounds})",
    )
    parser.add_argument(
        "--no-neighborhood-selection",
        action="store_true",
        default=_d(not PSOConfig.enable_neighborhood_selection),
        help="Disable local neighborhood-smoothed validation model selection and revert to single-point max val_acc",
    )
    parser.add_argument(
        "--selection-val-margin",
        type=float,
        default=_d(PSOConfig.selection_val_margin),
        help=f"Validation accuracy window (pp) below max val_acc for neighborhood-smoothed final selection (default: {PSOConfig.selection_val_margin})",
    )
    parser.add_argument(
        "--selection-self-weight",
        type=float,
        default=_d(PSOConfig.selection_self_weight),
        help=f"Self validation accuracy weight in (0, 1] for neighborhood-smoothed final selection (default: {PSOConfig.selection_self_weight})",
    )
    parser.add_argument(
        "--dedup-mutation-prob",
        type=float,
        default=_d(PSOConfig.dedup_mutation_prob),
        help=(
            f"Per-edge mutation probability in (0, 1] when deduplicating an already-queried "
            f"encoding (default: {PSOConfig.dedup_mutation_prob:.4f})"
        ),
    )
    parser.add_argument(
        "--social-max-per-group",
        type=int,
        default=_d(PSOConfig.social_max_per_group),
        help="Max high/low tool reads per group per particle (default 4, 0 disables tools, duplicate repair and crowding relocation)",
    )
    parser.add_argument(
        "--crowding-radius",
        type=int,
        default=_d(PSOConfig.crowding_radius),
        help="Maximum Hamming distance between a neighborhood center and a member (0-5)",
    )
    parser.add_argument(
        "--crowding-capacity",
        type=int,
        default=_d(PSOConfig.crowding_capacity),
        help="Maximum particles per neighborhood including its center (0 disables LLM relocation)",
    )
    parser.add_argument(
        "--gbest-update-mode",
        type=str,
        default=_d(PSOConfig.gbest_update_mode),
        choices=["per_batch", "per_iteration"],
        help="When to update gbest across mini-batches within an iteration",
    )
    parser.add_argument(
        "--show-nasbench201",
        "--show-search-space-name",
        dest="show_nasbench201",
        action="store_true",
        default=_d(PSOConfig.show_nasbench201),
        help=(
            "Explicitly state in the LLM prompt that the search space is NAS-Bench-201 "
            "(omitted by default)"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=_d(PSOConfig.seed),
        help=f"Base random seed (default: {PSOConfig.seed})",
    )
    parser.add_argument(
        "--num-runs",
        "--runs",
        dest="num_runs",
        type=int,
        default=_d(1),
        help="Number of consecutive runs using seeds [seed, seed+1, ..., seed+num_runs-1] (default: 1)",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        nargs="+",
        default=_d(None),
        help="Explicit list/range of seeds (e.g. `--seeds 42,43,44` or `--seeds 42 43 44` or `--seeds 42-46`)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=_d(PSOConfig.output_dir),
        help="Directory for logs/results",
    )

    # Resume flags
    parser.add_argument(
        "--resume",
        "--resume-from",
        dest="resume",
        nargs="?",
        const="auto",
        default=_d(None),
        metavar="PATH",
        help=(
            "Resume search from previous checkpoint/result logs. "
            "If PATH is omitted, resumes from `--output-dir`; otherwise loads state from PATH "
            "(single-run dir, multi-seed dir, checkpoint.json, or search_result.json)."
        ),
    )
    parser.add_argument(
        "--resume-if-exists",
        action="store_true",
        default=_d(False),
        help="Resume from `--output-dir` if previous logs exist; otherwise start a fresh search.",
    )

    # Dry-run convenience flag
    parser.add_argument(
        "--mock",
        action="store_true",
        default=_d(False),
        help="Run offline dry-run using MockLLMClient and MockNASBench201Evaluator",
    )

    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return _build_arg_parser(suppress_defaults=False).parse_args(argv)


def parse_explicit_arg_keys(argv: list[str] | None = None) -> Set[str]:
    return set(vars(_build_arg_parser(suppress_defaults=True).parse_args(argv)).keys())


_SEED_RANGE_RE = re.compile(r"^(\d+)\s*-\s*(\d+)$")


def resolve_seed_list(
    base_seed: int,
    num_runs: int,
    seed_tokens: Sequence[str] | None = None,
) -> List[int]:
    """Resolve the ordered list of distinct seeds to execute."""
    if seed_tokens:
        parsed: List[int] = []
        for token in seed_tokens:
            for part in token.split(","):
                item = part.strip()
                if not item:
                    continue
                range_match = _SEED_RANGE_RE.match(item)
                if range_match:
                    start_s, end_s = int(range_match.group(1)), int(range_match.group(2))
                    if start_s > end_s:
                        raise ValueError(
                            f"Invalid seed range '{item}': start ({start_s}) must be <= end ({end_s})."
                        )
                    parsed.extend(range(start_s, end_s + 1))
                else:
                    parsed.append(int(item))
        unique_seeds = list(dict.fromkeys(parsed))
        if not unique_seeds:
            raise ValueError("No valid integer seeds found in `--seeds`.")
        return unique_seeds

    if num_runs < 1:
        raise ValueError(f"`--num-runs` must be >= 1, got {num_runs}.")
    return [base_seed + idx for idx in range(num_runs)]


def build_multi_seed_summary_payload(
    base_cfg: ExperimentConfig,
    proxy_display_name: str,
    planned_seeds: Sequence[int],
    run_records: Sequence[Dict[str, Any]],
    use_mock_llm: bool = False,
) -> Dict[str, Any]:
    """Build aggregated statistics and per-seed records for multi-seed experiments."""
    n = len(run_records)
    cfg_dict = dataclasses.asdict(base_cfg)
    if cfg_dict["llm"].get("api_key"):
        cfg_dict["llm"]["api_key"] = "***REDACTED***"

    if n == 0:
        return {
            "dataset": base_cfg.benchmark.dataset,
            "model": base_cfg.llm.model,
            "proxy_metric": proxy_display_name,
            "use_mock_llm": use_mock_llm,
            "planned_seeds": list(planned_seeds),
            "completed_seeds": [],
            "num_runs_planned": len(planned_seeds),
            "num_runs_completed": 0,
            "statistics": None,
            "best_run_by_val": None,
            "best_run_by_test": None,
            "runs": [],
            "config": cfg_dict,
        }

    val_accs = [float(r["best_val_acc"]) for r in run_records]
    test_accs = [float(r["final_test_acc"]) for r in run_records]
    queries = [int(r["total_unique_true_queries"]) for r in run_records]
    iters = [int(r["total_iterations_run"]) for r in run_records]
    elapsed = [float(r["elapsed_sec"]) for r in run_records]

    val_std = statistics.stdev(val_accs) if n >= 2 else 0.0
    test_std = statistics.stdev(test_accs) if n >= 2 else 0.0
    q_std = statistics.stdev(queries) if n >= 2 else 0.0

    best_by_val = max(run_records, key=lambda r: (r["best_val_acc"], r["final_test_acc"]))
    best_by_test = max(run_records, key=lambda r: (r["final_test_acc"], r["best_val_acc"]))

    return {
        "dataset": base_cfg.benchmark.dataset,
        "model": base_cfg.llm.model,
        "proxy_metric": proxy_display_name,
        "use_mock_llm": use_mock_llm,
        "planned_seeds": list(planned_seeds),
        "completed_seeds": [int(r["seed"]) for r in run_records],
        "num_runs_planned": len(planned_seeds),
        "num_runs_completed": n,
        "statistics": {
            "val_acc_mean": round(statistics.mean(val_accs), 4),
            "val_acc_std": round(val_std, 4),
            "val_acc_population_std": round(statistics.pstdev(val_accs), 4),
            "val_acc_min": round(min(val_accs), 4),
            "val_acc_max": round(max(val_accs), 4),
            "test_acc_mean": round(statistics.mean(test_accs), 4),
            "test_acc_std": round(test_std, 4),
            "test_acc_population_std": round(statistics.pstdev(test_accs), 4),
            "test_acc_min": round(min(test_accs), 4),
            "test_acc_max": round(max(test_accs), 4),
            "unique_queries_mean": round(statistics.mean(queries), 2),
            "unique_queries_std": round(q_std, 2),
            "iterations_mean": round(statistics.mean(iters), 2),
            "elapsed_sec_total": round(sum(elapsed), 3),
            "elapsed_sec_mean": round(statistics.mean(elapsed), 3),
        },
        "best_run_by_val": best_by_val,
        "best_run_by_test": best_by_test,
        "runs": list(run_records),
        "config": cfg_dict,
    }


_SEED_DIR_RE = re.compile(r"^seed_(-?\d+)$")


@dataclasses.dataclass
class _InspectedResumeTarget:
    """Metadata discovered from an existing single-seed or multi-seed output path."""

    source_path: Path
    is_multi_seed: bool
    saved_config_dict: Optional[Dict[str, Any]] = None
    saved_use_mock_llm: Optional[bool] = None
    saved_planned_seeds: Optional[List[int]] = None
    existing_records_by_seed: Dict[int, Dict[str, Any]] = dataclasses.field(
        default_factory=dict
    )


def _discover_seed_subdirs(root_dir: Path) -> List[Tuple[int, Path]]:
    if not root_dir.is_dir():
        return []
    found: List[Tuple[int, Path]] = []
    for child in root_dir.iterdir():
        if not child.is_dir():
            continue
        m = _SEED_DIR_RE.match(child.name)
        if m and has_resumable_artifact(child):
            found.append((int(m.group(1)), child))
    found.sort(key=lambda pair: pair[0])
    return found


def _inspect_resume_target(target: Path) -> Optional[_InspectedResumeTarget]:
    """Inspect `target` to determine whether it holds single-seed or multi-seed state."""
    if not target.exists():
        return None

    # Direct pointer to multi_seed_summary.json -> inspect its parent directory as multi-seed
    if target.is_file() and target.name == "multi_seed_summary.json":
        target = target.parent

    # Single-seed file or directory containing top-level checkpoint.json / search_result.json
    if has_resumable_artifact(target):
        art_path = resolve_resume_artifact_path(target)
        raw = json.loads(art_path.read_text(encoding="utf-8"))
        saved_cfg = raw.get("config") if isinstance(raw.get("config"), dict) else None
        use_mock = raw.get("use_mock_llm")
        if use_mock is None and saved_cfg is not None:
            use_mock = saved_cfg.get("benchmark", {}).get("backend") == "mock"
        return _InspectedResumeTarget(
            source_path=target,
            is_multi_seed=False,
            saved_config_dict=saved_cfg,
            saved_use_mock_llm=bool(use_mock) if use_mock is not None else None,
        )

    # Multi-seed directory containing multi_seed_summary.json and/or seed_<id>/ folders
    if target.is_dir():
        summary_path = target / "multi_seed_summary.json"
        seed_dirs = _discover_seed_subdirs(target)
        if not summary_path.is_file() and not seed_dirs:
            return None

        saved_cfg: Optional[Dict[str, Any]] = None
        use_mock: Optional[bool] = None
        planned_seeds: List[int] = []
        records_by_seed: Dict[int, Dict[str, Any]] = {}

        if summary_path.is_file():
            raw_sum = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(raw_sum.get("config"), dict):
                saved_cfg = raw_sum["config"]
            if raw_sum.get("use_mock_llm") is not None:
                use_mock = bool(raw_sum["use_mock_llm"])
            if isinstance(raw_sum.get("planned_seeds"), list):
                planned_seeds = [int(s) for s in raw_sum["planned_seeds"]]
            for rec in raw_sum.get("runs", []) or []:
                if isinstance(rec, dict) and "seed" in rec:
                    records_by_seed[int(rec["seed"])] = rec

        for s_val, s_dir in seed_dirs:
            if s_val not in planned_seeds:
                planned_seeds.append(s_val)
            if saved_cfg is None or use_mock is None:
                art_path = resolve_resume_artifact_path(s_dir)
                art_raw = json.loads(art_path.read_text(encoding="utf-8"))
                if saved_cfg is None and isinstance(art_raw.get("config"), dict):
                    saved_cfg = art_raw["config"]
                if use_mock is None and art_raw.get("use_mock_llm") is not None:
                    use_mock = bool(art_raw["use_mock_llm"])

        if use_mock is None and saved_cfg is not None:
            use_mock = saved_cfg.get("benchmark", {}).get("backend") == "mock"

        return _InspectedResumeTarget(
            source_path=target,
            is_multi_seed=True,
            saved_config_dict=saved_cfg,
            saved_use_mock_llm=use_mock,
            saved_planned_seeds=planned_seeds or None,
            existing_records_by_seed=records_by_seed,
        )

    return None


def _try_load_completed_terminal_seed(
    seed_source_dir: Path,
    seed_out_dir: Path,
    run_exp_cfg: ExperimentConfig,
    existing_rec: Optional[Dict[str, Any]],
) -> Optional[Tuple[SearchResult, float]]:
    """If `seed_source_dir` already has a completed `search_result.json` that satisfies a
    terminal stop condition under `run_exp_cfg.pso`, validate compatibility and return
    `(SearchResult, elapsed_sec)` without re-entering the optimizer loop."""
    ckpt_path = seed_source_dir / CHECKPOINT_FILENAME
    res_path = seed_source_dir / RESULT_FILENAME
    if not res_path.is_file():
        return None

    if ckpt_path.is_file():
        ckpt_raw = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if ckpt_raw.get("status") == "in_progress":
            return None

    res_raw = json.loads(res_path.read_text(encoding="utf-8"))
    saved_cfg = res_raw.get("config") or {}
    saved_dataset = (saved_cfg.get("benchmark") or {}).get("dataset")
    if saved_dataset and saved_dataset != run_exp_cfg.benchmark.dataset:
        raise ValueError(
            f"Cannot resume seed directory '{seed_source_dir}': saved dataset is "
            f"'{saved_dataset}', but current config specifies '{run_exp_cfg.benchmark.dataset}'."
        )
    saved_proxy = (saved_cfg.get("proxy") or {}).get("proxy_name")
    if (
        saved_proxy
        and str(saved_proxy).strip().lower()
        != run_exp_cfg.proxy.proxy_name.strip().lower()
    ):
        raise ValueError(
            f"Cannot resume seed directory '{seed_source_dir}': saved proxy is "
            f"'{saved_proxy}', but current config specifies '{run_exp_cfg.proxy.proxy_name}'."
        )

    prev_result = SearchResult.from_dict(res_raw["result"])
    terminal_reason = check_terminal_stop_reason(
        completed_iterations=prev_result.total_iterations_run,
        active_iteration=None,
        num_unique_queries=prev_result.total_unique_true_queries,
        history=prev_result.history,
        pso_cfg=run_exp_cfg.pso,
        previous_stop_reason=prev_result.stop_reason,
    )
    if terminal_reason is None:
        return None
    limit = run_exp_cfg.pso.max_true_queries
    if (
        terminal_reason.startswith("early_stopping")
        and limit is not None
        and prev_result.total_unique_true_queries < limit
    ):
        # Older completed runs or an increased budget still need validation before final testing.
        return None

    if seed_source_dir.resolve() != seed_out_dir.resolve():
        seed_out_dir.mkdir(parents=True, exist_ok=True)
        for fname in (RESULT_FILENAME, CHECKPOINT_FILENAME, TRACES_FILENAME):
            src_f = seed_source_dir / fname
            if src_f.is_file():
                shutil.copyfile(src_f, seed_out_dir / fname)

    if existing_rec is not None and "elapsed_sec" in existing_rec:
        elapsed_sec = float(existing_rec["elapsed_sec"])
    else:
        elapsed_sec = round(sum(h.elapsed_sec for h in prev_result.history), 3)

    return prev_result, elapsed_sec


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("llm_pso_nas")
    args = parse_args(argv)
    explicit_keys = parse_explicit_arg_keys(argv)

    # Resolve resume mode & inspect existing logs (if any)
    resume_active = False
    inspected_resume: Optional[_InspectedResumeTarget] = None

    if args.resume is not None:
        if args.resume == "auto":
            candidate_path = Path(args.output_dir)
        else:
            candidate_path = Path(args.resume)
            if "output_dir" not in explicit_keys:
                if candidate_path.is_file():
                    args.output_dir = str(candidate_path.parent)
                else:
                    args.output_dir = str(candidate_path)

        inspected_resume = _inspect_resume_target(candidate_path)
        if inspected_resume is None:
            raise FileNotFoundError(
                f"Cannot resume from '{candidate_path}': no '{CHECKPOINT_FILENAME}', "
                f"'{RESULT_FILENAME}', 'multi_seed_summary.json', or 'seed_*' logs found."
            )
        resume_active = True
    elif args.resume_if_exists:
        candidate_path = Path(args.output_dir)
        inspected_resume = _inspect_resume_target(candidate_path)
        if inspected_resume is not None:
            resume_active = True
        else:
            logger.info(
                "`--resume-if-exists`: no existing logs found in '%s'; starting fresh search.",
                candidate_path,
            )

    saved_exp_cfg = (
        ExperimentConfig.from_dict(inspected_resume.saved_config_dict)
        if (inspected_resume is not None and inspected_resume.saved_config_dict is not None)
        else None
    )

    if args.seeds and "num_runs" in explicit_keys and args.num_runs != 1:
        logger.warning("Both `--seeds` and `--num-runs` were provided; using explicit `--seeds`.")

    user_specified_seeds = any(k in explicit_keys for k in ("seeds", "num_runs", "seed"))
    if resume_active and not user_specified_seeds and inspected_resume is not None:
        if inspected_resume.is_multi_seed and inspected_resume.saved_planned_seeds:
            seeds = list(inspected_resume.saved_planned_seeds)
        elif saved_exp_cfg is not None:
            seeds = [saved_exp_cfg.pso.seed]
        else:
            seeds = resolve_seed_list(args.seed, args.num_runs, args.seeds)
    else:
        seeds = resolve_seed_list(
            base_seed=args.seed,
            num_runs=args.num_runs,
            seed_tokens=args.seeds,
        )

    # Determine whether MockLLMClient should be used
    if "mock" in explicit_keys:
        use_mock_llm = bool(args.mock)
    elif (
        resume_active
        and inspected_resume is not None
        and inspected_resume.saved_use_mock_llm is not None
        and not any(k in explicit_keys for k in ("model", "api_key", "api_base"))
    ):
        use_mock_llm = bool(inspected_resume.saved_use_mock_llm)
    else:
        use_mock_llm = bool(args.mock)

    if saved_exp_cfg is not None:
        model_val = args.model if "model" in explicit_keys else saved_exp_cfg.llm.model
        if "api_key" in explicit_keys:
            api_key_val = args.api_key
        elif "model" in explicit_keys or "api_base" in explicit_keys:
            api_key_val = resolve_llm_api_key(model=model_val)
        else:
            api_key_val = saved_exp_cfg.llm.api_key

        if "no_thinking" in explicit_keys:
            thinking_flag: bool | None = False if args.no_thinking else None
        else:
            thinking_flag = saved_exp_cfg.llm.thinking

        if "reasoning_effort" in explicit_keys:
            effort_val: str | None = (
                None if args.reasoning_effort == "none" else args.reasoning_effort
            )
        else:
            effort_val = saved_exp_cfg.llm.reasoning_effort

        llm_cfg = dataclasses.replace(
            saved_exp_cfg.llm,
            model=model_val,
            api_base=args.api_base if "api_base" in explicit_keys else saved_exp_cfg.llm.api_base,
            api_key=api_key_val,
            reasoning_effort=effort_val,
            thinking=thinking_flag,
            api_mode=args.api_mode if "api_mode" in explicit_keys else saved_exp_cfg.llm.api_mode,
            max_completion_tokens=(
                args.max_tokens
                if "max_tokens" in explicit_keys
                else saved_exp_cfg.llm.max_completion_tokens
            ),
            temperature=(
                args.temperature
                if "temperature" in explicit_keys
                else saved_exp_cfg.llm.temperature
            ),
        )

        proxy_cfg = dataclasses.replace(
            saved_exp_cfg.proxy,
            proxy_name=args.proxy if "proxy" in explicit_keys else saved_exp_cfg.proxy.proxy_name,
            mixup_gamma=(
                args.zen_gamma
                if "zen_gamma" in explicit_keys
                else saved_exp_cfg.proxy.mixup_gamma
            ),
            batch_size=(
                args.zen_batch_size
                if "zen_batch_size" in explicit_keys
                else saved_exp_cfg.proxy.batch_size
            ),
            repeat=(
                args.zen_repeat
                if "zen_repeat" in explicit_keys
                else saved_exp_cfg.proxy.repeat
            ),
            device=args.device if "device" in explicit_keys else saved_exp_cfg.proxy.device,
        )

        if "mock" in explicit_keys and args.mock:
            bench_backend = "mock"
        elif "benchmark_backend" in explicit_keys:
            bench_backend = args.benchmark_backend
        else:
            bench_backend = saved_exp_cfg.benchmark.backend

        bench_path = (
            args.benchmark_path
            if "benchmark_path" in explicit_keys
            else (saved_exp_cfg.benchmark.benchmark_path or BenchmarkConfig().benchmark_path)
        )
        bench_cfg = dataclasses.replace(
            saved_exp_cfg.benchmark,
            backend=bench_backend,
            benchmark_path=bench_path,
            dataset=(
                args.dataset
                if "dataset" in explicit_keys
                else saved_exp_cfg.benchmark.dataset
            ),
        )

        base_pso_cfg = dataclasses.replace(
            saved_exp_cfg.pso,
            num_particles=(
                args.num_particles
                if "num_particles" in explicit_keys
                else saved_exp_cfg.pso.num_particles
            ),
            llm_batch_size=(
                args.llm_batch_size
                if "llm_batch_size" in explicit_keys
                else saved_exp_cfg.pso.llm_batch_size
            ),
            max_iters=(
                args.max_iters
                if "max_iters" in explicit_keys
                else saved_exp_cfg.pso.max_iters
            ),
            enable_early_stopping=(
                (not args.no_early_stop)
                if "no_early_stop" in explicit_keys
                else saved_exp_cfg.pso.enable_early_stopping
            ),
            warmup_iters=(
                args.warmup_iters
                if "warmup_iters" in explicit_keys
                else saved_exp_cfg.pso.warmup_iters
            ),
            early_stop_patience=(
                args.patience
                if "patience" in explicit_keys
                else saved_exp_cfg.pso.early_stop_patience
            ),
            max_true_queries=(
                args.max_true_queries
                if "max_true_queries" in explicit_keys
                else saved_exp_cfg.pso.max_true_queries
            ),
            queries_per_iter=(
                args.queries_per_iter
                if "queries_per_iter" in explicit_keys
                else saved_exp_cfg.pso.queries_per_iter
            ),
            query_diversity_weight=(
                args.query_diversity_weight
                if "query_diversity_weight" in explicit_keys
                else saved_exp_cfg.pso.query_diversity_weight
            ),
            propose_max_tool_rounds=(
                args.propose_max_tool_rounds
                if "propose_max_tool_rounds" in explicit_keys
                else saved_exp_cfg.pso.propose_max_tool_rounds
            ),
            repair_extra_tool_rounds=(
                args.repair_extra_tool_rounds
                if "repair_extra_tool_rounds" in explicit_keys
                else saved_exp_cfg.pso.repair_extra_tool_rounds
            ),
            enable_neighborhood_selection=(
                (not args.no_neighborhood_selection)
                if "no_neighborhood_selection" in explicit_keys
                else saved_exp_cfg.pso.enable_neighborhood_selection
            ),
            selection_val_margin=(
                args.selection_val_margin
                if "selection_val_margin" in explicit_keys
                else saved_exp_cfg.pso.selection_val_margin
            ),
            selection_self_weight=(
                args.selection_self_weight
                if "selection_self_weight" in explicit_keys
                else saved_exp_cfg.pso.selection_self_weight
            ),
            dedup_mutation_prob=(
                args.dedup_mutation_prob
                if "dedup_mutation_prob" in explicit_keys
                else saved_exp_cfg.pso.dedup_mutation_prob
            ),
            crowding_radius=(
                args.crowding_radius if "crowding_radius" in explicit_keys else saved_exp_cfg.pso.crowding_radius
            ),
            crowding_capacity=(
                args.crowding_capacity if "crowding_capacity" in explicit_keys else saved_exp_cfg.pso.crowding_capacity
            ),
            social_max_per_group=(
                args.social_max_per_group
                if "social_max_per_group" in explicit_keys
                else saved_exp_cfg.pso.social_max_per_group
            ),
            gbest_update_mode=(
                args.gbest_update_mode
                if "gbest_update_mode" in explicit_keys
                else saved_exp_cfg.pso.gbest_update_mode
            ),
            show_nasbench201=(
                args.show_nasbench201
                if "show_nasbench201" in explicit_keys
                else saved_exp_cfg.pso.show_nasbench201
            ),
            seed=seeds[0],
            output_dir=args.output_dir,
        )
    else:
        if "no_thinking" in explicit_keys:
            thinking_flag = False if args.no_thinking else None
        else:
            thinking_flag = False if args.no_thinking else LLMConfig.thinking
        effort_val = None if args.reasoning_effort == "none" else args.reasoning_effort
        llm_cfg = LLMConfig(
            model=args.model,
            api_base=args.api_base,
            api_key=args.api_key,
            reasoning_effort=effort_val,
            thinking=thinking_flag,
            api_mode=args.api_mode,
            max_completion_tokens=args.max_tokens,
            temperature=args.temperature,
        )

        proxy_cfg = ProxyConfig(
            proxy_name=args.proxy,
            mixup_gamma=args.zen_gamma,
            batch_size=args.zen_batch_size,
            repeat=args.zen_repeat,
            device=args.device,
        )

        bench_backend = "mock" if use_mock_llm else args.benchmark_backend
        bench_cfg = BenchmarkConfig(
            backend=bench_backend,
            benchmark_path=args.benchmark_path or BenchmarkConfig().benchmark_path,
            dataset=args.dataset,
        )

        base_pso_cfg = PSOConfig(
            num_particles=args.num_particles,
            llm_batch_size=args.llm_batch_size,
            max_iters=args.max_iters,
            enable_early_stopping=not args.no_early_stop,
            warmup_iters=args.warmup_iters,
            early_stop_patience=args.patience,
            max_true_queries=args.max_true_queries,
            queries_per_iter=args.queries_per_iter,
            query_diversity_weight=args.query_diversity_weight,
            propose_max_tool_rounds=args.propose_max_tool_rounds,
            repair_extra_tool_rounds=args.repair_extra_tool_rounds,
            enable_neighborhood_selection=not args.no_neighborhood_selection,
            selection_val_margin=args.selection_val_margin,
            selection_self_weight=args.selection_self_weight,
            dedup_mutation_prob=args.dedup_mutation_prob,
            crowding_radius=args.crowding_radius,
            crowding_capacity=args.crowding_capacity,
            social_max_per_group=args.social_max_per_group,
            gbest_update_mode=args.gbest_update_mode,
            show_nasbench201=args.show_nasbench201,
            seed=seeds[0],
            output_dir=args.output_dir,
        )

    base_exp_cfg = ExperimentConfig(
        llm=llm_cfg,
        proxy=proxy_cfg,
        benchmark=bench_cfg,
        pso=base_pso_cfg,
    )

    proxy_evaluator = build_proxy_evaluator(
        proxy_name=base_exp_cfg.proxy.proxy_name,
        resolution=base_exp_cfg.input_resolution,
        num_classes=base_exp_cfg.num_classes,
        init_channels=base_exp_cfg.proxy.init_channels,
        num_stack_cells=base_exp_cfg.proxy.num_stack_cells,
        mixup_gamma=base_exp_cfg.proxy.mixup_gamma,
        batch_size=base_exp_cfg.proxy.batch_size,
        repeat=base_exp_cfg.proxy.repeat,
        device=base_exp_cfg.proxy.device,
        use_cache=base_exp_cfg.proxy.use_cache,
        deterministic_eval_seed=base_exp_cfg.proxy.deterministic_eval_seed,
        perturbation_norm=base_exp_cfg.proxy.perturbation_norm,
        disconnected_score=base_exp_cfg.proxy.disconnected_score,
    )

    benchmark_evaluator = build_benchmark_evaluator(base_exp_cfg.benchmark)

    use_multi_seed_layout = len(seeds) > 1 or (
        resume_active and inspected_resume is not None and inspected_resume.is_multi_seed
    )

    # Single-seed path (preserves flat `<output_dir>/search_result.json` layout)
    if not use_multi_seed_layout:
        llm_client = build_llm_client(
            base_exp_cfg.llm, use_mock=use_mock_llm, seed=seeds[0]
        )
        optimizer = LLMPSONASOptimizer(
            cfg=base_exp_cfg,
            proxy_evaluator=proxy_evaluator,
            benchmark_evaluator=benchmark_evaluator,
            llm_client=llm_client,
        )
        if resume_active and inspected_resume is not None:
            result = optimizer.run(
                resume=True, resume_from=inspected_resume.source_path
            )
        else:
            result = optimizer.run(resume=False)

        print("\n" + "=" * 72)
        print("LLM-PSO-NAS Search Completed")
        print("=" * 72)
        print(f"Dataset                  : {base_exp_cfg.benchmark.dataset}")
        print(f"Proxy Metric             : {proxy_evaluator.name}")
        print(f"Seed                     : {seeds[0]}")
        print(f"Iterations Completed     : {result.total_iterations_run}")
        print(f"Stop Reason              : {result.stop_reason}")
        print(f"Unique True Val Queries  : {result.total_unique_true_queries}")
        print(f"Best Architecture        : {result.best_arch}")
        print(f"Best Validation Accuracy : {result.best_val_acc:.2f}%")
        print(f"Final Test Accuracy      : {result.final_test_acc:.2f}%")
        print(f"Artifacts Saved To       : {base_exp_cfg.pso.output_dir}/search_result.json")
        print("=" * 72)
        return 0

    # Multi-seed path: isolate per-seed outputs in `<output_dir>/seed_<seed>/` and aggregate stats
    root_out_dir = Path(args.output_dir)
    root_out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = root_out_dir / "multi_seed_summary.json"
    resume_multi_root = (
        inspected_resume.source_path
        if (
            resume_active
            and inspected_resume is not None
            and inspected_resume.is_multi_seed
        )
        else None
    )
    existing_records_by_seed = (
        dict(inspected_resume.existing_records_by_seed)
        if inspected_resume is not None
        else {}
    )

    shared_llm_client = (
        None
        if use_mock_llm
        else build_llm_client(base_exp_cfg.llm, use_mock=False, seed=seeds[0])
    )
    run_records: List[Dict[str, Any]] = []

    # Persist initial multi-seed plan metadata upfront so even a Run-1 interruption is resumable
    if not summary_path.is_file():
        init_summary = build_multi_seed_summary_payload(
            base_cfg=base_exp_cfg,
            proxy_display_name=proxy_evaluator.name,
            planned_seeds=seeds,
            run_records=[],
            use_mock_llm=use_mock_llm,
        )
        _atomic_write_json(summary_path, init_summary)

    for run_idx, run_seed in enumerate(seeds, start=1):
        benchmark_evaluator.reset_query_archive()
        if base_exp_cfg.proxy.deterministic_eval_seed is None:
            proxy_evaluator.clear_cache()

        seed_out_dir = root_out_dir / f"seed_{run_seed}"
        run_pso_cfg = dataclasses.replace(
            base_pso_cfg,
            seed=run_seed,
            output_dir=str(seed_out_dir),
        )
        run_exp_cfg = dataclasses.replace(base_exp_cfg, pso=run_pso_cfg)

        seed_resume_dir: Optional[Path] = None
        if resume_active:
            if resume_multi_root is not None and has_resumable_artifact(
                resume_multi_root / f"seed_{run_seed}"
            ):
                seed_resume_dir = resume_multi_root / f"seed_{run_seed}"
            elif has_resumable_artifact(seed_out_dir):
                seed_resume_dir = seed_out_dir

        if seed_resume_dir is not None:
            completed_pair = _try_load_completed_terminal_seed(
                seed_source_dir=seed_resume_dir,
                seed_out_dir=seed_out_dir,
                run_exp_cfg=run_exp_cfg,
                existing_rec=existing_records_by_seed.get(run_seed),
            )
            if completed_pair is not None:
                result, run_elapsed = completed_pair
                logger.info(
                    "========== [Run %d/%d | seed=%d] Already completed (%s) | val=%.2f%% | test=%.2f%% ==========",
                    run_idx,
                    len(seeds),
                    run_seed,
                    result.stop_reason,
                    result.best_val_acc,
                    result.final_test_acc,
                )
            else:
                run_llm_client = (
                    build_llm_client(run_exp_cfg.llm, use_mock=True, seed=run_seed)
                    if use_mock_llm
                    else shared_llm_client
                )
                assert run_llm_client is not None
                logger.info(
                    "========== [Run %d/%d | seed=%d] Resuming -> %s ==========",
                    run_idx,
                    len(seeds),
                    run_seed,
                    seed_out_dir,
                )
                optimizer = LLMPSONASOptimizer(
                    cfg=run_exp_cfg,
                    proxy_evaluator=proxy_evaluator,
                    benchmark_evaluator=benchmark_evaluator,
                    llm_client=run_llm_client,
                )
                result = optimizer.run(resume=True, resume_from=seed_resume_dir)
                run_elapsed = round(optimizer.cumulative_elapsed_sec, 3)
        else:
            run_llm_client = (
                build_llm_client(run_exp_cfg.llm, use_mock=True, seed=run_seed)
                if use_mock_llm
                else shared_llm_client
            )
            assert run_llm_client is not None
            logger.info(
                "========== [Run %d/%d | seed=%d] Output -> %s ==========",
                run_idx,
                len(seeds),
                run_seed,
                seed_out_dir,
            )
            t0 = time.monotonic()
            optimizer = LLMPSONASOptimizer(
                cfg=run_exp_cfg,
                proxy_evaluator=proxy_evaluator,
                benchmark_evaluator=benchmark_evaluator,
                llm_client=run_llm_client,
            )
            result = optimizer.run(resume=False)
            run_elapsed = round(time.monotonic() - t0, 3)

        run_records.append(
            {
                "run_index": run_idx,
                "seed": run_seed,
                "best_arch": result.best_arch,
                "best_val_acc": result.best_val_acc,
                "final_test_acc": result.final_test_acc,
                "total_iterations_run": result.total_iterations_run,
                "total_unique_true_queries": result.total_unique_true_queries,
                "stop_reason": result.stop_reason,
                "elapsed_sec": run_elapsed,
                "output_dir": str(seed_out_dir),
            }
        )

        # Persist running multi-seed summary after each completed seed
        summary_payload = build_multi_seed_summary_payload(
            base_cfg=base_exp_cfg,
            proxy_display_name=proxy_evaluator.name,
            planned_seeds=seeds,
            run_records=run_records,
            use_mock_llm=use_mock_llm,
        )
        _atomic_write_json(summary_path, summary_payload)

    final_summary = build_multi_seed_summary_payload(
        base_cfg=base_exp_cfg,
        proxy_display_name=proxy_evaluator.name,
        planned_seeds=seeds,
        run_records=run_records,
        use_mock_llm=use_mock_llm,
    )
    stats = final_summary["statistics"]
    best_val_run = final_summary["best_run_by_val"]

    print("\n" + "=" * 80)
    print(f"LLM-PSO-NAS Multi-Seed Experiment Summary ({len(run_records)} Runs)")
    print("=" * 80)
    print(f"Dataset                  : {base_exp_cfg.benchmark.dataset}")
    print(f"Model                    : {base_exp_cfg.llm.model}")
    print(f"Proxy Metric             : {proxy_evaluator.name}")
    print(f"Seeds                    : {seeds}")
    print("-" * 80)
    for rec in run_records:
        print(
            f"Run {rec['run_index']:>2d} | seed={rec['seed']:<8d} | "
            f"val={rec['best_val_acc']:6.2f}% | test={rec['final_test_acc']:6.2f}% | "
            f"queries={rec['total_unique_true_queries']:<4d} | "
            f"iters={rec['total_iterations_run']:<2d} | {rec['elapsed_sec']:.1f}s"
        )
    print("-" * 80)
    print(
        f"Validation Accuracy (%)  : {stats['val_acc_mean']:.2f} ± {stats['val_acc_std']:.2f} "
        f"(min={stats['val_acc_min']:.2f}, max={stats['val_acc_max']:.2f})"
    )
    print(
        f"Final Test Accuracy (%)  : {stats['test_acc_mean']:.2f} ± {stats['test_acc_std']:.2f} "
        f"(min={stats['test_acc_min']:.2f}, max={stats['test_acc_max']:.2f})"
    )
    print(
        f"Unique True Val Queries  : {stats['unique_queries_mean']:.1f} ± {stats['unique_queries_std']:.1f}"
    )
    print(f"Iterations Completed     : {stats['iterations_mean']:.1f}")
    print(
        f"Best Seed (by Val Acc)   : seed={best_val_run['seed']} | "
        f"val={best_val_run['best_val_acc']:.2f}% | test={best_val_run['final_test_acc']:.2f}%"
    )
    print(f"Best Architecture        : {best_val_run['best_arch']}")
    print(f"Summary Saved To         : {summary_path}")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
