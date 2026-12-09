"""CLI entry point for running the LLM-assisted PSO NAS baseline on NAS-Bench-201."""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

from llm_pso_nas.benchmark import build_benchmark_evaluator
from llm_pso_nas.config import (
    BenchmarkConfig,
    ExperimentConfig,
    LLMConfig,
    PSOConfig,
    ProxyConfig,
)
from llm_pso_nas.llm import build_llm_client
from llm_pso_nas.optimizer import LLMPSONASOptimizer
from llm_pso_nas.proxies import ProxyRegistry, build_proxy_evaluator


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LLM-assisted PSO Neural Architecture Search on NAS-Bench-201 with Zen-Score"
    )

    # LLM parameters
    parser.add_argument(
        "--model",
        type=str,
        default="deepseek-v4.1-flash",
        help="LLM model name (default: deepseek-v4.1-flash)",
    )
    parser.add_argument(
        "--api-base",
        type=str,
        default="https://token0001.com/v1",
        help="OpenAI-compatible API base URL",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="LLM API key (defaults to LLM_API_KEY / DEEPSEEK_API_KEY / OPENAI_API_KEY or .env)",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default="low",
        choices=["low", "medium", "high", "minimal", "none"],
        help="Thinking/reasoning effort strength (default: low; pass 'none' to disable thinking)",
    )
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="Explicitly disable thinking mode (for DeepSeek V4 sends thinking={'type': 'disabled'})",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional max output tokens override (defaults to 8192 for DeepSeek models)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional sampling temperature",
    )
    parser.add_argument(
        "--api-mode",
        type=str,
        default="chat_completions",
        choices=["chat_completions", "responses"],
        help="OpenAI endpoint mode (/v1/chat/completions or /v1/responses)",
    )

    # Benchmark parameters
    parser.add_argument(
        "--benchmark-path",
        type=str,
        default=None,
        help="Path to NAS-Bench-201 .acc_cache.pkl / .pth / NATS-tss directory / .json table",
    )
    parser.add_argument(
        "--benchmark-backend",
        type=str,
        default="auto",
        choices=["auto", "nasbench201", "nats_bench", "pkl_cache", "json_table", "mock"],
        help="Benchmark lookup backend",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="cifar10",
        choices=["cifar10", "cifar10-valid", "cifar100", "ImageNet16-120"],
        help="Target NAS-Bench-201 dataset",
    )

    # Proxy parameters
    parser.add_argument(
        "--proxy",
        type=str,
        default="zenscore",
        choices=ProxyRegistry.available_proxies(),
        help="Zero-cost proxy metric name (default: zenscore)",
    )
    parser.add_argument("--zen-batch-size", type=int, default=32, help="Zen-Score mini-batch size")
    parser.add_argument("--zen-repeat", type=int, default=8, help="Zen-Score Monte Carlo repeats")
    parser.add_argument("--zen-gamma", type=float, default=1e-2, help="Zen-Score perturbation alpha")
    parser.add_argument("--device", type=str, default="auto", help="PyTorch device (auto/cuda/mps/cpu)")

    # PSO & early stopping parameters
    parser.add_argument("--num-particles", type=int, default=12, help="Swarm population size N")
    parser.add_argument("--llm-batch-size", type=int, default=4, help="Mini-batch size sent to LLM")
    parser.add_argument("--max-iters", type=int, default=30, help="Maximum PSO iterations")
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=5,
        help="Warmup iterations k excluded from early-stopping patience count",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=8,
        help="Early-stopping patience rounds after warmup",
    )
    parser.add_argument(
        "--no-early-stop",
        action="store_true",
        help="Disable early stopping",
    )
    parser.add_argument(
        "--max-true-queries",
        type=int,
        default=None,
        help="Optional cap on total unique true validation queries",
    )
    parser.add_argument(
        "--gbest-update-mode",
        type=str,
        default="per_batch",
        choices=["per_batch", "per_iteration"],
        help="When to update gbest across mini-batches within an iteration",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed (default: 42)")
    parser.add_argument(
        "--num-runs",
        "--runs",
        dest="num_runs",
        type=int,
        default=1,
        help="Number of consecutive runs using seeds [seed, seed+1, ..., seed+num_runs-1] (default: 1)",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        nargs="+",
        default=None,
        help="Explicit list/range of seeds (e.g. `--seeds 42,43,44` or `--seeds 42 43 44` or `--seeds 42-46`)",
    )
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for logs/results")

    # Dry-run convenience flag
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run offline dry-run using MockLLMClient and MockNASBench201Evaluator",
    )

    return parser.parse_args(argv)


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
) -> Dict[str, Any]:
    """Build aggregated statistics and per-seed records for multi-seed experiments."""
    val_accs = [float(r["best_val_acc"]) for r in run_records]
    test_accs = [float(r["final_test_acc"]) for r in run_records]
    queries = [int(r["total_unique_true_queries"]) for r in run_records]
    iters = [int(r["total_iterations_run"]) for r in run_records]
    elapsed = [float(r["elapsed_sec"]) for r in run_records]

    n = len(run_records)
    val_std = statistics.stdev(val_accs) if n >= 2 else 0.0
    test_std = statistics.stdev(test_accs) if n >= 2 else 0.0
    q_std = statistics.stdev(queries) if n >= 2 else 0.0

    best_by_val = max(run_records, key=lambda r: (r["best_val_acc"], r["final_test_acc"]))
    best_by_test = max(run_records, key=lambda r: (r["final_test_acc"], r["best_val_acc"]))

    cfg_dict = dataclasses.asdict(base_cfg)
    if cfg_dict["llm"].get("api_key"):
        cfg_dict["llm"]["api_key"] = "***REDACTED***"

    return {
        "dataset": base_cfg.benchmark.dataset,
        "model": base_cfg.llm.model,
        "proxy_metric": proxy_display_name,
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


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("llm_pso_nas")
    args = parse_args(argv)

    if args.seeds and args.num_runs != 1:
        logger.warning("Both `--seeds` and `--num-runs` were provided; using explicit `--seeds`.")
    seeds = resolve_seed_list(
        base_seed=args.seed,
        num_runs=args.num_runs,
        seed_tokens=args.seeds,
    )

    thinking_flag: bool | None = False if args.no_thinking else None
    effort_val: str | None = None if args.reasoning_effort == "none" else args.reasoning_effort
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

    bench_backend = "mock" if args.mock else args.benchmark_backend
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
        gbest_update_mode=args.gbest_update_mode,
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

    # Single-seed path (preserves flat `<output_dir>/search_result.json` layout)
    if len(seeds) == 1:
        llm_client = build_llm_client(base_exp_cfg.llm, use_mock=args.mock, seed=seeds[0])
        optimizer = LLMPSONASOptimizer(
            cfg=base_exp_cfg,
            proxy_evaluator=proxy_evaluator,
            benchmark_evaluator=benchmark_evaluator,
            llm_client=llm_client,
        )
        result = optimizer.run()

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

    shared_llm_client = (
        None
        if args.mock
        else build_llm_client(base_exp_cfg.llm, use_mock=False, seed=seeds[0])
    )
    run_records: List[Dict[str, Any]] = []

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
        run_llm_client = (
            build_llm_client(run_exp_cfg.llm, use_mock=True, seed=run_seed)
            if args.mock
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
        result = optimizer.run()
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
        )
        summary_path.write_text(
            json.dumps(summary_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    final_summary = build_multi_seed_summary_payload(
        base_cfg=base_exp_cfg,
        proxy_display_name=proxy_evaluator.name,
        planned_seeds=seeds,
        run_records=run_records,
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
