"""CLI entry point for running the LLM-assisted PSO NAS baseline on NAS-Bench-201."""

from __future__ import annotations

import argparse
import logging
import sys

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
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for logs/results")

    # Dry-run convenience flag
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run offline dry-run using MockLLMClient and MockNASBench201Evaluator",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)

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

    pso_cfg = PSOConfig(
        num_particles=args.num_particles,
        llm_batch_size=args.llm_batch_size,
        max_iters=args.max_iters,
        enable_early_stopping=not args.no_early_stop,
        warmup_iters=args.warmup_iters,
        early_stop_patience=args.patience,
        max_true_queries=args.max_true_queries,
        gbest_update_mode=args.gbest_update_mode,
        seed=args.seed,
        output_dir=args.output_dir,
    )

    exp_cfg = ExperimentConfig(
        llm=llm_cfg,
        proxy=proxy_cfg,
        benchmark=bench_cfg,
        pso=pso_cfg,
    )

    proxy_evaluator = build_proxy_evaluator(
        proxy_name=exp_cfg.proxy.proxy_name,
        resolution=exp_cfg.input_resolution,
        num_classes=exp_cfg.num_classes,
        init_channels=exp_cfg.proxy.init_channels,
        num_stack_cells=exp_cfg.proxy.num_stack_cells,
        mixup_gamma=exp_cfg.proxy.mixup_gamma,
        batch_size=exp_cfg.proxy.batch_size,
        repeat=exp_cfg.proxy.repeat,
        device=exp_cfg.proxy.device,
        use_cache=exp_cfg.proxy.use_cache,
        deterministic_eval_seed=exp_cfg.proxy.deterministic_eval_seed,
        perturbation_norm=exp_cfg.proxy.perturbation_norm,
        disconnected_score=exp_cfg.proxy.disconnected_score,
    )

    benchmark_evaluator = build_benchmark_evaluator(exp_cfg.benchmark)
    llm_client = build_llm_client(exp_cfg.llm, use_mock=args.mock, seed=exp_cfg.pso.seed)

    optimizer = LLMPSONASOptimizer(
        cfg=exp_cfg,
        proxy_evaluator=proxy_evaluator,
        benchmark_evaluator=benchmark_evaluator,
        llm_client=llm_client,
    )
    result = optimizer.run()

    print("\n" + "=" * 72)
    print("LLM-PSO-NAS Search Completed")
    print("=" * 72)
    print(f"Dataset                  : {exp_cfg.benchmark.dataset}")
    print(f"Proxy Metric             : {proxy_evaluator.name}")
    print(f"Iterations Completed     : {result.total_iterations_run}")
    print(f"Stop Reason              : {result.stop_reason}")
    print(f"Unique True Val Queries  : {result.total_unique_true_queries}")
    print(f"Best Architecture        : {result.best_arch}")
    print(f"Best Validation Accuracy : {result.best_val_acc:.2f}%")
    print(f"Final Test Accuracy      : {result.final_test_acc:.2f}%")
    print(f"Artifacts Saved To       : {exp_cfg.pso.output_dir}/search_result.json")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
