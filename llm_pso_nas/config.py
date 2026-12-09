"""Configuration dataclasses for LLM-assisted PSO NAS."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal, Optional


DATASET_NUM_CLASSES = {
    "cifar10": 10,
    "cifar10-valid": 10,
    "cifar100": 100,
    "ImageNet16-120": 120,
}

DATASET_DEFAULT_RESOLUTION = {
    "cifar10": 32,
    "cifar10-valid": 32,
    "cifar100": 32,
    "ImageNet16-120": 16,
}


@dataclass
class LLMConfig:
    """Configuration for the OpenAI-compatible reasoning LLM."""

    model: str = "gpt-6.1-sol"
    api_base: str = "https://token0001.com/v1"
    api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("OPENAI_API_KEY")
        or os.environ.get("LLM_API_KEY")
    )
    # Thinking / reasoning effort setting ("low" as required)
    reasoning_effort: Optional[str] = "low"
    # Endpoint style: "chat_completions" (/v1/chat/completions) or "responses" (/v1/responses)
    api_mode: Literal["chat_completions", "responses"] = "chat_completions"
    timeout: float = 180.0
    max_retries: int = 3
    retry_backoff: float = 2.0
    max_completion_tokens: Optional[int] = None
    # Note: many reasoning models disallow temperature when reasoning_effort is set.
    # Leave None by default; set explicitly only if supported by your endpoint.
    temperature: Optional[float] = None


@dataclass
class ProxyConfig:
    """Configuration for zero-cost proxy evaluation (default: Zen-Score)."""

    proxy_name: str = "zenscore"
    # Zen-Score parameters matching Lin et al. (ICCV 2021) & official compute_zen_score.py
    mixup_gamma: float = 1e-2
    batch_size: int = 32
    repeat: int = 8
    resolution: Optional[int] = None  # Auto-inferred from dataset if None (32 or 16)
    init_channels: int = 16
    num_stack_cells: int = 5
    device: str = "auto"  # "auto", "cuda", "mps", or "cpu"
    use_cache: bool = True
    deterministic_eval_seed: Optional[int] = 42
    # "l1" matches official ZenNAS compute_zen_score.py; "l2" matches paper Eq. (6) Frobenius norm
    perturbation_norm: Literal["l1", "l2"] = "l1"
    # Fallback score assigned to disconnected architectures (where output is constant 0)
    disconnected_score: float = -1e9


@dataclass
class BenchmarkConfig:
    """Configuration for NAS-Bench-201 / NATS-Bench true performance oracle."""

    # "auto", "nasbench201", "nats_bench", "pkl_cache", "json_table", or "mock"
    backend: Literal["auto", "nasbench201", "nats_bench", "pkl_cache", "json_table", "mock"] = "auto"
    benchmark_path: Optional[str] = field(
        default_factory=lambda: os.environ.get("NASBENCH201_PATH")
    )
    # Target dataset: "cifar10" (queries cifar10-valid for validation, cifar10 ori-test for final test),
    # "cifar100", or "ImageNet16-120"
    dataset: Literal["cifar10", "cifar10-valid", "cifar100", "ImageNet16-120"] = "cifar10"
    hp: str = "200"  # Training epochs in NAS-Bench-201: "12" or "200"
    # False -> mean accuracy across all seeds (deterministic, standard for reproducible baselines)
    # True  -> sample random seed during validation queries (noisy oracle)
    random_seed_during_search: bool = False


@dataclass
class PSOConfig:
    """Configuration for the LLM-assisted PSO algorithm."""

    num_particles: int = 20
    llm_batch_size: int = 5
    max_iters: int = 15
    # Early stopping with k-round warmup (first warmup_iters rounds are excluded from patience counting)
    enable_early_stopping: bool = True
    warmup_iters: int = 10
    early_stop_patience: int = 3
    early_stop_min_delta: float = 1e-6
    # Optional budget cap on total true performance queries (None = unlimited within max_iters)
    max_true_queries: Optional[int] = None
    # "per_batch": update gbest immediately after each mini-batch (asynchronous PSO)
    # "per_iteration": update gbest after all mini-batches in the current round finish (synchronous PSO)
    gbest_update_mode: Literal["per_batch", "per_iteration"] = "per_batch"
    # Avoid sampling completely disconnected (Node 0 -/-> Node 3) cells during random init/mutation
    avoid_disconnected: bool = False
    seed: int = 42
    output_dir: str = "outputs"


@dataclass
class ExperimentConfig:
    """Top-level configuration aggregating all sub-configs."""

    llm: LLMConfig = field(default_factory=LLMConfig)
    proxy: ProxyConfig = field(default_factory=ProxyConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    pso: PSOConfig = field(default_factory=PSOConfig)

    @property
    def num_classes(self) -> int:
        return DATASET_NUM_CLASSES[self.benchmark.dataset]

    @property
    def input_resolution(self) -> int:
        if self.proxy.resolution is not None:
            return self.proxy.resolution
        return DATASET_DEFAULT_RESOLUTION[self.benchmark.dataset]
