"""Configuration dataclasses for LLM-assisted PSO NAS."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from typing import Any, Dict, Literal, Optional


SOCIAL_MAX_PER_GROUP = 64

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


def _read_dotenv_vars(dotenv_path: str = ".env") -> dict[str, str]:
    """Read key-value pairs from a local `.env` file if present (zero external dependency)."""
    vals: dict[str, str] = {}
    if not os.path.isfile(dotenv_path):
        return vals
    try:
        with open(dotenv_path, "r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :].strip()
                if "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                    val = val[1:-1]
                if key and val:
                    vals[key] = val
    except OSError:
        pass
    return vals


def resolve_llm_api_key(
    model: str = "deepseek-v4.1-flash",
    explicit_key: Optional[str] = None,
    dotenv_path: str = ".env",
) -> Optional[str]:
    """Resolve API key from explicit value, environment variables, or `.env`.

    For `deepseek*` models, prefers `LLM_API_KEY` -> `DEEPSEEK_API_KEY` -> `OPENAI_API_KEY`
    so environments with separate DeepSeek and OpenAI tokens pick the DeepSeek token automatically.
    """
    if explicit_key:
        return explicit_key
    dotenv_vars = _read_dotenv_vars(dotenv_path=dotenv_path)

    def _lookup(var_name: str) -> Optional[str]:
        return os.environ.get(var_name) or dotenv_vars.get(var_name)

    if "deepseek" in (model or "").lower():
        order = ("LLM_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY")
    else:
        order = ("LLM_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY")

    for name in order:
        found = _lookup(name)
        if found:
            return found
    return None


@dataclass
class LLMConfig:
    """Configuration for OpenAI-compatible and DeepSeek reasoning/chat LLMs."""

    model: str = "deepseek-flash"
    # model: str = "deepseek-v4.1-flash"
    api_base: str = "https://api.deepseek.com"
#   api_base: str = "https://token0001.com/v1"

    api_key: Optional[str] = None
    # Thinking / reasoning effort setting ("low", "medium", "high", "minimal", or None/"none" to disable)
    reasoning_effort: Optional[str] = "None"
    # Explicit DeepSeek V4 thinking toggle:
    #   None  -> auto (enabled if reasoning_effort is set, disabled if reasoning_effort is None/"none")
    #   True  -> send `thinking: {"type": "enabled"}`
    #   False -> send `thinking: {"type": "disabled"}` (non-thinking fast chat mode)
    thinking: Optional[bool] = None
    # Endpoint style: "chat_completions" (/v1/chat/completions) or "responses" (/v1/responses)
    api_mode: Literal["chat_completions", "responses"] = "chat_completions"
    timeout: float = 100.0
    max_retries: int = 3
    retry_backoff: float = 2.0
    max_completion_tokens: Optional[int] = None
    # Note: many reasoning models disallow temperature when thinking/reasoning_effort is active.
    # Leave None by default; set explicitly only if supported by your endpoint/mode.
    temperature: Optional[float] = None

    def __post_init__(self) -> None:
        if self.api_key in (None, "", "***REDACTED***"):
            self.api_key = resolve_llm_api_key(model=self.model)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LLMConfig":
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        if filtered.get("api_key") in ("", "***REDACTED***"):
            filtered["api_key"] = None
        return cls(**filtered)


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

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProxyConfig":
        valid_keys = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid_keys})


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

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BenchmarkConfig":
        valid_keys = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid_keys})


@dataclass
class PSOConfig:
    """Configuration for the LLM-assisted PSO algorithm."""

    num_particles: int = 10
    llm_batch_size: int = 2
    max_iters: int = 20
    # Early stopping with k-round warmup (first warmup_iters rounds are excluded from patience counting)
    enable_early_stopping: bool = True
    warmup_iters: int = 12
    early_stop_patience: int = 3
    early_stop_min_delta: float = 1e-6
    # Total budget of unique true performance queries across init + search (default: 100; None/<=0 = unlimited).
    # Early stopping spends any remaining finite budget before final testing.
    max_true_queries: Optional[int] = 100
    # Quota-based Top-K true validation queries per iteration (None/<=0 = query all unqueried candidates each round).
    # Default 6 pairs with 10 initial particles + 15 search rounds (10 + 15 * 6 = 100 queries).
    queries_per_iter: Optional[int] = 6
    # Weight in [0, 1] balancing structural Hamming diversity vs proxy rank during per-iteration Top-K selection.
    query_diversity_weight: float = 0.4
    # Per-edge mutation probability when deduplicating an already-evaluated (or self-colliding) encoding
    dedup_mutation_prob: float = 1.0 / 6.0
    # Native tool-calling round limits for batch proposals and targeted retry / duplicate repair
    propose_max_tool_rounds: int = 8
    repair_extra_tool_rounds: int = 3
    # Local neighborhood-smoothed validation model selection parameters (Step 4 final architecture selection)
    enable_neighborhood_selection: bool = True
    selection_val_margin: float = 0.45
    selection_self_weight: float = 0.6
    selection_neighborhood_radius: int = 1
    selection_neighborhood_top_k: int = 3
    # "per_batch": update gbest immediately when evaluated; "per_iteration": update at round end
    gbest_update_mode: Literal["per_batch", "per_iteration"] = "per_batch"
    # Avoid sampling completely disconnected (Node 0 -/-> Node 3) cells during random init
    avoid_disconnected: bool = False
    # Whether to explicitly state in the prompt that the search space is NAS-Bench-201 (False by default)
    show_nasbench201: bool = False
    seed: int = 42
    output_dir: str = "outputs"
    # Per-particle cap for each of the two validation groups. Zero disables retrieval and repair.
    social_max_per_group: int = 4
    crowding_radius: int = 1
    crowding_capacity: int = 3

    def __post_init__(self) -> None:
        if self.max_true_queries is not None and self.max_true_queries <= 0:
            self.max_true_queries = None
        if self.queries_per_iter is not None and self.queries_per_iter <= 0:
            self.queries_per_iter = None
        if not (0.0 <= self.query_diversity_weight <= 1.0):
            raise ValueError(
                f"query_diversity_weight must be in [0, 1], got {self.query_diversity_weight}"
            )
        if not (0.0 < self.dedup_mutation_prob <= 1.0):
            raise ValueError(
                f"dedup_mutation_prob must be in (0, 1], got {self.dedup_mutation_prob}"
            )
        if type(self.propose_max_tool_rounds) is not int or self.propose_max_tool_rounds < 1:
            raise ValueError("propose_max_tool_rounds must be an integer >= 1")
        if type(self.repair_extra_tool_rounds) is not int or self.repair_extra_tool_rounds < 0:
            raise ValueError("repair_extra_tool_rounds must be a nonnegative integer")
        if self.selection_val_margin < 0.0:
            raise ValueError(
                f"selection_val_margin must be >= 0.0, got {self.selection_val_margin}"
            )
        if not (0.0 < self.selection_self_weight <= 1.0):
            raise ValueError(
                f"selection_self_weight must be in (0, 1], got {self.selection_self_weight}"
            )
        if (
            type(self.selection_neighborhood_radius) is not int
            or not 1 <= self.selection_neighborhood_radius <= 5
        ):
            raise ValueError("selection_neighborhood_radius must be an integer in [1, 5]")
        if type(self.selection_neighborhood_top_k) is not int or self.selection_neighborhood_top_k < 1:
            raise ValueError("selection_neighborhood_top_k must be an integer >= 1")
        if type(self.crowding_radius) is not int or not 0 <= self.crowding_radius < 6:
            raise ValueError("crowding_radius must be an integer in [0, 5]")
        if type(self.crowding_capacity) is not int or self.crowding_capacity < 0:
            raise ValueError("crowding_capacity must be a nonnegative integer")
        if (type(self.social_max_per_group) is not int
                or not 0 <= self.social_max_per_group <= SOCIAL_MAX_PER_GROUP):
            raise ValueError(f"social_max_per_group must be an integer in [0, {SOCIAL_MAX_PER_GROUP}]")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PSOConfig":
        valid_keys = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid_keys})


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

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentConfig":
        return cls(
            llm=LLMConfig.from_dict(data.get("llm", {})),
            proxy=ProxyConfig.from_dict(data.get("proxy", {})),
            benchmark=BenchmarkConfig.from_dict(data.get("benchmark", {})),
            pso=PSOConfig.from_dict(data.get("pso", {})),
        )
