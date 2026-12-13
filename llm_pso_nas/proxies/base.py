"""Abstract interface and registry for zero-cost / surrogate NAS proxy metrics.

To add a new proxy metric (e.g., SynFlow, ZiCo, NASWOT, GradNorm):
1. Subclass `BaseProxyEvaluator`.
2. Decorate with `@register_proxy("your_proxy_name")`.
3. Implement `_compute_score(self, arch_str: str) -> float`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Sequence, Type

from ..search_space.nasbench201 import normalize_arch_str


class BaseProxyEvaluator(ABC):
    """Unified base class for NAS proxy metrics with caching and direction awareness."""

    # Increment when the metric changes so resumed searches never mix score scales.
    score_version = 1

    def __init__(self, use_cache: bool = True) -> None:
        self.use_cache = use_cache
        self._cache: Dict[str, float] = {}
        self.num_evaluations: int = 0

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable metric name used in prompts and logs (e.g., 'Zen-Score')."""

    @property
    def higher_is_better(self) -> bool:
        """Return True if a larger metric value indicates better architecture quality."""
        return True

    @abstractmethod
    def _compute_score(self, arch_str: str) -> float:
        """Compute raw proxy score for a normalized NAS-Bench-201 architecture string."""

    def evaluate(self, arch_str: str) -> float:
        """Evaluate proxy score for `arch_str` with optional memoization."""
        norm_arch = normalize_arch_str(arch_str)
        if self.use_cache and norm_arch in self._cache:
            return self._cache[norm_arch]
        score = float(self._compute_score(norm_arch))
        self.num_evaluations += 1
        if self.use_cache:
            self._cache[norm_arch] = score
        return score

    def evaluate_batch(self, arch_list: Sequence[str]) -> List[float]:
        """Evaluate proxy scores for a batch of architectures."""
        return [self.evaluate(arch) for arch in arch_list]

    def is_better(self, candidate_score: float, reference_score: float) -> bool:
        """Return True if `candidate_score` is strictly better than `reference_score`."""
        if self.higher_is_better:
            return candidate_score > reference_score
        return candidate_score < reference_score

    def clear_cache(self) -> None:
        self._cache.clear()


class ProxyRegistry:
    """Global registry mapping proxy names to `BaseProxyEvaluator` subclasses."""

    _registry: Dict[str, Type[BaseProxyEvaluator]] = {}

    @classmethod
    def register(cls, key: str) -> Callable[[Type[BaseProxyEvaluator]], Type[BaseProxyEvaluator]]:
        norm_key = key.strip().lower()

        def decorator( proxy_cls: Type[BaseProxyEvaluator]) -> Type[BaseProxyEvaluator]:
            cls._registry[norm_key] = proxy_cls
            return proxy_cls

        return decorator

    @classmethod
    def get(cls, key: str) -> Type[BaseProxyEvaluator]:
        norm_key = key.strip().lower()
        if norm_key not in cls._registry:
            available = ", ".join(sorted(cls._registry.keys()))
            raise KeyError(
                f"Unknown proxy evaluator '{key}'. Available proxies: [{available}]"
            )
        return cls._registry[norm_key]

    @classmethod
    def available_proxies(cls) -> List[str]:
        return sorted(cls._registry.keys())


register_proxy = ProxyRegistry.register


def build_proxy_evaluator(
    proxy_name: str,
    **kwargs,
) -> BaseProxyEvaluator:
    """Instantiate a registered proxy evaluator by name."""
    proxy_cls = ProxyRegistry.get(proxy_name)
    return proxy_cls(**kwargs)
