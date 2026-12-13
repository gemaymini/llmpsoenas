"""Zen-Score zero-cost proxy evaluator for NAS-Bench-201.

Reference:
    Ming Lin et al., "Zen-NAS: A Zero-Shot NAS for High-Performance Deep Image
    Recognition", ICCV 2021 (arXiv:2102.01063).
    Official implementation: `ZeroShotProxy/compute_zen_score.py` in ZenNAS.
"""

from __future__ import annotations

import contextlib
import math
from typing import Iterator, Literal, Optional

from ..search_space.nasbench201 import (
    EDGES,
    arch_str_to_ops,
    get_active_edges,
    has_active_path,
    ops_to_arch_str,
)
from .base import BaseProxyEvaluator, register_proxy


def _resolve_torch_device(device_spec: str):
    import torch

    if device_spec != "auto":
        return torch.device(device_spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@contextlib.contextmanager
def _isolated_torch_seed(seed: Optional[int], device) -> Iterator[None]:
    """Run block under an isolated deterministic PyTorch RNG state if `seed` is given."""
    import torch

    if seed is None:
        yield
        return

    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def network_weight_gaussian_init(net) -> None:
    """Standard normal N(0, 1) weight initialization matching Zen-NAS Algorithm 1."""
    import torch
    import torch.nn as nn

    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                if isinstance(m, nn.BatchNorm2d) and m.track_running_stats:
                    m.running_mean.zero_()
                    m.running_var.fill_(1.0)
                    if m.num_batches_tracked is not None:
                        m.num_batches_tracked.zero_()
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


def _normalize_parallel_paths(model, ops: tuple[str, ...]) -> None:
    """Average parallel BN-free inputs at each merge in the proxy model only."""
    from ..search_space.network import InferCell

    # Normal cells preserve channels and resolution, so both skip and pool
    # bypass BN. Identical skip signals add coherently: divide by k, not sqrt(k).
    incoming: dict[int, list[int]] = {}
    for index, ((_, dst), op) in enumerate(zip(EDGES, ops)):
        if op in ("skip_connect", "avg_pool_3x3"):
            incoming.setdefault(dst, []).append(index)
    for indices in incoming.values():
        if len(indices) < 2:
            continue
        for cell in model.cells:
            if isinstance(cell, InferCell):
                for index in indices:
                    cell.layers[index].register_forward_hook(
                        lambda module, args, out, count=len(indices): out / count
                    )


@register_proxy("zenscore")
class ZenScoreEvaluator(BaseProxyEvaluator):
    """Zen-Score on active NAS-Bench-201 paths with normalized BN-free merges."""

    score_version = 2

    def __init__(
        self,
        resolution: int = 32,
        num_classes: int = 10,
        init_channels: int = 16,
        num_stack_cells: int = 5,
        mixup_gamma: float = 1e-2,
        batch_size: int = 32,
        repeat: int = 8,
        device: str = "auto",
        use_cache: bool = True,
        deterministic_eval_seed: Optional[int] = 42,
        perturbation_norm: Literal["l1", "l2"] = "l1",
        disconnected_score: float = -1e9,
        **_: object,
    ) -> None:
        super().__init__(use_cache=use_cache)
        self.resolution = resolution
        self.num_classes = num_classes
        self.init_channels = init_channels
        self.num_stack_cells = num_stack_cells
        self.mixup_gamma = mixup_gamma
        self.batch_size = batch_size
        self.repeat = max(1, repeat)
        self.device_spec = device
        self.deterministic_eval_seed = deterministic_eval_seed
        self.perturbation_norm = perturbation_norm
        self.disconnected_score = disconnected_score

    @property
    def name(self) -> str:
        return "Zen-Score"

    @property
    def higher_is_better(self) -> bool:
        return True

    def _compute_score(self, arch_str: str) -> float:
        # Disconnected DAG cells produce identically zero feature maps (Delta == 0 -> log(0) = -inf)
        active = set(get_active_edges(arch_str))
        if not active:
            return self.disconnected_score
        # Prune before construction so dead BNs contribute neither running variance
        # nor changes to the random weights and inputs of the active subnetwork.
        ops = tuple(
            op if edge in active else "none"
            for edge, op in zip(EDGES, arch_str_to_ops(arch_str))
        )

        import torch
        import torch.nn as nn

        from ..search_space.network import build_nasbench201_network

        device = _resolve_torch_device(self.device_spec)

        with _isolated_torch_seed(self.deterministic_eval_seed, device):
            model = build_nasbench201_network(
                arch_str=ops_to_arch_str(ops),
                C=self.init_channels,
                N=self.num_stack_cells,
                num_classes=self.num_classes,
            ).to(device)
            _normalize_parallel_paths(model, ops)
            # Only active cell BNs and the fixed stem, reduction and final BNs remain.
            active_bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
            model.train()

            scores: list[float] = []
            with torch.no_grad():
                for _ in range(self.repeat):
                    network_weight_gaussian_init(model)

                    x = torch.randn(
                        size=(self.batch_size, 3, self.resolution, self.resolution),
                        dtype=torch.float32,
                        device=device,
                    )
                    eps = torch.randn(
                        size=(self.batch_size, 3, self.resolution, self.resolution),
                        dtype=torch.float32,
                        device=device,
                    )
                    mixup_x = x + self.mixup_gamma * eps

                    out = model.forward_pre_GAP(x)
                    mixup_out = model.forward_pre_GAP(mixup_x)
                    diff = out - mixup_out

                    if self.perturbation_norm == "l1":
                        # Official ZenNAS `ZeroShotProxy/compute_zen_score.py` formulation
                        delta = torch.mean(torch.sum(torch.abs(diff), dim=[1, 2, 3]))
                    else:
                        # Paper Eq. (6) Frobenius norm formulation
                        delta = torch.mean(
                            torch.sqrt(torch.sum(diff * diff, dim=[1, 2, 3]) + 1e-12)
                        )

                    delta_val = float(delta.item())
                    if not math.isfinite(delta_val) or delta_val <= 0.0:
                        return self.disconnected_score

                    log_bn_scaling_factor = 0.0
                    for m in active_bns:
                        bn_scaling = torch.sqrt(torch.mean(m.running_var))
                        bn_val = float(bn_scaling.item())
                        if bn_val <= 0.0 or not math.isfinite(bn_val):
                            return self.disconnected_score
                        log_bn_scaling_factor += math.log(bn_val)

                    nas_score = math.log(delta_val) + log_bn_scaling_factor
                    if not math.isfinite(nas_score):
                        return self.disconnected_score
                    scores.append(nas_score)

            return float(sum(scores) / len(scores))


@register_proxy("param_count")
class ParamCountProxyEvaluator(BaseProxyEvaluator):
    """Lightweight analytical parameter-complexity proxy (example extension & zero-dependency fallback).

    Demonstrates how additional zero-cost proxies plug into `BaseProxyEvaluator`.
    """

    _OP_WEIGHT = {
        "none": 0.0,
        "skip_connect": 0.15,
        "avg_pool_3x3": 0.10,
        "nor_conv_1x1": 1.0,
        "nor_conv_3x3": 9.0,
    }

    def __init__(
        self,
        use_cache: bool = True,
        disconnected_score: float = -1e9,
        **_: object,
    ) -> None:
        super().__init__(use_cache=use_cache)
        self.disconnected_score = disconnected_score

    @property
    def name(self) -> str:
        return "LogParamProxy"

    def _compute_score(self, arch_str: str) -> float:
        if not has_active_path(arch_str):
            return self.disconnected_score
        ops = arch_str_to_ops(arch_str)
        total = sum(self._OP_WEIGHT[op] for op in ops)
        # Bonus if direct residual shortcut 0->3 is skip_connect or conv
        shortcut_bonus = 0.5 if ops[3] == "skip_connect" else 0.0
        return math.log(total + 1.0) + shortcut_bonus
