"""Exact PyTorch implementation of NAS-Bench-201 TinyNetwork.

Matches official AutoDL-Projects (`xautodl/models/cell_infers/tiny_network.py`
and `xautodl/models/cell_operations.py`) from Dong & Yang (ICLR 2020), with
`forward_pre_GAP` exposed for Zen-Score computation (Lin et al., ICCV 2021).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from .nasbench201 import EDGES, arch_str_to_ops


class Zero(nn.Module):
    """Zeroize operation (`none` in NAS-Bench-201)."""

    def __init__(self, C_in: int, C_out: int, stride: int) -> None:
        super().__init__()
        self.C_in = C_in
        self.C_out = C_out
        self.stride = stride
        self.is_zero = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.C_in == self.C_out:
            if self.stride == 1:
                return x.mul(0.0)
            return x[:, :, :: self.stride, :: self.stride].mul(0.0)
        shape = list(x.shape)
        shape[1] = self.C_out
        shape[2] = (shape[2] + self.stride - 1) // self.stride
        shape[3] = (shape[3] + self.stride - 1) // self.stride
        return x.new_zeros(shape, dtype=x.dtype, device=x.device)


class FactorizedReduce(nn.Module):
    """Factorized spatial reduction for skip connection when stride == 2 or C_in != C_out."""

    def __init__(
        self,
        C_in: int,
        C_out: int,
        stride: int,
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None:
        super().__init__()
        self.stride = stride
        self.C_in = C_in
        self.C_out = C_out
        self.relu = nn.ReLU(inplace=False)
        if stride == 2:
            C_outs = [C_out // 2, C_out - C_out // 2]
            self.convs = nn.ModuleList(
                [
                    nn.Conv2d(C_in, C_outs[0], 1, stride=stride, padding=0, bias=False),
                    nn.Conv2d(C_in, C_outs[1], 1, stride=stride, padding=0, bias=False),
                ]
            )
            self.pad = nn.ConstantPad2d((0, 1, 0, 1), 0)
        elif stride == 1:
            self.conv = nn.Conv2d(C_in, C_out, 1, stride=1, padding=0, bias=False)
        else:
            raise ValueError(f"Invalid stride {stride}")
        self.bn = nn.BatchNorm2d(C_out, affine=affine, track_running_stats=track_running_stats)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(x)
        if self.stride == 2:
            y = self.pad(x)
            out = torch.cat([self.convs[0](x), self.convs[1](y[:, :, 1:, 1:])], dim=1)
        else:
            out = self.conv(x)
        return self.bn(out)


class ReLUConvBN(nn.Module):
    """ReLU -> Conv2d -> BatchNorm2d block used in NAS-Bench-201."""

    def __init__(
        self,
        C_in: int,
        C_out: int,
        kernel_size: int,
        stride: int,
        padding: int,
        dilation: int = 1,
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None:
        super().__init__()
        self.op = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Conv2d(
                C_in,
                C_out,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=1,
                bias=False,
            ),
            nn.BatchNorm2d(C_out, affine=affine, track_running_stats=track_running_stats),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class Pooling(nn.Module):
    """3x3 Average Pooling block matching `POOLING` in xautodl."""

    def __init__(
        self,
        C_in: int,
        C_out: int,
        stride: int,
        mode: str = "avg",
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None:
        super().__init__()
        if C_in == C_out:
            self.preprocess = None
        else:
            self.preprocess = ReLUConvBN(
                C_in, C_out, 1, 1, 0, affine=affine, track_running_stats=track_running_stats
            )
        if mode == "avg":
            self.op = nn.AvgPool2d(3, stride=stride, padding=1, count_include_pad=False)
        elif mode == "max":
            self.op = nn.MaxPool2d(3, stride=stride, padding=1)
        else:
            raise ValueError(f"Unsupported pooling mode: {mode}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.preprocess is not None:
            x = self.preprocess(x)
        return self.op(x)


class ResNetBasicblock(nn.Module):
    """Fixed inter-stage reduction block in NAS-Bench-201 macro skeleton."""

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int,
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None:
        super().__init__()
        if stride not in (1, 2):
            raise ValueError(f"Invalid stride {stride}")
        self.conv_a = ReLUConvBN(
            inplanes, planes, 3, stride, 1, 1, affine, track_running_stats
        )
        self.conv_b = ReLUConvBN(
            planes, planes, 3, 1, 1, 1, affine, track_running_stats
        )
        if stride == 2:
            self.downsample = nn.Sequential(
                nn.AvgPool2d(kernel_size=2, stride=2, padding=0),
                nn.Conv2d(inplanes, planes, kernel_size=1, stride=1, padding=0, bias=False),
            )
        elif inplanes != planes:
            self.downsample = ReLUConvBN(
                inplanes, planes, 1, 1, 0, 1, affine, track_running_stats
            )
        else:
            self.downsample = None
        self.in_dim = inplanes
        self.out_dim = planes
        self.stride = stride
        self.num_conv = 2

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        basicblock = self.conv_a(inputs)
        basicblock = self.conv_b(basicblock)
        residual = self.downsample(inputs) if self.downsample is not None else inputs
        return residual + basicblock


def build_nasbench201_op(
    op_name: str,
    C_in: int,
    C_out: int,
    stride: int = 1,
    affine: bool = True,
    track_running_stats: bool = True,
) -> nn.Module:
    """Instantiate one of the 5 NAS-Bench-201 candidate operators."""
    if op_name == "none":
        return Zero(C_in, C_out, stride)
    if op_name == "avg_pool_3x3":
        return Pooling(C_in, C_out, stride, "avg", affine, track_running_stats)
    if op_name == "nor_conv_3x3":
        return ReLUConvBN(C_in, C_out, 3, stride, 1, 1, affine, track_running_stats)
    if op_name == "nor_conv_1x1":
        return ReLUConvBN(C_in, C_out, 1, stride, 0, 1, affine, track_running_stats)
    if op_name == "skip_connect":
        if C_in == C_out and stride == 1:
            return nn.Identity()
        return FactorizedReduce(C_in, C_out, stride, affine, track_running_stats)
    raise ValueError(f"Unknown NAS-Bench-201 operation: {op_name}")


class InferCell(nn.Module):
    """NAS-Bench-201 4-node DAG cell (`InferCell` in xautodl)."""

    def __init__(
        self,
        ops: Tuple[str, ...],
        C_in: int,
        C_out: int,
        stride: int = 1,
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None:
        super().__init__()
        if len(ops) != 6:
            raise ValueError(f"Expected 6 ops for InferCell, got {len(ops)}")

        self.layers = nn.ModuleList()
        self.edge_info: list[Tuple[int, int]] = []
        for (src, dst), op_name in zip(EDGES, ops):
            edge_stride = stride if src == 0 else 1
            edge_c_in = C_in if src == 0 else C_out
            layer = build_nasbench201_op(
                op_name=op_name,
                C_in=edge_c_in,
                C_out=C_out,
                stride=edge_stride,
                affine=affine,
                track_running_stats=track_running_stats,
            )
            self.layers.append(layer)
            self.edge_info.append((src, dst))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # Node 0 is cell input; Nodes 1, 2, 3 aggregate incoming edges via summation
        nodes: list[torch.Tensor] = [inputs]
        # Edge indices per destination node:
        # Node 1 <- edge 0 (0->1)
        nodes.append(self.layers[0](nodes[0]))
        # Node 2 <- edge 1 (0->2) + edge 2 (1->2)
        nodes.append(self.layers[1](nodes[0]) + self.layers[2](nodes[1]))
        # Node 3 <- edge 3 (0->3) + edge 4 (1->3) + edge 5 (2->3)
        nodes.append(
            self.layers[3](nodes[0]) + self.layers[4](nodes[1]) + self.layers[5](nodes[2])
        )
        return nodes[3]


class TinyNetwork(nn.Module):
    """NAS-Bench-201 macro network architecture (`TinyNetwork` in xautodl).

    Macro structure (default C=16, N=5):
      Stem(3 -> 16)
      -> 5 x InferCell(16) -> ResNetBasicblock(16 -> 32, stride=2)
      -> 5 x InferCell(32) -> ResNetBasicblock(32 -> 64, stride=2)
      -> 5 x InferCell(64)
      -> BN(64) + ReLU -> AdaptiveAvgPool2d(1) -> Linear(64, num_classes)
    """

    def __init__(
        self,
        arch_str: str,
        C: int = 16,
        N: int = 5,
        num_classes: int = 10,
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None:
        super().__init__()
        self._C = C
        self._layerN = N
        self.arch_str = arch_str
        ops = arch_str_to_ops(arch_str)

        self.stem = nn.Sequential(
            nn.Conv2d(3, C, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(C, affine=affine, track_running_stats=track_running_stats),
        )

        layer_channels = [C] * N + [C * 2] + [C * 2] * N + [C * 4] + [C * 4] * N
        layer_reductions = [False] * N + [True] + [False] * N + [True] + [False] * N

        C_prev = C
        self.cells = nn.ModuleList()
        for C_curr, reduction in zip(layer_channels, layer_reductions):
            if reduction:
                cell = ResNetBasicblock(
                    C_prev, C_curr, 2, affine=affine, track_running_stats=track_running_stats
                )
            else:
                cell = InferCell(
                    ops, C_prev, C_curr, 1, affine=affine, track_running_stats=track_running_stats
                )
            self.cells.append(cell)
            C_prev = C_curr

        self.lastact = nn.Sequential(
            nn.BatchNorm2d(C_prev, affine=affine, track_running_stats=track_running_stats),
            nn.ReLU(inplace=True),
        )
        self.global_pooling = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(C_prev, num_classes)

    def forward_pre_GAP(self, inputs: torch.Tensor) -> torch.Tensor:
        """Forward pass up to the feature map immediately prior to Global Average Pooling."""
        feature = self.stem(inputs)
        for cell in self.cells:
            feature = cell(feature)
        feature = self.lastact(feature)
        return feature

    def forward(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feature = self.forward_pre_GAP(inputs)
        out = self.global_pooling(feature)
        out = out.view(out.size(0), -1)
        logits = self.classifier(out)
        return out, logits


def build_nasbench201_network(
    arch_str: str,
    C: int = 16,
    N: int = 5,
    num_classes: int = 10,
) -> TinyNetwork:
    """Factory helper to construct a NAS-Bench-201 TinyNetwork from an encoding string."""
    return TinyNetwork(arch_str=arch_str, C=C, N=N, num_classes=num_classes)
