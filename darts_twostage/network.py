"""Discrete CIFAR DARTS network and the PSO Zen-Score proxy."""

import math
import torch
from torch import nn

from .space import decode


class Reduce(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.left = nn.Conv2d(cin, cout//2, 1, stride=2, bias=False)
        self.right = nn.Conv2d(cin, cout//2, 1, stride=2, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        x = x.relu()
        return self.bn(torch.cat((self.left(x), self.right(x[:, :, 1:, 1:])), 1))


def project(cin, cout):
    return nn.Sequential(nn.ReLU(), nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))


def operation(op, channels, stride):
    if op == 0:
        return nn.MaxPool2d(3, stride, 1)
    if op == 1:
        return nn.AvgPool2d(3, stride, 1, count_include_pad=False)
    if op == 2:
        return Reduce(channels, channels) if stride == 2 else nn.Identity()
    kernel = 3 if op in (3, 5) else 5
    dilation = 1 if op in (3, 4) else 2
    modules = []
    for step in range(2 if dilation == 1 else 1):
        modules.extend([
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel, stride if step == 0 else 1,
                      padding=(kernel//2)*dilation, dilation=dilation, groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        ])
    return nn.Sequential(*modules)


class Cell(nn.Module):
    def __init__(self, edges, c0, c1, channels, previous_reduction, reduce, proxy):
        super().__init__()
        self.pre0 = (Reduce if previous_reduction else project)(c0, channels)
        self.pre1 = project(c1, channels)
        self.sources = [src for src, _ in edges]
        self.ops = nn.ModuleList(operation(op, channels, 2 if reduce and src < 2 else 1)
                                 for src, op in edges)
        free = (nn.MaxPool2d, nn.AvgPool2d, nn.Identity)
        self.average = [proxy and all(isinstance(self.ops[j], free) for j in (i, i+1))
                        for i in range(0, 8, 2)]

    def forward(self, x0, x1):
        states = [self.pre0(x0), self.pre1(x1)]
        for i in range(0, 8, 2):
            merged = self.ops[i](states[self.sources[i]]) + self.ops[i+1](states[self.sources[i+1]])
            states.append(merged * .5 if self.average[i//2] else merged)
        return torch.cat(states[2:], dim=1)


class Network(nn.Module):
    def __init__(self, key, channels=32, layers=8, proxy=False, classes=10):
        super().__init__()
        if channels < 2 or channels % 2 or layers < 3:
            raise ValueError("Expected even channels >= 2 and at least three layers")
        edges = decode(key)
        self.stem = nn.Sequential(nn.Conv2d(3, 3*channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(3*channels))
        c0 = c1 = 3*channels
        previous = False
        self.cells = nn.ModuleList()
        for i in range(layers):
            reduce = i in (layers//3, 2*layers//3)
            if reduce:
                channels *= 2
            self.cells.append(Cell(edges[8:] if reduce else edges[:8], c0, c1,
                                   channels, previous, reduce, proxy))
            previous = reduce
            c0, c1 = c1, channels*4
        self.head = nn.Linear(c1, classes)

    def features(self, images):
        a = b = self.stem(images)
        for cell in self.cells:
            a, b = b, cell(a, b)
        return b

    def forward(self, images):
        return self.head(self.features(images).mean((2, 3)))


@torch.no_grad()
def zen(key, channels=16, layers=8, batch=32, repeats=8, device="cpu", side=32, classes=10):
    """Use the same noise scale, BN adjustment and fixed proxy seed as LLM-PSO-NAS."""
    if min(batch, repeats) <= 0:
        raise ValueError("Zen batch and repeats must be positive")
    # Isolate construction, weights and noise from the search RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = Network(key, channels, layers, proxy=True, classes=classes).to(device)
        generator = torch.Generator(device=device).manual_seed(42)
        convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
        bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
        values = []
        for _ in range(repeats):
            for conv in convs:
                conv.weight.normal_(generator=generator)
            for bn in bns:
                bn.reset_running_stats()
            x = torch.randn(batch, 3, side, side, generator=generator, device=device)
            noise = torch.randn(x.shape, generator=generator, device=device)
            diff = model.features(x) - model.features(x + 0.01*noise)
            delta = diff.abs().flatten(1).sum(1).mean()
            scaling = torch.stack([bn.running_var.mean() for bn in bns]).log().sum() / 2
            score = float(delta.log() + scaling)
            if not math.isfinite(score):
                raise ValueError(f"Non-finite Zen-Score for {key}")
            values.append(score)
        return sum(values) / len(values)
