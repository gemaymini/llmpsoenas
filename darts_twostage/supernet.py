"""One operation per active edge, with layer-local weights and tied architecture choices."""

import torch
from torch import nn

from .network import Network, Reduce, operation, project
from .space import OPS, decode


class ChoiceCell(nn.Module):
    def __init__(self, c0, c1, width, previous_reduction, reduction):
        super().__init__()
        self.reduction = reduction
        self.pre0 = (Reduce if previous_reduction else project)(c0, width)
        self.pre1 = project(c1, width)
        self.edges = nn.ModuleDict()
        for dst in range(2, 6):
            for src in range(dst):
                stride = 2 if reduction and src < 2 else 1
                self.edges[f"{src}_{dst}"] = nn.ModuleList(
                    operation(op, width, stride) for op in range(len(OPS))
                )

    def active(self, path):
        for i, (src, op) in enumerate(path):
            yield self.edges[f"{src}_{2 + i // 2}"][op]

    def forward(self, a, b, path):
        states = [self.pre0(a), self.pre1(b)]
        selected = self.active(path)
        for i in range(0, 8, 2):
            x = next(selected)(states[path[i][0]])
            y = next(selected)(states[path[i + 1][0]])
            states.append(x + y)
        return torch.cat(states[2:], dim=1)


class Supernet(nn.Module):
    def __init__(self, channels=16, layers=8, classes=10):
        super().__init__()
        if channels < 2 or channels % 2 or layers < 3:
            raise ValueError("Require positive even channels and at least three cells")
        self.channels, self.layers = channels, layers
        c0 = c1 = 3 * channels
        self.stem = nn.Sequential(nn.Conv2d(3, c0, 3, padding=1, bias=False), nn.BatchNorm2d(c0))
        self.cells = nn.ModuleList()
        previous = False
        for i in range(layers):
            reduction = i in (layers // 3, 2 * layers // 3)
            if reduction:
                channels *= 2
            self.cells.append(ChoiceCell(c0, c1, channels, previous, reduction))
            c0, c1, previous = c1, 4 * channels, reduction
        self.head = nn.Linear(c1, classes)

    def forward(self, images, key):
        edges = decode(key)
        a = b = self.stem(images)
        for cell in self.cells:
            a, b = b, cell(a, b, edges[8:] if cell.reduction else edges[:8])
        return self.head(b.mean((2, 3)))

    def extract(self, key):
        """Copy just the selected weights/buffers. Calibration cannot affect the next candidate."""
        edges = decode(key)
        subnet = Network(key, self.channels, self.layers, classes=self.head.out_features)
        subnet.stem.load_state_dict(self.stem.state_dict())
        subnet.head.load_state_dict(self.head.state_dict())
        for cell, target in zip(self.cells, subnet.cells):
            target.pre0.load_state_dict(cell.pre0.state_dict())
            target.pre1.load_state_dict(cell.pre1.state_dict())
            path = edges[8:] if cell.reduction else edges[:8]
            for source_op, target_op in zip(cell.active(path), target.ops):
                target_op.load_state_dict(source_op.state_dict())
        return subnet.requires_grad_(False).eval()


@torch.no_grad()
def calibrate(model, batches, device):
    """Recompute BN buffers on a fixed training subset, no augmentation or gradient updates."""
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    for bn in bns:
        bn.reset_running_stats()
        bn.train()
    seen = 0
    for images, _ in batches:
        for bn in bns:
            bn.momentum = len(images) / (seen + len(images))
        model(images.to(device))
        seen += len(images)
    if seen == 0:
        raise ValueError("No BN calibration data")
    model.eval()
    return seen


@torch.no_grad()
def accuracy(model, batches, device):
    model.eval()
    correct, count = torch.zeros((), dtype=torch.long, device=device), 0
    for images, labels in batches:
        logits = model(images.to(device))
        correct += (logits.argmax(1) == labels.to(device)).sum()
        count += len(labels)
    if count == 0:
        raise ValueError("Empty evaluation split")
    return 100 * correct.item() / count
