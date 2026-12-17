"""Preflight all seven operations and both cell types on the selected device."""

import argparse

import torch

from darts.space import OPS
from .runtime import device_for
from .supernet import Supernet, calibrate


def check(device):
    torch.manual_seed(42)
    net = Supernet(4, 4).to(device)
    x = torch.randn(4, 3, 32, 32).to(device)
    y = torch.arange(4).to(device)
    opt = torch.optim.SGD(net.parameters(), lr=.01, momentum=.9, foreach=False)
    for i, op in enumerate(OPS):
        # Nodes 2 and 3 force both stride=2 and stride=1 in reduction cells.
        key = "".join(f"{pair}{i}{i}" for pair in (0, 1, 4, 6)) * 2
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(net(x, key), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5., foreach=False)
        opt.step()
        if not torch.isfinite(loss).item():
            raise ValueError(f"Non-finite loss for {op}")
        print(f"{op} forward/backward OK", flush=True)
    net.eval().cpu()
    chosen = net.extract(key).to(device)
    with torch.no_grad():
        logits = chosen(x)
        expected = net.to(device)(x, key)
        torch.testing.assert_close(logits.cpu(), expected.cpu(), atol=1e-4, rtol=1e-4)
        calibrate(chosen, [(x, y)], device)
        if not torch.isfinite(chosen(x)).all().item():
            raise ValueError("Non-finite calibrated logits")
    print("Weight inheritance and BN calibration OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="musa:0")
    torch.set_num_threads(1)
    check(device_for(parser.parse_args().device))
