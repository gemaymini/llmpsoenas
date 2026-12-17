"""Stage one. Uniform single-path training, no architecture ranking or LLM calls."""

import argparse
import hashlib
import math
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import CLASSES, loader, prepare, read_data, split
from .runtime import atomic_save, bind_settings, device_for, load
from .space import sample
from .supernet import Supernet


def fingerprint(data):
    digest = hashlib.sha256()
    images, labels = data
    for chunk in images.split(1000):
        digest.update(chunk.contiguous().numpy())
    digest.update(labels.numpy())
    return digest.hexdigest()


def train_epoch(net, batches, opt, device, seed, log_every=100):
    net.train()
    paths = random.Random(seed)
    loss_sum = torch.zeros((), device=device)
    hits = torch.zeros((), dtype=torch.long, device=device)
    count = 0
    for i, (x, y) in enumerate(batches, 1):
        x, y = x.to(device), y.to(device)
        # Inactive edges must have grad=None so momentum and weight decay skip them.
        opt.zero_grad(set_to_none=True)
        logits = net(x, sample(paths))
        loss = F.cross_entropy(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5., foreach=False)
        opt.step()
        loss_sum += loss.detach() * len(y)
        hits += (logits.detach().argmax(1) == y).sum()
        count += len(y)
        if log_every and i % log_every == 0:
            print(f"  step {i}/{len(batches)} loss={loss_sum.item()/count:.4f}", flush=True)
    epoch_loss = loss_sum.item() / count
    if not math.isfinite(epoch_loss):
        raise FloatingPointError("Non-finite training loss")
    return dict(loss=epoch_loss, top1=100 * hits.item() / count, samples=count, steps=len(batches))


def train(args):
    device = device_for(args.device)
    if min(args.batch_size, args.epochs, args.lr) <= 0:
        raise ValueError("Batch size, epochs and learning rate must be positive")
    dataset = args.dataset
    prepare(args.data, args.download, dataset)
    data = read_data(args.data, dataset)
    valid_size = args.valid_size
    if valid_size is None:
        valid_size = 6000 if dataset == "imagenet16-120" else 5000
    train_ids, valid_ids = split(data[1], valid_size, args.seed, args.train_limit, CLASSES[dataset])
    settings = dict(channels=args.channels, layers=args.layers, epochs=args.epochs, lr=args.lr,
                    train_size=len(train_ids), valid_size=len(valid_ids), seed=args.seed,
                    batch_size=args.batch_size, workers=args.workers, data_sha256=fingerprint(data))
    if dataset != "cifar10":  # Preserve existing CIFAR-10 checkpoint settings.
        settings["dataset"] = dataset
    bind_settings(args.out, settings)
    print(f"dataset={dataset} train={len(train_ids)} validation={len(valid_ids)}", flush=True)
    torch.manual_seed(args.seed)
    net = Supernet(args.channels, args.layers, CLASSES[dataset]).to(device)
    opt = torch.optim.SGD(net.parameters(), lr=args.lr, momentum=.9, weight_decay=3e-4,
                          foreach=False)
    history = []
    last = args.out / "last.pt"
    final = args.out / "supernet.pt"
    if final.exists():
        raise FileExistsError(f"Training is complete at {final}. Use this checkpoint for search.")
    if last.exists():
        if not args.resume:
            raise FileExistsError(f"Use --resume to continue from {last}")
        checkpoint = load(last)
        if checkpoint["settings"] != settings:
            raise ValueError("Training checkpoint settings mismatch")
        net.load_state_dict(checkpoint["weights"])
        opt.load_state_dict(checkpoint["optimizer"])
        history = checkpoint["history"]
        del checkpoint

    # Per-epoch RNG streams allow resumption without replaying prior epochs.
    for epoch in range(len(history), args.epochs):
        start = time.monotonic()
        seed = args.seed + 1 + epoch
        torch.manual_seed(seed)
        batches = loader(data, train_ids, args.batch_size, args.workers, augment=True, seed=seed, dataset=dataset)
        lr = args.lr * (1 + math.cos(math.pi * epoch / args.epochs)) * .5
        for group in opt.param_groups:
            group["lr"] = lr
        stats = train_epoch(net, batches, opt, device, seed, args.log_every)
        stats.update(epoch=epoch + 1, lr=lr, elapsed_s=round(time.monotonic() - start, 3))
        history.append(stats)
        print(stats, flush=True)
        atomic_save(last, dict(settings=settings, history=history, weights=net.state_dict(),
                               optimizer=opt.state_dict()))
        atomic_save(args.out / "train.json", history)
    # Only a fully trained checkpoint can be used by stage two.
    atomic_save(final, dict(kind="darts-supernet-v1", settings=settings,
                            train_ids=train_ids, valid_ids=valid_ids, weights=net.cpu().state_dict()))
    print(f"Ready for search: {final}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=CLASSES, default="cifar10")
    parser.add_argument("--data", type=Path, default=Path("darts_twostage/data"))
    parser.add_argument("--out", type=Path, default=Path("darts_twostage/runs/train"))
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--channels", type=int, default=16)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--valid-size", type=int)
    parser.add_argument("--train-limit", type=int, help="Optional smaller training split for a pilot")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args)


if __name__ == "__main__":
    main()
