"""Stage two. Rank DARTS subnets using inherited weights and real validation images."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean, stdev
from time import monotonic

import torch

from .data import CLASSES, checksum, loader, read_data
from .network import zen
from .optimizer import Config, Search
from .proposals import API, DiscretePSO, Transcript, interactive
from .runtime import atomic_save, bind_settings, device_for, load
from .space import genotype, sample
from .supernet import Supernet, accuracy, calibrate
from .train import fingerprint

DEEPSEEK = "https://api.deepseek.com"


class Validation:
    """The only fitness API exposed to PSO. There is no test loader here."""

    sample = staticmethod(sample)

    def __init__(self, supernet, calibration, validation, device, directory, proxy):
        self.supernet = supernet
        self.calibration = calibration
        self.validation = validation
        self.device = device
        self.path = directory / "measurements.json"
        self.proxy = proxy
        self.cache = (json.loads(self.path.read_text()) if self.path.exists()
                      else {"zen": {}, "validation": {}})

    def subnet(self, key):
        net = self.supernet.extract(key).to(self.device)
        calibrate(net, self.calibration, self.device)
        return net

    def score(self, key):
        cache = self.cache["zen"]
        if key not in cache:
            cache[key] = zen(key, **self.proxy)
            atomic_save(self.path, self.cache)
        return cache[key]

    def evaluate(self, key):
        cache = self.cache["validation"]
        if key not in cache:
            start = monotonic()
            model = self.subnet(key)
            value = accuracy(model, self.validation, self.device)
            cache[key] = {"top1": value, "seconds": monotonic() - start,
                          "parameters": sum(p.numel() for p in model.parameters())}
            atomic_save(self.path, self.cache)
            print(f"query={len(cache)} arch={key} valid={value:.3f}% "
                  f"best={max(r['top1'] for r in cache.values()):.3f}%", flush=True)
        return cache[key]["top1"]


def search_inputs(args):
    ckpt = load(args.checkpoint)
    if ckpt.get("kind") != "darts-supernet-v1":
        raise ValueError("Stage two requires the completed supernet.pt")
    cfg = ckpt["settings"]
    dataset = cfg.get("dataset", "cifar10")
    if args.dataset and args.dataset != dataset:
        raise ValueError(f"Selected {args.dataset} but checkpoint uses {dataset}")
    model = Supernet(cfg["channels"], cfg["layers"], CLASSES[dataset])
    model.load_state_dict(ckpt["weights"])
    model.requires_grad_(False).eval()
    data = read_data(args.data, dataset)
    if fingerprint(data) != cfg["data_sha256"]:
        raise ValueError("Dataset training files differ from the supernet training set")
    train, valid = ckpt["train_ids"], ckpt["valid_ids"]
    if set(train.tolist()) & set(valid.tolist()):
        raise ValueError("Overlapping train and validation splits")
    if not 1 <= args.bn_samples <= len(train):
        raise ValueError("Set --bn-samples between 1 and the training split size")
    calibration = loader(data, train[:args.bn_samples], args.batch_size, args.workers, dataset=dataset)
    validation = loader(data, valid, args.batch_size, args.workers, dataset=dataset)
    print(f"supernet={args.checkpoint} calibration={args.bn_samples} validation={len(valid)}", flush=True)
    return model, calibration, validation, cfg


def proposer(args, seed, out):
    if args.method == "random":
        return None
    if args.method == "pso":
        return DiscretePSO(seed)
    if args.method == "api":
        if args.api_base.rstrip("/") == DEEPSEEK and os.environ.get("DEEPSEEK_API_KEY"):
            os.environ["LLM_API_KEY"] = os.environ["DEEPSEEK_API_KEY"]
        source = API(args.model, args.api_base)
    else:
        source = interactive
    return Transcript(out / "proposals.jsonl", source)


def run(args):
    if args.runs < 1 or args.batch_size < 1 or args.workers < 0:
        raise ValueError("Invalid run count, batch size or workers")
    device = device_for(args.device)
    config = Config(particles=args.particles, budget=args.budget, iterations=args.iterations,
                    batch_size=args.llm_batch, max_architectures=args.max_architectures)
    proxy = dict(channels=args.zen_channels, layers=args.zen_layers, batch=args.zen_batch,
                 repeats=args.zen_repeats, device=args.zen_device)
    if args.method != "random" and args.zen_device != "cpu":
        device_for(args.zen_device)
    model, calibration, validation, training = search_inputs(args)
    dataset = training.get("dataset", "cifar10")
    if dataset != "cifar10":
        proxy.update(classes=CLASSES[dataset], side=16 if dataset == "imagenet16-120" else 32)
    signature = checksum(args.checkpoint)
    settings = dict(method=args.method, checkpoint_sha256=signature, training=training,
                    device=str(device), batch_size=args.batch_size, bn_samples=args.bn_samples,
                    proxy=proxy, search=vars(config), seed=args.seed, runs=args.runs)
    if args.method == "api":
        settings.update(model=args.model, api_base=args.api_base)
    bind_settings(args.out, settings)
    rows = []
    for seed in range(args.seed, args.seed + args.runs):
        out = args.out / str(seed)
        out.mkdir(parents=True, exist_ok=True)
        result = out / "result.json"
        if result.exists() and (out / "winner.pt").exists():
            rows.append(json.loads(result.read_text())["summary"])
            continue
        source = proposer(args, seed, out)
        evaluator = Validation(model, calibration, validation, device, out, proxy)
        evaluator.dataset = dataset
        resumed = evaluator.path.exists()
        optimizer = Search(evaluator, evaluator.score, config, seed)
        start = monotonic()
        stop = optimizer.run(source)
        key = optimizer.best
        meta = evaluator.cache["validation"][key]
        row = dict(seed=seed, method=args.method, best=key, validation=optimizer.valid[key],
                   parameters=meta["parameters"], queries=len(optimizer.valid),
                   explored=max(len(optimizer.valid), len(optimizer.scores)), stop=stop,
                   resumed=resumed, invocation_search_seconds=monotonic() - start)
        # Recalibrate only the chosen architecture on exactly the same training images.
        winner = evaluator.subnet(key).cpu()
        atomic_save(out / "winner.pt", dict(kind="darts-inherited-v1", key=key,
                    channels=training["channels"], layers=training["layers"],
                    checkpoint_sha256=signature, weights=winner.state_dict()))
        atomic_save(result, dict(summary=row, genotype=genotype(key),
                                 events=optimizer.events, history=optimizer.history))
        print(row, flush=True)
        rows.append(row)
    values = [r["validation"] for r in rows]
    atomic_save(args.out / "summary.json", dict(runs=rows, validation_mean=mean(values),
                validation_sample_sd=stdev(values) if len(values) > 1 else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=CLASSES)
    parser.add_argument("--data", type=Path, default=Path("darts_twostage/data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("darts_twostage/runs/train/supernet.pt"))
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--method", choices=("api", "interactive", "pso", "random"), default="api")
    parser.add_argument("--api-base", default=DEEPSEEK)
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--batch-size", type=int, default=128, help="Image batch for BN and validation")
    parser.add_argument("--bn-samples", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--budget", type=int, default=100, help="Maximum unique validation queries")
    parser.add_argument("--max-architectures", type=int, help="Optional cap including proxy-only candidates")
    parser.add_argument("--particles", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--llm-batch", type=int, default=2)
    parser.add_argument("--zen-device", default="cpu")
    parser.add_argument("--zen-channels", type=int, default=16)
    parser.add_argument("--zen-layers", type=int, default=8)
    parser.add_argument("--zen-batch", type=int, default=32)
    parser.add_argument("--zen-repeats", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args)


if __name__ == "__main__":
    main()
