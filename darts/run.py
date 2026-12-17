"""Run with python -m darts.run from the repository root."""

import argparse
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path
from statistics import mean, stdev
from time import monotonic

import torch

from .benchmark import GIN, Records
from .network import zen
from .prepare import DATA
from .proposals import API, DiscretePSO, Transcript, interactive
from .search import Config, Search
from .space import genotype


def finish(search, stop, metadata, data, out):
    key = search.best
    row = dict(seed=metadata["seed"], method=metadata["method"], backend=metadata["backend"],
               queries=len(search.valid), zen_evaluations=len(search.scores),
               stop=stop, best=key, validation=search.valid[key], test=None)
    if metadata["backend"] == "records":
        # Freeze selection before accessing the held-out field.
        row["test"], row["records"] = json.loads((data / "test.json").read_text())[key]
    report = dict(config=metadata, result=row, genotype=genotype(key), history=search.history,
                  events=search.events)
    (out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(row), flush=True)
    return row


def summarize(rows, out):
    summary = {"runs": rows}
    for field in ("validation", "test", "queries", "zen_evaluations"):
        values = [r[field] for r in rows if r[field] is not None]
        if values:
            summary[field] = {"mean": mean(values), "sample_sd": stdev(values) if len(values)>1 else None}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("gin", "records"), required=True)
    parser.add_argument("--method", choices=("api", "interactive", "replay", "pso", "random"), required=True)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", type=Path, help="Directory with one transcript per seed")
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--max-architectures", type=int, help="Also cap all distinct candidates including Zen-only")
    parser.add_argument("--particles", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--channels", type=int, default=8)
    parser.add_argument("--zen-batch", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    args = parser.parse_args()
    if args.method == "api" and not (args.model and args.base_url):
        parser.error("--method api requires --base-url and --model")
    if args.method == "replay" and not args.replay:
        parser.error("--method replay requires --replay")
    if args.runs < 1:
        parser.error("--runs must be positive")

    torch.set_num_threads(1)
    cfg = Config(args.particles, args.budget, args.iterations, args.batch_size, args.warmup,
                 args.patience, max_architectures=args.max_architectures)
    proxy = partial(zen, channels=args.channels, layers=8, batch=args.zen_batch,
                    repeats=args.repeats, device=args.device)
    oracle = (GIN if args.backend == "gin" else Records)(args.data)
    rows = []
    for seed in range(args.seed, args.seed + args.runs):
        out = args.out / str(seed)
        out.mkdir(parents=True, exist_ok=True)
        metadata = dict(backend=args.backend, method=args.method, model=args.model, seed=seed,
                        search=asdict(cfg), proxy=proxy.keywords)
        if cfg.max_architectures is None:
            del metadata["search"]["max_architectures"]
        config_path = out / "settings.json"
        if config_path.exists() and json.loads(config_path.read_text()) != metadata:
            raise ValueError(f"Use a new output directory. Settings differ in {out}")
        config_path.write_text(json.dumps(metadata, indent=2))
        if args.method == "replay":
            source = Transcript(args.replay / str(seed) / "proposals.jsonl")
        elif args.method in ("interactive", "api"):
            source = interactive if args.method == "interactive" else API(args.model, args.base_url)
            source = Transcript(out / "proposals.jsonl", source)
        else:
            source = DiscretePSO(seed) if args.method == "pso" else None
        search = Search(oracle, proxy, cfg, seed)
        start = monotonic()
        stop = search.run(source)
        metadata["elapsed_seconds"] = monotonic() - start
        rows.append(finish(search, stop, metadata, args.data, out))
        summarize(rows, args.out)


if __name__ == "__main__":
    main()
