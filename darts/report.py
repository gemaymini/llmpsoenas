"""Paired analysis of completed searches, including a candidate-capped sensitivity check."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from .curves import render
from .prepare import DATA
from .space import genotype

METHODS = ("random", "pso", "llm_pso")
CAP = 100


def select(events, cap=None):
    # A prefix also counts proposals evaluated only with Zen. Do not
    # retroactively assign a later validation query to an earlier move.
    prefix = []
    for event in events:
        prefix.append(event)
        if cap is not None and event["explored"] >= cap:
            break
    observed = [e for e in prefix if e["validation"] is not None]
    winner = max(observed, key=lambda e: (e["validation"], e["zen"] or 0))
    return winner, prefix[-1], len(observed)


def analyze(root, data, output, llm_dir, seeds):
    rows, winners, summary = [], {}, {}
    traces = defaultdict(list)
    for backend in ("gin", "records"):
        for seed in seeds:
            initial = None
            for method in METHODS:
                directory = llm_dir if method == "llm_pso" else method
                path = root / backend / directory / str(seed) / "result.json"
                run = json.loads(path.read_text())
                events, result = run["events"], run["result"]
                if result["backend"] != backend or result["seed"] != seed:
                    raise ValueError(f"Incorrect run at {path}")
                start = [e["key"] for e in events[:10]]
                if initial is not None and start != initial:
                    raise ValueError(f"Different initialization at {path}")
                initial = start
                unique = {e["key"] for e in events if e["validation"] is not None}
                winner, last, queries = select(events)
                if queries != len(unique) or queries != CAP or result["best"] != winner["key"]:
                    raise ValueError(f"Unexpected budget or winner at {path}")
                capped, end, n = select(events, CAP)
                traces[backend, method].append([e["best_validation"] for e in events
                                                 if e["validation"] is not None])
                moves = [e["edits_to_landing"] for e in events if e["phase"] == "move"]
                rows.append(dict(backend=backend, seed=seed, method=method, validation=winner["validation"],
                                 test=result["test"], best=winner["key"], queries=queries,
                                 explored=last["explored"], capped_queries=n,
                                 capped_validation=capped["validation"], capped_best=capped["key"],
                                 capped_test=None, mean_repair_distance=mean(moves) if moves else None))
                winners[winner["key"]] = genotype(winner["key"])

    # Join the recorded test scores only after all choices have been made.
    labels = json.loads((data / "test.json").read_text())
    for row in rows:
        if row["backend"] == "records":
            if row["test"] != labels[row["best"]][0]:
                raise ValueError("Held-out label mismatch")
            row["capped_test"] = labels[row["capped_best"]][0]
        elif row["test"] is not None:
            raise ValueError("GIN does not provide test scores")

    for backend in ("gin", "records"):
        groups = {m: [r for r in rows if r["backend"] == backend and r["method"] == m]
                  for m in METHODS}
        summary[backend] = {}
        for method, group in groups.items():
            stats = {"distinct_winners": len({r["best"] for r in group})}
            for name in ("validation", "test", "explored", "capped_queries",
                         "capped_validation", "capped_test", "mean_repair_distance"):
                values = [r[name] for r in group if r[name] is not None]
                if values:
                    stats[name] = dict(mean=mean(values), sample_sd=stdev(values))
            summary[backend][method] = stats
        for ref in ("pso", "random"):
            comparisons = {}
            for name in ("validation", "test", "capped_validation", "capped_test"):
                deltas = [a[name]-b[name] for a,b in zip(groups["llm_pso"], groups[ref])
                          if a[name] is not None]
                if deltas:
                    comparisons[name] = dict(mean_pp=mean(deltas), wins=sum(d>0 for d in deltas),
                                             ties=sum(d==0 for d in deltas), losses=sum(d<0 for d in deltas))
            summary[backend]["llm_pso_vs_" + ref] = comparisons

    output.mkdir(exist_ok=True, parents=True)
    render(traces, output / "curves.svg")
    with (output / "by_seed.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name, content in (("genotypes", winners), ("summary", summary)):
        (output / f"{name}.json").write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--llm-dir", default="live")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.root, args.data, args.out, args.llm_dir, range(42, 52))
