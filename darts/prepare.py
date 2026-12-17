"""Prepare the official Figshare v1.0 data without extracting arbitrary ZIP paths."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from .space import OPS, NAMES, encode

DATA = Path(__file__).parent / "data"
TABLE_HASH = "b87932196bf235d40ecaf0311ba98ebec7e6d6ea1245258339e64a8db6a86fd0"
GIN_HASH = "f16811bfdd41e01b74114b380a7d95d13004190a13dd9a5025fae38be70a7fd3"


def config_key(config):
    edges = []
    for name in NAMES:
        for index in range(14):
            op = config.get(f"NetworkSelectorDatasetInfo:darts:edge_{name}_{index}")
            if op is not None:
                start = max(k for k in (0, 2, 5, 9) if k <= index)
                edges.append((index - start, OPS.index(op)))
    return encode(edges)


def prepare_table(path, output):
    if hashlib.sha256(path.read_bytes()).hexdigest() != TABLE_HASH:
        raise ValueError("Expected the official nb301_data.zip from Figshare 25509518")
    results = defaultdict(list)
    with ZipFile(path) as archive:
        for name in archive.namelist():
            if name.endswith(".json"):
                row = json.loads(archive.read(name))
                key = config_key(row["optimized_hyperparamater_config"])
                val, test = row["info"][0]["val_accuracy"], row["test_accuracy"]
                if row["budget"] != 100 or not all(math.isfinite(x) and 0 <= x <= 100
                                                   for x in (val, test)):
                    raise ValueError(f"Unexpected record {name}")
                results[key].append((val, test, "/".join(name.split("/")[-2:])))
    # Test labels never enter the search object.
    valid = {k: mean(r[0] for r in rows) for k, rows in results.items()}
    test = {k: [mean(r[1] for r in rows), [r[2] for r in rows]] for k, rows in results.items()}
    for name, table in (("validation", valid), ("test", test)):
        (output / f"{name}.json").write_text(json.dumps(table, sort_keys=True))
    print(f"{sum(map(len, results.values()))} training records, {len(valid)} unique architectures")


def prepare_gin(path, output):
    with ZipFile(path) as archive:
        weights = [archive.read(f) for f in sorted(archive.namelist())
                   if "/gnn_gin_v1.0/" in f and f.endswith("/surrogate_model.model")]
    if len(weights) != 10 or hashlib.sha256(b"".join(weights)).hexdigest() != GIN_HASH:
        raise ValueError("Expected all 10 official GIN v1.0 checkpoints from Figshare 24992018")
    for i, blob in enumerate(weights):
        (output / f"gin-{i}.pt").write_bytes(blob)
    print("Verified all 10 GIN v1.0 weights")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--output", type=Path, default=DATA)
    args = parser.parse_args()
    if not (args.records or args.models):
        parser.error("Pass --records and/or --models")
    args.output.mkdir(exist_ok=True, parents=True)
    if args.records:
        prepare_table(args.records, args.output)
    if args.models:
        prepare_gin(args.models, args.output)
