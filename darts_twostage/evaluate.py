"""Optional held-out test of the single inherited winner saved by each completed search."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import torch

from .data import CLASSES, loader, read_data
from .network import Network
from .runtime import atomic_save, device_for, load
from .supernet import accuracy


def evaluate(directory, data_path, device, batch_size=128, expected_dataset=None):
    summary = json.loads((directory / "summary.json").read_text())
    settings = json.loads((directory / "settings.json").read_text())
    if len(summary["runs"]) != settings["runs"]:
        raise ValueError("Wait for all searches to finish before testing")
    dataset = settings["training"].get("dataset", "cifar10")
    if expected_dataset and expected_dataset != dataset:
        raise ValueError(f"Selected {expected_dataset} but search uses {dataset}")
    test = read_data(data_path, dataset, test=True)
    batches = loader(test, torch.arange(len(test[1])), batch_size, dataset=dataset)
    rows = []
    for row in summary["runs"]:
        saved = load(directory / str(row["seed"]) / "winner.pt")
        if (saved["kind"] != "darts-inherited-v1" or saved["key"] != row["best"]
                or saved["checkpoint_sha256"] != settings["checkpoint_sha256"]):
            raise ValueError("Selected architecture and inherited checkpoint differ")
        model = Network(saved["key"], saved["channels"], saved["layers"], classes=CLASSES[dataset])
        model.load_state_dict(saved["weights"])
        score = accuracy(model.to(device), batches, device)
        rows.append(dict(seed=row["seed"], best=row["best"], validation=row["validation"],
                         inherited_test_top1=score))
        print(rows[-1], flush=True)
    scores = [r["inherited_test_top1"] for r in rows]
    result = dict(runs=rows, images=len(test[1]), mean=mean(scores),
                  sample_sd=stdev(scores) if len(scores) > 1 else None)
    atomic_save(directory / "inherited_test.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=CLASSES)
    parser.add_argument("--data", type=Path, default=Path("darts_twostage/data"))
    parser.add_argument("--search", type=Path, required=True)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate(args.search, args.data, device_for(args.device), args.batch_size, args.dataset)


if __name__ == "__main__":
    main()
