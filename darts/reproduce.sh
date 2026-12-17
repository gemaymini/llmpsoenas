#!/usr/bin/env bash
# Replay the ten fixed traces and rerun both controls. Does not use a model API.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON_BIN:-.venv/bin/python}"
work="${1:-darts/runs/reproduction}"
for backend in gin records; do
    options=(--backend "$backend" --batch-size 10 --seed 42 --runs 10)
    for method in random pso; do
        "$python_bin" -m darts.run "${options[@]}" --method "$method" \
            --out "$work/$backend/$method"
    done
    "$python_bin" -m darts.run "${options[@]}" --method replay \
        --replay "darts/experiment/proposals/$backend" --out "$work/$backend/replay"
done
"$python_bin" -m darts.report --root "$work" --llm-dir replay --out "$work/report"
for file in by_seed.csv summary.json genotypes.json; do
    cmp "darts/experiment/$file" "$work/report/$file"
done
echo "All 60 searches match the saved summary, per-seed scores and genotypes."
