#!/usr/bin/env bash
# Run from either the repository or the unpacked S4000 distribution.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON_BIN:-python3}"
device="${DEVICE:-musa:0}"
data="${DATA:-darts_twostage/data}"
root="${OUT:-darts_twostage/runs}"
dataset="${DATASET:-cifar10}"
case "$dataset" in
    cifar10) ;;
    cifar100|imagenet16-120) root="$root/$dataset" ;;
    *) echo "Unknown DATASET $dataset" >&2; exit 2 ;;
esac
method="${METHOD:-api}"
train_dir="$root/train"
search_dir="${SEARCH_DIR:-$root/$method}"
action="${1:-check}"
if (( $# > 0 )); then shift; fi

train_supernet() {
    "$python_bin" -u -m darts_twostage.train --dataset "$dataset" --data "$data" --device "$device" \
        --out "$train_dir" --download --resume "$@"
}

search_subnets() {
    "$python_bin" -u -m darts_twostage.search --dataset "$dataset" --data "$data" --device "$device" \
        --checkpoint "$train_dir/supernet.pt" --out "$search_dir" --method "$method" \
        --model "${LLM_MODEL:-deepseek-flash}" --runs "${RUNS:-1}" "$@"
}

case "$action" in
    check) "$python_bin" -m darts_twostage.check --device "$device" "$@" ;;
    train) train_supernet "$@" ;;
    search) search_subnets "$@" ;;
    test) "$python_bin" -m darts_twostage.evaluate --dataset "$dataset" --data "$data" --device "$device" \
        --search "$search_dir" "$@" ;;
    all)
        if [[ ! -f "$train_dir/supernet.pt" ]]; then train_supernet; fi
        search_subnets "$@"
        ;;
    *) echo "Usage: bash darts_twostage/s4000.sh {check|train|search|test|all}" >&2; exit 2 ;;
esac
