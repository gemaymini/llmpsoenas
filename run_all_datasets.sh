#!/usr/bin/env bash
# Sequentially run LLM-PSO-NAS experiments across CIFAR-10, CIFAR-100, and ImageNet16-120.
#
# Usage examples:
#   # 1) Default sequential 10-seed runs (prompt hides explicit 'NAS-Bench-201' name by default):
#   ./run_all_datasets.sh
#
#   # 2) Specify custom output root or benchmark cache path:
#   OUTPUT_ROOT=results/V1_2 BENCHMARK_PATH=~/nas/NAS-Bench-201-v1_1-096897.acc_cache.pkl ./run_all_datasets.sh
#
#   # 3) Enable explicit 'NAS-Bench-201' search space mention in prompt (or pass extra CLI flags):
#   ./run_all_datasets.sh --show-nasbench201

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Prefer local virtualenv Python if available, unless PYTHON_BIN is explicitly provided
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "${SCRIPT_DIR}/.venv/bin/python" ]]; then
    PYTHON_BIN="${SCRIPT_DIR}/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  else
    PYTHON_BIN="python"
  fi
fi

# Auto-detect benchmark table path (.acc_cache.pkl preferred over .pth) unless overridden
BENCHMARK_PATH="${BENCHMARK_PATH:-${NASBENCH201_PATH:-}}"
if [[ -z "${BENCHMARK_PATH}" ]]; then
  CANDIDATE_PATHS=(
    "${SCRIPT_DIR}/NAS-Bench-201-v1_1-096897.acc_cache.pkl"
    "${HOME}/nas/NAS-Bench-201-v1_1-096897.acc_cache.pkl"
    "/root/nas/NAS-Bench-201-v1_1-096897.acc_cache.pkl"
    "${SCRIPT_DIR}/NAS-Bench-201-v1_1-096897.pth"
    "${HOME}/nas/NAS-Bench-201-v1_1-096897.pth"
  )
  for cand in "${CANDIDATE_PATHS[@]}"; do
    if [[ -e "${cand}" ]]; then
      BENCHMARK_PATH="${cand}"
      break
    fi
  done
fi

# Read default hyperparameters directly from llm_pso_nas/config.py (overridable via env vars)
{
  IFS= read -r _CFG_MODEL
  IFS= read -r _CFG_API_BASE
  IFS= read -r _CFG_EFFORT
  IFS= read -r _CFG_NO_THINKING
  IFS= read -r _CFG_SHOW_NB201
  IFS= read -r _CFG_PROXY
  IFS= read -r _CFG_DEVICE
  IFS= read -r _CFG_NUM_PARTICLES
  IFS= read -r _CFG_BATCH_SIZE
  IFS= read -r _CFG_MAX_ITERS
  IFS= read -r _CFG_WARMUP
  IFS= read -r _CFG_PATIENCE
  IFS= read -r _CFG_BUDGET
  IFS= read -r _CFG_SEED
  IFS= read -r _CFG_OUTPUT_ROOT
} < <(
  "${PYTHON_BIN}" -c '
from llm_pso_nas.config import LLMConfig, ProxyConfig, PSOConfig

raw_effort = (LLMConfig.reasoning_effort or "").strip().lower()
disable_aliases = {"none", "disabled", "off", "false"}
if LLMConfig.thinking is False or raw_effort in disable_aliases:
    no_thinking = "1"
elif LLMConfig.thinking is True or bool(raw_effort):
    no_thinking = "0"
else:
    no_thinking = "1"
effort = (
    raw_effort
    if raw_effort in ("low", "medium", "high", "minimal", "none")
    else ("low" if no_thinking == "0" else "none")
)
budget = PSOConfig.max_true_queries if PSOConfig.max_true_queries is not None else 0
vals = [
    LLMConfig.model,
    LLMConfig.api_base,
    effort,
    no_thinking,
    "1" if PSOConfig.show_nasbench201 else "0",
    ProxyConfig.proxy_name,
    ProxyConfig.device,
    PSOConfig.num_particles,
    PSOConfig.llm_batch_size,
    PSOConfig.max_iters,
    PSOConfig.warmup_iters,
    PSOConfig.early_stop_patience,
    budget,
    PSOConfig.seed,
    PSOConfig.output_dir,
]
print("\n".join(str(v) for v in vals))
'
)

MODEL="${MODEL:-${_CFG_MODEL}}"
API_BASE="${API_BASE:-${_CFG_API_BASE}}"
REASONING_EFFORT="${REASONING_EFFORT:-${_CFG_EFFORT}}"
if [[ -z "${NO_THINKING:-}" ]]; then
  if [[ "${REASONING_EFFORT}" != "none" ]]; then
    NO_THINKING="0"
  else
    NO_THINKING="${_CFG_NO_THINKING}"
  fi
fi
SHOW_NASBENCH201="${SHOW_NASBENCH201:-${_CFG_SHOW_NB201}}"  # 0 -> omit NAS-Bench-201 name; 1 -> pass --show-nasbench201

PROXY="${PROXY:-${_CFG_PROXY}}"
DEVICE="${DEVICE:-${_CFG_DEVICE}}"
NUM_PARTICLES="${NUM_PARTICLES:-${_CFG_NUM_PARTICLES}}"
LLM_BATCH_SIZE="${LLM_BATCH_SIZE:-${_CFG_BATCH_SIZE}}"
MAX_ITERS="${MAX_ITERS:-${_CFG_MAX_ITERS}}"
WARMUP_ITERS="${WARMUP_ITERS:-${_CFG_WARMUP}}"
PATIENCE="${PATIENCE:-${_CFG_PATIENCE}}"
MAX_TRUE_QUERIES="${MAX_TRUE_QUERIES:-${_CFG_BUDGET}}"
SEED="${SEED:-${_CFG_SEED}}"
NUM_RUNS="${NUM_RUNS:-10}"
RESUME_IF_EXISTS="${RESUME_IF_EXISTS:-1}"  # 1 -> auto-resume unfinished runs if output dir exists
OUTPUT_ROOT="${OUTPUT_ROOT:-${_CFG_OUTPUT_ROOT}}"

EXTRA_ARGS=("$@")
IS_MOCK=0
for arg in "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"; do
  if [[ "${arg}" == "--mock" ]]; then
    IS_MOCK=1
  fi
done

if [[ "${IS_MOCK}" -eq 0 && -z "${BENCHMARK_PATH}" ]]; then
  echo "[ERROR] No NAS-Bench-201 benchmark file found. Set BENCHMARK_PATH=/path/to/NAS-Bench-201-v1_1-096897.acc_cache.pkl (or .pth)." >&2
  exit 1
fi

DATASETS=("ImageNet16-120" "cifar10" "cifar100" )
OUT_SUBDIRS=("ImageNet_multiseed" "cifar10_multiseed" "cifar100_multiseed" )

echo "========================================================================"
echo "Starting Sequential 3-Dataset LLM-PSO-NAS Experiments"
echo "  Python         : ${PYTHON_BIN}"
echo "  Model          : ${MODEL} (${API_BASE})"
echo "  Benchmark Path : ${BENCHMARK_PATH:-<mock>}"
echo "  Proxy / Device : ${PROXY} / ${DEVICE}"
echo "  Swarm / Iters  : N=${NUM_PARTICLES}, batch=${LLM_BATCH_SIZE}, max_iters=${MAX_ITERS}, warmup=${WARMUP_ITERS}, patience=${PATIENCE}, budget=${MAX_TRUE_QUERIES}"
echo "  Seeds          : base_seed=${SEED}, num_runs=${NUM_RUNS}"
echo "  Show Space Name: ${SHOW_NASBENCH201}"
echo "  Output Root    : ${OUTPUT_ROOT}"
echo "========================================================================"

TOTAL_START_TS="$(date +%s)"

for idx in "${!DATASETS[@]}"; do
  DATASET="${DATASETS[$idx]}"
  SUBDIR="${OUT_SUBDIRS[$idx]}"
  OUT_DIR="${OUTPUT_ROOT}/${SUBDIR}"
  mkdir -p "${OUT_DIR}"

  CMD=(
    "${PYTHON_BIN}" "${SCRIPT_DIR}/main.py"
    --model "${MODEL}"
    --api-base "${API_BASE}"
    --reasoning-effort "${REASONING_EFFORT}"
    --dataset "${DATASET}"
    --proxy "${PROXY}"
    --device "${DEVICE}"
    --num-particles "${NUM_PARTICLES}"
    --llm-batch-size "${LLM_BATCH_SIZE}"
    --max-iters "${MAX_ITERS}"
    --warmup-iters "${WARMUP_ITERS}"
    --patience "${PATIENCE}"
    --max-true-queries "${MAX_TRUE_QUERIES}"
    --seed "${SEED}"
    --num-runs "${NUM_RUNS}"
    --output-dir "${OUT_DIR}"
  )

  if [[ -n "${BENCHMARK_PATH}" && "${IS_MOCK}" -eq 0 ]]; then
    CMD+=(--benchmark-path "${BENCHMARK_PATH}")
  fi
  if [[ "${NO_THINKING}" == "1" ]]; then
    CMD+=(--no-thinking)
  fi
  if [[ "${SHOW_NASBENCH201}" == "1" ]]; then
    CMD+=(--show-nasbench201)
  fi
  if [[ "${RESUME_IF_EXISTS}" == "1" ]]; then
    CMD+=(--resume-if-exists)
  fi
  if [[ "${#EXTRA_ARGS[@]}" -gt 0 ]]; then
    CMD+=("${EXTRA_ARGS[@]}")
  fi

  STEP_NUM=$((idx + 1))
  echo ""
  echo ">>> [${STEP_NUM}/${#DATASETS[@]}] Running dataset '${DATASET}' -> ${OUT_DIR} ($(date '+%Y-%m-%d %H:%M:%S'))"
  DS_START_TS="$(date +%s)"

  "${CMD[@]}" 2>&1 | tee -a "${OUT_DIR}/run.log"

  DS_ELAPSED=$(( $(date +%s) - DS_START_TS ))
  echo "<<< [${STEP_NUM}/${#DATASETS[@]}] Completed '${DATASET}' in ${DS_ELAPSED}s (summary: ${OUT_DIR}/multi_seed_summary.json)"
done

TOTAL_ELAPSED=$(( $(date +%s) - TOTAL_START_TS ))
echo ""
echo "========================================================================"
echo "All 3 dataset experiments finished successfully in ${TOTAL_ELAPSED}s."
echo "Results saved under: ${OUTPUT_ROOT}"
echo "========================================================================"
