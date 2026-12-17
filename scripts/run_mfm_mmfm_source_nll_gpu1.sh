#!/usr/bin/env bash
# MFM & MMFM joint source_nll(t=0) + velocity_mse distillation (direct_w1 selection).
# Physical GPU 1 only, <= 16 GB combined worker VRAM budget.
# Defaults to --prepare (generates & validates configs only). Pass --launch to run,
# or --dry-run to print the planned teacher/trial inventory without writing files.
set -euo pipefail

FLOW2PC_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
FLOW2PC_PYTHON="${FLOW2PC_PYTHON:-/data/nvidia/conda_envs/uffm/bin/python}"
FLOW2PC_GPU_MEMORY_BUDGET_GB="${FLOW2PC_GPU_MEMORY_BUDGET_GB:-16.0}"
FLOW2PC_WORKERS_PER_GPU="${FLOW2PC_WORKERS_PER_GPU:-16}"
FLOW2PC_MIN_FREE_GB="${FLOW2PC_MIN_FREE_GB:-2.0}"
FLOW2PC_THREADS="${FLOW2PC_THREADS:-4}"
FLOW2PC_POLL_SECONDS="${FLOW2PC_POLL_SECONDS:-20}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${FLOW2PC_REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"

has_mode=0
passthrough_args=()
for arg in "$@"; do
  case "$arg" in
    --dry-run)
      has_mode=1
      ;;
    --prepare|--launch|--summarize)
      has_mode=1
      passthrough_args+=("$arg")
      ;;
    *)
      passthrough_args+=("$arg")
      ;;
  esac
done

mode_args=()
if [[ "${has_mode}" == 0 ]]; then
  mode_args=(--prepare)
fi

exec "${FLOW2PC_PYTHON}" "${FLOW2PC_REPO}/scripts/run_mfm_mmfm_source_nll.py" \
  --python "${FLOW2PC_PYTHON}" \
  --gpu 1 \
  --gpu-memory-budget-gb "${FLOW2PC_GPU_MEMORY_BUDGET_GB}" \
  --share-gpu-budget \
  --retry-incomplete \
  --workers-per-gpu "${FLOW2PC_WORKERS_PER_GPU}" \
  --min-free-gb "${FLOW2PC_MIN_FREE_GB}" \
  --threads "${FLOW2PC_THREADS}" \
  --poll-seconds "${FLOW2PC_POLL_SECONDS}" \
  --wandb-mode "${WANDB_MODE:-offline}" \
  "${mode_args[@]}" \
  "${passthrough_args[@]}"
