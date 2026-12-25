#!/usr/bin/env bash
# Compute E1.1, E1.2, and E2.1 metrics from main_results students and bound frozen teachers.
# Physical GPU 1 only, <= 16 GB combined worker VRAM budget.
# Defaults to --prepare (generates & validates configs only). Pass --launch to run on GPU 1.
set -euo pipefail

FLOW2PC_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
FLOW2PC_PYTHON="${FLOW2PC_PYTHON:-/data/nvidia/conda_envs/uffm/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${FLOW2PC_REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"

has_mode=0
for arg in "$@"; do
  case "$arg" in
    --prepare|--launch|--summarize)
      has_mode=1
      break
      ;;
  esac
done

mode_args=()
if [[ "${has_mode}" == 0 ]]; then
  mode_args=(--prepare)
fi

exec "${FLOW2PC_PYTHON}" "${FLOW2PC_REPO}/scripts/run_main_results_e1_e2.py" \
  --python "${FLOW2PC_PYTHON}" \
  --gpu 1 \
  --gpu-memory-budget-gb 16 \
  --workers-per-gpu 2 \
  --e2-1-workers 1 \
  --min-free-gb 4 \
  --threads 4 \
  "${mode_args[@]}" \
  "$@"
