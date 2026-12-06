#!/usr/bin/env bash
# ALI-CFM ST/CITE-100D: joint velocity + NLL(t=0), eight GPU-1 workers, <=16 GB.
# 256 balanced configurations/dataset; bounded 24-hour window, resumable.
set -euo pipefail

FLOW2PC_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
FLOW2PC_PYTHON="${FLOW2PC_PYTHON:-/data/nvidia/conda_envs/uffm/bin/python}"
FLOW2PC_WINDOW="${FLOW2PC_INITIAL_NLL_WALLTIME:-24h}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${FLOW2PC_REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"

flow2pc_command=(
  "${FLOW2PC_PYTHON}" "${FLOW2PC_REPO}/scripts/run_source_nll_pilot.py"
  --nll-scope initial --method alicfm --datasets st cite100
  --preset-subdir intensive --checkpoint-selection validation_objective
  --direct-pc-only
  --weights 0.001 0.003 0.01 0.03 0.1 0.3 1 1.5 3 10
  --learning-rates 0.0001 0.0003 0.001 0.002 0.003 0.005
  --latents 128 192 256 --time-features 16 32 64 128
  --training-seeds 0 --step-budgets 20000
  --configs-per-dataset 256 --grid-seed 20261205
  --gpus 1 --gpu-memory-budget-gb 16
  --workers-per-gpu 8 --max-parallel 8 --threads 2 --min-free-gb 1.5
  --worker-retries 1 --retry-incomplete
  --output-root "${FLOW2PC_INITIAL_NLL_OUTPUT_ROOT:-/data/lthung/flow2pc/distill/alicfm-initial-nll-intensive-v1}"
  --mode "${WANDB_MODE:-online}"
)

# Later flags override defaults; keep identical scientific flags when resuming.
if [[ "${FLOW2PC_WINDOW}" == 0 ]]; then
  exec "${flow2pc_command[@]}" "$@"
fi
if ! command -v timeout >/dev/null 2>&1; then
  echo "GNU timeout is required; set FLOW2PC_INITIAL_NLL_WALLTIME=0 for an untimed queue." >&2
  exit 1
fi
flow2pc_exit=0
timeout --signal=INT --kill-after=2m "${FLOW2PC_WINDOW}" \
  "${flow2pc_command[@]}" "$@" || flow2pc_exit=$?
if [[ "${flow2pc_exit}" == 124 ]]; then
  echo "24-hour window ended. Rerun the same command to resume unfinished students and skip completed ones."
  exit 0
fi
exit "${flow2pc_exit}"
