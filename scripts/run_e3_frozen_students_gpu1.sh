#!/usr/bin/env bash
# Frozen students: E3.1/E3.2, one GPU-1 queue; default velocity-only cohort.
# No training and no time limit. Repeated commands skip completed evaluations.
set -euo pipefail

FLOW2PC_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
FLOW2PC_PYTHON="${FLOW2PC_PYTHON:-/data/nvidia/conda_envs/uffm/bin/python}"
FLOW2PC_E3_PHASE=e3_all
flow2pc_extra=()
while (($#)); do
  case "$1" in
    --phase)
      if (($# < 2)); then echo "--phase needs both, e3_1 or e3_2" >&2; exit 2; fi
      case "$2" in
        both) FLOW2PC_E3_PHASE=e3_all ;;
        e3_1|e3_2) FLOW2PC_E3_PHASE="$2" ;;
        *) echo "--phase needs both, e3_1 or e3_2" >&2; exit 2 ;;
      esac
      shift 2 ;;
    --experiment|--experiment=*)
      echo "Use --phase both|e3_1|e3_2 so phase-specific outputs stay consistent." >&2
      exit 2 ;;
    *) flow2pc_extra+=("$1"); shift ;;
  esac
done
FLOW2PC_E3_ROOT="${FLOW2PC_E3_OUTPUT_ROOT:-/data/lthung/flow2pc/experiments/velocity-only-e3-v1}"
if [[ "${FLOW2PC_E3_PHASE}" != e3_all ]]; then
  FLOW2PC_E3_ROOT="${FLOW2PC_E3_ROOT}/${FLOW2PC_E3_PHASE}"
fi
export PYTHONDONTWRITEBYTECODE=1

exec "${FLOW2PC_PYTHON}" "${FLOW2PC_REPO}/scripts/run_experiments.py" \
  --experiment "${FLOW2PC_E3_PHASE}" --preset-subdir velocity_only \
  --methods alicfm otpfm --datasets all \
  --gpus 1 --gpu-memory-budget-gb 16 \
  --workers-per-gpu 8 --max-parallel 8 --threads 2 --min-free-gb 1.5 \
  --output-root "${FLOW2PC_E3_ROOT}" --mode "${WANDB_MODE:-online}" \
  "${flow2pc_extra[@]}"
