#!/usr/bin/env bash
# Joint source_nll(t=0) + velocity_mse distillation wrapper for the 7 remaining datasets:
#   arch, beijing, cell_tracking, gom, knot, lidar, sphere
# across MFM and MMFM (14 pairs x 4 weights [0.5, 1.0, 1.5, 2.0] = 56 runs).
# Physical GPU 1 only, <= 16 GB combined worker VRAM budget (shared across repo workers).
#
# Usage:
#   1) Preview inventory only (no files written, no GPU used):
#        bash scripts/run_mfm_mmfm_remaining_7_gpu1.sh --dry-run
#   2) Prepare & schema-validate YAML configs + batch launch.sh (default, no GPU training):
#        bash scripts/run_mfm_mmfm_remaining_7_gpu1.sh
#   3) Prepare & launch detached background queue on physical GPU 1:
#        bash scripts/run_mfm_mmfm_remaining_7_gpu1.sh --daemon
#   4) Foreground launch or resume an existing batch on physical GPU 1:
#        bash scripts/run_mfm_mmfm_remaining_7_gpu1.sh --launch
#        bash scripts/run_mfm_mmfm_remaining_7_gpu1.sh --launch --resume-batch <BATCH_DIR>
#   5) Summarize a batch directory:
#        bash scripts/run_mfm_mmfm_remaining_7_gpu1.sh --summarize <BATCH_DIR>
set -euo pipefail

FLOW2PC_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_WRAPPER="${FLOW2PC_REPO}/scripts/run_mfm_mmfm_source_nll_gpu1.sh"
# Default 8 concurrent workers => 2.0 GB Torch allocator cap per worker within the 16.0 GB GPU 1 budget.
export FLOW2PC_WORKERS_PER_GPU="${FLOW2PC_WORKERS_PER_GPU:-8}"

daemon_mode=0
forward_args=()
for arg in "$@"; do
  if [[ "$arg" == "--daemon" ]]; then
    daemon_mode=1
  else
    forward_args+=("$arg")
  fi
done

if [[ "${daemon_mode}" == 1 ]]; then
  prep_out="$("${BASE_WRAPPER}" --tuning-preset remaining-7 --prepare "${forward_args[@]}")"
  printf '%s\n' "${prep_out}"
  batch_dir="$(printf '%s\n' "${prep_out}" | awk -F': ' '/^Batch directory: / {print $2; exit}')"
  if [[ -z "${batch_dir}" || ! -x "${batch_dir}/launch.sh" ]]; then
    echo "ERROR: Could not locate generated ${batch_dir}/launch.sh" >&2
    exit 1
  fi
  exec "${batch_dir}/launch.sh"
fi

exec "${BASE_WRAPPER}" --tuning-preset remaining-7 "${forward_args[@]}"
