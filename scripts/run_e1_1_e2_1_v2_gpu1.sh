#!/usr/bin/env bash
# E1.1 + E2.1 (v2) for the promoted main_results students and their bound frozen teachers.
#   E1.1: adds `{Teacher} + KDE (1k|10k)` NLL rows (full-D Gaussian KDE on teacher ODE samples,
#         same held-out rows as the Flow2PC NLL, raw coordinates, total nats).
#   E2.1: exhaustive masks through 5D, seeded random masks above 5D; KDE Scott bandwidth from the number
#         of distinct teacher bank rows, and cold latency/speedup that include the timed teacher
#         ODE sample-bank generation required for every evaluated t (amortized over all queries
#         at t), plus the unamortized ODE bank time per time point and time-to-first-batch
#         latency/speedup (ODE bank for a t with no cached bank + one query batch).
#   Summarize writes tables/combined_e1_1_e2_1.{md,csv} joining both experiments per method.
#
# Physical GPU 1 only, <= 16 GB combined worker VRAM budget shared with other Flow2PC queues.
# E2.1 jobs run isolated (1 worker) for clean latency timing.
# Defaults to --prepare (Torch-free config generation & validation only).
#   scripts/run_e1_1_e2_1_v2_gpu1.sh                      # prepare a fresh batch
#   scripts/run_e1_1_e2_1_v2_gpu1.sh --launch             # prepare + run on GPU 1
#   scripts/run_e1_1_e2_1_v2_gpu1.sh --launch --resume-batch <BATCH_DIR>
#   scripts/run_e1_1_e2_1_v2_gpu1.sh --summarize --resume-batch <BATCH_DIR>
set -euo pipefail

FLOW2PC_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
FLOW2PC_PYTHON="${FLOW2PC_PYTHON:-/data/nvidia/conda_envs/uffm/bin/python}"
KDE_BANK_SIZES="${KDE_BANK_SIZES:-1000 10000}"
OUTPUT_PARENT="${OUTPUT_PARENT:-${FLOW2PC_REPO}/outputs/experiments/main_results_e1_1_e2_1_v2}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${FLOW2PC_REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"

has_mode=0
has_resume=0
has_output=0
for arg in "$@"; do
  case "$arg" in
    --prepare|--launch|--summarize) has_mode=1 ;;
    --resume-batch|--resume-batch=*) has_resume=1 ;;
    --output-root|--output-root=*) has_output=1 ;;
  esac
done

mode_args=()
if [[ "${has_mode}" == 0 ]]; then
  mode_args=(--prepare)
fi

output_args=()
if [[ "${has_resume}" == 0 && "${has_output}" == 0 ]]; then
  output_args=(--output-root "${OUTPUT_PARENT}/$(date -u +%Y%m%dT%H%M%SZ)")
fi

# shellcheck disable=SC2206
bank_args=(--e1-1-teacher-kde-bank-sizes ${KDE_BANK_SIZES} --e2-1-kde-bank-sizes ${KDE_BANK_SIZES})

exec "${FLOW2PC_PYTHON}" "${FLOW2PC_REPO}/scripts/run_main_results_e1_e2.py" \
  --python "${FLOW2PC_PYTHON}" \
  --experiments e1_1 e2_1 \
  "${bank_args[@]}" \
  --e2-1-mask-mode auto \
  --kde-bandwidth-count unique \
  --gpu 1 \
  --gpu-memory-budget-gb 16 \
  --workers-per-gpu 2 \
  --e2-1-workers 1 \
  --min-free-gb 4 \
  --threads 4 \
  --share-gpu-budget \
  "${output_args[@]}" \
  "${mode_args[@]}" \
  "$@"
