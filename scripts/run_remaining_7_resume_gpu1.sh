#!/usr/bin/env bash
# Resume the previously launched remaining-7 batch. Does not prepare a new batch.
set -euo pipefail

ROOT="/data/pqhung_group/pdtung/flow2pc"
BATCH="$ROOT/outputs/distill/source-nll-direct/remaining-7/20261214T152400Z-c5b7d62c"
PYTHON="${FLOW2PC_PYTHON:-/data/nvidia/conda_envs/uffm/bin/python}"

[[ -f "$BATCH/sweep_manifest.json" ]] || { echo "Missing batch manifest: $BATCH" >&2; exit 1; }
[[ -x "$PYTHON" ]] || { echo "Python is not executable: $PYTHON" >&2; exit 1; }

mkdir -p "$BATCH/_runtime/tmp"
export TMPDIR="$BATCH/_runtime/tmp"
export PYTHONDONTWRITEBYTECODE=1
cd "$ROOT"

setsid "$PYTHON" scripts/run_mfm_mmfm_source_nll.py \
  --python "$PYTHON" \
  --launch \
  --resume-batch "$BATCH" \
  --retry-incomplete \
  --gpu 1 \
  --workers-per-gpu "${FLOW2PC_WORKERS_PER_GPU:-16}" \
  --gpu-memory-budget-gb "${FLOW2PC_GPU_MEMORY_BUDGET_GB:-16.0}" \
  --share-gpu-budget \
  --min-free-gb "${FLOW2PC_MIN_FREE_GB:-2.0}" \
  --threads "${FLOW2PC_THREADS:-4}" \
  --poll-seconds "${FLOW2PC_POLL_SECONDS:-20}" \
  </dev/null >> "$BATCH/launcher.resume.log" 2>&1 &

echo "Launcher PID=$!; log: $BATCH/launcher.resume.log"
