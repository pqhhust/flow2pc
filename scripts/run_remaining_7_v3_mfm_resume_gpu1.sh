#!/usr/bin/env bash
# Resume the interrupted MFM LiDAR/Sphere remaining-7-v3 batch.
set -euo pipefail

ROOT="/data/pqhung_group/pdtung/flow2pc"
BATCH="$ROOT/outputs/distill/source-nll-direct/remaining-7-v3/20261218T014632Z-c3c75c24"
PYTHON="${FLOW2PC_PYTHON:-/data/nvidia/conda_envs/uffm/bin/python}"
MIN_DISK_FREE_GIB="${FLOW2PC_MIN_DISK_FREE_GIB:-20}"

[[ -f "$BATCH/sweep_manifest.json" ]] || { echo "Missing batch manifest: $BATCH" >&2; exit 1; }
[[ -x "$PYTHON" ]] || { echo "Python is not executable: $PYTHON" >&2; exit 1; }
[[ "$MIN_DISK_FREE_GIB" =~ ^[0-9]+$ ]] || { echo "Invalid disk threshold: $MIN_DISK_FREE_GIB" >&2; exit 1; }

cd "$ROOT"
"$PYTHON" - "$BATCH/sweep_manifest.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
jobs = manifest["jobs"]
expected = {("mfm", "lidar"), ("mfm", "sphere")}
actual = {(job["method"], job["profile"]) for job in jobs}
if len(jobs) != 12 or actual != expected or manifest.get("tuning_preset") != "remaining-7-v3":
    raise SystemExit(f"Unexpected resume batch: {len(jobs)} jobs, targets={sorted(actual)}")
for name, recorded in manifest["runtime_sha256"].items():
    if name == "scripts/run_mfm_mmfm_source_nll.py":
        continue  # Reviewed changes: v4 preparation and worker memory allocation.
    current = hashlib.sha256(Path(name).read_bytes()).hexdigest()
    if current != recorded:
        raise SystemExit(f"Training source changed since batch preparation: {name}")
PY

free_kib="$(df -Pk "$ROOT" | awk 'NR == 2 {print $4}')"
if (( free_kib < MIN_DISK_FREE_GIB * 1024 * 1024 )); then
  echo "Insufficient free space on /data: need ${MIN_DISK_FREE_GIB} GiB; have $((free_kib / 1024 / 1024)) GiB" >&2
  exit 1
fi

mkdir -p "$BATCH/_runtime/tmp"
export TMPDIR="$BATCH/_runtime/tmp"
export PYTHONDONTWRITEBYTECODE=1
export FLOW2PC_ALLOW_MFM_ADAPTER_DRIFT=1

setsid "$PYTHON" scripts/run_mfm_mmfm_source_nll.py \
  --python "$PYTHON" \
  --launch \
  --resume-batch "$BATCH" \
  --retry-incomplete \
  --gpu 1 \
  --workers-per-gpu "${FLOW2PC_WORKERS_PER_GPU:-12}" \
  --gpu-memory-budget-gb 12.0 \
  --share-gpu-budget \
  --min-free-gb "${FLOW2PC_MIN_FREE_GB:-2.0}" \
  --threads "${FLOW2PC_THREADS:-4}" \
  --poll-seconds "${FLOW2PC_POLL_SECONDS:-20}" \
  </dev/null >> "$BATCH/launcher.resume.log" 2>&1 &

echo "Launcher PID=$!; log: $BATCH/launcher.resume.log"
