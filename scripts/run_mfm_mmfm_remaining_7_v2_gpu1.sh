#!/usr/bin/env bash
# Prepare by default; --launch explicitly starts training. GPU 1, shared 16 GB.
set -euo pipefail
FLOW2PC_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export FLOW2PC_WORKERS_PER_GPU="${FLOW2PC_WORKERS_PER_GPU:-2}"
exec bash "${FLOW2PC_REPO}/scripts/run_mfm_mmfm_source_nll_gpu1.sh" \
  --tuning-preset remaining-7-v2 "$@"
