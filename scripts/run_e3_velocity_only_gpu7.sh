#!/usr/bin/env bash
# Frozen velocity-only baselines: 30 E3.1 + 26 E3.2 tasks, one GPU-1 queue.
# No training and no time limit.
set -euo pipefail

FLOW2PC_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export FLOW2PC_E3_OUTPUT_ROOT="${FLOW2PC_E3_OUTPUT_ROOT:-/data/lthung/flow2pc/experiments/velocity-only-e3-v1}"
exec bash "${FLOW2PC_REPO}/scripts/run_e3_frozen_students_gpu1.sh" \
  --preset-subdir velocity_only "$@"
