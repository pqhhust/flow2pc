#!/usr/bin/env bash
# Top five ST/CITE100 recipes x 10k/15k x four seeds = 80 fresh students.
# Four additional workers alongside the existing sweep on physical GPU1.
# Both sweeps share one combined 16 decimal GB budget; nine-hour window.
set -euo pipefail

FLOW2PC_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
FLOW2PC_PYTHON="${FLOW2PC_PYTHON:-/data/nvidia/conda_envs/uffm/bin/python}"
FLOW2PC_WINDOW="${FLOW2PC_SHORT_BUDGET_WALLTIME:-9h}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${FLOW2PC_REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"

flow2pc_recipes=()
for flow2pc_rank in 01 02 03 04 05; do
  for flow2pc_dataset in st cite100; do
    flow2pc_recipes+=("${FLOW2PC_REPO}/configs/distill/alicfm/source_anchor/short_budget/rank${flow2pc_rank}/alicfm_${flow2pc_dataset}_hclt.yaml")
  done
done

flow2pc_command=(
  "${FLOW2PC_PYTHON}" "${FLOW2PC_REPO}/scripts/run_source_nll_pilot.py"
  --nll-scope initial --method alicfm --datasets st cite100
  --recipe-configs "${flow2pc_recipes[@]}"
  --checkpoint-selection validation_objective --direct-pc-only
  --training-seeds 0 1 2 3 --step-budgets 10000 15000
  --configs-per-dataset 40 --grid-seed 20261206
  --gpus 1 --gpu-memory-budget-gb 16
  --share-gpu-budget
  --workers-per-gpu 4 --max-parallel 4 --threads 2 --min-free-gb 2
  --worker-retries 1 --retry-incomplete
  --output-root "${FLOW2PC_SHORT_BUDGET_OUTPUT_ROOT:-/data/lthung/flow2pc/distill/alicfm-initial-nll-short-budget-v1}"
  --mode "${WANDB_MODE:-online}"
)

# The companion queue counts both cohorts; the existing sweep need not stop.
# Later flags override defaults. Keep scientific flags identical on resume.
if [[ "${FLOW2PC_WINDOW}" == 0 ]]; then
  exec "${flow2pc_command[@]}" "$@"
fi
if ! command -v timeout >/dev/null 2>&1; then
  echo "GNU timeout is required; set FLOW2PC_SHORT_BUDGET_WALLTIME=0 for an untimed queue." >&2
  exit 1
fi
flow2pc_exit=0
timeout --signal=INT --kill-after=2m "${FLOW2PC_WINDOW}" \
  "${flow2pc_command[@]}" "$@" || flow2pc_exit=$?
if [[ "${flow2pc_exit}" == 124 ]]; then
  echo "${FLOW2PC_WINDOW} window ended; workers stopped. Rerun this command to resume saved last.pt checkpoints and skip completed students."
  exit 0
fi
exit "${flow2pc_exit}"
