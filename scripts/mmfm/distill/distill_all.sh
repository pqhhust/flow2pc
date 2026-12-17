#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
if [[ " ${*} " == *" --finish-batch "* || " ${*} " == *" --start-batch "* ]]; then
  exec env -u FLOW2PC_REPO_ROOT "${PYTHON:-python}" "$repo_root/scripts/mmfm/finish_main_results.py" "$@"
fi
if [[ " ${*} " == *" --launch "* ]]; then
  echo "The legacy launcher does not enforce the GPU 7 / 16 GiB policy; prepare a batch, then use --start-batch ID --launch." >&2
  exit 2
fi
exec env -u FLOW2PC_REPO_ROOT "${PYTHON:-python}" "$repo_root/scripts/mmfm/distill_main_results.py" "$@"
