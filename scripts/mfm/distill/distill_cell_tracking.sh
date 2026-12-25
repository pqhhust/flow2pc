#!/usr/bin/env bash
set -euo pipefail

# No arguments: inspect only. Pass --prepare or --launch explicitly.
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
exec env -u FLOW2PC_REPO_ROOT "${PYTHON:-python}" "$repo_root/scripts/mfm/distill_main_results.py" "$@" --profiles cell_tracking --cell-tracking-full-mask
