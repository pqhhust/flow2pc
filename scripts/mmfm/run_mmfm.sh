#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ $# -lt 2 ]]; then
  echo 'Usage: bash scripts/mmfm/run_mmfm.sh pretrain|distill|evaluate PROFILE [hclt|gaussian|teacher] [--dry-run] [CLI options]' >&2
  exit 2
fi
stage="$1"
profile="$2"
shift 2
if [[ "$stage" == pretrain && "$profile" == all ]]; then
  exec "${FLOW2PC_PYTHON:-python}" "$repo_root/scripts/mmfm/run_all.py" "$@"
fi
case "$profile" in *[!a-zA-Z0-9_]*|'') echo 'Invalid profile' >&2; exit 2;; esac
case "$stage" in
  pretrain) config="$repo_root/configs/pretrain/mmfm/mmfm_$profile.yaml";;
  distill|evaluate)
    kind=hclt
    if [[ ${1:-} != --* && $# -gt 0 ]]; then kind="$1"; shift; fi
    case "$kind" in hclt|gaussian|teacher) ;; *) echo 'Invalid role/student' >&2; exit 2;; esac
    config="$repo_root/configs/$stage/mmfm/mmfm_${profile}_${kind}.yaml";;
  *) echo 'Invalid stage' >&2; exit 2;;
esac
[[ -f "$config" ]] || { echo "Missing config: $config" >&2; exit 2; }
args=()
for arg in "$@"; do
  if [[ "$arg" == --dry-run ]]; then args+=(--validate-only); else args+=("$arg"); fi
done
export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$repo_root"
if [[ "$stage" == pretrain && ( "$profile" == cite5 || "$profile" == cite50 || "$profile" == cite100 || "$profile" == multi5 || "$profile" == multi50 || "$profile" == multi100 ) ]]; then
  for arg in "${args[@]}"; do
    case "$arg" in
      data.root=*|--set=data.root=*|output.dir=*|--set=output.dir=*)
        echo 'Single-cell fold runs use separate data and output paths; do not override data.root or output.dir.' >&2
        exit 2;;
    esac
  done
  configs=("$repo_root/configs/pretrain/mmfm/mmfm_${profile}.yaml"
           "$repo_root/configs/pretrain/mmfm/mmfm_${profile}_holdout2.yaml")
  validate_args=()
  for arg in "${args[@]}"; do
    [[ "$arg" == --validate-only ]] || validate_args+=("$arg")
  done
  for fold_config in "${configs[@]}"; do
    [[ -f "$fold_config" ]] || { echo "Missing config: $fold_config" >&2; exit 2; }
    "${FLOW2PC_PYTHON:-python}" main.py --config "$fold_config" --validate-only "${validate_args[@]}"
  done
  for arg in "${args[@]}"; do
    [[ "$arg" != --validate-only ]] || exit 0
  done
  for fold_config in "${configs[@]}"; do
    "${FLOW2PC_PYTHON:-python}" main.py --config "$fold_config" --set "wandb.group=${profile}-mmfm" "${args[@]}"
  done
  exit 0
fi
exec "${FLOW2PC_PYTHON:-python}" main.py --config "$config" "${args[@]}"
