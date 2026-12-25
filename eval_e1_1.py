#!/usr/bin/env python3
"""E1.1: Marginal Distribution Reconstruction (`to real`) CLI and Python entrypoint.

Supports:
  1. Synthetic Gaussian verification:
       python eval_e1_1.py --demo --n-samples 2000 --seeds 0 1 2 3 4 --output-dir outputs/e1_1_demo
  2. Single E1.1 experiment config (same format as E3.1/E3.2):
       python eval_e1_1.py --config configs/experiments/e1_1/alicfm/alicfm_arch_hclt.yaml
  3. Multi-method comparison (MFM, MMFM, OTP-FM, ALI-CFM + Flow2PC):
       python eval_e1_1.py --configs mfm.yaml mmfm.yaml otpfm.yaml alicfm.yaml --output-dir outputs/e1_1_all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow direct invocation (`python eval_e1_1.py ...`) without editable install.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from flow2pc.experiments import run as run_experiment
from flow2pc.experiments.e1_1.metrics import (
    EM_DASH,
    TABLE_COLUMNS,
    MarginalModel,
    compute_nll,
    compute_w1,
    compute_w2,
    evaluate_models,
    format_mean_std,
    format_summary_table,
    run_gaussian_demo,
)
from flow2pc.experiments.e1_1.runner import _resolve_selection
from flow2pc.experiments.io import write_csv
from flow2pc.utils.config import load_config

__all__ = [
    "EM_DASH",
    "TABLE_COLUMNS",
    "MarginalModel",
    "compute_w1",
    "compute_w2",
    "compute_nll",
    "evaluate_models",
    "format_mean_std",
    "format_summary_table",
    "run_gaussian_demo",
    "main",
]


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Flow2PC E1.1: Marginal Distribution Reconstruction (to real)"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--demo",
        action="store_true",
        help="Run quick end-to-end verification on synthetic Gaussian marginals",
    )
    mode.add_argument(
        "--config",
        help="Run a single E1.1 YAML config (Experiment 3 format)",
    )
    mode.add_argument(
        "--configs",
        nargs="+",
        help="Run multiple E1.1 YAML configs and aggregate into one 4-column table & CSV",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Resolve config and checkpoint selection metadata without loading models/GPU",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a YAML setting (for --config / --configs)",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=2000,
        help="Sample count N per time and seed for --demo (default: 2000)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="Random seeds for --demo (default: 0 1 2 3 4)",
    )
    parser.add_argument(
        "--times",
        type=float,
        nargs="+",
        default=[0.25, 0.5, 0.75, 1.0],
        help="Evaluation times for --demo (default: 0.25 0.5 0.75 1.0)",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=2,
        help="State dimension for --demo (default: 2)",
    )
    parser.add_argument(
        "--std-ddof",
        type=int,
        choices=(0, 1),
        default=1,
        help="Degrees of freedom for std across seeds in --demo (default: 1)",
    )
    parser.add_argument(
        "--output-dir",
        help="Directory to save CSV outputs (for --demo or --configs)",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)

    if args.demo:
        run_gaussian_demo(
            n_samples=args.n_samples,
            seeds=args.seeds,
            times=args.times,
            dim=args.dim,
            output_dir=args.output_dir,
            std_ddof=args.std_ddof,
            print_table=True,
        )
        return 0

    config_paths = [args.config] if args.config else list(args.configs)
    combined_table: list[dict] = []
    combined_summary: list[dict] = []

    for path in config_paths:
        config = load_config(path, args.set)
        if not isinstance(config, dict) or config.get("experiment") != "e1_1":
            raise ValueError(f"Expected an experiment: e1_1 config, got {path}")
        if args.validate_only:
            payload = {
                "config": config,
                "selection": _resolve_selection(config),
                "validation": "metadata only; no model, GPU or dataset loaded",
            }
            print(json.dumps(payload, indent=2))
            continue
        result = run_experiment(config)
        combined_table.extend(result.get("table", []))
        combined_summary.extend(result.get("summary", []))

    if args.validate_only:
        return 0

    if args.configs:
        print("\n=== Combined E1.1 Summary ===")
        print(format_summary_table(combined_table))
        if args.output_dir:
            out = Path(args.output_dir)
            out.mkdir(parents=True, exist_ok=True)
            write_csv(out / "table.csv", combined_table)
            write_csv(out / "summary.csv", combined_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
