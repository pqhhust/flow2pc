#!/usr/bin/env python3
"""E1.2: Continuous-Time & Dynamics Preservation CLI and Python entrypoint.

Supports:
  1. Synthetic velocity-field verification (`--dummy`):
       python eval_e1_2.py --dummy --n-samples 1000 --rk4-steps 100 --seeds 0 1 2 3 4 --output-dir outputs/e1_2_dummy
  2. Single E1.2 experiment config:
       python eval_e1_2.py --config configs/experiments/e1_2/alicfm/alicfm_arch_hclt.yaml
  3. Multi-method comparison (MFM, MMFM, OTP-FM, ALI-CFM → Flow2PC):
       python eval_e1_2.py --configs mfm.yaml mmfm.yaml otpfm.yaml alicfm.yaml --output-dir outputs/e1_2_all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow direct invocation (`python eval_e1_2.py ...`) without editable install.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from flow2pc.experiments import run as run_experiment
from flow2pc.experiments.e1_1.runner import _resolve_selection
from flow2pc.experiments.e1_2.metrics import (
    EM_DASH,
    TABLE_COLUMNS,
    VelocityField,
    VelocityPair,
    compute_endpoint_rmse,
    compute_rel_l2_velocity,
    compute_trajectory_rmse,
    evaluate_pairs,
    format_mean_std,
    format_summary_table,
    rk4_integrate,
    run_dummy_demo,
)
from flow2pc.experiments.io import write_csv
from flow2pc.utils.config import load_config

__all__ = [
    "EM_DASH",
    "TABLE_COLUMNS",
    "VelocityField",
    "VelocityPair",
    "rk4_integrate",
    "compute_rel_l2_velocity",
    "compute_trajectory_rmse",
    "compute_endpoint_rmse",
    "evaluate_pairs",
    "format_mean_std",
    "format_summary_table",
    "run_dummy_demo",
    "main",
]


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Flow2PC E1.2: Continuous-Time & Dynamics Preservation"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dummy",
        action="store_true",
        help="Run quick end-to-end verification using synthetic continuous-time velocity fields",
    )
    mode.add_argument(
        "--config",
        help="Run a single E1.2 YAML config",
    )
    mode.add_argument(
        "--configs",
        nargs="+",
        help="Run multiple E1.2 YAML configs and aggregate into one 4-column table & CSV",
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
        default=1000,
        help="Held-out initial condition count N per seed for --dummy (default: 1000)",
    )
    parser.add_argument(
        "--rk4-steps",
        type=int,
        default=100,
        help="Number of fixed RK4 steps K on [0, 1] for --dummy (default: 100)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="Random seeds for --dummy (default: 0 1 2 3 4)",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=2,
        help="State dimension D for --dummy (default: 2)",
    )
    parser.add_argument(
        "--marginal-times",
        type=float,
        nargs="+",
        default=None,
        help="Optional list of multi-marginal times t in [0, 1] for per-marginal RMSE breakdown",
    )
    parser.add_argument(
        "--endpoint-mode",
        choices=("final", "marginals"),
        default="final",
        help="Report Endpoint RMSE at final t_K ('final') or averaged across --marginal-times ('marginals')",
    )
    parser.add_argument(
        "--std-ddof",
        type=int,
        choices=(0, 1),
        default=1,
        help="Degrees of freedom for std across seeds in --dummy (default: 1)",
    )
    parser.add_argument(
        "--output-dir",
        help="Directory to save CSV outputs (for --dummy or --configs)",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)

    if args.dummy:
        run_dummy_demo(
            n_samples=args.n_samples,
            rk4_steps=args.rk4_steps,
            seeds=args.seeds,
            dim=args.dim,
            marginal_times=args.marginal_times,
            endpoint_mode=args.endpoint_mode,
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
        if not isinstance(config, dict) or config.get("experiment") != "e1_2":
            raise ValueError(f"Expected an experiment: e1_2 config, got {path}")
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
        print("\n=== Combined E1.2 Summary ===")
        print(format_summary_table(combined_table))
        if args.output_dir:
            out = Path(args.output_dir)
            out.mkdir(parents=True, exist_ok=True)
            write_csv(out / "table.csv", combined_table)
            write_csv(out / "summary.csv", combined_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
