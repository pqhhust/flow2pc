#!/usr/bin/env python3
"""E2.1: Marginal Query Efficiency (Table 3) CLI and Python entrypoint.

Evaluates marginal log-density queries log p_hat_t(x_O) directly on held-out real
data X_real(t) across 4 backbones (`MFM`, `MMFM`, `OTP-FM`, `ALI-CFM`) and 3 methods:
  1. `{Teacher} + KDE (1k)`   (sample bank M = 1,000)
  2. `{Teacher} + KDE (10k)`  (sample bank M = 10,000)
  3. `{Teacher} + Flow2PC`    (single-forward exact marginalization)

Supports:
  1. 16D Gaussian Mixture verification (`--dummy`):
       CUDA_VISIBLE_DEVICES=1 python eval_e2_1.py --dummy --query-batch-size 256 --output-dir outputs/e2_1_dummy
  2. Single E2.1 experiment YAML config:
       CUDA_VISIBLE_DEVICES=1 python eval_e2_1.py --config configs/experiments/e2_1/alicfm_cite50_hclt.yaml
  3. Multi-backbone Table 3 aggregation (MFM, MMFM, OTP-FM, ALI-CFM):
       CUDA_VISIBLE_DEVICES=1 python eval_e2_1.py --configs mfm.yaml mmfm.yaml otpfm.yaml alicfm.yaml --output-dir outputs/e2_1_all
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Allow direct invocation (`python eval_e2_1.py ...`) without editable install.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from flow2pc.experiments import run as run_experiment
from flow2pc.experiments.e2_1.adapters import (
    Flow2PCMarginalStudent,
    RealHeldoutData,
    TeacherSampleAdapter,
    resolve_e2_1_device,
)
from flow2pc.experiments.e2_1.metrics import (
    EM_DASH,
    TABLE_COLUMNS,
    BackboneBundle,
    GaussianMixtureRealData,
    RealData,
    Student,
    Teacher,
    benchmark_marginal_queries,
    format_kde_method_name,
    format_mean_std,
    format_student_method_name,
    format_summary_table,
    generate_observation_masks,
    kde_marginal_log_prob,
    run_dummy_demo,
)
from flow2pc.experiments.e2_1.runner import _resolve_selection
from flow2pc.experiments.io import write_csv
from flow2pc.utils.config import load_config

__all__ = [
    "EM_DASH",
    "TABLE_COLUMNS",
    "Teacher",
    "Student",
    "RealData",
    "BackboneBundle",
    "GaussianMixtureRealData",
    "Flow2PCMarginalStudent",
    "TeacherSampleAdapter",
    "RealHeldoutData",
    "resolve_e2_1_device",
    "generate_observation_masks",
    "kde_marginal_log_prob",
    "benchmark_marginal_queries",
    "format_kde_method_name",
    "format_student_method_name",
    "format_mean_std",
    "format_summary_table",
    "run_dummy_demo",
    "main",
]


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Flow2PC E2.1: Marginal Query Efficiency (Table 3)"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dummy",
        action="store_true",
        help="Run end-to-end verification on a 16D time-varying Gaussian Mixture across all 4 backbones",
    )
    mode.add_argument(
        "--config",
        help="Run a single E2.1 YAML config on held-out real data",
    )
    mode.add_argument(
        "--configs",
        nargs="+",
        help="Run multiple E2.1 YAML configs and aggregate into one 5-column Table 3 & CSV",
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
        "--query-batch-size",
        type=int,
        default=None,
        help="Query batch size for latency/VRAM benchmarking (default: 256; supports 1 or 256+)",
    )
    parser.add_argument(
        "--masks-per-ratio",
        type=int,
        default=None,
        help="Number of random binary masks K per |O|/D ratio (default: 5)",
    )
    parser.add_argument(
        "--mask-ratios",
        type=float,
        nargs="+",
        default=None,
        help="Observed dimension ratios |O|/D (default: 0.25 0.50 0.75)",
    )
    parser.add_argument(
        "--kde-bank-sizes",
        type=int,
        nargs="+",
        default=None,
        help="KDE sample bank sizes M (default: 1000 10000)",
    )
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=None,
        help="Number of untimed warm-up query iterations before timing (default: 20)",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=512,
        help="Held-out real sample count N per time and seed for --dummy (default: 512)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="Random seeds for --dummy (default: 0 1 2 3 4)",
    )
    parser.add_argument(
        "--times",
        type=float,
        nargs="+",
        default=[0.25, 0.50, 0.75, 1.0],
        help="Evaluation times t in T for --dummy (default: 0.25 0.50 0.75 1.0)",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=16,
        help="State dimension D for --dummy Gaussian Mixture (default: 16)",
    )
    parser.add_argument(
        "--dummy-pc",
        choices=("hclt", "gaussian"),
        default="hclt",
        help="Probabilistic circuit architecture used in --dummy mode (default: hclt)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Execution device ('auto', 'cpu', 'cuda', 'cuda:0' with CUDA_VISIBLE_DEVICES=1, or 'cuda:1')",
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


def _build_cli_overrides(args) -> list[str]:
    overrides = list(args.set)
    if args.query_batch_size is not None:
        overrides.append(f"evaluation.query_batch_size={int(args.query_batch_size)}")
    if args.masks_per_ratio is not None:
        overrides.append(f"evaluation.masks_per_ratio={int(args.masks_per_ratio)}")
    if args.mask_ratios is not None:
        ratios_str = "[" + ", ".join(str(float(r)) for r in args.mask_ratios) + "]"
        overrides.append(f"evaluation.mask_ratios={ratios_str}")
    if args.kde_bank_sizes is not None:
        banks_str = "[" + ", ".join(str(int(m)) for m in args.kde_bank_sizes) + "]"
        overrides.append(f"evaluation.kde_bank_sizes={banks_str}")
    if args.warmup_iters is not None:
        overrides.append(f"evaluation.warmup_iters={int(args.warmup_iters)}")
    if args.device is not None:
        overrides.append(f"device={args.device}")
    return overrides


def main(argv=None) -> int:
    args = _parse_args(argv)

    if args.dummy:
        run_dummy_demo(
            dim=args.dim,
            n_samples=args.n_samples,
            seeds=args.seeds,
            times=args.times,
            kde_bank_sizes=args.kde_bank_sizes or (1_000, 10_000),
            mask_ratios=args.mask_ratios or (0.25, 0.50, 0.75),
            masks_per_ratio=5 if args.masks_per_ratio is None else args.masks_per_ratio,
            query_batch_size=256 if args.query_batch_size is None else args.query_batch_size,
            warmup_iters=20 if args.warmup_iters is None else args.warmup_iters,
            pc_kind=args.dummy_pc,
            device="auto" if args.device is None else args.device,
            output_dir=args.output_dir,
            std_ddof=args.std_ddof,
            print_table=True,
        )
        return 0

    overrides = _build_cli_overrides(args)
    config_paths = [args.config] if args.config else list(args.configs)
    combined_table: list[dict] = []
    combined_summary: list[dict] = []

    for path in config_paths:
        config = load_config(path, overrides)
        if not isinstance(config, dict) or config.get("experiment") != "e2_1":
            raise ValueError(f"Expected an experiment: e2_1 config, got {path}")
        if args.validate_only:
            payload = {
                "config": config,
                "selection": _resolve_selection(config),
                "validation": "metadata only; no model, GPU or dataset loaded",
            }
            print(json.dumps(payload, indent=2))
            continue
        if (
            config.get("device") == "auto"
            and os.environ.get("FLOW2PC_CUDA_MEMORY_LIMIT_BYTES") is not None
        ):
            config = {**config, "device": "cuda:0"}
        result = run_experiment(config)
        combined_table.extend(result.get("table", []))
        combined_summary.extend(result.get("summary", []))

    if args.validate_only:
        return 0

    if args.configs:
        print("\n=== Combined E2.1 Summary (Table 3) ===")
        print(format_summary_table(combined_table))
        if args.output_dir:
            out = Path(args.output_dir)
            out.mkdir(parents=True, exist_ok=True)
            write_csv(out / "table.csv", combined_table)
            write_csv(out / "summary.csv", combined_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
