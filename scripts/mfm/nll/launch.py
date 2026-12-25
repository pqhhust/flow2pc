#!/usr/bin/env python3
"""Prepare or launch the opt-in MFM Multi source-NLL experiment."""

import argparse
import math
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/mfm"))
import distill_main_results as base


def make_source_nll_config(original, record, source, destination, *, weight,
                           selection_weight=1.0, steps=None, num_latents=64,
                           wandb_mode="offline", native_provenance=None):
    config = original(record, source, destination, wandb_mode=wandb_mode,
                      native_provenance=native_provenance)
    if record.get("kind") != "native" or record.get("profile") not in ("multi5", "multi50", "multi100"):
        raise ValueError("Source-NLL launcher only supports native MFM Multi teachers")
    config["student"]["params"]["num_latents"] = num_latents
    config["distillation"].update(
        selection_metric="velocity_source_nll", validation_scope="observed_rows",
        source_nll_protocol="observed_initial_per_dimension_v1", source_nll_weight=weight,
        selection_nll_weight=selection_weight,
    )
    if steps is not None:
        config["distillation"]["steps"] = steps
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--nll-weight", type=float, default=1.0)
    parser.add_argument("--selection-nll-weight", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--num-latents", type=int, default=64)
    parser.add_argument("--folds", nargs="+", type=int, choices=(1, 2), default=None)
    parser.add_argument("--profiles", nargs="+", choices=("multi5", "multi50", "multi100"),
                        default=["multi5", "multi50", "multi100"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/distill/mfm-source-nll")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="offline")
    parser.add_argument("--exclude-gpus", nargs="+", type=int, default=[])
    args, remaining = parser.parse_known_args()
    if (not math.isfinite(args.nll_weight) or args.nll_weight <= 0
            or not math.isfinite(args.selection_nll_weight) or args.selection_nll_weight <= 0
            or (args.steps is not None and args.steps < 1) or args.num_latents < 2
            or any(index < 0 for index in args.exclude_gpus)):
        parser.error("Invalid NLL weight, selection weight, steps, latent count or excluded GPU")
    original_make_config, original_inventory, original_argv = base.make_config, base.inventory, sys.argv

    def inventory(input_root, source_root):
        records = original_inventory(input_root, source_root)
        if args.folds:
            records = [record for record in records if record.get("heldout_index") in args.folds]
        return records

    def make_config(record, source, destination, *, wandb_mode="offline", native_provenance=None):
        return make_source_nll_config(
            original_make_config, record, source, destination, weight=args.nll_weight,
            selection_weight=args.selection_nll_weight, steps=args.steps,
            num_latents=args.num_latents, wandb_mode=wandb_mode,
            native_provenance=native_provenance,
        )

    base.make_config, base.inventory = make_config, inventory
    sys.argv = [sys.argv[0], *remaining, "--profiles", *args.profiles,
                "--seeds", *(str(seed) for seed in args.seeds),
                "--output-root", str(args.output_root), "--wandb-mode", args.wandb_mode]
    if args.exclude_gpus and "--launch" in remaining:
        from run_mfm_data import eligible_gpus, gpu_inventory

        available = gpu_inventory()
        allowed = [index for index in eligible_gpus("auto", available)
                   if int(index) not in args.exclude_gpus]
        if not allowed:
            parser.error("No GPUs remain after --exclude-gpus")
        sys.argv.extend(["--gpus", ",".join(available[index]["uuid"] for index in allowed)])
    try:
        base.main()
    finally:
        base.make_config, base.inventory, sys.argv = original_make_config, original_inventory, original_argv


if __name__ == "__main__":
    main()
