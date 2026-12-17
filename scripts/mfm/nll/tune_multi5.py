#!/usr/bin/env python3
"""Prepare or launch a provenance-bound MFM Multi5 HCLT/NLL sweep."""

import argparse
import copy
import csv
import hashlib
import itertools
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/mfm"))
import distill_main_results as base
from launch import make_source_nll_config


def _positive_unique(values, label):
    if not values or len(set(values)) != len(values) or any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError(f"{label} must contain unique finite positive values")


def summarize(sweep, *, write=True):
    """Rank the loss-selected checkpoints by held-out direct-PC W1 per fold."""
    sweep = Path(sweep).expanduser().resolve()
    manifest = json.loads((sweep / "sweep_manifest.json").read_text())
    rows = []
    for job in manifest["jobs"]:
        run = Path(job["run"])
        status_path = run / "status.json"
        status = json.loads(status_path.read_text()) if status_path.is_file() else {}
        row = {**job, "status": status.get("status", "not_started"), "selection_score": None,
               "checkpoint": None, "checkpoint_step": None, "teacher_w1": None,
               "student_w1": None, "direct_pc_w1": None, "note": status.get("error")}
        if row["status"] == "complete":
            score = status.get("best_selection_score")
            protocol = status.get("selection_protocol", {})
            best = run / "checkpoints/best.pt"
            if (type(score) not in (int, float) or not math.isfinite(score) or not best.is_file()
                    or protocol.get("selection") != "velocity_source_nll"
                    or protocol.get("weight") != manifest["selection_nll_weight"]
                    or protocol.get("training_weight") != job["nll_weight"]):
                row["status"] = "invalid"
                row["note"] = "Missing or incompatible best checkpoint, score, or selection protocol"
            else:
                row["selection_score"] = score
                row["checkpoint"] = str(best)
                evaluation = run / "evaluation.json"
                if evaluation.is_file():
                    report = json.loads(evaluation.read_text())
                    row.update(checkpoint_step=report.get("checkpoint_step"),
                               teacher_w1=report.get("teacher_ode_emd_heldout"),
                               student_w1=report.get("student_ode_emd_heldout"),
                               direct_pc_w1=report.get("direct_pc_emd_heldout"))
                    if (report.get("heldout_indices") != [job["fold"]]
                            or report.get("space") != "teacher_input_coordinates"
                            or type(row["direct_pc_w1"]) not in (int, float)
                            or not math.isfinite(row["direct_pc_w1"])
                            or row["direct_pc_w1"] < 0):
                        row["status"] = "invalid"
                        row["note"] = "Missing or incompatible heldout direct-PC W1"
                else:
                    row["status"] = "invalid"
                    row["note"] = "Completed run has no evaluation.json"
        rows.append(row)
    winners = {}
    for fold in manifest["folds"]:
        entries = [r for r in rows if r["fold"] == fold]
        candidates = [r for r in entries if r["status"] == "complete" and r["direct_pc_w1"] is not None]
        winners[str(fold)] = {
            "all_trials_complete": all(r["status"] == "complete" for r in entries),
            "completed": len(candidates), "total": len(entries),
            "best": min(candidates, key=lambda r: r["direct_pc_w1"]) if candidates else None,
        }
    report = {"checkpoint_selection": manifest["checkpoint_selection"],
              "trial_ranking": manifest["trial_ranking"],
              "selection_nll_weight": manifest["selection_nll_weight"],
              "note": "Heldout populations rank hyperparameters and are tuning data, not independent tests.",
              "best_by_fold": winners, "trials": rows}
    if write:
        (sweep / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        fields = ("fold", "seed", "trial", "num_latents", "learning_rate", "nll_weight", "status",
                  "selection_score", "checkpoint_step", "teacher_w1", "student_w1", "direct_pc_w1", "run", "note")
        with (sweep / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({"sweep": str(sweep), "best_by_fold": winners}, indent=2, allow_nan=False), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true", help="Create separate trial configs only")
    action.add_argument("--launch", action="store_true", help="Create configs and train")
    action.add_argument("--summarize", type=Path, metavar="SWEEP_DIR", help="Rank completed trials by direct-PC W1")
    parser.add_argument("--seed", type=int, default=42, help="Exactly one teacher/student seed")
    parser.add_argument("--folds", nargs="+", type=int, choices=(1, 2), default=[1, 2])
    parser.add_argument("--num-latents", nargs="+", type=int, default=[64, 128])
    parser.add_argument("--nll-weights", nargs="+", type=float, default=[0.1, 0.5, 1.0])
    parser.add_argument("--selection-nll-weight", type=float, default=1.0,
                        help="Fixed common NLL weight for checkpoint/trial ranking")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--input", type=Path, default=base.DEFAULT_INPUT)
    parser.add_argument("--source-root", type=Path, default=base.SOURCE)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/tuning/mfm-source-nll/multi5")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="offline")
    parser.add_argument("--gpus", default="auto")
    parser.add_argument("--min-free-gb", type=float, default=8.0)
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--poll-seconds", type=int, default=20)
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize)
        return
    try:
        _positive_unique(args.nll_weights, "NLL weights")
        _positive_unique([args.selection_nll_weight], "selection NLL weight")
        _positive_unique([args.min_free_gb], "minimum free GPU memory")
        if (not 0 <= args.seed < 2**32 or len(set(args.folds)) != len(args.folds)
                or len(set(args.num_latents)) != len(args.num_latents)
                or not args.num_latents or min(args.num_latents) < 2 or args.steps < 1
                or args.workers_per_gpu < 0 or args.poll_seconds < 1):
            raise ValueError("Invalid seed, fold, latent count, steps or GPU scheduling options")
    except ValueError as error:
        parser.error(str(error))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    sweep = args.output_root.expanduser().resolve() / stamp
    sweep.mkdir(parents=True, exist_ok=False)
    print(f"Sweep: {sweep}", flush=True)

    # Reuse the existing inventory, teacher verification, hash binding and
    # config generation. Templates are retained as provenance, never launched.
    original_make_config, original_argv = base.make_config, sys.argv
    def template_config(record, source, destination, *, wandb_mode="offline", native_provenance=None):
        return make_source_nll_config(original_make_config, record, source, destination,
                                      weight=1.0, wandb_mode=wandb_mode,
                                      native_provenance=native_provenance)
    base.make_config = template_config
    sys.argv = [sys.argv[0], "--prepare", "--profiles", "multi5", "--seeds", str(args.seed),
                "--input", str(args.input), "--source-root", str(args.source_root),
                "--output-root", str(sweep / "templates"), "--wandb-mode", args.wandb_mode]
    try:
        base.main()
    finally:
        base.make_config, sys.argv = original_make_config, original_argv

    inventory_files = list((sweep / "templates/multi5").glob("*/inventory.json"))
    if len(inventory_files) != 1:
        raise ValueError("Expected one Multi5 teacher inventory; inspect sweep templates")
    inventory = json.loads(inventory_files[0].read_text())
    selected = {}
    for record in inventory:
        fold = record.get("heldout_index")
        if fold in args.folds:
            if fold in selected:
                raise ValueError(f"Multiple teacher records for fold {fold}; inspect inventory")
            selected[fold] = record
    if set(selected) != set(args.folds) or any(r.get("status") != "ready" or not r.get("config") for r in selected.values()):
        raise ValueError("Required seed/fold teacher is missing or blocked; inspect inventory")

    jobs = []
    combinations = list(itertools.product(args.num_latents, args.nll_weights))
    for fold in args.folds:
        record = selected[fold]
        template = yaml.safe_load(Path(record["config"]).read_text())
        for index, (latents, weight) in enumerate(combinations, start=1):
            lr = 0.001
            trial = f"trial-{index:03d}"
            run = sweep / "runs" / f"fold-{fold}" / f"seed-{args.seed}" / trial
            config_path = sweep / "configs" / f"fold-{fold}" / f"seed-{args.seed}" / f"{trial}.yaml"
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config = copy.deepcopy(template)
            config["student"]["params"]["num_latents"] = latents
            config["distillation"].update(lr=lr, steps=args.steps, source_nll_weight=weight,
                                          selection_nll_weight=args.selection_nll_weight)
            config["output"]["dir"] = str(run)
            config["wandb"]["run_name"] = f"multi5-mfm-hclt-fold{fold}-seed{args.seed}-{trial}"
            config_path.write_text(yaml.safe_dump(config, sort_keys=False))
            jobs.append({"fold": fold, "seed": args.seed, "trial": trial, "num_latents": latents,
                         "learning_rate": lr, "nll_weight": weight, "config": str(config_path),
                         "run": str(run), "teacher": record["run"]})
    runtime_files = ("scripts/mfm/nll/tune_multi5.py", "scripts/mfm/nll/launch.py",
                     "scripts/mfm/distill_main_results.py")
    manifest = {"version": 1, "dataset": "multi5", "teacher": "mfm", "student": "hclt",
                "runtime": str(ROOT), "seed": args.seed, "folds": args.folds, "steps": args.steps,
                "runtime_code_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                        for name in runtime_files},
                "selection_nll_weight": args.selection_nll_weight,
                "checkpoint_selection": "validation_velocity_mse + selection_nll_weight * validation_source_nll_per_dimension",
                "trial_ranking": "heldout direct_pc_emd W1 in teacher-input coordinates, independently per fold",
                "training": "velocity_mse + trial_nll_weight * source_nll_per_dimension",
                "teacher_inventory": str(inventory_files[0]), "jobs": jobs}
    (sweep / "sweep_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(f"Prepared {len(jobs)} trials across {len(args.folds)} folds. Runtime: {ROOT}", flush=True)
    if args.launch:
        try:
            base.launch([job["config"] for job in jobs], args)
        finally:
            summarize(sweep)


if __name__ == "__main__":
    main()
