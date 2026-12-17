#!/usr/bin/env python3
"""Prepare Multi direct-W1 sweeps; training requires --launch.

Uses the existing MFM/MMFM inventories, teacher bindings and shared GPU
launcher. --summarize reads artifacts only and never evaluates a model.
"""

import argparse
import copy
import csv
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys
from datetime import datetime, timezone
from uuid import uuid4

import yaml

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = [0, 0.1, 0.5, 1]
VALIDATION_SEEDS = [1234, 1235, 1236]
REPORT_SEEDS = [2026, 2027, 2028]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def launchers():
    sys.path.insert(0, str(ROOT / "scripts/mfm"))
    mfm = _module("pilot_mfm_launcher", ROOT / "scripts/mfm/distill_main_results.py")
    inventory = _module("pilot_mmfm_inventory", ROOT / "scripts/mmfm/distill_inventory.py")
    previous = sys.modules.get("distill_inventory")
    sys.modules["distill_inventory"] = inventory
    try:
        mmfm = _module("pilot_mmfm_launcher", ROOT / "scripts/mmfm/distill_main_results.py")
    finally:
        if previous is None:
            sys.modules.pop("distill_inventory", None)
        else:
            sys.modules["distill_inventory"] = previous
    return mfm, mmfm


def mfm_template(base, args, batch, folds, profile="multi5"):
    # Delegate native checkpoint/data/source hash binding to the existing
    # preparer; its templates are audit artifacts, never training jobs.
    previous = sys.argv
    sys.argv = [sys.argv[0], "--prepare", "--profiles", profile, "--seeds", "42",
                "--input", str(args.mfm_input), "--source-root", str(args.source_root),
                "--output-root", str(batch / "templates"), "--wandb-mode", args.wandb_mode]
    try:
        base.main()
    finally:
        sys.argv = previous
    inventories = list((batch / f"templates/{profile}").glob("*/inventory.json"))
    if len(inventories) != 1:
        raise ValueError(f"Expected one MFM {profile} inventory; inspect the retained templates")
    records = json.loads(inventories[0].read_text())
    (batch / "inventory.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    templates = {}
    for fold in folds:
        selected = [r for r in records if r.get("seed") == 42 and r.get("heldout_index") == fold]
        if len(selected) != 1 or selected[0].get("status") != "ready" or not selected[0].get("config"):
            raise ValueError(f"MFM {profile} seed-42/fold-{fold} teacher is missing or blocked; inspect inventory")
        templates[fold] = yaml.safe_load(Path(selected[0]["config"]).read_text())
    return templates, records


def mmfm_template(base, args, batch, folds, profile="multi5"):
    records = base.records(args.mmfm_input.resolve(), verify_arrays=True, profiles=[profile])
    (batch / "inventory.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    templates = {}
    for fold in folds:
        selected = [r for r in records if r.get("seed") == 42 and r.get("heldout_indices") == [fold]]
        if len(selected) != 1 or selected[0].get("status") != "ready":
            raise ValueError(f"MMFM {profile} seed-42/fold-{fold} teacher is missing or blocked; inspect inventory")
        templates[fold] = base.make_config(selected[0], batch / f"template-fold-{fold}",
                                           wandb_mode=args.wandb_mode)
    return templates, records


def trial_config(template, method, batch, weight, steps, fold=1, num_latents=64,
                 profile="multi5"):
    config = copy.deepcopy(template)
    run = batch / f"runs/fold-{fold}/seed-42/latent-{num_latents}" / f"lambda-{weight:g}"
    config["seed"] = 42
    config["student"] = {"name": "hclt", "params": {
        "num_latents": num_latents, "time_embedding_dim": 64, "topology": "learned",
        "topology_samples": 2048, "time_order": 4}}
    config["distillation"] = {
        "objective": "velocity_observed_nll", "observed_nll_weight": weight,
        "selection_metric": "direct_w1", "steps": steps, "batch_size": 128,
        "lr": 0.001, "device": "auto", "gradient_clip": 1.0,
        "log_every": 100, "validate_every": 1000, "checkpoint_every": 5000,
        "validation_scope": "observed_rows", "validation_population_metrics": False,
        "source_initialization": "empirical", "direct_validation_samples": 512,
        "direct_validation_seeds": VALIDATION_SEEDS, "direct_report_seeds": REPORT_SEEDS,
    }
    config["output"]["dir"] = str(run)
    config["evaluation"].update(enabled=True, batch_size=128,
        teacher_baseline_dir=str(batch / "teacher_baseline"))
    # Each teacher retains its own solver/metric coordinates from the template.
    config["wandb"].update(group=f"{profile}-{method}-hclt",
                          run_name=f"{profile}-{method}-hclt-fold{fold}-seed42-latent{num_latents}-nll{weight:g}-direct")
    return config


def completed_trials(output_root, method, profile="multi5"):
    """Read completed matching trials from earlier source-NLL batches."""
    done = set()
    for summary_path in (Path(output_root) / f"{method}-source-nll/tuning/{profile}").glob("*/summary.json"):
        try:
            summary = json.loads(summary_path.read_text())
            for row in summary.get("trials", []):
                if row.get("status") != "complete":
                    continue
                config_path = Path(row["config"])
                if not config_path.is_file():
                    continue
                config = yaml.safe_load(config_path.read_text())
                latent = int(config["student"]["params"]["num_latents"])
                done.add((int(row.get("fold", json.loads((summary_path.parent / "sweep_manifest.json").read_text()).get("fold", 0))),
                          latent, float(row["nll_weight"])))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return done


def summarize(batch, *, write=True):
    """Rank by selection W1, never by the full-population report."""
    batch = Path(batch).resolve()
    manifest = json.loads((batch / "sweep_manifest.json").read_text())
    rows = []
    for job in manifest["jobs"]:
        run = Path(job["run"])
        status = json.loads((run / "status.json").read_text()) if (run / "status.json").exists() else {}
        row = {**job, "status": status.get("status", "not_started"),
               "validation_w1": None, "teacher_w1": None, "direct_w1": None,
               "direct_w1_std": None, "student_minus_teacher": None, "note": status.get("error")}
        if row["status"] == "complete":
            try:
                score = status["best_selection_score"]
                protocol = status["selection_protocol"]
                report = json.loads((run / "evaluation.json").read_text())
                best = run / "checkpoints/best.pt"
                if (type(score) not in (int, float) or not math.isfinite(score) or score < 0
                        or protocol.get("selection") != "direct_w1"
                        or protocol.get("samples") != 512 or protocol.get("seeds") != VALIDATION_SEEDS
                        or protocol.get("report_seeds") != REPORT_SEEDS
                        or report.get("selection_protocol") != protocol
                        or report.get("method") != manifest["method"]
                        or report.get("best_selection_score") != score
                        or report.get("checkpoint_sha256") != sha(best)
                        or sha(job["config"]) != job["config_sha256"]):
                    raise ValueError("Selected checkpoint, config or evaluation protocol differs from this sweep")
                direct = report["student_direct"]
                replicates = direct["replicates"]
                if ([r["seed"] for r in replicates] != REPORT_SEEDS
                        or report["source_count"] != protocol["source_count"]
                        or report["reference_count"] != protocol["reference_count"]
                        or any(r["sample_count"] != report["source_count"]
                               or r["reference_count"] != report["reference_count"] for r in replicates)
                        or report["teacher"]["sample_count"] != report["source_count"]):
                    raise ValueError("Final comparison does not use the complete populations")
                values = [direct["mean_w1"], direct["std_w1"], report["teacher"]["w1"]]
                if any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in values):
                    raise ValueError("Invalid full-population W1")
                row.update(validation_w1=score, teacher_w1=values[2], direct_w1=values[0],
                           direct_w1_std=values[1], student_minus_teacher=report["student_minus_teacher"],
                           checkpoint_step=report["checkpoint_step"])
            except (OSError, ValueError, KeyError, TypeError) as error:
                row.update(status="invalid", note=str(error))
        rows.append(row)
    eligible = [r for r in rows if r["status"] == "complete"]
    best_by_fold = {}
    for fold in manifest.get("folds", [manifest.get("fold", 1)]):
        fold_rows = [r for r in eligible if r.get("fold") == fold]
        best_by_fold[str(fold)] = min(fold_rows, key=lambda r: r["validation_w1"]) if fold_rows else None
    summary = {"method": manifest["method"], "trial_ranking": "validation subset direct W1",
               "comparison": "each student against its own teacher, full populations",
               "all_trials_complete": all(r["status"] == "complete" for r in rows),
               "best_by_fold": best_by_fold,
               "best": min(eligible, key=lambda r: r["validation_w1"]) if eligible else None,
               "trials": rows, "note": "Holdout is tuning data, not an independent test"}
    if write:
        (batch / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        fields = ["method", "fold", "num_latents", "nll_weight", "status", "validation_w1", "teacher_w1", "direct_w1",
                  "direct_w1_std", "student_minus_teacher", "checkpoint_step", "run", "note"]
        with (batch / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({"batch": str(batch), "best_by_fold": summary["best_by_fold"]}, indent=2, allow_nan=False))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true", help="Write fresh inventories/configs, no training")
    action.add_argument("--launch", action="store_true", help="Prepare and run training plus final evaluation")
    action.add_argument("--summarize", type=Path, help="Read one batch's saved artifacts only")
    parser.add_argument("--methods", nargs="+", choices=("mfm", "mmfm"), default=["mfm", "mmfm"])
    parser.add_argument("--profiles", nargs="+", choices=("multi5", "multi50", "multi100"),
                        default=["multi5"], help="Multi datasets to tune; defaults to multi5")
    parser.add_argument("--steps", type=int, default=40000, help="Updates per trial (default: 40000)")
    parser.add_argument("--fold", type=int, choices=(1, 2), default=None,
                        help="Single fold (legacy option; defaults to fold 1)")
    parser.add_argument("--folds", nargs="+", type=int, choices=(1, 2), default=None,
                        help="Folds to include in one sweep")
    parser.add_argument("--num-latents", nargs="+", type=int, default=[64],
                        help="HCLT latent counts to tune; other student settings stay fixed")
    parser.add_argument("--nll-weights", nargs="+", type=float, default=WEIGHTS,
                        help="Trial NLL weights; default preserves the original 0/0.1/0.5/1 grid")
    parser.add_argument("--mfm-input", type=Path, default=ROOT / "outputs/pretrain/mfm/main results")
    parser.add_argument("--mmfm-input", type=Path, default=ROOT / "outputs/pretrain/mmfm/main results")
    parser.add_argument("--source-root", type=Path, default=ROOT / "src/flow2pc/pretrain/models/mfm/_source")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/distill")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="offline")
    parser.add_argument("--gpus", default="auto")
    parser.add_argument("--exclude-gpus", nargs="+", type=int, default=[],
                        help="Physical GPU indices excluded even when --gpus is auto or UUIDs")
    parser.add_argument("--min-free-gb", type=float, default=8)
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--poll-seconds", type=int, default=20)
    parser.add_argument("--skip-completed", action="store_true",
                        help="Skip matching completed fold/latent/NLL combinations in prior batches")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize)
        return
    folds = args.folds or [args.fold or 1]
    if (args.steps < 1 or len(set(args.methods)) != len(args.methods)
            or not args.profiles or len(set(args.profiles)) != len(args.profiles)
            or len(set(folds)) != len(folds) or not args.num_latents
            or len(set(args.num_latents)) != len(args.num_latents)
            or any(n < 2 for n in args.num_latents)
            or not args.nll_weights or len(set(args.nll_weights)) != len(args.nll_weights)
            or any(not math.isfinite(w) or w < 0 for w in args.nll_weights)
            or any(index < 0 for index in args.exclude_gpus)
            or args.workers_per_gpu < 0 or args.poll_seconds < 1
            or not math.isfinite(args.min_free_gb) or args.min_free_gb <= 0):
        parser.error("Invalid steps, methods or GPU scheduling options")
    mfm, mmfm = launchers()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    batches, configs = [], []
    from flow2pc.utils.metric_config import prepare

    for method, profile in itertools.product(args.methods, args.profiles):
        batch = args.output_root.resolve() / f"{method}-source-nll/tuning/{profile}" / stamp
        batch.mkdir(parents=True, exist_ok=False)
        templates, inventory = (mfm_template(mfm, args, batch, folds, profile) if method == "mfm"
                                else mmfm_template(mmfm, args, batch, folds, profile))
        (batch / "inventory.json").write_text(json.dumps(inventory, indent=2, allow_nan=False) + "\n")
        jobs = []
        already_done = completed_trials(args.output_root, method, profile) if args.skip_completed else set()
        for fold, num_latents, weight in itertools.product(folds, args.num_latents, args.nll_weights):
            if (fold, num_latents, float(weight)) in already_done:
                print(f"Skipping completed {method} {profile} fold={fold} latent={num_latents} lambda={weight:g}", flush=True)
                continue
            config = trial_config(templates[fold], method, batch, weight, args.steps,
                                  fold=fold, num_latents=num_latents, profile=profile)
            prepare(config)  # Schema validation only; never load a teacher or dataset here.
            path = batch / f"configs/fold-{fold}/seed-42/latent-{num_latents}" / f"lambda-{weight:g}.yaml"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(config, sort_keys=False))
            jobs.append({"method": method, "fold": fold, "nll_weight": weight,
                         "num_latents": num_latents, "run": config["output"]["dir"],
                         "config": str(path), "config_sha256": sha(path)})
            configs.append(str(path))
        if not jobs:
            print(f"No pending {method} {profile} trials after skipping completed combinations", flush=True)
            continue
        manifest = {"version": 1, "method": method, "dataset": profile, "seed": 42, "folds": folds,
                    "steps": args.steps, "jobs": jobs, "nll_weights": args.nll_weights,
                    "num_latents": args.num_latents,
                    "objective": "velocity_mse + lambda * observed NLL / dimension",
                    "validation_samples": 512, "validation_seeds": VALIDATION_SEEDS, "report_seeds": REPORT_SEEDS,
                    "final_comparison": "full source and reference populations, no truncation",
                    "checkpoint_selection": "minimum validation direct W1; ties keep earlier checkpoint",
                    "trial_ranking": "validation subset W1, independently for each teacher",
                    "launcher_sha256": sha(Path(__file__)), "note": "Holdout is tuning, not an independent test"}
        (batch / "sweep_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        batches.append(batch)
        print(f"Prepared {method} {profile}: {batch}", flush=True)
    print(f"Prepared {len(configs)} trials at {args.steps} steps; no training without --launch", flush=True)
    if args.launch:
        if args.exclude_gpus:
            from run_mfm_data import eligible_gpus, gpu_inventory

            inventory = gpu_inventory()
            allowed = [index for index in eligible_gpus(args.gpus, inventory)
                       if int(index) not in args.exclude_gpus]
            if not allowed:
                raise ValueError("No GPUs remain after --exclude-gpus")
            args.gpus = ",".join(inventory[index]["uuid"] for index in allowed)
            print(f"Permitted physical GPUs: {','.join(allowed)}", flush=True)
        try:
            mfm.launch(configs, args)
        finally:
            for batch in batches:
                summarize(batch)


if __name__ == "__main__":
    main()
