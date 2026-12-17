#!/usr/bin/env python3
"""Finish an existing ST tuning batch in a separate recovery directory."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from itertools import product
import json
import math
from pathlib import Path
import shlex
import sys
from uuid import uuid4

from st_folds_common import CONFIGS, ROOT, SNAPSHOTS, command, ensure_snapshots
from run_cite_folds import run_jobs
from flow2pc.data.mfm_snapshots import read_manifest
from flow2pc.utils.checkpoint import atomic_json, sha256
from flow2pc.utils.config import load_config

DEFAULT_BATCH = ROOT / "outputs/pretrain/mmfm/tuning/st_tuning/20261123T160931Z-70b508e1"


def read_json(path):
    return json.loads(path.read_text())


def checked_score(path, fold, checkpoint, snapshot):
    report = read_json(path)
    rows = report.get("per_time", [])
    if (report.get("fold") != fold or report.get("checkpoint_sha256") != sha256(checkpoint)
            or report.get("snapshot_identity") != snapshot
            or report.get("metric") != "uniform_mass_euclidean_w1"
            or report.get("solver") != "euler" or report.get("steps_per_interval") != 16
            or report.get("scope") != "observed validation rows, excluding initial and held-out slides"
            or report.get("coordinate_space") != "raw aligned (y,x) coordinates"
            or len(rows) != 2 or [r.get("index") for r in rows] != [i for i in (1, 2, 3) if i != fold]
            or any(not math.isfinite(r.get("w1", float("nan"))) for r in rows)
            or not math.isfinite(report.get("mean_w1", float("nan")))
            or not math.isclose(report["mean_w1"], sum(r["w1"] for r in rows) / 2)):
        raise ValueError(f"Incompatible validation report: {path}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=DEFAULT_BATCH,
                        help="Original complete-grid batch to recover")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/pretrain/mmfm/tuning/st_tuning_recovery")
    parser.add_argument("--gpus", default="auto")
    parser.add_argument("--min-free-gb", type=float, default=4.0)
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="offline")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (not math.isfinite(args.min_free_gb) or args.min_free_gb <= 0
            or not math.isfinite(args.poll_seconds) or args.poll_seconds <= 0
            or args.workers_per_gpu < 0):
        parser.error("GPU threshold and polling interval must be positive; worker limit must be nonnegative")

    original = args.batch.expanduser().resolve()
    ensure_snapshots([1, 2], dry_run=True)
    identities = {fold: read_manifest(SNAPSHOTS[fold])["identity"] for fold in (1, 2)}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    recovery = args.output_root.expanduser().resolve() / f"{stamp}-{uuid4().hex[:8]}"
    train_jobs, entries = [], []
    common_recipe = None
    for fold, m, lr in product((1, 2), (0.4, 1, 2, 4), (0.001, 0.003, 0.01)):
        name = f"holdout{fold}-m{m:g}-lr{lr:g}-seed42"
        old_run = original / name
        config_path = old_run / "resolved_config.json"
        status_path = old_run / "status.json"
        if not config_path.is_file() or not status_path.is_file():
            raise FileNotFoundError(f"Missing original run configuration or status: {old_run}; use a full-grid batch")
        saved = read_json(config_path)
        status = read_json(status_path).get("status")
        if (saved["seed"] != 42 or saved["matcher"]["flow_variance"] != f"adaptive2-{m:g}-0.01"
                or saved["training"]["lr"] != lr
                or Path(saved["dataset_config"]["data_dir"]).resolve() != SNAPSHOTS[fold].resolve()):
            raise ValueError(f"Original run does not match its grid name: {old_run}")
        recipe = deepcopy(saved)
        for key in ("output_dir", "wandb"):
            recipe.pop(key, None)
        recipe["matcher"].pop("flow_variance")
        recipe["training"].pop("lr")
        recipe["dataset_config"].pop("data_dir")
        if common_recipe is None:
            common_recipe = recipe
        elif recipe != common_recipe:
            raise ValueError(f"Run has a different scientific recipe: {old_run}")
        if status == "complete":
            run = old_run
            if not (run / "checkpoints/best.pt").is_file():
                raise FileNotFoundError(f"Completed run has no best checkpoint: {run}")
        elif status == "failed":
            last = old_run / "checkpoints/last.pt"
            if not last.is_file():
                raise FileNotFoundError(f"Cannot resume without last checkpoint: {last}")
            run = recovery / "runs" / name
            overrides = {"data.root": str(SNAPSHOTS[fold]), "output.dir": str(run),
                         "model.params.flow_variance": f"adaptive2-{m:g}-0.01", "training.lr": lr,
                         "training.device": "cuda:0", "training.resume_checkpoint": str(last),
                         "evaluation.enabled": False, "wandb.group": "st-mmfm",
                         "wandb.run_name": f"st-recover-{name}-{recovery.name}", "wandb.mode": args.wandb_mode}
            _, resolved = load_config(CONFIGS[fold], [f"{k}={json.dumps(v)}" for k, v in overrides.items()])
            # Only output, tracking and the resume path may differ from the saved recipe.
            for key in ("method", "source_root", "model_config", "matcher", "seed", "dataset_profile", "dataset_config", "evaluation"):
                if resolved[key] != saved[key]:
                    raise ValueError(f"Current {key} differs from the original recipe: {old_run}")
            original_training = {k: v for k, v in saved["training"].items() if k != "resume_checkpoint"}
            resumed_training = {k: v for k, v in resolved["training"].items() if k != "resume_checkpoint"}
            if original_training != resumed_training:
                raise ValueError(f"Current training settings differ from original: {old_run}")
            cmd = command(CONFIGS[fold], overrides)
            train_jobs.append({"name": name, "command": cmd, "log": recovery / "training" / f"{name}.log"})
        else:
            raise ValueError(f"Run status is {status!r}; refusing to resume a possibly active run: {old_run}")
        entries.append((fold, m, lr, name, run, old_run))

    score_jobs = []
    for fold, m, lr, name, run, old_run in entries:
        old_score = old_run / "validation_score.json"
        if run == old_run and old_score.is_file():
            checked_score(old_score, fold, run / "checkpoints/best.pt", identities[fold])
            continue
        cmd = [sys.executable, str(ROOT / "scripts/mmfm/tune_st.py"), "--worker-run", str(run),
               "--worker-fold", str(fold), "--worker-output", str(recovery / "scores" / f"{name}.json")]
        score_jobs.append({"name": f"score-{name}", "command": cmd,
                           "log": recovery / "scores" / f"{name}.log"})
    print(f"Original batch: {original}\nRecovery output: {recovery}", flush=True)
    print(f"PLAN: {len(train_jobs)} training resumes, {len(score_jobs)} validation scores, then rank and evaluate both selected holdouts", flush=True)
    for job in train_jobs + score_jobs:
        print("PLAN " + job["name"] + ": " + shlex.join(job["command"]), flush=True)
    if args.dry_run:
        return

    recovery.mkdir(parents=True, exist_ok=False)
    if train_jobs:
        run_jobs(train_jobs, recovery / "training", args)
    if score_jobs:
        run_jobs(score_jobs, recovery / "scores", args)
    ranking = {}
    for fold, m, lr, name, run, old_run in entries:
        if read_json(run / "status.json").get("status") != "complete":
            raise ValueError(f"Training did not complete: {run}")
        checkpoint = run / "checkpoints/best.pt"
        report_path = (old_run / "validation_score.json" if run == old_run
                       and (old_run / "validation_score.json").is_file()
                       else recovery / "scores" / f"{name}.json")
        report = checked_score(report_path, fold, checkpoint, identities[fold])
        ranking.setdefault(str(fold), []).append({"name": name, "m": m, "learning_rate": lr,
            "seed": 42, "validation_w1": report["mean_w1"], "run": str(run),
            "score_report": str(report_path), "snapshot_identity": identities[fold],
            "checkpoint_sha256": report["checkpoint_sha256"]})
    for rows in ranking.values():
        rows.sort(key=lambda row: (row["validation_w1"], row["name"]))
    result = {"source_batch": str(original), "selection_metric": "observed validation W1",
              "note": "Seed 42 tuning only; selection is fixed before temporal holdout evaluation.",
              "folds": ranking, "selected": {fold: rows[0]["name"] for fold, rows in ranking.items()},
              "final_holdout": {}}
    result_path = recovery / "tuning_results.json"
    atomic_json(result_path, result)
    from flow2pc.evaluation.metric_flow import evaluate_teacher_checkpoint
    for fold, rows in ranking.items():
        run = Path(rows[0]["run"])
        settings = dict(read_json(run / "resolved_config.json")["evaluation"],
                        enabled=True, time_indices=[int(fold)])
        output = recovery / "final_holdout" / f"holdout{fold}"
        report = evaluate_teacher_checkpoint(run / "checkpoints/best.pt", output_dir=output,
                                             device="cpu", settings=settings)
        result["final_holdout"][fold] = {"run": str(run), "w1": report["teacher_ode_emd_heldout"],
                                           "report": str(output / "evaluation.json")}
        atomic_json(result_path, result)
    print(f"Results: {result_path}", flush=True)


if __name__ == "__main__":
    main()
