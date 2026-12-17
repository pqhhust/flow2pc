#!/usr/bin/env python3
"""Tune ST folds independently on observed-row validation W1, not holdout W1."""
import argparse
from datetime import datetime, timezone
from itertools import product
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
from uuid import uuid4

from st_folds_common import CONFIGS, ROOT, SNAPSHOTS, command, ensure_snapshots
from run_cite_folds import run_jobs


def score(run, fold, output=None):
    import numpy as np
    import torch
    from flow2pc.evaluation.metric_flow import _raw
    from flow2pc.evaluation.ode import emd, fixed_subset
    from flow2pc.pretrain.models.mmfm.adapter import load_teacher, load_teacher_data
    from flow2pc.utils.checkpoint import atomic_json, sha256

    checkpoint = run / "checkpoints/best.pt"
    teacher = load_teacher({"checkpoint_path": str(checkpoint)}, "cuda:0")
    data = load_teacher_data(teacher)
    if data.heldout_indices != [fold] or data.source_info["profile"] != "st":
        raise ValueError("Teacher snapshot does not match the requested ST fold")
    state = fixed_subset(data.validation_marginals[0], 128, 1234).to("cuda:0")
    rows = []
    with torch.no_grad():
        for i in range(1, len(data.times)):
            left, right = float(data.times[i - 1]), float(data.times[i])
            dt = (right - left) / 16
            for j in range(16):
                state = state + dt * teacher.velocity(state, left + j * dt)
            if not torch.isfinite(state).all():
                raise FloatingPointError(f"Nonfinite ST rollout at index {i}")
            if i != fold:
                target = fixed_subset(data.validation_marginals[i], 128, 1234 + i + 1)
                rows.append({"index": i, "w1": emd(_raw(target, data), _raw(state.cpu(), data), order=1),
                             "reference_count": len(target)})
    value = float(np.mean([row["w1"] for row in rows]))
    if len(rows) != 2 or not math.isfinite(value):
        raise ValueError("Incomplete ST observed-time validation")
    report = {"metric": "uniform_mass_euclidean_w1", "mean_w1": value, "per_time": rows,
              "scope": "observed validation rows, excluding initial and held-out slides",
              "coordinate_space": "raw aligned (y,x) coordinates", "fold": fold,
              "source_count": len(state), "solver": "euler", "steps_per_interval": 16,
              "snapshot_identity": data.source_info["snapshots_sha256"],
              "checkpoint_sha256": sha256(checkpoint)}
    atomic_json(output if output is not None else run / "validation_score.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdouts", nargs="+", type=int, choices=(1, 2), default=[1, 2])
    parser.add_argument("--gpus", default="auto")
    parser.add_argument("--min-free-gb", type=float, default=4.0)
    parser.add_argument("--workers-per-gpu", type=int, default=0)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="offline")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/pretrain/mmfm/tuning/st_tuning")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker-run", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-fold", type=int, choices=(1, 2), help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_run:
        if args.worker_fold is None:
            parser.error("--worker-run requires --worker-fold")
        score(args.worker_run, args.worker_fold, args.worker_output)
        return
    if (len(set(args.holdouts)) != len(args.holdouts) or args.workers_per_gpu < 0
            or not math.isfinite(args.min_free_gb) or args.min_free_gb <= 0
            or not math.isfinite(args.poll_seconds) or args.poll_seconds <= 0):
        parser.error("Invalid holdouts, GPU threshold, concurrency or polling interval")
    ensure_snapshots(args.holdouts, dry_run=args.dry_run)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    batch = args.output_root.expanduser().resolve() / f"{stamp}-{uuid4().hex[:8]}"
    jobs, entries = [], []
    for fold, (m, lr) in product(args.holdouts, product((0.4, 1, 2, 4), (0.001, 0.003, 0.01))):
        name = f"holdout{fold}-m{m:g}-lr{lr:g}-seed42"
        run = batch / name
        cmd = command(CONFIGS[fold], {"data.root": str(SNAPSHOTS[fold]), "output.dir": str(run),
            "model.params.flow_variance": f"adaptive2-{m:g}-0.01", "training.lr": lr,
            "training.device": "cuda:0", "evaluation.enabled": False,
            "wandb.group": "st-mmfm", "wandb.run_name": f"st-{name}-{batch.name}",
            "wandb.mode": args.wandb_mode})
        jobs.append({"name": name, "command": cmd, "log": batch / f"{name}.log"})
        entries.append((fold, m, lr, name, run))
        print(f"PLAN {name}: {shlex.join(cmd)}", flush=True)
    print(f"Output: {batch}; rank each fold on observed validation W1, never heldout W1", flush=True)
    if args.dry_run:
        return
    run_jobs(jobs, batch, args)
    score_batch = batch / "scores"
    score_jobs = [{"name": f"score-{name}",
                   "command": [sys.executable, str(Path(__file__).resolve()), "--worker-run", str(run),
                               "--worker-fold", str(fold)],
                   "log": score_batch / f"{name}.log"}
                  for fold, _, _, name, run in entries]
    run_jobs(score_jobs, score_batch, args)
    ranking = {}
    for fold, m, lr, name, run in entries:
        status = json.loads((run / "status.json").read_text())
        report = json.loads((run / "validation_score.json").read_text())
        if status["status"] != "complete" or report["fold"] != fold:
            raise ValueError(f"Incomplete ST tuning trial: {run}")
        ranking.setdefault(str(fold), []).append({"name": name, "m": m, "learning_rate": lr,
            "seed": 42, "validation_w1": report["mean_w1"], "run": str(run),
            "snapshot_identity": report["snapshot_identity"], "checkpoint_sha256": report["checkpoint_sha256"]})
    for rows in ranking.values():
        rows.sort(key=lambda row: (row["validation_w1"], row["name"]))
    from flow2pc.utils.checkpoint import atomic_json
    summary = {"selection_metric": "observed validation W1",
        "note": "Seed 42 tuning only; selection is fixed before temporal holdout evaluation.",
        "folds": ranking, "selected": {fold: rows[0]["name"] for fold, rows in ranking.items()},
        "final_holdout": {}}
    atomic_json(batch / "tuning_results.json", summary)
    # The held-out slide is scored only after all selections have been written.
    from flow2pc.evaluation.metric_flow import evaluate_teacher_checkpoint
    from flow2pc.utils.config import load_config
    for fold, rows in ranking.items():
        run = Path(rows[0]["run"])
        _, resolved = load_config(CONFIGS[int(fold)])
        settings = dict(resolved["evaluation"], time_indices=[int(fold)])
        report = evaluate_teacher_checkpoint(run / "checkpoints/best.pt", output_dir=run / "final_holdout",
                                             device="cpu", settings=settings)
        summary["final_holdout"][fold] = {"run": str(run), "w1": report["teacher_ode_emd_heldout"],
                                           "report": str(run / "final_holdout/evaluation.json")}
        atomic_json(batch / "tuning_results.json", summary)
    print(f"Results: {batch / 'tuning_results.json'}", flush=True)


if __name__ == "__main__":
    main()
