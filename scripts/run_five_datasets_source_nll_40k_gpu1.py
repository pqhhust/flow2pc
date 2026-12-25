#!/usr/bin/env python3
"""Prepare and run the five-dataset MFM/MMFM source-NLL lambda sweep.

All trials train for 40,000 steps. The existing v5 worker performs training,
full-population evaluation, student ODE evaluation, and own-p0 consistency.
Only --run starts GPU work; --prepare creates a new, reviewable batch.
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import sys
from uuid import uuid4

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import run_remaining_7_v5_gpu1 as worker
from flow2pc.utils.config import load_config


V5 = ROOT / "outputs/distill/source-nll-direct/remaining-7-v5/20261223T110526Z-73b81a97"
FOLLOWUP = ROOT / "outputs/distill/source-nll-direct/remaining-7-followup/20261224T105925Z-788ccfe6"
PARENT = ROOT / "outputs/distill/source-nll-direct/five-datasets-40k"
STEPS = 40_000
MAX_WORKERS = 4

# Each tuple is (source-NLL weights, fixed learning rate). The learning rates
# are anchored in the completed v5/followup runs, not tuned in this sweep.
GRID = {
    "mfm/beijing/holdouts-2-5-8-11": ((0.005, 0.025, 0.05, 0.1, 0.2), 3e-4),
    "mmfm/beijing/holdouts-2-5-8-11": ((0.005, 0.025, 0.05, 0.1, 0.2), 1e-4),
    "mfm/gom/holdouts-1-3-5-7": ((0.01, 0.025, 0.05, 0.1, 0.2), 1e-3),
    "mmfm/gom/holdouts-1-3-5-7": ((0.005, 0.01, 0.025, 0.05, 0.1, 0.2), 3e-4),
    "mfm/knot/all-times": ((0.25, 0.5, 1.0, 2.0, 4.0), 1e-4),
    "mmfm/knot/all-times": ((0.25, 0.5, 1.0, 1.5, 3.0), 1e-4),
    "mfm/lidar/all-times": ((0.005, 0.01, 0.025, 0.05, 0.1), 1e-3),
    "mmfm/lidar/all-times": ((0.01, 0.025, 0.075, 0.15, 0.3), 1e-3),
    "mfm/sphere/fold-1": ((0.05, 0.15, 0.35, 0.7, 1.4), 1e-3),
    "mmfm/sphere/fold-1": ((0.1, 0.2, 0.6, 1.2, 2.4), 1e-3),
}
EXPECTED_JOBS = sum(len(weights) for weights, _ in GRID.values())


def source_jobs():
    by_group = {group: [] for group in GRID}
    for batch in (V5, FOLLOWUP):
        manifest = json.loads((batch / "sweep_manifest.json").read_text())
        for job in manifest["jobs"]:
            if job["group"] in by_group:
                by_group[job["group"]].append(job)
    if any(not jobs for jobs in by_group.values()):
        raise ValueError("A source teacher/dataset group is missing")
    return by_group


def prepare():
    if worker.GPU != "1" or worker.BUDGET > 16 * 10**9:
        raise ValueError("The source worker no longer meets the GPU 1 / 16 GB policy")
    by_group = source_jobs()
    recipes = []
    for group, (weights, lr) in GRID.items():
        choices = [job for job in by_group[group] if abs(job["lr"] - lr) < 1e-12]
        if not choices:
            raise ValueError(f"No completed source recipe at lr={lr}: {group}")
        reference = yaml.safe_load(Path(by_group[group][0]["config"]).read_text())
        for job in by_group[group]:
            if (job["teacher_sha256"] != choices[0]["teacher_sha256"]
                    or job["source_data_manifest_sha256"]
                    != choices[0]["source_data_manifest_sha256"]):
                raise ValueError(f"Teacher/data provenance differs within {group}")
        scored = []
        for job in choices:
            status = json.loads((Path(job["run"]) / "status.json").read_text())
            if status.get("status") != "complete":
                raise ValueError(f"Source recipe is incomplete: {job['id']}")
            scored.append((status["best_selection_score"], job))
        selected = min(scored, key=lambda item: item[0])[1]
        if worker.digest(selected["teacher"]) != selected["teacher_sha256"]:
            raise ValueError(f"Teacher checkpoint changed: {group}")
        source_manifest = Path(selected["run"]) / "data_manifest.json"
        if worker.digest(source_manifest) != selected["source_data_manifest_sha256"]:
            raise ValueError(f"Data manifest changed: {group}")
        original = yaml.safe_load(Path(selected["config"]).read_text())
        if any(original[key] != reference[key] for key in ("teacher", "data", "student")):
            raise ValueError(f"Teacher/data/student settings differ within {group}")
        evaluation_keys = set(original["evaluation"]) | set(reference["evaluation"])
        if any(original["evaluation"].get(key) != reference["evaluation"].get(key)
               for key in evaluation_keys - {"teacher_baseline_dir"}):
            raise ValueError(f"Evaluation protocol differs within {group}")
        if (original["teacher"]["name"] != selected["method"]
                or original["distillation"]["objective"] != "velocity_mse"
                or original["distillation"]["selection_metric"] not in ("direct_w1", "direct_w2")):
            raise ValueError(f"Unexpected source recipe: {group}")
        recipes.append((group, weights, lr, selected, original, source_manifest))

    batch = PARENT / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                      + "-" + uuid4().hex[:8])
    batch.mkdir(parents=True, exist_ok=False)
    jobs = []
    for group, weights, lr, selected, original, source_manifest in recipes:
        for weight in weights:
            config = json.loads(json.dumps(original))
            train = config["distillation"]
            train.update(source_nll_weight=weight, lr=lr, steps=STEPS,
                         min_selection_step=1000, validate_initial=True,
                         early_validate_every=250, early_validate_until=2000,
                         checkpoint_every=5000)
            if lr == 1e-3:
                train.update(lr_schedule="cosine", min_lr_ratio=0.05)
            else:
                train.pop("lr_schedule", None)
                train.pop("min_lr_ratio", None)
            train.pop("resume_checkpoint", None)
            rel = Path(group) / "seed-42" / f"lambda-{weight:g}_lr-{lr:g}"
            run = batch / "runs" / rel
            config_path = batch / "configs" / rel.parent / (rel.name + ".yaml")
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config["output"]["dir"] = str(run)
            config["evaluation"]["enabled"] = False
            config["evaluation"]["teacher_baseline_dir"] = str(
                V5 / "teacher_baselines" / group)
            config_path.write_text(yaml.safe_dump(config, sort_keys=False))
            load_config(config_path)
            jobs.append({"id": str(rel), "group": group, "method": selected["method"],
                         "profile": selected["profile"], "weight": weight, "lr": lr,
                         "steps": STEPS, "config": str(config_path), "run": str(run),
                         "config_sha256": worker.digest(config_path),
                         "teacher": selected["teacher"],
                         "teacher_sha256": selected["teacher_sha256"],
                         "source_data_manifest": str(source_manifest),
                         "source_data_manifest_sha256": selected["source_data_manifest_sha256"],
                         "recipe_run": selected["run"]})
    if len(jobs) != EXPECTED_JOBS or len({job["run"] for job in jobs}) != EXPECTED_JOBS:
        raise ValueError("Incomplete or duplicate lambda sweep")
    manifest = {"batch": str(batch), "source_v5": str(V5),
                "source_followup": str(FOLLOWUP), "jobs": jobs,
                "physical_gpu": 1, "combined_vram_budget_bytes": worker.BUDGET,
                "max_parallel_runs": MAX_WORKERS, "steps_per_run": STEPS,
                "selection": "direct W1/W2 validation; ODE and source NLL are diagnostics",
                "note": "Retrospective tuning on the saved holdouts; not independent test"}
    (batch / "sweep_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(batch)


def read_manifest(batch):
    batch = Path(batch).resolve()
    manifest = json.loads((batch / "sweep_manifest.json").read_text())
    jobs = manifest["jobs"]
    if (manifest["batch"] != str(batch) or batch.parent != PARENT.resolve()
            or len(jobs) != EXPECTED_JOBS
            or len({job["id"] for job in jobs}) != EXPECTED_JOBS
            or {job["group"] for job in jobs} != set(GRID)
            or manifest["physical_gpu"] != 1
            or manifest["combined_vram_budget_bytes"] > 16 * 10**9
            or manifest["max_parallel_runs"] != MAX_WORKERS
            or any(job["steps"] != STEPS for job in jobs)):
        raise ValueError("Unexpected batch manifest")
    for group, (weights, lr) in GRID.items():
        observed = {(job["weight"], job["lr"]) for job in jobs if job["group"] == group}
        if observed != {(weight, lr) for weight in weights}:
            raise ValueError(f"Lambda grid differs from the prepared plan: {group}")
    return batch, manifest


def check_job(batch, job):
    config_path = Path(job["config"])
    run = Path(job["run"])
    relative = Path(job["id"])
    if (not config_path.is_file() or relative.is_absolute() or ".." in relative.parts
            or "/".join(relative.parts[:3]) != job["group"]
            or run != batch / "runs" / relative
            or config_path != batch / "configs" / relative.parent / (relative.name + ".yaml")):
        raise ValueError(f"Job paths escaped the batch: {job['id']}")
    if worker.digest(config_path) != job["config_sha256"]:
        raise ValueError(f"Prepared config changed: {job['id']}")
    config = yaml.safe_load(config_path.read_text())
    train = config["distillation"]
    if (config["output"]["dir"] != str(run)
            or config["teacher"]["checkpoint"] != job["teacher"]
            or config["teacher"]["name"] != job["method"]
            or train["source_nll_weight"] != job["weight"]
            or train["lr"] != job["lr"]
            or train["steps"] != STEPS
            or train["device"] != "cuda:0"
            or train["selection_metric"] not in ("direct_w1", "direct_w2")):
        raise ValueError(f"Job config differs from manifest: {job['id']}")


def verify_complete(batch, job):
    run = Path(job["run"])
    operation = batch / "operations" / job["id"] / "sweep_status.json"
    if not operation.is_file():
        return False
    state = json.loads(operation.read_text())
    if state.get("status") != "complete":
        return False
    checkpoint = run / "checkpoints/best.pt"
    if not checkpoint.is_file():
        raise ValueError(f"Completed run lacks best checkpoint: {job['id']}")
    checkpoint_sha = worker.digest(checkpoint)
    if state.get("checkpoint_sha256") != checkpoint_sha:
        raise ValueError(f"Completed run checkpoint changed: {job['id']}")
    for relative in ("full_point/evaluation.json", "student_ode/evaluation.json",
                     "own_p0_consistency/evaluation.json"):
        report = run / relative
        if (not report.is_file()
                or json.loads(report.read_text()).get("checkpoint_sha256") != checkpoint_sha):
            raise ValueError(f"Completed run report changed: {report}")
    return True


def run(batch, workers):
    batch_root, manifest = read_manifest(batch)
    if (not 1 <= workers <= MAX_WORKERS or worker.GPU != "1"
            or worker.BUDGET > 16 * 10**9):
        raise ValueError("Use one to four workers on physical GPU 1 within 16 GB")
    for job in manifest["jobs"]:
        check_job(batch_root, job)
    for group in GRID:
        job = next(item for item in manifest["jobs"] if item["group"] == group)
        if (worker.digest(job["teacher"]) != job["teacher_sha256"]
                or worker.digest(job["source_data_manifest"])
                != job["source_data_manifest_sha256"]):
            raise ValueError(f"Source teacher or data changed: {group}")

    lock_path = batch_root / ".controller.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = iter(enumerate(worker.interleave(manifest["jobs"]), 1))
        active = {}
        failures = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            def submit_next():
                try:
                    number, job = next(pending)
                except StopIteration:
                    return False
                if verify_complete(batch_root, job):
                    print(f"[{number}/{EXPECTED_JOBS} SKIP] {job['id']}", flush=True)
                    return True
                print(f"[{number}/{EXPECTED_JOBS} START] {job['id']}", flush=True)
                active[pool.submit(worker.run_one, batch_root, number, job)] = (number, job["id"])
                return True

            while len(active) < workers and submit_next():
                pass
            while active:
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    number, label = active.pop(future)
                    try:
                        failed = future.result()
                    except Exception as error:
                        failed = label
                        print(f"[FAILED] {label}: {error}", flush=True)
                    if failed is not None:
                        failures.append(failed)
                    else:
                        print(f"[{number}/{EXPECTED_JOBS} DONE] {label}", flush=True)
                while not failures and len(active) < workers and submit_next():
                    pass
        if failures:
            raise RuntimeError(f"Failed jobs; rerun --run after resolving: {failures}")


def summarize(batch):
    batch_root, manifest = read_manifest(batch)
    print(f"Batch: {batch_root} ({EXPECTED_JOBS} runs, 40k steps each)")
    for group in GRID:
        completed = []
        for job in manifest["jobs"]:
            if job["group"] != group or not verify_complete(batch_root, job):
                continue
            run = Path(job["run"])
            state = json.loads((run / "status.json").read_text())
            direct = json.loads((run / "full_point/evaluation.json").read_text())
            ode = json.loads((run / "student_ode/evaluation.json").read_text())
            metric = ode["metric"]
            completed.append((state["best_selection_score"], job, direct, ode, metric))
        if not completed:
            print(f"{group}: 0/{len(GRID[group][0])} complete")
            continue
        score, job, direct, ode, metric = min(completed, key=lambda row: row[0])
        print(f"{group}: {len(completed)}/{len(GRID[group][0])} complete; "
              f"best lambda={job['weight']:g}, lr={job['lr']:g}, "
              f"validation {metric}={score:.6g}, "
              f"full direct={direct['student_direct'][f'mean_{metric}']:.6g}, "
              f"student ODE={ode['student_ode']:.6g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--run", type=Path, metavar="BATCH")
    action.add_argument("--summarize", type=Path, metavar="BATCH")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS,
                        help="Concurrent jobs for --run; 1 to 4 (default: 4)")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.run:
        run(args.run, args.workers)
    else:
        summarize(args.summarize)


if __name__ == "__main__":
    main()
