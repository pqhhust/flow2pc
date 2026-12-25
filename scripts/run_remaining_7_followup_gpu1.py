"""Prepare the focused direct-distance follow-up; launch only with --run.

The existing v5 worker handles training, full-point evaluation, student ODE,
and own-p0 consistency. This wrapper preserves its provenance and GPU guards.
"""

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
from uuid import uuid4

import yaml

import run_remaining_7_v5_gpu1 as previous
from flow2pc.utils.config import load_config


ROOT = previous.ROOT
V5 = ROOT / "outputs/distill/source-nll-direct/remaining-7-v5/20261223T110526Z-73b81a97"
V2 = ROOT / "outputs/distill/source-nll-direct/remaining-7-v2/20261222T165749Z-7395e3f5"
PARENT = ROOT / "outputs/distill/source-nll-direct/remaining-7-followup"
GRID = {
    "mfm/gom/holdouts-1-3-5-7": ((0.05, 0.1), (3e-4, 1e-3), 10000),
    "mfm/lidar/all-times": ((0.05, 0.1), (1e-3,), 20000),
    "mmfm/beijing/holdouts-2-5-8-11": ((0.05, 0.1), (1e-4, 3e-4), 10000),
    "mmfm/gom/holdouts-1-3-5-7": ((0.05, 0.1), (3e-4,), 10000),
}
def prepare():
    source = json.loads((V5 / "sweep_manifest.json").read_text())
    old = json.loads((V2 / "summary.json").read_text())["best_by_dataset"]
    by_group = {}
    for job in source["jobs"]:
        if job["group"] in GRID:
            by_group.setdefault(job["group"], []).append(job)
    if set(by_group) != set(GRID):
        raise ValueError("The v5 source batch does not contain all pilot groups")
    batch = PARENT / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    jobs, anchors, source_checkpoints, source_diagnostics = [], [], {}, {}
    for group, (weights, lrs, steps) in GRID.items():
        baseline = old[group]["best"]
        if baseline is None or old[group]["completed"] != old[group]["total"]:
            raise ValueError(f"Incomplete v2 anchor for {group}")
        anchor_config = yaml.safe_load(Path(baseline["config"]).read_text())
        anchor_run = Path(baseline["run"])
        first = by_group[group][0]
        v5_config = yaml.safe_load(Path(first["config"]).read_text())
        if any(anchor_config[key] != v5_config[key] for key in ("teacher", "data", "student")):
            raise ValueError(f"v2/v5 teacher, data or student configuration differs: {group}")
        evaluation_keys = set(anchor_config["evaluation"]) | set(v5_config["evaluation"])
        if any(anchor_config["evaluation"].get(key) != v5_config["evaluation"].get(key)
               for key in evaluation_keys - {"teacher_baseline_dir"}):
            raise ValueError(f"v2/v5 evaluation protocol differs: {group}")
        selected = min(by_group[group], key=lambda item: json.loads(
            (Path(item["run"]) / "status.json").read_text())["best_selection_score"])
        selected_checkpoint = Path(selected["run"]) / "checkpoints/best.pt"
        source_checkpoints[group] = str(selected_checkpoint)
        source_diagnostics[group] = previous.digest(selected_checkpoint)
        if (previous.digest(anchor_config["teacher"]["checkpoint"]) != first["teacher_sha256"]
                or previous.digest(anchor_run / "data_manifest.json") != first["source_data_manifest_sha256"]):
            raise ValueError(f"Teacher/data provenance differs between v2 and v5: {group}")
        anchors.append({"group": group, "run": str(anchor_run), "config": baseline["config"],
                        "weight": baseline["source_nll_weight"], "lr": baseline["lr"],
                        "selection_score": baseline["best_selection_score"],
                        "teacher_sha256": first["teacher_sha256"],
                        "data_manifest_sha256": first["source_data_manifest_sha256"]})
        for weight in weights:
            for lr in lrs:
                if weight == baseline["source_nll_weight"] and lr == baseline["lr"]:
                    continue
                match = min(by_group[group], key=lambda item: abs(item["lr"] - lr))
                config = yaml.safe_load(Path(match["config"]).read_text())
                if (config["teacher"]["name"] != first["method"]
                        or config["distillation"]["objective"] != "velocity_mse"
                        or previous.digest(config["teacher"]["checkpoint"]) != first["teacher_sha256"]):
                    raise ValueError(f"Invalid v5 source recipe for {group}")
                train = config["distillation"]
                train.update(source_nll_weight=weight, lr=lr, steps=steps)
                if lr == 1e-3:
                    train.update(lr_schedule="cosine", min_lr_ratio=0.05)
                else:
                    train.pop("lr_schedule", None)
                    train.pop("min_lr_ratio", None)
                train.pop("resume_checkpoint", None)
                rel = Path(group) / "seed-42" / f"lambda-{weight:g}_lr-{lr:g}"
                run = batch / "runs" / rel
                path = batch / "configs" / rel.parent / (rel.name + ".yaml")
                config["output"]["dir"] = str(run)
                config["evaluation"]["teacher_baseline_dir"] = str(V5 / "teacher_baselines" / group)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(yaml.safe_dump(config, sort_keys=False))
                load_config(path)
                jobs.append({"id": str(rel), "group": group, "method": first["method"],
                             "profile": first["profile"], "weight": weight, "lr": lr,
                             "steps": steps, "config": str(path), "run": str(run),
                             "teacher": first["teacher"], "teacher_sha256": first["teacher_sha256"],
                             "source_data_manifest_sha256": first["source_data_manifest_sha256"]})
    if len(jobs) != 9:
        raise ValueError(f"Expected nine new jobs, got {len(jobs)}")
    manifest = {"batch": str(batch), "source_v5": str(V5), "source_v2": str(V2),
                "jobs": jobs, "anchors": anchors, "source_checkpoints": source_checkpoints,
                "source_diagnostics": source_diagnostics, "physical_gpu": 1,
                "combined_vram_budget_bytes": previous.BUDGET,
                "selection": "direct W1/W2 validation; ODE and source NLL are diagnostics",
                "note": "Tuning only; no independent test. Run source-p0 diagnostic before launching."}
    (batch / "sweep_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(batch)


def run(batch):
    batch = Path(batch).resolve()
    manifest = json.loads((batch / "sweep_manifest.json").read_text())
    if manifest["batch"] != str(batch) or len(manifest["jobs"]) != 9:
        raise ValueError("Unexpected follow-up manifest")
    for group, expected in manifest["source_diagnostics"].items():
        report = batch / "source_p0" / group / "evaluation.json"
        if not report.is_file() or json.loads(report.read_text()).get("checkpoint_sha256") != expected:
            raise ValueError(f"Run --diagnose first; missing/stale source-p0 report: {group}")
    failures = []
    with (batch / ".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for number, job in enumerate(manifest["jobs"], 1):
            if previous.run_one(batch, number, job) is not None:
                failures.append(job["id"])
    if failures:
        raise RuntimeError(f"Failed jobs: {failures}")


def diagnose(batch):
    batch = Path(batch).resolve()
    manifest = json.loads((batch / "sweep_manifest.json").read_text())
    if manifest["batch"] != str(batch):
        raise ValueError("Unexpected follow-up manifest")
    for group, expected in manifest["source_diagnostics"].items():
        destination = batch / "source_p0" / group
        report = destination / "evaluation.json"
        if report.is_file():
            if json.loads(report.read_text()).get("checkpoint_sha256") != expected:
                raise ValueError(f"Existing source-p0 report is stale: {group}")
            continue
        checkpoint = Path(manifest["source_checkpoints"][group])
        if previous.digest(checkpoint) != expected:
            raise ValueError(f"Selected v5 checkpoint changed: {group}")
        destination.mkdir(parents=True, exist_ok=True)
        argv = [previous.PYTHON, str(ROOT / "scripts/diagnose_remaining_7_source_p0.py"),
                group, str(checkpoint), str(destination)]
        if previous.command(argv, destination / "evaluate.log"):
            raise RuntimeError(f"Source-p0 diagnostic failed: {group}")
        if json.loads(report.read_text()).get("checkpoint_sha256") != expected:
            raise ValueError(f"Source-p0 checkpoint hash mismatch: {group}")


def summarize(batch):
    batch = Path(batch).resolve()
    manifest = json.loads((batch / "sweep_manifest.json").read_text())
    if manifest["batch"] != str(batch):
        raise ValueError("Unexpected follow-up manifest")
    candidates = {group: [] for group in GRID}
    source_v5 = json.loads((V5 / "sweep_manifest.json").read_text())
    for job in source_v5["jobs"] + manifest["jobs"]:
        if job["group"] not in candidates:
            continue
        run = Path(job["run"])
        status_path = run / "status.json"
        direct_path = run / "full_point/evaluation.json"
        ode_path = run / "student_ode/evaluation.json"
        if not all(path.is_file() for path in (status_path, direct_path, ode_path)):
            if job in manifest["jobs"]:
                raise ValueError(f"Pilot job is incomplete: {job['id']}")
            continue
        status = json.loads(status_path.read_text())
        direct = json.loads(direct_path.read_text())
        ode = json.loads(ode_path.read_text())
        checkpoint = run / "checkpoints/best.pt"
        if (status.get("status") != "complete" or not checkpoint.is_file()
                or direct.get("checkpoint_sha256") != previous.digest(checkpoint)
                or ode.get("checkpoint_sha256") != direct["checkpoint_sha256"]):
            raise ValueError(f"Incomplete or mismatched reports: {job['id']}")
        metric = ode["metric"]
        candidates[job["group"]].append({"source": "v5" if run.is_relative_to(V5) else "pilot",
            "run": str(run), "weight": job["weight"], "lr": job["lr"],
            "selection_score": status["best_selection_score"], "metric": metric,
            "student_direct": direct["student_direct"][f"mean_{metric}"],
            "student_ode": ode["student_ode"], "teacher_ode": ode["teacher_ode"],
            "source_nll_per_dimension": status.get("best_source_nll_per_dimension")})
    for anchor in manifest["anchors"]:
        group = anchor["group"]
        direct = json.loads((V2 / "full_point_finalists" / group / "evaluation.json").read_text())
        ode = json.loads((V2 / "student_ode_finalists" / group / "evaluation.json").read_text())
        checkpoint = Path(anchor["run"]) / "checkpoints/best.pt"
        if direct.get("checkpoint_sha256") != previous.digest(checkpoint) or ode.get("checkpoint_sha256") != direct["checkpoint_sha256"]:
            raise ValueError(f"v2 anchor checkpoint mismatch: {group}")
        metric = ode["metric"]
        candidates[group].append({"source": "v2", "run": anchor["run"],
            "weight": anchor["weight"], "lr": anchor["lr"],
            "selection_score": anchor["selection_score"], "metric": metric,
            "student_direct": direct["student_direct"][f"mean_{metric}"],
            "student_ode": ode["student_ode"], "teacher_ode": ode["teacher_ode"]})
    result = {"note": "Ranked by validation direct W1/W2; tuning, not independent test",
              "best_by_group": {group: min(rows, key=lambda row: row["selection_score"])
                                for group, rows in candidates.items()},
              "candidates": candidates}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--diagnose", type=Path)
    action.add_argument("--run", type=Path)
    action.add_argument("--summarize", type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.diagnose:
        diagnose(args.diagnose)
    elif args.summarize:
        summarize(args.summarize)
    else:
        run(args.run)
