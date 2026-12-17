#!/usr/bin/env python3
"""Finish MFM Multi5 fold-1 ODE reports and tune fold 2; never use physical GPU 3.

--prepare writes a fresh plan/configs only. --launch explicitly runs the plan.
Reuse --plan to resume the same jobs; completed, matching ODE reports are skipped.
"""

import argparse
import csv
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BATCH = ROOT / "outputs/distill/mfm-source-nll/tuning/multi5/20261125T092803Z-be61fc8a"
DEFAULT_RUNTIME = ROOT / "outputs/.runtime/mfm-direct-fold1-20261125T092803Z-be61fc8a"
FOLD2_WEIGHTS = [0.5, 1, 1.25, 1.5]
if __name__ == "__main__":
    os.environ.pop("FLOW2PC_REPO_ROOT", None)
sys.path.insert(0, str(ROOT / "scripts/mfm"))
from run_mfm_data import eligible_gpus, gpu_inventory
from train_mfm_three_seeds import gpu_candidates, gpu_process_groups


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pilot_module():
    spec = importlib.util.spec_from_file_location("completion_direct_pilot", ROOT / "scripts/tune_multi5_direct.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def direct_report(job):
    run = Path(job["run"])
    report = read(run / "evaluation.json")
    if (read(run / "status.json").get("status") != "complete"
            or report.get("method") != "mfm"
            or report.get("checkpoint_sha256") != sha(run / "checkpoints/best.pt")
            or report.get("selection_protocol", {}).get("time_indices") != [job["fold"]]
            or report.get("selection_protocol", {}).get("source_index") != job["fold"] - 1):
        raise ValueError(f"Incomplete or mismatched direct report: {run}")
    return report


def completed_ode(job):
    """Skip only complete reports bound to the currently selected checkpoint."""
    try:
        direct = direct_report(job)
    except (OSError, ValueError, KeyError):
        return None
    for path in sorted(Path(job["run"]).glob("ode_evaluation/*/evaluation.json")):
        try:
            report = read(path)
            score = report.get("student_ode_w1")
            if (read(path.parent / "status.json").get("status") == "complete"
                    and report.get("checkpoint_sha256") == direct["checkpoint_sha256"]
                    and report.get("teacher_data_identity") == direct["teacher_data_identity"]
                    and report.get("source_index") == job["fold"] - 1
                    and report.get("target_index") == job["fold"]
                    and report.get("observed_nll_weight") == job["nll_weight"]
                    and report.get("source_count") == direct["source_count"]
                    and report.get("reference_count") == direct["reference_count"]
                    and report.get("source_sha256") == direct["selection_protocol"]["source_sha256"]
                    and report.get("reference_sha256") == direct["reference_sha256"]
                    and report.get("solver") == direct["selection_protocol"]["teacher_solver"]
                    and type(score) in (int, float) and math.isfinite(score) and score >= 0
                    and (path.parent / "student_ode_points.pt").is_file()):
                return path
        except (OSError, ValueError, KeyError):
            continue
    return None


def verify_runtime(config, runtime):
    """Read hashes only; model/data loading remains the worker's responsibility."""
    import yaml
    document = yaml.safe_load(Path(config).read_text())
    provenance = document["teacher"]["params"]["native_single_cell_provenance"]
    for relative, expected in provenance["current_source"]["runtime_files"].items():
        if sha(Path(runtime) / relative) != expected:
            raise ValueError(f"Runtime no longer matches saved provenance: {runtime}/{relative}")


def prepare(args):
    pilot = pilot_module()
    old = args.fold1_batch.resolve()
    manifest = read(old / "sweep_manifest.json")
    if (manifest.get("method") != "mfm" or manifest.get("fold") != 1
            or manifest.get("steps") != 40000 or manifest.get("seed") != 42
            or sorted(j["nll_weight"] for j in manifest["jobs"]) != pilot.WEIGHTS):
        raise ValueError("Expected the completed MFM fold-1, seed-42, 40k four-weight pilot")
    jobs = []
    for original in manifest["jobs"]:
        job = {**original, "fold": 1, "kind": "ode", "runtime": str(args.fold1_runtime.resolve()),
               "name": f"fold1-lambda-{original['nll_weight']:g}"}
        if sha(job["config"]) != job["config_sha256"]:
            raise ValueError(f"Saved fold-1 config changed: {job['config']}")
        verify_runtime(job["config"], job["runtime"])
        direct_report(job)
        jobs.append(job)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8] + "-fold2"
    batch = args.output_root.resolve() / stamp
    batch.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(ROOT / "src"))
    # Reuse the existing teacher inventory, source audit and config builder.
    mfm = pilot._module("completion_mfm_launcher", ROOT / "scripts/mfm/distill_main_results.py")
    template, _ = pilot.mfm_template(mfm, SimpleNamespace(
        fold=2, mfm_input=args.mfm_input, source_root=ROOT / "src/flow2pc/pretrain/models/mfm/_source",
        wandb_mode=args.wandb_mode), batch)
    import yaml
    from flow2pc.utils.metric_config import prepare as validate_config
    trials = []
    for weight in args.nll_weights:
        config = pilot.trial_config(template, "mfm", batch, weight, 40000, fold=2)
        validate_config(config)
        path = batch / "configs/fold-2/seed-42" / f"lambda-{weight:g}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        trial = {"method": "mfm", "nll_weight": weight, "run": config["output"]["dir"],
                 "config": str(path), "config_sha256": sha(path)}
        trials.append(trial)
        jobs.append({**trial, "fold": 2, "kind": "train_ode", "runtime": str(ROOT),
                     "name": f"fold2-lambda-{weight:g}"})
    write(batch / "sweep_manifest.json", {
        "version": 1, "method": "mfm", "dataset": "multi5", "seed": 42, "fold": 2,
        "steps": 40000, "jobs": trials, "nll_weights": args.nll_weights,
        "objective": manifest["objective"],
        "validation_samples": 512, "validation_seeds": pilot.VALIDATION_SEEDS,
        "report_seeds": pilot.REPORT_SEEDS, "checkpoint_selection": manifest["checkpoint_selection"],
        "trial_ranking": "validation subset W1, separately per fold",
        "final_comparison": "full preceding observed source and full holdout; no truncation",
        "note": "Holdout is tuning, not an independent test"})
    plan = batch / "completion_plan.json"
    write(plan, {"version": 1, "fold1_batch": str(old), "fold2_batch": str(batch), "jobs": jobs,
                 "excluded_physical_gpus": [3], "launcher_sha256": sha(Path(__file__)),
                 "ode_evaluator_sha256": sha(ROOT / "scripts/mfm/evaluate_direct_pilot_ode.py")})
    print(f"Plan: {plan}\nPrepared {len(trials)} fold-2 trials and fold-1 ODE completion; no jobs launched yet.", flush=True)
    return plan


def preflight(plan):
    if sha(ROOT / "scripts/mfm/evaluate_direct_pilot_ode.py") != plan["ode_evaluator_sha256"]:
        raise ValueError("ODE evaluator changed since preparation; inspect the plan before running")
    for job in plan["jobs"]:
        if sha(job["config"]) != job["config_sha256"]:
            raise ValueError(f"Config changed: {job['config']}")
        verify_runtime(job["config"], job["runtime"])


def worker(plan_path, name):
    plan = read(plan_path)
    job = next(j for j in plan["jobs"] if j["name"] == name)
    preflight({**plan, "jobs": [job]})
    if completed_ode(job):
        print(f"Already complete: {name}", flush=True)
        return
    run = Path(job["run"])
    env = dict(os.environ)
    env.pop("FLOW2PC_REPO_ROOT", None)
    env["PYTHONPATH"] = str(ROOT / "src")
    if job["kind"] == "train_ode":
        state = read(run / "status.json") if (run / "status.json").exists() else {}
        if state.get("status") != "complete":
            command = [sys.executable, str(ROOT / "main.py"), "--config", job["config"]]
            checkpoint = run / "checkpoints/last.pt"
            if checkpoint.exists():
                command += ["--set", f"distillation.resume_checkpoint={checkpoint}"]
            elif run.exists() and any(run.iterdir()):
                raise ValueError(f"Partial run has no last.pt; inspect before retrying: {run}")
            subprocess.run(command, cwd=ROOT, env=env, check=True)
    direct = direct_report(job)
    command = [sys.executable, str(ROOT / "scripts/mfm/evaluate_direct_pilot_ode.py"),
               str(run / "checkpoints/best.pt"), "--expected-step", str(direct["checkpoint_step"]),
               "--device", "cuda:0", "--runtime-root", job["runtime"]]
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def selected_gpus(requested, inventory):
    selected = [index for index in eligible_gpus(requested, inventory) if index != "3"]
    if not selected:
        raise ValueError("No permitted GPUs after excluding physical GPU 3")
    return selected


def try_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def launch(plan_path, args):
    plan = read(plan_path)
    preflight(plan)
    # One plan can have only one scheduler; this also protects each run from double resume.
    plan_lock = try_lock(plan_path.with_suffix(".lock"))
    if plan_lock is None:
        raise ValueError("This completion plan is already running")
    pending = [j for j in plan["jobs"] if not completed_ode(j)]
    # Start the longer training jobs first; fill remaining GPUs with fold-1 ODE work.
    pending.sort(key=lambda j: (j["kind"] != "train_ode", j["name"]))
    running, failed = {}, []
    directory = plan_path.parent / "completion_logs"
    directory.mkdir(exist_ok=True)
    locks = ROOT / "outputs/.gpu_locks/mfm"
    try:
        while pending or running:
            groups = gpu_process_groups() if any(t["lock"] is not None for t in running.values()) else set()
            for pid, task in list(running.items()):
                code = task["process"].poll()
                if code is not None:
                    for field in ("lock", "slot", "log"):
                        if task[field] is not None:
                            task[field].close()
                    del running[pid]
                    write(directory / f"{task['job']['name']}.status.json", {"exit_code": code})
                    print(f"Finished {task['job']['name']}: exit {code}", flush=True)
                    if code:
                        failed.append(task["job"]["name"])
                elif task["lock"] is not None and (task["uuid"], pid) in groups:
                    if task["context_seen"] is None:
                        task["context_seen"] = time.monotonic()
                    if time.monotonic() - task["context_seen"] >= 30:
                        task["lock"].close()
                        task["lock"] = None
            if pending:
                inventory = gpu_inventory()
                selected = selected_gpus(args.gpus, inventory)
                candidates = gpu_candidates(selected, inventory, running, workers_per_gpu=args.workers_per_gpu,
                                            min_free_gb=args.min_free_gb, busy=set())
                for index in candidates:
                    if not pending:
                        break
                    uuid = inventory[index]["uuid"]
                    token = re.sub(r"[^A-Za-z0-9_-]", "_", uuid)
                    lock = try_lock(locks / f"{token}.launch.lock")
                    if lock is None:
                        continue
                    slot = None
                    log = None
                    try:
                        # Lifecycle slots coordinate concurrent instances of this launcher.
                        for number in range(args.workers_per_gpu):
                            slot = try_lock(locks / f"{token}.completion-slot-{number}.lock")
                            if slot is not None:
                                break
                        fresh_inventory = gpu_inventory()
                        fresh = fresh_inventory.get(index, {})
                        if (slot is None or index not in selected_gpus(args.gpus, fresh_inventory)
                                or fresh.get("uuid") != uuid or fresh.get("free_mib", 0) < args.min_free_gb * 1024):
                            continue
                        job = pending[0]
                        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, MFM_SELECTED_GPU=uuid,
                                   PYTHONUNBUFFERED="1")
                        for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                         "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
                            env[variable] = str(args.cpu_threads)
                        log = (directory / f"{job['name']}.log").open("a")
                        command = [sys.executable, str(Path(__file__).resolve()),
                                   "--worker-plan", str(plan_path), "--job", job["name"]]
                        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                                   stderr=subprocess.STDOUT, start_new_session=True)
                        pending.pop(0)
                        running[process.pid] = {"process": process, "lock": lock, "slot": slot, "log": log,
                                                "index": index, "uuid": uuid, "context_seen": None, "job": job}
                        print(f"Started {job['name']} on physical GPU {index}; log: {log.name}", flush=True)
                        lock = slot = log = None  # Ownership transferred to running.
                    finally:
                        for handle in (lock, slot, log):
                            if handle is not None:
                                handle.close()
            if pending or running:
                time.sleep(args.poll_seconds)
    finally:
        for task in running.values():
            if task["process"].poll() is None:
                os.killpg(task["process"].pid, signal.SIGTERM)
                try:
                    task["process"].wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(task["process"].pid, signal.SIGKILL)
                    task["process"].wait()
            for field in ("lock", "slot", "log"):
                if task[field] is not None:
                    task[field].close()
        plan_lock.close()
        summarize(plan_path)
    if failed:
        raise SystemExit(f"Failed jobs: {', '.join(failed)}; inspect completion_logs and retry with --plan")


def summarize(plan_path):
    plan = read(plan_path)
    pilot = pilot_module()
    for batch in (plan["fold1_batch"], plan["fold2_batch"]):
        pilot.summarize(batch)
    rows = []
    for job in plan["jobs"]:
        row = {"fold": job["fold"], "lambda": job["nll_weight"], "run": job["run"], "status": "incomplete"}
        try:
            direct = direct_report(job)
            row.update(checkpoint_step=direct["checkpoint_step"], validation_w1=direct["best_selection_score"],
                       direct_w1=direct["student_direct"]["mean_w1"], teacher_w1=direct["teacher"]["w1"])
            ode = completed_ode(job)
            if ode:
                row.update(status="complete", student_ode_w1=read(ode)["student_ode_w1"], ode_report=str(ode))
            else:
                row["status"] = "direct_complete_ode_missing"
        except (OSError, ValueError, KeyError) as error:
            row["note"] = str(error)
        rows.append(row)
    write(plan_path.parent / "completion_summary.json", {
        "trials": rows, "complete": all(r["status"] == "complete" for r in rows),
        "note": "Fold 1 and fold 2 are temporal holdouts; rank separately. Tuning, not independent tests."})
    with (plan_path.parent / "completion_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["fold", "lambda", "status", "checkpoint_step", "validation_w1",
            "direct_w1", "teacher_w1", "student_ode_w1", "run", "ode_report", "note"])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--launch", action="store_true")
    action.add_argument("--summarize", type=Path)
    action.add_argument("--worker-plan", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--job", help=argparse.SUPPRESS)
    parser.add_argument("--plan", type=Path, help="Reuse a prepared plan and resume unfinished jobs")
    parser.add_argument("--fold1-batch", type=Path, default=DEFAULT_BATCH)
    parser.add_argument("--fold1-runtime", type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_BATCH.parent)
    parser.add_argument("--mfm-input", type=Path, default=ROOT / "outputs/pretrain/mfm/main results")
    parser.add_argument("--wandb-mode", choices=("offline", "online", "disabled"), default="offline")
    parser.add_argument("--nll-weights", nargs="+", type=float, default=FOLD2_WEIGHTS,
                        help="Fold-2 NLL grid; default 0.5 1 1.25 1.5")
    parser.add_argument("--gpus", default="auto", help="Physical indices/UUIDs; physical GPU 3 is always excluded")
    parser.add_argument("--workers-per-gpu", type=int, default=2, help="Concurrent jobs per GPU for completion launchers")
    parser.add_argument("--min-free-gb", type=float, default=4)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--poll-seconds", type=int, default=5)
    args = parser.parse_args()
    if args.worker_plan:
        # A worker is internal; refuse invocation without a single allowed assigned GPU.
        selected = selected_gpus(os.environ.get("CUDA_VISIBLE_DEVICES", ""), gpu_inventory())
        if len(selected) != 1:
            parser.error("Worker requires one assigned GPU, excluding physical GPU 3")
        worker(args.worker_plan.resolve(), args.job)
        return
    if args.summarize:
        summarize(args.summarize.resolve())
        return
    if (args.workers_per_gpu < 1 or args.cpu_threads < 1 or not 1 <= args.poll_seconds <= 60
            or not args.nll_weights or len(set(args.nll_weights)) != len(args.nll_weights)
            or any(not math.isfinite(w) or w < 0 for w in args.nll_weights)
            or not math.isfinite(args.min_free_gb) or args.min_free_gb <= 0):
        parser.error("Invalid GPU/CPU scheduling parameters")
    if args.prepare and args.plan:
        parser.error("--plan is for --launch; --prepare always creates a fresh plan")
    os.environ.pop("FLOW2PC_REPO_ROOT", None)
    if args.launch:
        selected = selected_gpus(args.gpus, gpu_inventory())
        print(f"Permitted physical GPUs: {','.join(selected)}; GPU 3 excluded", flush=True)
    plan = args.plan.resolve() if args.plan else prepare(args)
    if args.launch:
        def terminate(signum, frame):
            raise KeyboardInterrupt("Termination requested; stopping this launcher's process groups")
        signal.signal(signal.SIGTERM, terminate)
        launch(plan, args)


if __name__ == "__main__":
    main()
