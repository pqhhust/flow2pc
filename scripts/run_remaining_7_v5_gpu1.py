"""Prepare and run the 40-trial remaining-7 follow-up on physical GPU 1.

Each trial is trained, fully evaluated at best.pt, and audited before the next
trial starts. Existing teacher, data, time and checkpoint contracts are reused.
"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Lock
import time
from datetime import datetime, timezone
from uuid import uuid4

import yaml

from flow2pc.utils.config import load_config
from flow2pc.utils.gpu_budget import process_memory_bytes
from flow2pc.utils.gpu_queue import gpu_inventory
from flow2pc.utils.paths import REPO_ROOT

ROOT = REPO_ROOT
SOURCE = ROOT / "outputs/distill/source-nll-direct/remaining-7-v2/20261222T165749Z-7395e3f5"
PARENT = ROOT / "outputs/distill/source-nll-direct/remaining-7-v5"
PYTHON = os.environ.get("FLOW2PC_PYTHON", "/data/nvidia/conda_envs/uffm/bin/python")
GPU = "1"
BUDGET = 16 * 10**9
ALLOCATOR = 1 * 10**9
MIN_FREE = 3 * 2**30
MIN_DISK_FREE = 20 * 2**30
MAX_WORKERS = 8
ADMISSION_LOCK = Lock()


def grid(method, profile):
    if profile in ("beijing", "gom"):
        weights, lrs, steps = (0.01, 0.025), (1e-4, 3e-4), 10000
    elif profile == "knot":
        weights = (0.25, 0.5) if method == "mfm" else (0.5, 1.0)
        lrs, steps = (1e-4, 3e-4), 10000
    elif profile == "lidar":
        weights = (0.01, 0.025) if method == "mfm" else (0.025, 0.075)
        lrs, steps = (3e-4, 1e-3), 20000 if method == "mfm" else 60000
    elif profile == "sphere":
        weights = (0.15, 0.35) if method == "mfm" else (0.2, 0.6)
        lrs, steps = (3e-4, 1e-3), 20000 if method == "mfm" else 60000
    else:
        raise ValueError(profile)
    return [(weight, lr, steps) for weight in weights for lr in lrs]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare():
    baseline = json.loads((SOURCE / "summary.json").read_text())
    if len(baseline["best_by_dataset"]) != 10:
        raise ValueError("Expected ten v2 teacher/dataset groups")
    batch = PARENT / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    batch.mkdir(parents=True, exist_ok=False)
    jobs = []
    for key, group in sorted(baseline["best_by_dataset"].items()):
        best = group["best"]
        if group["completed"] != group["total"] or best is None:
            raise ValueError(f"Incomplete source group: {key}")
        method, profile, fold = key.split("/")
        original = yaml.safe_load(Path(best["config"]).read_text())
        if (original["teacher"]["name"] != method
                or original["distillation"]["objective"] != "velocity_mse"):
            raise ValueError(f"Unexpected teacher/objective in {key}")
        teacher = Path(original["teacher"]["checkpoint"])
        if not teacher.is_file():
            raise FileNotFoundError(teacher)
        source_manifest = Path(best["run"]) / "data_manifest.json"
        if not source_manifest.is_file():
            raise FileNotFoundError(source_manifest)
        for weight, lr, steps in grid(method, profile):
            label = f"lambda-{weight:g}_lr-{lr:g}"
            rel = Path(method) / profile / fold / "seed-42" / label
            run = batch / "runs" / rel
            path = batch / "configs" / rel.parent / (rel.name + ".yaml")
            path.parent.mkdir(parents=True, exist_ok=True)
            config = json.loads(json.dumps(original))
            train = config["distillation"]
            train.update(source_nll_weight=weight, lr=lr, steps=steps,
                         min_selection_step=1000, validate_initial=True,
                         early_validate_every=250, early_validate_until=2000,
                         checkpoint_every=5000)
            if lr == 1e-3:
                train.update(lr_schedule="cosine", min_lr_ratio=0.05)
            else:
                train.pop("lr_schedule", None)
                train.pop("min_lr_ratio", None)
            train.pop("resume_checkpoint", None)
            config["output"]["dir"] = str(run)
            config["evaluation"]["enabled"] = False
            config["evaluation"]["teacher_baseline_dir"] = str(batch / "teacher_baselines" / key)
            path.write_text(yaml.safe_dump(config, sort_keys=False))
            load_config(path)
            jobs.append({"id": str(rel), "group": key, "method": method, "profile": profile,
                         "weight": weight, "lr": lr, "steps": steps, "config": str(path),
                         "run": str(run), "teacher": str(teacher),
                         "teacher_sha256": digest(teacher),
                         "source_data_manifest_sha256": digest(source_manifest)})
    if len(jobs) != 40 or len({j["run"] for j in jobs}) != 40:
        raise ValueError("Expected forty unique trials")
    manifest = {"batch": str(batch), "source_batch": str(SOURCE), "jobs": jobs,
                "physical_gpu": 1, "combined_vram_budget_bytes": BUDGET,
                "selection": "existing direct W1/W2 validation, eligible from step 1000",
                "status_rule": "complete only after full point, ODE and own-p0 consistency reports",
                "note": "Retrospective tuning; no independent test or teacher Knot baseline"}
    (batch / "sweep_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(batch)


def gpu_env():
    lock_path = ROOT / "outputs/.gpu_locks/gpu1_budget.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            item = gpu_inventory().get(GPU)
            if item is None:
                raise RuntimeError("Physical GPU 1 is unavailable")
            uuid = item["uuid"]
            used = process_memory_bytes(uuid, None, repo_root=ROOT)
            if item["free"] >= MIN_FREE + ALLOCATOR and used + ALLOCATOR + 10**9 <= BUDGET:
                return dict(os.environ, CUDA_VISIBLE_DEVICES=uuid,
                            FLOW2PC_BUDGET_GPU_UUID=uuid,
                            FLOW2PC_BUDGET_REPO_ROOT=str(ROOT.resolve()),
                            FLOW2PC_CUDA_TOTAL_BUDGET_BYTES=str(BUDGET),
                            FLOW2PC_CUDA_MEMORY_LIMIT_BYTES=str(ALLOCATOR),
                            FLOW2PC_ALLOW_MFM_ADAPTER_DRIFT="1",
                            PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
        print("[WAIT] GPU 1 budget/free memory", flush=True)
        time.sleep(30)


def command(argv, log):
    with ADMISSION_LOCK:
        env = gpu_env()
        with Path(log).open("a") as stream:
            process = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=stream,
                                       stderr=subprocess.STDOUT)
            # Account for this worker before admitting the next one. CUDA setup
            # can take several seconds after process creation.
            while process.poll() is None:
                if process_memory_bytes(env["FLOW2PC_BUDGET_GPU_UUID"], {process.pid}) > 0:
                    break
                time.sleep(2)
    return process.wait()


def run_one(batch, number, job):
    label = job["id"]
    run_dir = Path(job["run"])
    operation_dir = batch / "operations" / label
    operation_dir.mkdir(parents=True, exist_ok=True)
    status_path = operation_dir / "sweep_status.json"
    if status_path.is_file() and json.loads(status_path.read_text()).get("status") == "complete":
        print(f"[{number}/40 SKIP] {label}", flush=True)
        return None
    if __import__("shutil").disk_usage(batch).free < MIN_DISK_FREE:
        raise RuntimeError("Less than 20 GiB free disk space; preserving existing artifacts")
    last = run_dir / "checkpoints/last.pt"
    if run_dir.is_dir() and any(run_dir.iterdir()) and not last.is_file():
        archived = batch / "interrupted_runs" / label / uuid4().hex[:8]
        archived.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(run_dir), str(archived))
        print(f"[{number}/40 ARCHIVE] {label} -> {archived}", flush=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{number}/40 TRAIN] {label}", flush=True)
    try:
        training_status = run_dir / "status.json"
        trained = training_status.is_file() and json.loads(training_status.read_text()).get("status") == "complete"
        if not trained:
            argv = [PYTHON, str(ROOT / "scripts/run_mfm_mmfm_source_nll.py"),
                    "--worker-entry", "--config", job["config"]]
            if last.is_file():
                argv += ["--set", f"distillation.resume_checkpoint={last}"]
            if command(argv, operation_dir / "train.log"):
                raise RuntimeError("training worker failed")
        selected = run_dir / "checkpoints/best.pt"
        if not selected.is_file():
            raise FileNotFoundError(selected)
        full = run_dir / "full_point"
        full.mkdir(exist_ok=True)
        full_report = full / "evaluation.json"
        if not full_report.is_file():
            evaluate_config = full / "evaluate.yaml"
            evaluate_config.write_text(yaml.safe_dump({"stage": "evaluate",
                "evaluation": {"backend": job["method"], "role": "student",
                               "checkpoint": str(selected), "device": "cuda:0"},
                "output": {"dir": str(full)}}, sort_keys=False))
            argv = [PYTHON, str(ROOT / "scripts/evaluate_remaining_7_v2_finalists.py"),
                    "--worker", str(evaluate_config), job["method"], job["profile"]]
            print(f"[{number}/40 FULL] {label}", flush=True)
            if command(argv, full / "evaluate.log"):
                raise RuntimeError("full-point evaluator failed")
        ode = run_dir / "student_ode"
        ode.mkdir(exist_ok=True)
        if not (ode / "evaluation.json").is_file():
            argv = [PYTHON, str(ROOT / "scripts/evaluate_remaining_7_v2_student_ode.py"),
                    "--worker", job["group"], str(selected), str(full_report), str(ode)]
            print(f"[{number}/40 ODE] {label}", flush=True)
            if command(argv, ode / "evaluate.log"):
                raise RuntimeError("student-ODE evaluator failed")
        consistency = run_dir / "own_p0_consistency"
        consistency.mkdir(exist_ok=True)
        if not (consistency / "evaluation.json").is_file():
            argv = [PYTHON, str(Path(__file__).resolve()), "--consistency-worker",
                    str(selected), str(consistency)]
            print(f"[{number}/40 CONSISTENCY] {label}", flush=True)
            if command(argv, consistency / "evaluate.log"):
                raise RuntimeError("own-p0 consistency evaluator failed")
        checkpoint_sha = digest(selected)
        for report in (full_report, ode / "evaluation.json", consistency / "evaluation.json"):
            if json.loads(report.read_text()).get("checkpoint_sha256") != checkpoint_sha:
                raise ValueError(f"Report checkpoint hash mismatch: {report}")
        status_path.write_text(json.dumps({"status": "complete", "checkpoint_sha256": checkpoint_sha,
            "full_point": str(full_report), "student_ode": str(ode / "evaluation.json"),
            "own_p0_consistency": str(consistency / "evaluation.json")}, indent=2) + "\n")
        print(f"[{number}/40 DONE] {label}", flush=True)
        return None
    except Exception as error:
        status_path.write_text(json.dumps({"status": "failed", "error": str(error)}, indent=2) + "\n")
        print(f"[{number}/40 FAILED] {label}: {error}", flush=True)
        return label


def interleave(jobs):
    buckets = {}
    for job in jobs:
        buckets.setdefault(job["group"], deque()).append(job)
    active = deque(buckets.values())
    while active:
        bucket = active.popleft()
        yield bucket.popleft()
        if bucket:
            active.append(bucket)


def run(batch):
    batch = Path(batch).resolve()
    manifest = json.loads((batch / "sweep_manifest.json").read_text())
    if manifest["batch"] != str(batch) or len(manifest["jobs"]) != 40:
        raise ValueError("Unexpected batch manifest")
    lock_path = batch / ".controller.lock"
    with lock_path.open("a") as controller_lock:
        fcntl.flock(controller_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = [pool.submit(run_one, batch, number, job)
                       for number, job in enumerate(interleave(manifest["jobs"]), 1)]
            failed = [label for future in as_completed(futures)
                      if (label := future.result()) is not None]
        if failed:
            raise RuntimeError(f"Failed trials: {failed}")


def watch_and_retry(batch, pid):
    while True:
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            break
        time.sleep(60)
    print(f"[RETRY] Previous controller {pid} exited; resuming incomplete trials", flush=True)
    run(batch)


def consistency_worker(checkpoint_path, destination):
    import torch
    from flow2pc.data.metric_registry import load_dataset
    from flow2pc.distill.student import build_student_from_config
    from flow2pc.evaluation.metric_flow import _metric_transform, _rollout_batch, evaluation_seed
    from flow2pc.evaluation.ode import emd
    from flow2pc.utils.gpu_budget import apply_worker_memory_limit

    if apply_worker_memory_limit("cuda:0") is None:
        raise RuntimeError("Run this diagnostic through the GPU 1 budgeted launcher")
    checkpoint_path, destination = Path(checkpoint_path), Path(destination)
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    protocol, config = saved["validation_protocol"], saved["training_config"]
    ds = config["dataset"]
    options = {**ds.get("options", {}), "name": ds["name"], "data_dir": ds["data_dir"],
               "seed": config["training"].get("seed", 42), "batch_size": 128}
    data = load_dataset(options, {"teacher_metadata": saved["teacher_metadata"]})
    if (data.split_indices != saved["data_manifest"]["split_indices"]
            or data.normalization != saved["data_manifest"]["normalization"]
            or data.times.tolist() != saved["data_manifest"]["times"]):
        raise ValueError("Dataset identity differs from checkpoint")
    student = build_student_from_config(saved["model_config"]).to("cuda:0")
    student.load_state_dict(saved["state_dict"], strict=True)
    student.eval().requires_grad_(False)
    transform, space = _metric_transform(data, protocol)
    indices = protocol["time_indices"]
    if protocol.get("profile") == "knot":
        indices = [i for i in (24, 49, 74, 99, 119) if i in indices]
    settings = {**config["evaluation"], **protocol["teacher_solver"]}
    sample_count = 128
    rows = []
    device = torch.device("cuda:0")
    for seed in (2026, 2027, 2028):
        with evaluation_seed(seed, device):
            initial = student.sample(sample_count, torch.tensor(0.0, device=device))
        with torch.no_grad():
            grid = torch.tensor(protocol["model_times"][:max(indices) + 1], device=device,
                                dtype=initial.dtype)
            paths = []
            for chunk in initial.split(32):
                paths.append(_rollout_batch(student.velocity, chunk, grid, settings).detach().cpu())
            trajectory = torch.cat(paths, dim=1)
        for i in indices:
            with evaluation_seed(seed * 1000 + i, device):
                direct_a = student.sample(sample_count, grid[i]).detach().cpu()
            with evaluation_seed(seed * 1000 + i + 100000, device):
                direct_b = student.sample(sample_count, grid[i]).detach().cpu()
            ode = trajectory[i]
            rows.append({"seed": seed, "time_index": i,
                         "direct_vs_own_p0_ode_w1": emd(transform(direct_a), transform(ode)),
                         "direct_vs_direct_w1": emd(transform(direct_a), transform(direct_b))})
    destination.mkdir(parents=True, exist_ok=True)
    result = {"checkpoint": str(checkpoint_path), "checkpoint_sha256": digest(checkpoint_path),
              "sample_count": sample_count, "seeds": [2026, 2027, 2028], "space": space,
              "solver": protocol["teacher_solver"], "rows": rows,
              "mean_direct_vs_own_p0_ode_w1": sum(r["direct_vs_own_p0_ode_w1"] for r in rows) / len(rows),
              "mean_direct_vs_direct_w1": sum(r["direct_vs_direct_w1"] for r in rows) / len(rows),
              "note": "Raw-coordinate W1 diagnostic; 5 Knot times, all selected holdouts otherwise. Not a native benchmark."}
    (destination / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--run", type=Path)
    action.add_argument("--watch-and-retry", nargs=2, metavar=("BATCH", "PID"))
    action.add_argument("--consistency-worker", nargs=2, metavar=("CHECKPOINT", "OUTPUT"))
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.run:
        run(args.run)
    elif args.watch_and_retry:
        watch_and_retry(*args.watch_and_retry)
    else:
        consistency_worker(*args.consistency_worker)
