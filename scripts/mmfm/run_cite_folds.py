#!/usr/bin/env python3
"""Schedule both temporal folds of CITE or Multi MMFM on shared GPUs."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/mfm"))
from flow2pc.data.mfm_snapshots import read_manifest
from flow2pc.utils.checkpoint import atomic_json
from run_mfm_data import eligible_gpus, gpu_inventory
from train_mfm_three_seeds import gpu_candidates, gpu_process_groups


def main(default_family="cite"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("cite", "multi"), default=default_family)
    parser.add_argument("--gpus", default="auto", help="auto or physical GPU indices/UUIDs")
    parser.add_argument("--min-free-gb", type=float, default=4.0)
    parser.add_argument("--workers-per-gpu", type=int, default=0,
                        help="Maximum jobs from this launcher on each GPU; 0 has no fixed limit")
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without creating files or jobs")
    args = parser.parse_args()
    if (not math.isfinite(args.min_free_gb) or args.min_free_gb <= 0 or
            not math.isfinite(args.poll_seconds) or args.poll_seconds <= 0 or args.workers_per_gpu < 0):
        parser.error("GPU memory threshold and polling interval must be positive; worker limit must be nonnegative")

    output_root = args.output_root or ROOT / "outputs/pretrain/mmfm" / f"{args.family}_folds"
    batch = output_root.expanduser().resolve() / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    jobs = []
    for profile in (f"{args.family}5", f"{args.family}50", f"{args.family}100"):
        baseline = None
        for fold in (1, 2):
            snapshot = (ROOT / "data" / profile / "seed42" if fold == 1 else
                        ROOT / "data" / f"{args.family}_holdout2" / profile / "seed42")
            manifest = read_manifest(snapshot)
            if manifest["profile"] != profile or manifest["heldout_indices"] != [fold]:
                raise ValueError(f"Wrong profile or holdout in {snapshot}")
            if fold == 1:
                baseline = manifest
            elif (manifest["source_files"] != baseline["source_files"] or
                  manifest["split_seed"] != baseline["split_seed"]):
                raise ValueError(f"Fold source or split seed differs: {snapshot}")
            config = ROOT / "configs/pretrain/mmfm" / f"mmfm_{profile}{'_holdout2' if fold == 2 else ''}.yaml"
            if not config.is_file():
                raise FileNotFoundError(config)
            name = f"{profile}-holdout{fold}"
            output = batch / profile / f"holdout{fold}" / "run"
            command = [sys.executable, str(ROOT / "main.py"), "--config", str(config)]
            for key, value in {"data.root": str(snapshot), "output.dir": str(output),
                               "training.device": "cuda:0", "wandb.group": f"{profile}-mmfm",
                               "wandb.run_name": f"{name}-{batch.name}", "wandb.mode": args.wandb_mode}.items():
                command.extend(["--set", f"{key}={json.dumps(value)}"])
            jobs.append({"name": name, "command": command, "log": batch / f"{name}.log"})
            print(f"PLAN {name}: {shlex.join(command)}", flush=True)
    print(f"Output: {batch}", flush=True)
    if args.dry_run:
        return

    run_jobs(jobs, batch, args)


def run_jobs(jobs, batch, args):
    """Run already-planned jobs with shared GPU launch locks and capacity limits."""

    batch.mkdir(parents=True, exist_ok=False)
    lock_dir = ROOT / "outputs/.gpu_locks/mfm"
    lock_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT / "src"), os.getenv("PYTHONPATH")))))
    running, completed, failed = {}, [], []
    last_notice = 0.0
    try:
        while jobs or running:
            try:
                groups = gpu_process_groups() if any(task["lock"] is not None for task in running.values()) else set()
            except subprocess.TimeoutExpired:
                print("GPU process query timed out; keeping launch locks and retrying", flush=True)
                groups = None
            for pid, task in list(running.items()):
                process, lock = task["process"], task["lock"]
                code = process.poll()
                if code is not None:
                    if lock is not None:
                        lock.close()
                    task["log_handle"].close()
                    del running[pid]
                    (completed if code == 0 else failed).append({"name": task["name"], "exit_code": code})
                    print(f"FINISHED {task['name']} gpu={task['index']} exit={code}", flush=True)
                elif lock is not None and groups is not None and (task["uuid"], pid) in groups:
                    if task["context_seen"] is None:
                        task["context_seen"] = time.monotonic()
                    if time.monotonic() - task["context_seen"] >= 30:
                        lock.close()
                        task["lock"] = None
            if jobs and groups is not None:
                try:
                    inventory = gpu_inventory()
                except subprocess.TimeoutExpired:
                    print("GPU memory query timed out; postponing launches and retrying", flush=True)
                    inventory = None
            else:
                inventory = None
            if inventory is not None:
                selected = eligible_gpus(args.gpus, inventory)
                candidates = gpu_candidates(selected, inventory, running, workers_per_gpu=args.workers_per_gpu,
                                            min_free_gb=args.min_free_gb, busy=set())
                for index in candidates:
                    if not jobs:
                        break
                    uuid = inventory[index]["uuid"]
                    lock = (lock_dir / (re.sub(r"[^A-Za-z0-9_-]", "_", uuid) + ".launch.lock")).open("a")
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        lock.close()
                        continue
                    try:
                        fresh = gpu_inventory().get(index, {})
                    except subprocess.TimeoutExpired:
                        lock.close()
                        print("GPU memory recheck timed out; releasing unused lock and retrying", flush=True)
                        break
                    if fresh.get("uuid") != uuid or fresh.get("free_mib", 0) < args.min_free_gb * 1024:
                        lock.close()
                        continue
                    job = jobs.pop(0)
                    handle = job["log"].open("x")
                    try:
                        process = subprocess.Popen(job["command"], cwd=ROOT,
                                                   env=dict(env, CUDA_VISIBLE_DEVICES=uuid),
                                                   stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
                    except BaseException:
                        handle.close()
                        lock.close()
                        jobs.insert(0, job)
                        raise
                    running[process.pid] = {**job, "process": process, "log_handle": handle, "lock": lock,
                                            "index": index, "uuid": uuid, "context_seen": None}
                    print(f"START {job['name']} gpu={index} uuid={uuid} log={job['log']}", flush=True)
            if jobs or running:
                if jobs and time.monotonic() - last_notice >= 60:
                    print(f"Waiting for GPU capacity; {len(jobs)} jobs pending", flush=True)
                    last_notice = time.monotonic()
                time.sleep(args.poll_seconds)
    finally:
        interrupted = []
        for task in running.values():
            process = task["process"]
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait()
            if task["lock"] is not None:
                task["lock"].close()
            task["log_handle"].close()
            interrupted.append(task["name"])
        atomic_json(batch / "summary.json", {"completed": completed, "failed": failed,
                                            "not_started": [job["name"] for job in jobs],
                                            "interrupted": interrupted})
    if failed:
        raise SystemExit(f"Failed jobs: {failed}; see {batch / 'summary.json'}")


if __name__ == "__main__":
    main()
