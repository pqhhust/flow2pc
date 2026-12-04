#!/usr/bin/env python3
"""Queue default MMFM profiles on GPUs with free memory; never download data."""

import argparse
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
from datetime import datetime, timezone
from uuid import uuid4

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/mfm"))
from flow2pc.utils.paths import MMFM_ROOT
from run_mfm_data import eligible_gpus, gpu_inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="auto", help="auto or comma-separated GPU indices/UUIDs")
    parser.add_argument("--min-free-gb", type=float, default=4.0)
    parser.add_argument("--poll-seconds", type=float, default=20.0)
    parser.add_argument("--profiles", nargs="+", help="Restrict to named MMFM config profiles")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"),
                        help="Override W&B mode for this batch")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.min_free_gb) or args.min_free_gb <= 0 or not math.isfinite(args.poll_seconds) or args.poll_seconds <= 0:
        parser.error("GPU memory threshold and poll interval must be positive finite numbers")
    configs = {p.stem.removeprefix("mmfm_"): p for p in sorted((ROOT / "configs/pretrain/mmfm").glob("mmfm_*.yaml"))}
    profiles = args.profiles or list(configs)
    if len(set(profiles)) != len(profiles) or set(profiles) - set(configs):
        parser.error("Unknown or repeated profile")
    source = Path(os.environ.get("FLOW2PC_MMFM_ROOT", MMFM_ROOT))
    missing_source = [str(source / "src/mmfm" / f) for f in ("models.py", "multi_marginal_fm.py", "utils.py") if not (source / "src/mmfm" / f).is_file()]
    if missing_source:
        parser.error("MMFM source missing; set FLOW2PC_MMFM_ROOT: " + ", ".join(missing_source))
    batch = ROOT / "outputs/pretrain/mmfm/baseline" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    jobs, skipped = [], []
    for profile in profiles:
        config = yaml.safe_load(configs[profile].read_text())
        data_root = Path(config["data"]["root"])
        if not data_root.is_absolute():
            data_root = ROOT / data_root
        if not (data_root / "manifest.json").is_file():
            skipped.append(profile)
            print(f"SKIP {profile}: snapshot manifest missing at {data_root}", flush=True)
            continue
        output = batch / profile / "run"
        command = [sys.executable, str(ROOT / "main.py"), "--config", str(configs[profile]),
                   "--set", "output.dir=" + json.dumps(str(output)),
                   "--set", "wandb.group=" + json.dumps(profile + "-mmfm"),
                   "--set", "training.device=cuda:0"]
        if args.wandb_mode:
            command += ["--set", "wandb.mode=" + json.dumps(args.wandb_mode)]
        print(f"PLAN {profile}: {shlex.join(command)}", flush=True)
        jobs.append((profile, command))
    print(f"Output: {batch}; skipped: {skipped}", flush=True)
    if args.dry_run:
        return 0 if jobs else 1
    if not jobs:
        return 1
    lock_dir = ROOT / "outputs/.gpu_locks/mfm"
    lock_dir.mkdir(parents=True, exist_ok=True)
    batch.mkdir(parents=True, exist_ok=False)
    running, failed, completed = {}, [], []
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    try:
        while jobs or running:
            for index, (proc, lock, log, profile) in list(running.items()):
                code = proc.poll()
                if code is not None:
                    log.close()
                    lock.close()
                    del running[index]
                    (completed if code == 0 else failed).append(profile)
                    print(f"FINISHED {profile} gpu={index} exit={code}", flush=True)
            if jobs:
                inventory = gpu_inventory()
                for index in eligible_gpus(args.gpus, inventory):
                    if not jobs:
                        break
                    gpu = inventory[index]
                    uuid = gpu["uuid"]
                    if index in running or gpu["free_mib"] < args.min_free_gb * 1024:
                        continue
                    lock = (lock_dir / (re.sub(r"[^A-Za-z0-9_-]", "_", uuid) + ".lock")).open("a")
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        lock.close()
                        continue
                    fresh = gpu_inventory().get(index, {})
                    if fresh.get("uuid") != uuid or fresh.get("free_mib", 0) < args.min_free_gb * 1024:
                        lock.close()
                        continue
                    profile, command = jobs.pop(0)
                    log_path = batch / f"{profile}.log"
                    log = log_path.open("x")
                    job_env = dict(env, CUDA_VISIBLE_DEVICES=uuid)
                    try:
                        proc = subprocess.Popen(command, cwd=ROOT, env=job_env, stdout=log, stderr=subprocess.STDOUT,
                                                start_new_session=True, pass_fds=(lock.fileno(),))
                    except BaseException:
                        log.close()
                        lock.close()
                        jobs.insert(0, (profile, command))
                        raise
                    running[index] = (proc, lock, log, profile)
                    print(f"START {profile} gpu={index} uuid={uuid} log={log_path} command={shlex.join(command)}", flush=True)
            if jobs or running:
                time.sleep(args.poll_seconds)
    finally:
        for proc, lock, log, profile in running.values():
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait()
            log.close()
            lock.close()
        summary = {"completed": completed, "failed": failed, "skipped": skipped,
                   "not_started": [profile for profile, _ in jobs], "interrupted": [v[3] for v in running.values()]}
        (batch / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)
    return 1 if failed or skipped else 0


if __name__ == "__main__":
    raise SystemExit(main())
