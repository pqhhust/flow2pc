#!/usr/bin/env python3
"""Start prepared Cell Tracking or resume MMFM main-results through distill_all.sh.

This file is intentionally outside the MMFM student checkpoint runtime hash.
The original configs and checkpoint-bound Python sources are not rewritten.
"""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import yaml


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/distill/phase 1/mmfm"
LEGACY_OUTPUT = ROOT / "outputs/distill/mmfm"
LOCKS = ROOT / "outputs/.gpu_locks/mfm"
CAP_MIB = 16384
FLOOR_MIB = 2048


def archived_path(value):
    path = Path(value)
    if path == LEGACY_OUTPUT or LEGACY_OUTPUT in path.parents:
        return OUTPUT / path.relative_to(LEGACY_OUTPUT)
    return path


def gpu_seven():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=10,
    )
    for row in result.stdout.splitlines():
        parts = [item.strip() for item in row.split(",")]
        if len(parts) == 3 and parts[0] == "7" and parts[2].isdigit():
            return parts[1], int(parts[2])
    raise RuntimeError("Physical GPU 7 is unavailable or nvidia-smi output is invalid")


def check_selection(selection, uuid):
    if selection not in ("auto", "7", uuid):
        raise ValueError("Only physical GPU 7 or its current UUID may be selected")


def process_command(pid):
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except (OSError, ValueError):
        return ""


def repo_process(pid, command):
    if f"{ROOT}/" in command:
        return True
    try:
        return Path(f"/proc/{pid}/cwd").resolve().is_relative_to(ROOT)
    except (OSError, ValueError):
        return False


def live_config_pids(config):
    expected = str(config)
    matches = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            command = process_command(entry.name)
            if "main.py" in command and expected in command:
                matches.append(int(entry.name))
    return matches


def gpu_processes(uuid):
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=10,
    )
    seen = {}
    for row in result.stdout.splitlines():
        parts = [item.strip() for item in row.split(",")]
        if len(parts) == 3 and parts[1] == uuid:
            if not parts[0].isdigit() or not parts[2].isdigit():
                raise ValueError(f"Cannot account for GPU 7 process memory: {row!r}")
            seen[int(parts[0])] = int(parts[2])
    return seen


def jobs(batch_id, *, start=False):
    found = []
    for inventory in sorted(OUTPUT.glob(f"*/{batch_id}/inventory.json")):
        for item in json.loads(inventory.read_text()):
            if item.get("status") != "ready":
                continue
            config = archived_path(item["config"]).resolve()
            if not config.is_file() or not config.is_relative_to(inventory.parent / "configs"):
                raise ValueError(f"Missing or outside-batch config: {config}")
            run = Path(str(config).replace("/configs/", "/runs/")).with_suffix("")
            if not run.is_relative_to(inventory.parent / "runs"):
                raise ValueError(f"Invalid run path: {run}")
            recipe = yaml.safe_load(config.read_text())
            teacher = recipe.get("teacher", {})
            training = recipe.get("distillation", {})
            expected_teacher_root = ROOT / "outputs/pretrain/mmfm/main results"
            if (archived_path(recipe.get("output", {}).get("dir", "")).resolve() != run
                    or teacher.get("name") != "mmfm"
                    or not Path(teacher.get("checkpoint", "")).resolve().is_relative_to(expected_teacher_root)
                    or training.get("steps") != 20000
                    or training.get("objective", "velocity_mse" if start else None) != "velocity_mse"
                    or training.get("query_sampler", "method_path" if start else None) != "method_path"
                    or training.get("selection_metric") != ("teacher_rollout" if start else "velocity_mse")
                    or (start and (item.get("profile") != "cell_tracking"
                                   or training.get("validation_scope") != "dataset"))):
                raise ValueError(f"MMFM resume recipe does not match this batch: {config}")
            found.append((item["profile"], config, run))
    if not found:
        raise ValueError(f"No ready MMFM jobs for batch {batch_id}")
    if start and (len(found) != 1 or found[0][0] != "cell_tracking"):
        raise ValueError("Fresh start requires one Cell Tracking job in the prepared batch")
    return found


def state(run):
    status = run / "status.json"
    try:
        value = json.loads(status.read_text()).get("status") if status.is_file() else "not_started"
    except (OSError, ValueError) as error:
        raise ValueError(f"Unreadable status: {status}: {error}") from error
    complete = value == "complete" and (run / "evaluation.json").is_file() and (
        run / "checkpoints/best.pt").is_file()
    if value == "complete" and not complete:
        raise ValueError(f"Run says complete but lacks evaluation or best.pt: {run}")
    return "complete" if complete else value


def memory_budget(uuid, batch_id, reserve_mib, starting):
    """Reserve for every active batch process, including CUDA contexts still starting."""
    used = gpu_processes(uuid)
    reserved = 0
    for pid, actual in used.items():
        command = process_command(pid)
        if not repo_process(pid, command):
            continue
        if f"/{batch_id}/" in command:
            reserved += max(actual, reserve_mib)
        else:
            # Other repo jobs have no verified reservation in this launcher.
            reserved += CAP_MIB
    for pid in starting:
        if pid not in used and process_command(pid):
            reserved += reserve_mib
    return reserved


def launch_one(config, run, uuid, batch_id, reserve_mib, min_free_mib, starting,
               *, start=False):
    LOCKS.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9_-]", "_", uuid)
    lock = (LOCKS / f"{name}.launch.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    keep_lock = False
    try:
        fresh_uuid, free_mib = gpu_seven()
        if fresh_uuid != uuid or free_mib < max(min_free_mib, reserve_mib):
            return None
        reserved_mib = memory_budget(uuid, batch_id, reserve_mib, starting)
        if reserved_mib + reserve_mib > CAP_MIB:
            return None
        if (state(run) != "not_started" if start else state(run) == "complete") or live_config_pids(config):
            return None
        if start:
            if run.exists():
                raise FileExistsError(f"Fresh run directory already exists: {run}")
            command = [sys.executable, str(ROOT / "main.py"), "--config", str(config),
                       "--set", "output.dir=" + json.dumps(str(run))]
        else:
            checkpoint = run / "checkpoints/last.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Cannot resume without last.pt: {run}")
            command = [sys.executable, str(ROOT / "main.py"), "--config", str(config),
                       "--set", "output.dir=" + json.dumps(str(run)),
                       "--set", f"distillation.resume_checkpoint={checkpoint}",
                       "--set", "distillation.validation_population_metrics=false"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
        env.pop("FLOW2PC_REPO_ROOT", None)
        process = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True)
        print(f"{'Started' if start else 'Resumed'} {run} on physical GPU 7 (PID {process.pid}); "
              f"reserved {reserved_mib + reserve_mib}/{CAP_MIB} MiB, "
              f"free before launch {free_mib} MiB", flush=True)
        keep_lock = True
        return process, lock
    finally:
        # A successful launch retains the shared lock until its CUDA context appears.
        if not keep_lock:
            lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    batch = parser.add_mutually_exclusive_group(required=True)
    batch.add_argument("--finish-batch", help="Existing velocity-MSE MMFM batch ID")
    batch.add_argument("--start-batch", help="Prepared Cell Tracking teacher-rollout batch ID")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true", help="Read-only run inventory")
    mode.add_argument("--launch", action="store_true", help="Resume unfinished runs")
    parser.add_argument("--gpus", default="auto", help="auto, 7 or current GPU 7 UUID")
    parser.add_argument("--min-free-gb", type=float, default=2.0)
    parser.add_argument("--workers-per-gpu", type=int, default=0,
                        help="Maximum concurrent runs; 0 uses only the VRAM budget")
    parser.add_argument("--reserve-mib", type=int, default=3072,
                        help="Per-run VRAM estimate; default 3 GiB")
    parser.add_argument("--poll-seconds", type=int, default=20)
    args = parser.parse_args()
    start = args.start_batch is not None
    batch_id = args.start_batch if start else args.finish_batch
    if not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}", batch_id):
        parser.error("Batch must be an ID, not a path")
    if (not math.isfinite(args.min_free_gb) or args.min_free_gb < 2
            or args.workers_per_gpu < 0 or not FLOOR_MIB <= args.reserve_mib <= CAP_MIB
            or args.poll_seconds < 1):
        parser.error("Invalid GPU options: minimum free 2 GiB and positive worker/reservation/poll limits required")
    selected_uuid, _ = gpu_seven()
    check_selection(args.gpus, selected_uuid)
    selected_jobs = jobs(batch_id, start=start)
    if start:
        for _, config, run in selected_jobs:
            if run.exists() or live_config_pids(config):
                raise FileExistsError(f"Fresh Cell Tracking run already started: {run}")
    for profile, config, run in selected_jobs:
        print(f"{profile}: {state(run)}; active PIDs={live_config_pids(config)}; {run}")
    if args.prepare:
        print("Read-only inventory; no jobs launched.")
        return
    LOCKS.mkdir(parents=True, exist_ok=True)
    batch_lock = (LOCKS / f"mmfm-{batch_id}.finish.lock").open("a")
    try:
        fcntl.flock(batch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError("A completion launcher for this batch is already running") from error
    running = {}
    failed = set()
    last_notice = 0.0
    try:
        while True:
            unfinished = [(profile, config, run) for profile, config, run in selected_jobs
                          if state(run) != "complete" and run not in failed]
            for run, (process, lock, context_seen) in list(running.items()):
                code = process.poll()
                if code is not None:
                    if lock is not None:
                        lock.close()
                    del running[run]
                    if code != 0 or state(run) != "complete":
                        failed.add(run)
                        print(f"Failed or incomplete: {run} (exit {code})", flush=True)
                else:
                    contexts = gpu_processes(selected_uuid)
                    if process.pid in contexts:
                        context_seen = context_seen or time.monotonic()
                        if lock is not None and time.monotonic() - context_seen >= 30:
                            lock.close()
                            running[run] = (process, None, context_seen)
                        else:
                            running[run] = (process, lock, context_seen)
            if not unfinished and not running:
                break
            live_external = [(config, run) for _, config, run in unfinished
                             if run not in running and run not in failed and live_config_pids(config)]
            pending = [(config, run) for _, config, run in unfinished
                       if run not in running and run not in failed and not live_config_pids(config)]
            if pending and (not args.workers_per_gpu
                            or len(running) + len(live_external) < args.workers_per_gpu):
                uuid, _ = gpu_seven()
                if uuid != selected_uuid:
                    raise RuntimeError("Physical GPU 7 UUID changed; refusing to launch")
                for config, run in pending:
                    if args.workers_per_gpu and len(running) + len(live_external) >= args.workers_per_gpu:
                        break
                    if not start and not (run / "checkpoints/last.pt").is_file():
                        failed.add(run)
                        print(f"No resume checkpoint: {run}", flush=True)
                        continue
                    result = launch_one(config, run, uuid, batch_id, args.reserve_mib,
                                        int(args.min_free_gb * 1024),
                                        [proc.pid for proc, _, _ in running.values()]
                                        + [pid for config, _ in live_external for pid in live_config_pids(config)],
                                        start=start)
                    if result is not None:
                        process, lock = result
                        running[run] = (process, lock, None)
            if unfinished or running:
                if time.monotonic() - last_notice >= 60:
                    _, free_mib = gpu_seven()
                    reserved_mib = memory_budget(selected_uuid, batch_id,
                                                 args.reserve_mib,
                                                 [proc.pid for proc, _, _ in running.values()]
                                                 + [pid for config, _ in live_external
                                                    for pid in live_config_pids(config)])
                    print(f"GPU 7: reserved {reserved_mib}/{CAP_MIB} MiB for repo jobs; "
                          f"free {free_mib} MiB; {len(pending)} pending, "
                          f"{len(running) + len(live_external)} active", flush=True)
                    last_notice = time.monotonic()
                time.sleep(args.poll_seconds)
    finally:
        for process, lock, _ in running.values():
            if lock is not None:
                lock.close()
        batch_lock.close()
    if failed:
        raise SystemExit(f"Incomplete MMFM runs: {', '.join(str(path) for path in sorted(failed))}")
    print("All available MMFM runs in this batch are complete.")


if __name__ == "__main__":
    main()
