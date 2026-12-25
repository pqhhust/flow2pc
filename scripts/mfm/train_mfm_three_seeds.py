#!/usr/bin/env python3
"""Train MFM profiles on available GPUs, with three seeds by default."""

import argparse
import csv
import json
import statistics
import fcntl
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

from run_mfm_data import eligible_gpus, gpu_inventory
from tune_mfm_snapshots import busy_gpu_uuids


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILES = ("arch", "sphere", "cite5", "cite50", "cite100", "multi5",
                    "multi50", "multi100", "eb_pca5", "knot", "beijing")
SNAPSHOT_PROFILES = ("knot", "st", "cell_tracking", "gom", "beijing", "eb_pca50",
                     "eb_phate2", "gaussian_cli_defaults", "gaussian_quickstart",
                     "gaussian_exact_example")
PROFILES = (*DEFAULT_PROFILES, "lidar", *(p for p in SNAPSHOT_PROFILES if p not in DEFAULT_PROFILES))


def gpu_process_groups():
    """Identify CUDA contexts by GPU UUID and process group, including child processes."""
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=10,
    )
    groups = set()
    for row in result.stdout.splitlines():
        fields = [value.strip() for value in row.split(",")]
        if len(fields) != 2 or not fields[1].isdigit():
            raise ValueError(f"Unexpected nvidia-smi compute process row: {row!r}")
        try:
            groups.add((fields[0], os.getpgid(int(fields[1]))))
        except (ProcessLookupError, PermissionError):
            continue
    return groups


def gpu_candidates(selected, inventory, running, *, workers_per_gpu, min_free_gb, busy):
    """Prefer fewer local workers, but permit sharing while free VRAM remains."""
    counts = {index: sum(task["index"] == index for task in running.values())
              for index in selected}
    return [index for index in sorted(selected, key=lambda value: (counts[value], -inventory[value]["free_mib"]))
            if (not workers_per_gpu or counts[index] < workers_per_gpu)
            and inventory[index]["free_mib"] >= min_free_gb * 1024
            and inventory[index]["uuid"] not in busy]


def write_beijing_summary(batch_dir, seeds):
    """Summarize only successfully evaluated seeds; never hide incomplete jobs."""
    result_dir = batch_dir / "beijing"
    runs = []
    for seed in seeds:
        path = result_dir / f"seed-{seed}" / "summary_w2_initial_protocol.json"
        if path.exists():
            item = json.loads(path.read_text())
            if item["seed"] != seed or item["metric"] != "uniform_mass_euclidean_w2":
                raise ValueError(f"Invalid Beijing summary: {path}")
            runs.append(item)
    if not runs:
        return
    fields = ("rest_train_mean_w2", "train_mean_w2", "rest_validation_mean_w2", "holdout_mean_w2")
    metrics = {field: [run[field] for run in runs] for field in fields}
    for index in ("2", "5", "8", "11"):
        metrics[f"holdout_{index}_w2"] = [run["holdout_w2"][index] for run in runs]
    aggregate = {name: {"mean": statistics.mean(values),
                        "std_sample": statistics.stdev(values) if len(values) > 1 else None}
                 for name, values in metrics.items()}
    payload = {"metric": "uniform_mass_euclidean_w2", "expected_seeds": seeds,
               "completed_seeds": [run["seed"] for run in runs],
               "complete": len(runs) == len(seeds),
               "note": "rest_train_mean_w2 and train_mean_w2 both average the eight observed train times excluding the initial time",
               "aggregate": aggregate, "runs": runs}
    temp = result_dir / ".summary_w2_initial_protocol.json.tmp"
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(result_dir / "summary_w2_initial_protocol.json")
    with (result_dir / "summary_w2_initial_protocol.csv").open("w", newline="") as handle:
        columns = ["seed", *fields, *(f"holdout_{i}_w2" for i in (2, 5, 8, 11)), "run_dir"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for run in runs:
            row = {key: run[key] for key in ("seed", *fields, "run_dir")}
            row.update({f"holdout_{i}_w2": run["holdout_w2"][str(i)] for i in (2, 5, 8, 11)})
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(DEFAULT_PROFILES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--gpu", default="auto", help="auto, or comma-separated physical GPU indices/UUIDs")
    parser.add_argument("--min-free-gb", type=float, default=4, help="Minimum free GPU memory in GiB")
    parser.add_argument("--require-idle", action="store_true",
                        help="Only select GPUs without visible compute processes")
    parser.add_argument("--workers-per-gpu", type=int, default=0,
                        help="Maximum jobs per GPU for this launcher; 0 means no fixed limit")
    parser.add_argument("--poll-seconds", type=int, default=20)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/pretrain/mfm/three_seeds")
    parser.add_argument("--beijing-config", type=Path, default=ROOT / "outputs/pretrain/mfm/beijing/resolved_config.yaml",
                        help="Source configuration for Beijing")
    parser.add_argument("--disable-wandb", action="store_true",
                        help="Disable W&B for Beijing training and its nested metric trainers")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without writing or training")
    args = parser.parse_args()
    if args.disable_wandb and set(args.profiles) != {"beijing"}:
        parser.error("--disable-wandb currently supports only --profiles beijing")
    if "cell_tracking" in args.profiles:
        parser.error("Cell tracking uses the recorded ALI10 seed-42 snapshot; use "
                     "python main.py --config configs/pretrain/mfm/mfm_cell_tracking.yaml. "
                     "Independent-seed ALI10 snapshots are not configured.")
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("Provide distinct seeds in [0, 2**32)")
    if len(set(args.profiles)) != len(args.profiles):
        parser.error("Profiles must be unique")
    if not 0 < args.min_free_gb < float("inf") or args.poll_seconds < 1 or args.workers_per_gpu < 0:
        parser.error("Invalid GPU availability threshold or polling interval")

    batch = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    batch_dir = args.output_root.expanduser().resolve() / batch
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    if args.disable_wandb:
        # The nested RBF metric trainer constructs its own WandbLogger.
        env["WANDB_MODE"] = "disabled"
    jobs = []
    for profile in args.profiles:
        recipe = f"mfm_{profile}.yaml"
        entry_path = (args.beijing_config.expanduser().resolve() if profile == "beijing"
                      else ROOT / "configs/pretrain/mfm" / recipe)
        entry = yaml.safe_load(entry_path.read_text())
        native = None if profile in SNAPSHOT_PROFILES else entry["model"]["params"]["native"]
        for seed in args.seeds:
            run_dir = batch_dir / profile / f"seed-{seed}"
            native_config = run_dir / "native_config.yaml"
            entry_config = (batch_dir / "job_configs" / f"{profile}-seed-{seed}.yaml"
                            if native is None else run_dir / "entry_config.yaml")
            command = ([sys.executable, str(ROOT / "scripts/mfm/run_mfm_snapshot_job.py"),
                        profile, str(seed), str(entry_config)] if native is None else
                       [sys.executable, str(ROOT / "main.py"), "--config", str(entry_config)])
            print(f"{profile} seed={seed}: {shlex.join(command)}", flush=True)
            jobs.append((profile, seed, run_dir, native_config, entry_config, command, entry, native))
    print(f"Batch output: {batch_dir}", flush=True)
    if args.dry_run:
        return

    lock_dir = ROOT / "outputs/.gpu_locks/mfm"
    lock_dir.mkdir(parents=True, exist_ok=True)
    running = {}
    failed = []
    last_wait_notice = 0.0
    try:
        while jobs or running:
            groups = gpu_process_groups() if any(task["lock"] is not None for task in running.values()) else set()
            for pid, task in list(running.items()):
                process, lock, profile, seed, index = (task[key] for key in
                    ("process", "lock", "profile", "seed", "index"))
                code = process.poll()
                if code is not None:
                    if lock is not None:
                        lock.close()
                    del running[pid]
                    print(f"Finished {profile} seed={seed} on GPU {index}: exit {code}", flush=True)
                    if code:
                        failed.append((profile, seed, code))
                    elif profile == "beijing":
                        write_beijing_summary(batch_dir, args.seeds)
                elif lock is not None and (task["uuid"], pid) in groups:
                    # Keep the shared launch lock briefly after the CUDA context
                    # becomes visible so another launcher sees initial allocations.
                    if task["context_seen"] is None:
                        task["context_seen"] = time.monotonic()
                    if time.monotonic() - task["context_seen"] >= 30:
                        lock.close()
                        task["lock"] = None
            if failed and not running:
                break
            if jobs and not failed:
                inventory = gpu_inventory()
                selected = eligible_gpus(args.gpu, inventory)
                busy = busy_gpu_uuids() if args.require_idle else set()
                candidates = gpu_candidates(selected, inventory, running,
                                            workers_per_gpu=args.workers_per_gpu,
                                            min_free_gb=args.min_free_gb, busy=busy)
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
                    fresh = gpu_inventory().get(index, {})
                    if (fresh.get("uuid") != uuid or fresh.get("free_mib", 0) < args.min_free_gb * 1024
                            or (args.require_idle and uuid in busy_gpu_uuids())):
                        lock.close()
                        continue
                    profile, seed, run_dir, native_config, entry_config, command, entry, native = jobs.pop(0)
                    entry_run = dict(entry, seed=seed, output={"dir": str(run_dir)})
                    if profile == "beijing":
                        entry_run["wandb"] = {**entry.get("wandb", {}), "group": "beijing-mfm",
                                              "run_name": f"beijing-mfm-{batch}-seed-{seed}"}
                        if args.disable_wandb:
                            entry_run["wandb"]["mode"] = "disabled"
                    if native is None:
                        entry_config.parent.mkdir(parents=True, exist_ok=True)
                        data_root = ROOT / "data"
                        entry_run["data"] = {**entry["data"], "root": str(data_root / profile / f"seed{seed}")}
                    else:
                        run_dir.mkdir(parents=True, exist_ok=False)
                        native_config.write_text(yaml.safe_dump(dict(native, seeds=[seed]), sort_keys=False))
                        entry_run["model"] = {**entry["model"], "params": {
                            **entry["model"].get("params", {}), "config_path": str(native_config)}}
                        entry_run["model"]["params"].pop("native", None)
                    entry_config.write_text(yaml.safe_dump(entry_run, sort_keys=False))
                    job_env = dict(env, CUDA_VISIBLE_DEVICES=uuid, MFM_SELECTED_GPU=uuid)
                    try:
                        process = subprocess.Popen(command, cwd=ROOT, env=job_env, start_new_session=True)
                    except BaseException:
                        lock.close()
                        raise
                    running[process.pid] = {"process": process, "lock": lock, "profile": profile,
                                            "seed": seed, "index": index, "uuid": uuid,
                                            "context_seen": None}
                    print(f"Started {profile} seed={seed} on GPU {index} ({uuid})", flush=True)
            if jobs or running:
                if jobs and time.monotonic() - last_wait_notice >= 60:
                    idle_message = " and no visible compute processes" if args.require_idle else ""
                    print(f"Waiting for a GPU with {args.min_free_gb:g} GiB free{idle_message}; "
                          f"{len(jobs)} jobs pending", flush=True)
                    last_wait_notice = time.monotonic()
                time.sleep(args.poll_seconds)
    finally:
        for task in running.values():
            process, lock = task["process"], task["lock"]
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait()
            if lock is not None:
                lock.close()
    if failed:
        raise SystemExit(f"Training failed: {failed}; {len(jobs)} jobs were not started")


if __name__ == "__main__":
    main()
