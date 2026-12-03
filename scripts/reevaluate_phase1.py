#!/usr/bin/env python3
"""Prepare or run revised Phase-1 MFM/MMFM student evaluations without retraining."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from uuid import uuid4

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flow2pc.evaluation.pretrain_phase1 import settings_for

PHASE1 = ROOT / "outputs/distill/phase 1"
OUTPUT = PHASE1 / "phase1-reevaluation"
LOCKS = ROOT / "outputs/.gpu_locks/mfm"
MIN_FREE_MIB = 5 * 1024
MAX_REPO_VRAM_MIB = 16 * 1024


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(method_filter=None, profile_filter=None):
    records = []
    for method in ("mfm", "mmfm"):
        for status_path in sorted((PHASE1 / method).rglob("status.json")):
            run = status_path.parent
            config_path = run / "config.json"
            if not config_path.is_file():
                continue
            try:
                saved = json.loads(config_path.read_text())["experiment"]
                training = saved["training"]
                if training.get("objective", "velocity_mse") != "velocity_mse":
                    continue
                profile = run.relative_to(PHASE1 / method).parts[0]
                if (method_filter is not None and method != method_filter
                        or profile_filter is not None and profile != profile_filter):
                    continue
                best = run / "checkpoints/best.pt"
                status = json.loads(status_path.read_text())
                record = {"method": method, "profile": profile, "run": str(run.resolve()),
                          "checkpoint": str(best.resolve()), "status": "ready"}
                if status.get("status") != "complete" or not best.is_file():
                    record.update(status="blocked", reason="Phase-1 run is incomplete or best.pt is missing")
                else:
                    record["checkpoint_sha256"] = sha256(best)
                    record["run_status_sha256"] = sha256(status_path)
                    record["settings"] = settings_for(method, profile, saved["evaluation"])
                records.append(record)
            except (OSError, ValueError, KeyError, TypeError) as error:
                records.append({"method": method, "run": str(run.resolve()),
                                "status": "blocked", "reason": str(error)})
    for method, profile in (("mfm", "arch"), ("mmfm", "st")):
        if (method_filter is not None and method != method_filter
                or profile_filter is not None and profile != profile_filter):
            continue
        if not any(r.get("method") == method and r.get("profile") == profile for r in records):
            records.append({"method": method, "profile": profile, "status": "blocked",
                            "reason": "No Phase-1 student checkpoint; MMFM ST also lacks a main-results teacher" if method == "mmfm" else
                                      "No Phase-1 student checkpoint"})
    return records


def reusable_report(record):
    """Find an existing report for the same checkpoint and exact eval settings."""
    checkpoint = Path(record["checkpoint"]).resolve()
    relative = Path(record["run"]).resolve().relative_to(PHASE1 / record["method"])
    candidates = sorted((OUTPUT).glob(
        f"*/runs/{record['method']}/{relative.as_posix()}/evaluation.json"), reverse=True)
    for report_path in candidates:
        try:
            report = json.loads(report_path.read_text())
            settings = report["protocol"]["settings"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if (Path(report.get("checkpoint", "")).resolve() != checkpoint
                or report.get("checkpoint_sha256") != record["checkpoint_sha256"]
                or settings != record["settings"]):
            continue
        return report_path.resolve()
    return None


def prepare(method_filter=None, profile_filter=None):
    batch = OUTPUT / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    batch.mkdir(parents=True, exist_ok=False)
    records = inventory(method_filter, profile_filter)
    for record in records:
        if record["status"] != "ready":
            continue
        reused = reusable_report(record)
        if reused is not None:
            record.update(status="complete", reused_report=str(reused))
            continue
        run = Path(record["run"])
        relative = run.relative_to(PHASE1 / record["method"])
        destination = batch / "runs" / record["method"] / relative
        config_path = batch / "configs" / record["method"] / relative.with_suffix(".yaml")
        config_path.parent.mkdir(parents=True, exist_ok=True)
        raw = {"stage": "evaluate", "evaluation": {
            "backend": record["method"], "role": "student", "checkpoint": record["checkpoint"],
            "device": "cuda:0", "runtime_audit": True,
            "params": record.pop("settings")},
            "output": {"dir": str(destination)}}
        config_path.write_text(yaml.safe_dump(raw, sort_keys=False))
        record.update(config=str(config_path), output_dir=str(destination),
                      config_sha256=sha256(config_path))
    (batch / "inventory.json").write_text(json.dumps(records, indent=2) + "\n")
    ready = sum(r["status"] == "ready" for r in records)
    reused = sum("reused_report" in r for r in records)
    print(f"Prepared {ready} evaluations; reusing {reused} matching reports: {batch}")
    return batch


def selected_gpu(index):
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.free",
                                      "--format=csv,noheader,nounits"], text=True, timeout=15)
    rows = [line.replace(" ", "").split(",") for line in output.splitlines()]
    matches = [row for row in rows if len(row) == 3 and row[0] == str(index) and row[1].startswith("GPU-")]
    if len(matches) != 1:
        raise RuntimeError(f"Physical GPU {index} or its UUID is unavailable")
    return matches[0][1], int(matches[0][2])


def repo_gpu_usage(uuid, gpu_index):
    output = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
                                      "--format=csv,noheader,nounits"], text=True, timeout=15)
    used, active_pids = 0, set()
    for line in output.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 3 or fields[1] != uuid:
            continue
        if not fields[0].isdigit() or not fields[2].isdigit():
            raise RuntimeError(f"Cannot verify GPU {gpu_index} process memory")
        try:
            # A process in another mount namespace may have a cwd that does
            # not exist here. Read the link without resolving its target.
            cwd = Path(os.readlink(f"/proc/{fields[0]}/cwd"))
            command = Path(f"/proc/{fields[0]}/cmdline").read_bytes().replace(b"\0", b" ")
        except OSError:
            # If ownership cannot be checked, reserve its memory against our
            # budget so an unreadable repository process cannot be missed.
            used += int(fields[2])
            active_pids.add(int(fields[0]))
            continue
        if cwd == ROOT or ROOT in cwd.parents or str(ROOT).encode() in command:
            used += int(fields[2])
            active_pids.add(int(fields[0]))
    # Another launcher may have released its start lock before CUDA reports a
    # memory allocation. Do not admit this evaluation during that interval.
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) in active_pids:
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ")
            cwd = Path(os.readlink(entry / "cwd"))
            if (b"main.py" not in command
                    or not (str(ROOT).encode() in command or cwd == ROOT or ROOT in cwd.parents)):
                continue
            environment = (entry / "environ").read_bytes().split(b"\0")
        except OSError:
            continue
        if (f"CUDA_VISIBLE_DEVICES={uuid}".encode() in environment
                or f"CUDA_VISIBLE_DEVICES={gpu_index}".encode() in environment):
            raise RuntimeError(f"A repository GPU {gpu_index} job is still starting; retry after it appears in nvidia-smi")
    return used


def run_batch(batch, reserve_mib, *, gpu_index=0, wait_for_capacity=False):
    if not 1 <= reserve_mib <= MAX_REPO_VRAM_MIB:
        raise ValueError(f"--estimated-vram-mib must be in [1, {MAX_REPO_VRAM_MIB}]")
    batch = batch.resolve()
    if not batch.is_relative_to(OUTPUT.resolve()):
        raise ValueError("Batch must be under outputs/distill/phase 1/phase1-reevaluation")
    records = json.loads((batch / "inventory.json").read_text())
    LOCKS.mkdir(parents=True, exist_ok=True)
    for record in records:
        if record["status"] != "ready":
            continue
        config = Path(record["config"]).resolve()
        checkpoint = Path(record["checkpoint"]).resolve()
        output_dir = Path(record["output_dir"]).resolve()
        stderr_log = batch / "logs" / output_dir.relative_to(batch / "runs").with_suffix(".stderr.log")
        if (not config.is_relative_to(batch / "configs")
                or not output_dir.is_relative_to(batch / "runs")
                or sha256(config) != record["config_sha256"]
                or sha256(checkpoint) != record["checkpoint_sha256"]
                or sha256(Path(record["run"]) / "status.json") != record["run_status_sha256"]):
            raise ValueError(f"Prepared configuration or selected checkpoint changed: {config}")
        import torch

        selected = torch.load(checkpoint, map_location="cpu", weights_only=False)
        status = json.loads((Path(record["run"]) / "status.json").read_text())
        if (checkpoint.name != "best.pt" or selected.get("step", 0) < 1
                or selected.get("best_step", selected["step"]) != selected["step"]
                or selected.get("best_validation_loss") != status.get("best_validation_loss")
                or selected.get("validation_protocol") != status.get("selection_protocol")):
            raise ValueError(f"Selected best.pt does not match the completed Phase-1 run: {checkpoint}")
        del selected
        if output_dir.exists():
            raise FileExistsError(f"Refusing to overwrite evaluation: {output_dir}")
        while True:
            uuid, _ = selected_gpu(gpu_index)
            lock_path = LOCKS / (re.sub(r"[^A-Za-z0-9_-]", "_", uuid) + ".launch.lock")
            with lock_path.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                current_uuid, free = selected_gpu(gpu_index)
                try:
                    used = repo_gpu_usage(uuid, gpu_index)
                except RuntimeError as error:
                    if "still starting" not in str(error) or not wait_for_capacity:
                        raise
                    used = MAX_REPO_VRAM_MIB
                admitted = (current_uuid == uuid and free >= max(MIN_FREE_MIB, reserve_mib)
                            and used + reserve_mib <= MAX_REPO_VRAM_MIB)
                if admitted:
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
                    stderr_log.parent.mkdir(parents=True, exist_ok=True)
                    with stderr_log.open("w") as errors:
                        result = subprocess.run([sys.executable, str(ROOT / "main.py"), "--config", str(config)],
                                                cwd=ROOT, env=env, stderr=errors, check=False)
                    break
            if not wait_for_capacity:
                raise RuntimeError(f"GPU {gpu_index} memory admission failed; retry when capacity is available")
            print(f"Waiting for GPU {gpu_index} capacity before {checkpoint}; retrying in 20 seconds", flush=True)
            time.sleep(20)
        record["status"] = "complete" if result.returncode == 0 else "failed"
        record["exit_code"] = result.returncode
        record["stderr_log"] = str(stderr_log)
        (batch / "inventory.json").write_text(json.dumps(records, indent=2) + "\n")
        if result.returncode:
            print(f"Evaluation failed for {checkpoint}; stderr: {stderr_log}", flush=True)
            print(stderr_log.read_text(errors="replace")[-4000:], file=sys.stderr, flush=True)
    failures = [record["checkpoint"] for record in records if record["status"] == "failed"]
    if failures:
        raise RuntimeError(f"{len(failures)} evaluations failed; inspect {batch / 'inventory.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inventory", action="store_true", help="Read-only Phase-1 inventory")
    mode.add_argument("--prepare", action="store_true", help="Create a new evaluation batch")
    mode.add_argument("--run-all", type=Path, metavar="BATCH", help="Run a prepared batch on one physical GPU")
    mode.add_argument("--run-now", action="store_true",
                      help="Prepare and run a batch; require 5 GiB free and reserve the full 16 GiB repository GPU budget")
    parser.add_argument("--estimated-vram-mib", type=int)
    parser.add_argument("--gpu-index", type=int, default=0,
                        help="Physical GPU index for --run-all or --run-now (default: 0)")
    parser.add_argument("--method", choices=("mfm", "mmfm"),
                        help="Limit --inventory, --prepare or --run-now to one method")
    parser.add_argument("--profile", help="Limit --inventory, --prepare or --run-now to one profile")
    args = parser.parse_args()
    if args.inventory:
        print(json.dumps(inventory(args.method, args.profile), indent=2))
    elif args.prepare:
        prepare(args.method, args.profile)
    elif args.run_now:
        if args.estimated_vram_mib is not None:
            parser.error(f"--run-now uses the full {MAX_REPO_VRAM_MIB} MiB reservation; use --run-all for a verified smaller estimate")
        run_batch(prepare(args.method, args.profile), MAX_REPO_VRAM_MIB,
                  gpu_index=args.gpu_index, wait_for_capacity=True)
    else:
        if args.method or args.profile:
            parser.error("--method and --profile apply during preparation, not --run-all")
        if args.estimated_vram_mib is None:
            parser.error("--run-all requires a verified --estimated-vram-mib")
        run_batch(args.run_all, args.estimated_vram_mib, gpu_index=args.gpu_index)


if __name__ == "__main__":
    main()
