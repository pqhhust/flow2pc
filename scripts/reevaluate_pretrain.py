#!/usr/bin/env python3
"""Prepare or run Phase-1 protocol evaluations of pretrained MFM/MMFM teachers."""

import argparse
import csv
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from flow2pc.evaluation.pretrain_phase1 import pretrain_settings_for
from scripts import reevaluate_phase1 as shared

PRETRAIN = ROOT / "outputs/pretrain"
PRETRAIN_OUTPUT = PRETRAIN / "phase1-reevaluation"
LOCKS = shared.LOCKS
MIN_FREE_MIB = 5120
MAX_REPO_USAGE_MIB = 16384
sha256 = shared.sha256
repo_gpu_usage = shared.repo_gpu_usage


def selected_gpu(index):
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
        text=True, timeout=15)
    rows = [[part.strip() for part in line.split(",")] for line in output.splitlines()]
    matches = [row for row in rows if len(row) == 3 and row[0] == str(index)
               and row[1].startswith("GPU-")]
    if len(matches) != 1:
        raise RuntimeError(f"Physical GPU {index} or its UUID is unavailable")
    return matches[0][1], int(matches[0][2])


def inventory():
    """Inspect only checkpoint families with a verifiable teacher/data binding."""
    records = []
    for method in ("mfm", "mmfm"):
        root = PRETRAIN / method / "main results"
        if method == "mmfm":
            candidates = sorted(root.rglob("checkpoints/best.pt"))
        else:
            candidates = sorted(root.rglob("teacher_pair.json"))
        for candidate in candidates:
            run = candidate.parent.parent if method == "mmfm" else candidate.parent
            profile = run.relative_to(root).parts[0]
            record = {"method": method, "profile": profile, "run": str(run.resolve()),
                      "role": "teacher", "status": "blocked"}
            try:
                if method == "mmfm":
                    checkpoint = candidate
                    saved = json.loads((run / "resolved_config.json").read_text())["evaluation"]
                    if json.loads((run / "status.json").read_text()).get("status") != "complete":
                        raise ValueError("MMFM pretrain run is incomplete")
                else:
                    pair = json.loads(candidate.read_text())
                    binding = pair["binding"]
                    checkpoint = run / "checkpoints/flow.pt"
                    geopath = run / "checkpoints/geopath.pt"
                    if json.loads((run / "status.json").read_text()).get("status") != "complete":
                        raise ValueError("MFM pretrain run is incomplete")
                    if not checkpoint.is_file() or not geopath.is_file():
                        raise FileNotFoundError("MFM checkpoint pair is missing")
                    if sha256(checkpoint) != pair["files"]["flow"]["sha256"] or sha256(geopath) != pair["files"]["geopath"]["sha256"]:
                        raise ValueError("MFM checkpoint pair hash differs from binding")
                    from flow2pc.data.mfm_snapshots import read_manifest
                    if read_manifest(binding["prepared_path"])["identity"] != binding["snapshot_identity"]:
                        raise ValueError("MFM prepared data identity differs from checkpoint")
                    from flow2pc.pretrain.models.mfm.snapshots import source_identity
                    source_root = yaml.safe_load((run / "resolved_config.yaml").read_text())["model"]["params"]["source_root"]
                    actual_source = source_identity(source_root)
                    if actual_source["files"] != binding["source"]["files"]:
                        raise ValueError("MFM source files differ from the checkpoint")
                    expected_snapshot = binding["source"]["adapter_files"]["snapshots.py"]
                    if actual_source["adapter_files"]["snapshots.py"] != expected_snapshot:
                        historical = subprocess.run(
                            ["git", "-C", str(ROOT), "show",
                             f"{binding['source']['revision']}:src/flow2pc/pretrain/models/mfm/snapshots.py"],
                            capture_output=True, check=False)
                        if historical.returncode or hashlib.sha256(historical.stdout).hexdigest() != expected_snapshot:
                            raise ValueError("Historical MFM snapshot adapter is unavailable; cannot verify checkpoint provenance")
                    saved = yaml.safe_load((run / "resolved_config.yaml").read_text()).get("evaluation", {})
                    record.update(geopath_checkpoint=str(geopath.resolve()),
                                  geopath_sha256=sha256(geopath))
                record.update(checkpoint=str(checkpoint.resolve()), checkpoint_sha256=sha256(checkpoint),
                              run_status_sha256=sha256(run / "status.json"),
                              settings=pretrain_settings_for(method, profile, saved), status="ready")
            except (OSError, ValueError, KeyError, TypeError) as error:
                record["reason"] = str(error)
            records.append(record)
        if method == "mfm":
            for checkpoint in sorted(root.rglob("flow_model/*.ckpt")):
                run = checkpoint.parents[4]
                record = {"method": method, "profile": checkpoint.relative_to(root).parts[0],
                          "run": str(run.resolve()), "checkpoint": str(checkpoint.resolve()),
                          "role": "teacher", "native_run_id": checkpoint.parent.parent.name,
                          "status": "blocked"}
                try:
                    binding_path = run / "pretrain_evaluation_binding.json"
                    binding = json.loads(binding_path.read_text())
                    geopath = list((checkpoint.parent.parent / "geopath_model").glob("*.ckpt"))
                    if len(geopath) != 1:
                        raise ValueError("Native MFM checkpoint has no unique geopath pair")
                    from flow2pc.utils.mfm_source import fingerprint
                    if binding["data_sha256"].startswith("generated:"):
                        actual = "generated:" + fingerprint(Path(binding["source_root"]) / "mfm/dataloaders/trajectory_data.py")
                    else:
                        source_file = Path(binding["data_root"]) / next(p.name for p in (run / "data").iterdir() if p.is_symlink())
                        actual = fingerprint(source_file)
                    if actual != binding["data_sha256"]:
                        raise ValueError("Native MFM input differs from pretraining binding")
                    from flow2pc.pretrain.models.mfm.snapshots import source_identity
                    if source_identity(binding["source_root"]) != binding["source_identity"]:
                        raise ValueError("Native MFM source differs from pretraining binding")
                    record.update(status="ready", geopath_checkpoint=str(geopath[0].resolve()),
                                  geopath_sha256=sha256(geopath[0]),
                                  checkpoint_sha256=sha256(checkpoint),
                                  status_path=str(binding_path.resolve()),
                                  run_status_sha256=sha256(binding_path),
                                  data_root=binding["data_root"], source_root=binding["source_root"],
                                  data_sha256=binding["data_sha256"],
                                  source_identity=binding["source_identity"],
                                  settings=pretrain_settings_for(method, record["profile"], {}, native=True))
                except (OSError, ValueError, KeyError, TypeError, StopIteration) as error:
                    record["reason"] = str(error) or "Historical native MFM run has no pretraining-time data/source binding"
                records.append(record)
    return records


def prepare():
    batch = PRETRAIN_OUTPUT / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    batch.mkdir(parents=True, exist_ok=False)
    records = inventory()
    for record in records:
        if record["status"] != "ready":
            continue
        run = Path(record["run"])
        relative = run.relative_to(PRETRAIN / record["method"] / "main results")
        if record.get("native_run_id"):
            relative = relative / record["native_run_id"]
        destination = batch / "runs" / record["method"] / relative
        config_path = batch / "configs" / record["method"] / relative.with_suffix(".yaml")
        config_path.parent.mkdir(parents=True, exist_ok=True)
        evaluation = {"backend": record["method"], "role": "teacher",
                      "checkpoint": record["checkpoint"], "device": "cuda:0",
                      "params": record.pop("settings")}
        if record["method"] == "mfm":
            evaluation["geopath_checkpoint"] = record["geopath_checkpoint"]
            if record.get("native_run_id"):
                evaluation.update(data_root=record["data_root"], source_root=record["source_root"],
                                  data_sha256=record["data_sha256"],
                                  source_identity=record["source_identity"])
        config_path.write_text(yaml.safe_dump({"stage": "evaluate", "evaluation": evaluation,
                                               "output": {"dir": str(destination)}}, sort_keys=False))
        record.update(config=str(config_path), output_dir=str(destination),
                      config_sha256=sha256(config_path))
    (batch / "inventory.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"Prepared {sum(r['status'] == 'ready' for r in records)} teacher evaluations: {batch}")
    return batch


def run_batch(batch, reserve_mib, *, gpu_index=4, min_free_mib=MIN_FREE_MIB,
              wait_for_capacity=False):
    if not 1 <= reserve_mib <= MAX_REPO_USAGE_MIB:
        raise ValueError("--estimated-vram-mib must be in [1, 16384]")
    if not MIN_FREE_MIB <= min_free_mib <= MAX_REPO_USAGE_MIB:
        raise ValueError("--min-free-mib must be in [5120, 16384]")
    batch = batch.resolve()
    if not batch.is_relative_to(PRETRAIN_OUTPUT.resolve()):
        raise ValueError("Batch must be under outputs/pretrain/phase1-reevaluation")
    records = json.loads((batch / "inventory.json").read_text())
    LOCKS.mkdir(parents=True, exist_ok=True)
    for record in records:
        if record["status"] != "ready":
            continue
        config = Path(record["config"]).resolve()
        checkpoint = Path(record["checkpoint"]).resolve()
        output_dir = Path(record["output_dir"]).resolve()
        status_path = Path(record.get("status_path", Path(record["run"]) / "status.json"))
        if (not config.is_relative_to(batch / "configs")
                or not output_dir.is_relative_to(batch / "runs")
                or sha256(config) != record["config_sha256"]
                or sha256(checkpoint) != record["checkpoint_sha256"]
                or sha256(status_path) != record["run_status_sha256"]):
            raise ValueError(f"Prepared configuration or selected checkpoint changed: {config}")
        if record["method"] == "mfm" and sha256(record["geopath_checkpoint"]) != record["geopath_sha256"]:
            raise ValueError("MFM geopath checkpoint changed since preparation")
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
                    used = MAX_REPO_USAGE_MIB
                admitted = (current_uuid == uuid and free >= max(min_free_mib, reserve_mib)
                            and used + reserve_mib <= MAX_REPO_USAGE_MIB)
                if admitted:
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
                    log_path = batch / "logs" / record["method"] / (config.relative_to(batch / "configs").with_suffix(".log"))
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    record["log"] = str(log_path)
                    with log_path.open("w") as log:
                        result = subprocess.run([sys.executable, str(ROOT / "main.py"), "--config", str(config)],
                                                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                check=False)
                    break
            if not wait_for_capacity:
                raise RuntimeError(f"GPU {gpu_index} memory admission failed; retry when capacity is available")
            print(f"Waiting for GPU {gpu_index} capacity before {checkpoint}; retrying in 20 seconds", flush=True)
            time.sleep(20)
        record["status"] = "complete" if result.returncode == 0 else "failed"
        record["exit_code"] = result.returncode
        if result.returncode:
            record["reason"] = "\n".join(log_path.read_text(errors="replace").splitlines()[-12:])
        (batch / "inventory.json").write_text(json.dumps(records, indent=2) + "\n")
        if result.returncode:
            print(f"Evaluation failed for {checkpoint}; see {log_path}: {record['reason']}", flush=True)
    write_summary(batch, records)
    failures = [record["checkpoint"] for record in records if record["status"] == "failed"]
    if failures:
        raise RuntimeError(f"{len(failures)} evaluations failed; inspect {batch / 'inventory.json'}")


def write_summary(batch, records):
    """One row per selected teacher, with metric names kept distinct."""
    fields = ("method", "profile", "run", "status", "checkpoint", "output_dir",
              "teacher_ode_emd_mean", "teacher_ode_emd_heldout",
              "teacher_ode_w2_mean", "teacher_ode_w2_heldout", "reason")
    rows = []
    for record in records:
        row = {key: record.get(key, "") for key in fields}
        report_path = Path(record["output_dir"]) / "evaluation.json" if record.get("output_dir") else None
        if record["status"] == "complete" and report_path and report_path.is_file():
            report = json.loads(report_path.read_text())
            for key in fields[6:10]:
                row[key] = report.get(key, "")
        rows.append(row)
    with (batch / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inventory", action="store_true", help="Read-only teacher checkpoint inventory")
    mode.add_argument("--prepare", action="store_true", help="Prepare a teacher reevaluation batch")
    mode.add_argument("--run-all", type=Path, metavar="BATCH", help="Run a prepared batch on one physical GPU")
    mode.add_argument("--run-now", action="store_true", help="Prepare and evaluate ready teachers in one command")
    parser.add_argument("--gpu-index", type=int, default=4, help="Physical GPU index for evaluation (default: 4)")
    parser.add_argument("--min-free-mib", type=int, default=MIN_FREE_MIB,
                        help="Minimum free VRAM before each launch, at least 5120 MiB (default: 5120)")
    parser.add_argument("--estimated-vram-mib", type=int)
    args = parser.parse_args()
    if args.inventory:
        print(json.dumps(inventory(), indent=2))
    elif args.prepare:
        prepare()
    elif args.run_now:
        if args.estimated_vram_mib is None:
            parser.error("--run-now requires a verified --estimated-vram-mib")
        run_batch(prepare(), args.estimated_vram_mib, gpu_index=args.gpu_index,
                  min_free_mib=args.min_free_mib,
                  wait_for_capacity=True)
    else:
        if args.estimated_vram_mib is None:
            parser.error("--run-all requires a verified --estimated-vram-mib")
        run_batch(args.run_all, args.estimated_vram_mib, gpu_index=args.gpu_index,
                  min_free_mib=args.min_free_mib)


if __name__ == "__main__":
    main()
