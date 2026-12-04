#!/usr/bin/env python3
"""Prepare Phase-2 MSE+observed-NLL sweeps and evaluate student ODE.

Preparation checks the saved Phase-1 teacher ODE protocol before writing a ready
job. Backfill completed runs with --evaluate-existing BATCH --estimated-vram-mib N.
Select one physical GPU with --gpu auto|INDEX|UUID; the estimate must safely
cover one job on that GPU.
"""

import argparse
import csv
import copy
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from uuid import uuid4

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flow2pc.distill.runner import NATIVE_SINGLE_CELL_RUNTIME_FILES, load_resources
from flow2pc.distill.runner import _identity
from flow2pc.distill.mfm_mmfm_direct_sampling import validation_protocol
from flow2pc.utils.checkpoint import sha256
from flow2pc.utils.metric_config import prepare as prepare_config


def phase1_runs(root):
    for method in ("mfm", "mmfm"):
        for status_path in sorted((root / method).rglob("status.json")):
            run = status_path.parent
            status = json.loads(status_path.read_text())
            if status.get("status") != "complete":
                continue
            best = run / "checkpoints/best.pt"
            if best.is_file() and (run / "config.json").is_file():
                yield method, run, best


def scientific_identity(value):
    value = copy.deepcopy(value)
    value.pop("checkout_runtime_sha256", None)
    native = value.get("native_single_cell_provenance")
    if native:
        native.get("current_source", {}).pop("runtime_files", None)
        native.get("current_source", {}).pop("revision", None)
    def without_runtime(item):
        if isinstance(item, dict):
            return {key: without_runtime(part) for key, part in item.items()
                    if key not in ("runtime_files", "revision")}
        if isinstance(item, list):
            return [without_runtime(part) for part in item]
        return item
    if "source_compatibility" in value:
        value["source_compatibility"] = without_runtime(value["source_compatibility"])
    return value


def match_phase1_teacher(run, checkpoint, teacher, data, protocol):
    """Use the newest matching Phase-1 reevaluation, then validate its protocol."""
    from flow2pc.distill.mfm_mmfm_direct_sampling import _metric_transform

    report_path = run / "evaluation.json"
    if (protocol.get("method") == "mmfm" and
            data.source_info.get("profile") == "gom"):
        phase1_root = ROOT / "outputs/distill/phase 1"
        relative = run.relative_to(phase1_root / "mmfm")
        candidates = sorted((phase1_root / "phase1-reevaluation").glob(
            f"*/runs/mmfm/{relative.as_posix()}/evaluation.json"), reverse=True)
        for candidate in candidates:
            saved_report = json.loads(candidate.read_text())
            settings = saved_report.get("protocol", {}).get("settings", {})
            if (saved_report.get("checkpoint_sha256") == sha256(run / "checkpoints/best.pt")
                    and settings.get("solver") == "euler_fixed"
                    and settings.get("ode_substeps") == 100):
                report_path = candidate
                break
    phase1_root = next((parent for parent in run.parents if parent.name == "phase 1"), None)
    best = run / "checkpoints/best.pt"
    if phase1_root is not None and best.is_file():
        method = run.relative_to(phase1_root).parts[0]
        relative = run.relative_to(phase1_root / method)
        reevaluations = phase1_root / "phase1-reevaluation"
        candidates = sorted(reevaluations.glob(
            f"*/runs/{method}/{relative.as_posix()}/evaluation.json"), reverse=True)
        checkpoint_hash = sha256(best)
        for candidate in candidates:
            try:
                saved_report = json.loads(candidate.read_text())
            except (OSError, ValueError):
                continue
            if (Path(saved_report.get("checkpoint", "")).resolve() == best.resolve()
                    and saved_report.get("checkpoint_sha256") == checkpoint_hash):
                report_path = candidate
                break
    report = json.loads(report_path.read_text())
    if scientific_identity(checkpoint["identity"]) != scientific_identity(_identity(teacher, data)):
        raise ValueError("Phase-1 teacher/data identity differs from Phase-2 resources")
    settings = report["protocol"]["settings"]
    metric = "w2" if protocol["selection"] == "direct_w2" else "w1"
    if report["protocol"]["primary_distance"] not in (("w2",) if metric == "w2" else ("emd_w1", "w1")):
        raise ValueError("Phase-1 teacher distance differs from Phase 2")
    if report["space"] != _metric_transform(data, protocol)[1]:
        raise ValueError("Phase-1 teacher metric coordinates differ from Phase 2")
    if report["times"] != [float(time) for time in data.times]:
        raise ValueError("Phase-1 teacher model times differ from Phase 2")
    if (protocol.get("physical_times") is not None
            and report.get("physical_times") != protocol["physical_times"]):
        raise ValueError("Phase-1 teacher physical times differ from Phase 2")
    if (protocol.get("time_transform") is not None
            and report.get("time_transform") != protocol["time_transform"]):
        raise ValueError("Phase-1 teacher time transform differs from Phase 2")
    if settings.get("source_split") != "all" or settings.get("reference_split") != "all":
        raise ValueError("Phase-1 teacher must use full source/reference populations")
    solver = protocol["teacher_solver"]
    if (settings.get("solver", "rk4") != solver["solver"]
            or (solver["solver"] == "euler_fixed" and settings.get("ode_substeps") != solver["ode_substeps"])
            or (solver["solver"] == "dopri5" and settings.get("tolerance") != solver["tolerance"])
            or settings.get("max_nfe", 50000) != solver.get("max_nfe", 50000)):
        raise ValueError("Phase-1 teacher ODE solver differs from Phase 2")
    policy = protocol.get("population_policy", "full")
    phase1_policy = settings.get("transport_w2_population_policy", report["protocol"].get("transport_w2_population_policy", "truncate"))
    if metric == "w2" and (policy == "full") != (phase1_policy == "full"):
        equal_counts = all(len(data.marginals[int(protocol.get("source_indices", {}).get(
            str(index), protocol.get("source_index", 0)))]) == len(data.marginals[index])
            for index in protocol["time_indices"])
        if not equal_counts:
            raise ValueError("Phase-1 teacher W2 population policy differs from Phase 2")
    for index in protocol["time_indices"]:
        row = report["by_time"].get(str(index))
        source = int(protocol.get("source_indices", {}).get(str(index), protocol.get("source_index", 0)))
        if (row is None or row.get("source_index") != source
                or row.get("reference_count") != len(data.marginals[index])
                or ("teacher_ode_w2" if metric == "w2" else "teacher_ode_emd") not in row):
            raise ValueError(f"Phase-1 teacher source/reference or score differs at time {index}")
    return {"report": str(report_path.resolve()), "sha256": sha256(report_path),
            "report_source": "phase1_reevaluation" if report_path != run / "evaluation.json" else "phase1_run",
            "metric": metric, "time_indices": protocol["time_indices"]}


def phase2_config(method, profile, run, best, output, steps, knot_bank, weight):
    saved = json.loads((run / "config.json").read_text())["experiment"]
    old = saved["training"]
    # MMFM Cell Tracking's completed Phase-1 baseline intentionally selected
    # by teacher rollout. It can still seed the requested Phase-2 NLL tuning;
    # retain that provenance instead of silently relabeling Phase 1 as MSE.
    mmfm_cell_tracking_rollout = (
        method == "mmfm" and profile == "cell_tracking"
        and old.get("selection_metric") == "teacher_rollout"
    )
    if (not mmfm_cell_tracking_rollout and
            (old.get("objective", "velocity_mse") != "velocity_mse"
             or old.get("selection_metric", "velocity_mse") != "velocity_mse")):
        raise ValueError("Phase 1 must train and select with velocity MSE")
    checkpoint = torch.load(best, map_location="cpu", weights_only=False)
    if (checkpoint.get("step", 0) < 1 or checkpoint.get("student_settings") != saved["student"]
            or checkpoint.get("best_validation_loss") is None):
        raise ValueError("Phase-1 best.pt does not match its completed run")
    teacher = copy.deepcopy(saved["teacher"])
    if method == "mfm":
        teacher.setdefault("options", {})["allow_revision_only_source_drift"] = True
    native = teacher.get("options", {}).get("native_single_cell_provenance")
    if native:
        native["current_source"]["runtime_files"] = {
            name: sha256(ROOT / name) for name in NATIVE_SINGLE_CELL_RUNTIME_FILES}
    if method == "mfm" and profile in ("arch", "lidar", "sphere"):
        from flow2pc.pretrain.models.mfm.legacy_compat import LEGACY_PROFILES

        module = LEGACY_PROFILES[profile]
        key = f"legacy_{profile}_compatibility"
        old_record = teacher["options"].get(key)
        if old_record is None:
            raise ValueError(f"Missing reviewed {profile} compatibility record")
        current_record = module.inspect(teacher["checkpoint_path"],
                                        teacher["options"]["geopath_checkpoint"],
                                        saved["dataset"]["data_dir"], teacher["options"]["repo_path"])
        def without_runtime(value):
            if isinstance(value, dict):
                return {key: without_runtime(item) for key, item in value.items()
                        if key not in ("runtime_files", "revision")}
            if isinstance(value, list):
                return [without_runtime(item) for item in value]
            return value
        if without_runtime(old_record) != without_runtime(current_record):
            raise ValueError(f"{profile} teacher/data provenance changed beyond runtime files or Git revision")
        def runtime_files(record):
            return record.get("runtime_files", record.get("runtime_identity", {}).get("runtime_files", {}))
        before, after = runtime_files(old_record), runtime_files(current_record)
        changed = {name for name in set(before) | set(after) if before.get(name) != after.get(name)}
        allowed = {
            f"src/flow2pc/pretrain/models/mfm/{profile}_legacy_compat.py",
            "src/flow2pc/pretrain/models/mfm/legacy_compat.py",
            "src/flow2pc/utils/mfm_config.py", "src/flow2pc/utils/mfm_mmfm_config.py",
            "src/flow2pc/distill/runner.py", "src/flow2pc/distill/direct_sampling.py",
            "src/flow2pc/distill/mfm_mmfm_direct_sampling.py",
            "src/flow2pc/evaluation/metric_flow.py",
        }
        if not changed <= allowed:
            raise ValueError(f"Unreviewed {profile} runtime drift: {sorted(changed - allowed)}")
        teacher["options"][key] = current_record
        teacher["options"]["phase2_legacy_runtime_review"] = {
            name: {"phase1_sha256": before.get(name), "phase2_sha256": after.get(name)}
            for name in sorted(changed)}
    dataset = saved["dataset"]
    student = dict(saved["student"])
    structure = student.pop("pc_structure", "hclt")
    if structure != "hclt":
        raise ValueError("Direct selection currently requires an HCLT student")
    metric = "direct_w2" if profile in ("gom", "beijing") else "direct_w1"
    training = {k: old[k] for k in ("batch_size", "lr", "gradient_clip", "log_every",
                "validate_every", "checkpoint_every", "source_initialization") if k in old}
    training.update(steps=steps, device="auto", objective="velocity_observed_nll",
                    observed_nll_weight=weight,
                    selection_metric=metric, init_checkpoint=str(best.resolve()),
                    init_checkpoint_sha256=sha256(best),
                    validation_scope="observed_rows", validation_population_metrics=False,
                    direct_validation_samples=111 if profile == "gom" else 240 if profile == "knot" else 500 if profile == "lidar" else 512)
    if profile == "knot":
        if knot_bank is None:
            raise ValueError("MFM Knot requires --knot-bank with its independent validation bank")
        training["direct_validation_bank"] = str(knot_bank.resolve())
    evaluation = dict(saved["evaluation"])
    evaluation.update(enabled=True, batch_size=128,
                      teacher_baseline_dir=str(output.parent / "teacher_baseline"))
    evaluation.pop("time_indices", None)
    if profile in ("gom", "beijing"):
        evaluation.update(metric_space="dataset", raw_coordinates_float64=True,
                          transport_w2_population_policy="full" if profile == "gom" else "truncate")
    if profile == "gom":
        evaluation.update(solver="euler_fixed", ode_substeps=100)
        if method == "mfm":
            evaluation["phase2_source_from_initial"] = True
    if profile == "beijing":
        if method == "mfm":
            evaluation.update(solver="euler_fixed", ode_substeps=100)
            evaluation["phase2_match_phase1_solver"] = True
        else:
            evaluation.update(solver="dopri5", tolerance=1e-5)
    if profile in ("st", "cell_tracking"):
        evaluation["metric_space"] = "dataset"
    if profile == "st":
        evaluation["raw_coordinates_float64"] = True
    if profile in ("arch", "sphere", "knot", "lidar"):
        evaluation.update(metric_space="dataset", solver="euler_fixed", ode_substeps=100)
    if profile == "lidar":
        evaluation["raw_coordinates_float64"] = True
    raw = {"stage": "distill", "seed": old.get("seed", 42),
           "teacher": {"name": method, "checkpoint": teacher["checkpoint_path"],
                       "params": teacher.get("options", {})},
           "data": {"name": dataset["name"], **({"root": dataset["data_dir"]} if dataset.get("data_dir") else {}),
                    "params": dataset.get("options", {})},
           "student": {"name": structure, "params": student},
           "distillation": training, "output": {"dir": str(output)},
           "evaluation": evaluation,
           "wandb": {"project": saved.get("wandb", {}).get("project", "flow2pc"),
                     "mode": "offline", "group": f"{profile}-{method}-hclt"}}
    _, resolved = prepare_config(raw)
    teacher_model, data = load_resources(resolved, "cpu")
    protocol = validation_protocol(data, teacher_model, resolved.training, resolved.evaluation)
    try:
        matching = match_phase1_teacher(run, checkpoint, teacher_model, data, protocol)
    except ValueError as error:
        pending = (method == "mmfm" and profile in
                   ("cite5", "cite50", "cite100", "multi5", "multi50", "multi100",
                    "eb_pca5", "cell_tracking", "lidar", "knot")
                   and (str(error).startswith("Phase-1 teacher source/reference or score differs")
                        or str(error) == "Phase-1 teacher must use full source/reference populations"))
        if not pending:
            raise
        raw["evaluation"]["phase1_teacher_pending_reason"] = str(error)
    else:
        raw["evaluation"]["phase1_teacher_report"] = matching["report"]
        raw["evaluation"]["phase1_teacher_report_sha256"] = matching["sha256"]
    return raw


CAP_MIB = 16384
FLOOR_MIB = 2048


def gpu_inventory():
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.free",
                                      "--format=csv,noheader,nounits"], text=True, timeout=15)
    rows = {}
    for line in output.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 3 or not fields[0].isdigit() or not fields[2].isdigit():
            raise RuntimeError(f"Invalid nvidia-smi GPU row: {line!r}")
        rows[fields[0]] = {"uuid": fields[1], "free": int(fields[2])}
    if not rows:
        raise RuntimeError("nvidia-smi reported no physical GPUs")
    return rows


def select_gpu(rows, selection):
    if selection == "auto":
        return max(rows, key=lambda index: rows[index]["free"])
    for index, gpu in rows.items():
        if selection == index or selection == gpu["uuid"] or gpu["uuid"].startswith(selection):
            return index
    raise ValueError(f"Unknown or ambiguous physical GPU: {selection!r}")


def repo_gpu_processes(uuid):
    output = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
                                      "--format=csv,noheader,nounits"], text=True, timeout=15)
    processes = {}
    for line in output.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 3 or fields[1] != uuid or not fields[2].isdigit():
            continue
        try:
            pid = int(fields[0])
        except ValueError as error:
            raise RuntimeError("Cannot verify repository GPU usage") from error
        try:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            cwd = Path(f"/proc/{pid}/cwd").resolve()
            if f"{ROOT}/" in command or cwd.is_relative_to(ROOT):
                processes[pid] = int(fields[2])
        except OSError:
            # The PID may exit between nvidia-smi and /proc inspection. Count
            # unreadable usage as external so no new job starts on this poll.
            processes[pid] = int(fields[2])
    return processes


def repo_gpu_usage(uuid):
    return sum(repo_gpu_processes(uuid).values())


def run_on_gpu(command, estimated_vram_mib, selection):
    if estimated_vram_mib is None or estimated_vram_mib < 1 or estimated_vram_mib > CAP_MIB:
        raise ValueError(f"A run requires --estimated-vram-mib in [1, {CAP_MIB}]")
    lock_dir = ROOT / "outputs/.gpu_locks/mfm"
    lock_dir.mkdir(parents=True, exist_ok=True)
    while True:
        rows = gpu_inventory()
        candidates = [select_gpu(rows, selection)] if selection != "auto" else sorted(
            rows, key=lambda index: rows[index]["free"], reverse=True)
        for index in candidates:
            uuid = rows[index]["uuid"]
            lock = lock_dir / (re.sub(r"[^A-Za-z0-9_-]", "_", uuid) + ".launch.lock")
            with lock.open("a") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                refreshed = gpu_inventory()
                gpu = refreshed.get(index)
                if (gpu is None or gpu["uuid"] != uuid
                        or gpu["free"] < max(FLOOR_MIB, estimated_vram_mib)
                        or repo_gpu_usage(uuid) + estimated_vram_mib > CAP_MIB):
                    continue
                print(f"Launching on physical GPU {index} ({uuid})", flush=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
                result = subprocess.run(command, cwd=ROOT, env=env, check=False)
                if result.returncode:
                    raise RuntimeError(f"GPU {index} job failed ({result.returncode}): {command}")
                return index, uuid
        print("Waiting for a selected physical GPU to meet the VRAM policy", flush=True)
        time.sleep(20)


def evaluate_ode(run, estimated_vram_mib, selection):
    status = json.loads((run / "status.json").read_text())
    checkpoint, comparison = run / "checkpoints/best.pt", run / "evaluation.json"
    if status.get("status") != "complete" or not checkpoint.is_file() or not comparison.is_file():
        raise ValueError(f"Phase-2 run is not complete with a selected comparison: {run}")
    checkpoint_hash, comparison_hash = sha256(checkpoint), sha256(comparison)
    for report in sorted((run / "ode_evaluation").glob("*/evaluation.json")):
        saved = json.loads(report.read_text())
        if (saved.get("checkpoint_sha256") == checkpoint_hash
                and saved.get("comparison_report_sha256") == comparison_hash
                and saved.get("population_split") == "all"
                and json.loads((report.parent / "status.json").read_text()).get("status") == "complete"):
            print(f"Student ODE already evaluated: {report}", flush=True)
            return
    rows = gpu_inventory()
    gpu_uuid = rows[select_gpu(rows, selection)]["uuid"]
    command = [sys.executable, str(ROOT / "scripts/mfm/evaluate_direct_pilot_ode.py"),
               str(checkpoint), "--phase2", "--saved-comparison", str(comparison),
               "--device", "cuda:0", "--gpu-uuid", gpu_uuid]
    run_on_gpu(command, estimated_vram_mib, gpu_uuid)


def run_all(configs, estimated_vram_mib, selection, skip_complete=False):
    for config in configs:
        recipe = yaml.safe_load(Path(config).read_text())
        run = Path(recipe["output"]["dir"])
        status_path = run / "status.json"
        if (skip_complete and status_path.is_file()
                and json.loads(status_path.read_text()).get("status") == "complete"):
            print(f"Skipping completed Phase-2 run: {run}", flush=True)
            continue
        evaluation = recipe["evaluation"]
        if ("phase1_teacher_report" in evaluation and
                sha256(evaluation["phase1_teacher_report"]) != evaluation["phase1_teacher_report_sha256"]):
            raise ValueError(f"Phase-1 teacher report changed before launch: {config}")
        command = ([sys.executable, str(ROOT / "scripts/mfm/run_phase2_config_with_time_fix.py"), str(config)]
                   if recipe["teacher"]["name"] == "mfm"
                   else [sys.executable, str(ROOT / "main.py"), "--config", str(config)])
        _, gpu_uuid = run_on_gpu(command, estimated_vram_mib, selection)
        evaluate_ode(Path(recipe["output"]["dir"]), estimated_vram_mib, gpu_uuid)


def run_parallel(configs, estimated_vram_mib, selection, workers_per_gpu):
    """Run fresh Phase-2 jobs together on one pinned GPU, then return."""
    if (estimated_vram_mib is None or not 1 <= estimated_vram_mib <= CAP_MIB
            or workers_per_gpu < 1):
        raise ValueError("Parallel runs need a 1..16384 MiB estimate and positive worker limit")
    rows = gpu_inventory()
    index = select_gpu(rows, selection)
    uuid = rows[index]["uuid"]
    pending = []
    failed = []
    for config in configs:
        recipe = yaml.safe_load(Path(config).read_text())
        run = Path(recipe["output"]["dir"])
        status_path = run / "status.json"
        if status_path.is_file() and json.loads(status_path.read_text()).get("status") == "complete":
            print(f"Skipping completed Phase-2 run: {run}", flush=True)
            continue
        if run.exists() and any(run.iterdir()):
            failed.append((str(run), "Existing unfinished output needs review"))
            print(f"Skipping existing unfinished Phase-2 output: {run}", flush=True)
            continue
        evaluation = recipe["evaluation"]
        if ("phase1_teacher_report" in evaluation and
                sha256(evaluation["phase1_teacher_report"]) != evaluation["phase1_teacher_report_sha256"]):
            raise ValueError(f"Phase-1 teacher report changed before launch: {config}")
        pending.append((config, recipe, run))

    lock_dir = ROOT / "outputs/.gpu_locks/mfm"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / (re.sub(r"[^A-Za-z0-9_-]", "_", uuid) + ".launch.lock")
    with lock_path.open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                print(f"Waiting for shared GPU launch lock: {uuid}", flush=True)
                time.sleep(20)
        active = {}
        last_notice = 0.0
        while pending or active:
            for pid, (process, run) in list(active.items()):
                exit_code = process.poll()
                if exit_code is None:
                    continue
                del active[pid]
                status_path = run / "status.json"
                status = json.loads(status_path.read_text()).get("status") if status_path.is_file() else None
                if exit_code or status != "complete":
                    failed.append((str(run), f"exit {exit_code}, status {status}"))
                    print(f"Failed Phase-2 run: {run} (exit {exit_code}, status {status})", flush=True)
                else:
                    print(f"Completed Phase-2 run: {run}", flush=True)

            refreshed = gpu_inventory()
            if index not in refreshed or refreshed[index]["uuid"] != uuid:
                raise RuntimeError(f"Physical GPU {index} changed UUID during the batch")
            processes = repo_gpu_processes(uuid)
            external = set(processes) - set(active)
            reserved = sum(max(estimated_vram_mib, processes.get(pid, 0)) for pid in active)
            while (pending and not external
                   and len(active) < workers_per_gpu
                   and reserved + estimated_vram_mib <= CAP_MIB):
                refreshed = gpu_inventory()
                if index not in refreshed or refreshed[index]["uuid"] != uuid:
                    raise RuntimeError(f"Physical GPU {index} changed UUID before launch")
                free = refreshed[index]["free"]
                if free < max(FLOOR_MIB, estimated_vram_mib):
                    break
                # Recheck actual usage while the lock is held. The reservation
                # above covers active children with no CUDA context yet.
                processes = repo_gpu_processes(uuid)
                external = set(processes) - set(active)
                reserved = sum(max(estimated_vram_mib, processes.get(pid, 0)) for pid in active)
                if external or reserved + estimated_vram_mib > CAP_MIB:
                    break
                config, recipe, run = pending.pop(0)
                command = ([sys.executable, str(ROOT / "scripts/mfm/run_phase2_config_with_time_fix.py"), str(config)]
                           if recipe["teacher"]["name"] == "mfm"
                           else [sys.executable, str(ROOT / "main.py"), "--config", str(config)])
                process = subprocess.Popen(command, cwd=ROOT,
                                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid))
                active[process.pid] = (process, run)
                reserved += estimated_vram_mib
                print(f"Started {run} on GPU {index} ({uuid}), PID {process.pid}; "
                      f"reserved {reserved}/{CAP_MIB} MiB", flush=True)
            if (pending or active) and time.monotonic() - last_notice >= 60:
                print(f"GPU {index}: {len(active)} active, {len(pending)} pending; "
                      f"reserved {reserved}/{CAP_MIB} MiB", flush=True)
                last_notice = time.monotonic()
            if pending or active:
                time.sleep(20)
    return failed


def run_batch(batch, estimated_vram_mib, selection, skip_complete=False):
    batch = batch.resolve()
    if not batch.is_relative_to((ROOT / "outputs/distill/phase2").resolve()):
        raise ValueError("Phase-2 batch must be under outputs/distill/phase2")
    inventory_path = batch / "inventory.json"
    if not inventory_path.is_file():
        raise FileNotFoundError(f"Phase-2 inventory is missing: {batch}")
    records = json.loads(inventory_path.read_text())
    configs = []
    for record in records:
        if record.get("status") != "ready":
            continue
        config = Path(record["config"])
        if not config.is_absolute():
            config = ROOT / config
        if not config.is_file():
            raise FileNotFoundError(f"Ready Phase-2 config is missing: {config}")
        configs.append(config)
    if not configs:
        raise ValueError(f"Phase-2 batch has no ready jobs: {batch}")
    print(f"Running {len(configs)} ready Phase-2 jobs from {batch}", flush=True)
    run_all(configs, estimated_vram_mib, selection, skip_complete=skip_complete)
    summarize(batch)


def summarize(batch):
    """Record completed comparisons without changing the selected checkpoint."""
    batch = Path(batch).resolve()
    fields = ["method", "profile", "phase1_run", "lambda", "status", "metric",
              "checkpoint_sha256", "teacher_ode", "student_direct", "student_ode",
              "phase1_teacher_report", "direct_report", "ode_report"]
    rows = []
    for record in json.loads((batch / "inventory.json").read_text()):
        run_path = Path(record["phase1_run"])
        row = {key: "" for key in fields}
        row.update(method=record["method"], phase1_run=str(run_path),
                   profile=run_path.parts[(run_path.parts.index("phase 1") + 2)
                                          if "phase 1" in run_path.parts else
                                          (run_path.parts.index("distill") + 2)],
                   **{"lambda": record.get("observed_nll_weight", "")},
                   status=record["status"])
        if record["status"] == "ready":
            recipe = yaml.safe_load(Path(record["config"]).read_text())
            run = Path(recipe["output"]["dir"])
            status_path = run / "status.json"
            row["status"] = (json.loads(status_path.read_text()).get("status", "unknown")
                             if status_path.is_file() else "not_started")
            report_path = run / "evaluation.json"
            if row["status"] == "complete" and report_path.is_file():
                report = json.loads(report_path.read_text())
                metric = "w2" if report["student_selection"] == "direct_w2" else "w1"
                teacher = report["teacher"]
                row.update(metric=metric, checkpoint_sha256=report["checkpoint_sha256"],
                           teacher_ode=teacher.get(metric, ""),
                           student_direct=report["student_direct"][f"mean_{metric}"],
                           phase1_teacher_report=teacher.get("phase1_report", ""),
                           direct_report=str(report_path))
                for ode_path in sorted((run / "ode_evaluation").glob("*/evaluation.json")):
                    ode = json.loads(ode_path.read_text())
                    if (ode.get("checkpoint_sha256") == row["checkpoint_sha256"]
                            and ode.get("comparison_report_sha256") == sha256(report_path)
                            and ode.get("population_split") == "all"):
                        row.update(student_ode=ode[f"student_ode_{metric}"],
                                   ode_report=str(ode_path))
                        break
        rows.append(row)
    with (batch / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Summary: {batch / 'summary.csv'}", flush=True)


def evaluate_existing(batch, estimated_vram_mib, selection, *, continue_on_error=False):
    batch = batch.resolve()
    if not batch.is_relative_to((ROOT / "outputs/distill/phase2").resolve()):
        raise ValueError("Existing Phase-2 batch must be under outputs/distill/phase2")
    if not (batch / "inventory.json").is_file():
        raise FileNotFoundError(f"Phase-2 inventory is missing: {batch}")
    runs = sorted({status.parent for method in ("mfm", "mmfm")
                   for status in (batch / method).rglob("status.json")
                   if (status.parent / "config.json").is_file()})
    failures = []
    for run in runs:
        if json.loads((run / "status.json").read_text()).get("status") == "complete":
            try:
                evaluate_ode(run, estimated_vram_mib, selection)
            except (RuntimeError, ValueError, OSError) as error:
                if not continue_on_error:
                    raise
                failures.append((str(run), str(error)))
                print(f"ODE evaluation failed for {run}: {error}", flush=True)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root", type=Path, default=ROOT / "outputs/distill/phase 1")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/distill/phase2")
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--weights", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0])
    parser.add_argument("--knot-bank", type=Path)
    parser.add_argument("--estimated-vram-mib", type=int)
    parser.add_argument("--workers-per-gpu", type=int, default=2,
                        help="Maximum simultaneous Phase-2 training runs on the one selected GPU (default: 2)")
    parser.add_argument("--gpu", default="auto",
                        help="One physical GPU for this invocation: auto, index, or UUID")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--run-all", action="store_true")
    action.add_argument("--run-batch", type=Path, metavar="BATCH",
                        help="Run ready jobs from an existing Phase-2 batch")
    action.add_argument("--run-remaining", type=Path, metavar="BATCH",
                        help="Finish missing ODE reports, then run only unfinished ready jobs on one GPU")
    action.add_argument("--evaluate-existing", type=Path, metavar="BATCH",
                        help="Evaluate student ODE for completed Phase-2 runs without retraining")
    action.add_argument("--summarize", type=Path, metavar="BATCH",
                        help="Write a comparison table from completed reports without evaluation")
    parser.add_argument("--skip-complete", action="store_true",
                        help="With --run-batch, skip jobs whose output status is complete")
    args = parser.parse_args()
    if args.workers_per_gpu < 1:
        parser.error("--workers-per-gpu must be positive")
    if args.skip_complete and args.run_batch is None:
        parser.error("--skip-complete requires --run-batch")
    if args.summarize is not None:
        summarize(args.summarize)
        return
    if args.run_batch is not None:
        run_batch(args.run_batch, args.estimated_vram_mib, args.gpu,
                  skip_complete=args.skip_complete)
        return
    if args.run_remaining is not None:
        batch = args.run_remaining.resolve()
        if not (batch / "inventory.json").is_file():
            raise FileNotFoundError(f"Phase-2 inventory is missing: {batch}")
        for record in json.loads((batch / "inventory.json").read_text()):
            if record.get("status") != "ready":
                continue
            recipe = yaml.safe_load(Path(record["config"]).read_text())
            status_path = Path(recipe["output"]["dir"]) / "status.json"
            if (status_path.is_file()
                    and json.loads(status_path.read_text()).get("status") == "running"):
                raise RuntimeError(f"Wait for the existing Phase-2 run to finish: {status_path.parent}")
        rows = gpu_inventory()
        selected_uuid = rows[select_gpu(rows, args.gpu)]["uuid"]
        records = json.loads((batch / "inventory.json").read_text())
        configs = [Path(record["config"]) for record in records if record.get("status") == "ready"]
        training_failures = run_parallel(configs, args.estimated_vram_mib,
                                         selected_uuid, args.workers_per_gpu)
        try:
            evaluation_failures = evaluate_existing(batch, args.estimated_vram_mib,
                                                    selected_uuid, continue_on_error=True)
        finally:
            summarize(batch)
        (batch / "remaining_failures.json").write_text(json.dumps({
            "training": training_failures,
            "ode_evaluation": evaluation_failures,
        }, indent=2) + "\n")
        if training_failures or evaluation_failures:
            raise RuntimeError(f"Phase-2 incomplete: {len(training_failures)} training, "
                               f"{len(evaluation_failures)} ODE evaluations failed; inspect summary.csv")
        return
    if args.evaluate_existing is not None:
        evaluate_existing(args.evaluate_existing, args.estimated_vram_mib, args.gpu)
        summarize(args.evaluate_existing)
        return
    if args.steps < 1:
        parser.error("--steps must be positive")
    if (len(set(args.weights)) != len(args.weights)
            or any(not 0 < weight < float("inf") for weight in args.weights)):
        parser.error("--weights must be distinct, finite and positive")
    if args.knot_bank is None:
        banks = sorted((ROOT / "outputs/distill/combine-loss/mfm-nll/tuning/knot").glob(
            "*/validation_bank_seed-2025.npz"))
        if len(banks) == 1:
            args.knot_bank = banks[0]
    batch = args.output_root.resolve() / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    records, configs = [], []
    prior_inventory = ROOT / "outputs/distill/phase2/20261130T194703Z-bf83e641/inventory.json"
    deferred = set()
    if prior_inventory.is_file():
        for prior in json.loads(prior_inventory.read_text()):
            if prior.get("status") == "deferred":
                deferred.add(prior["phase1_run"].split("/outputs/distill/", 1)[-1])
    for method, run, best in phase1_runs(args.phase1_root.resolve()):
        relative = run.relative_to(args.phase1_root.resolve() / method)
        for weight in args.weights:
            label = f"lambda-{weight:g}"
            target = batch / method / relative / label
            record = {"method": method, "phase1_run": str(run), "phase1_best": str(best),
                      "phase1_sha256": sha256(best), "observed_nll_weight": weight}
            if f"{method}/{relative}" in deferred:
                record.update(status="deferred", reason="Preserved user deferral from previous Phase-2 inventory")
                records.append(record)
                continue
            try:
                raw = phase2_config(method, relative.parts[0], run, best, target,
                                    args.steps, args.knot_bank, weight)
                path = batch / "configs" / method / relative / f"{label}.yaml"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(yaml.safe_dump(raw, sort_keys=False))
                record.update(status="ready", config=str(path),
                              phase1_teacher_report=raw["evaluation"].get("phase1_teacher_report"),
                              phase1_teacher_report_sha256=raw["evaluation"].get("phase1_teacher_report_sha256"),
                              phase1_teacher_pending_reason=raw["evaluation"].get("phase1_teacher_pending_reason"))
                configs.append(path)
            except (ValueError, KeyError, OSError, RuntimeError) as error:
                reason = str(error)
                record.update(status="skipped" if reason == "Phase 1 must train and select with velocity MSE"
                              else "blocked", reason=reason)
            records.append(record)
    batch.mkdir(parents=True, exist_ok=True)
    (batch / "inventory.json").write_text(json.dumps(records, indent=2) + "\n")
    blocked = sum(record["status"] == "blocked" for record in records)
    skipped = sum(record["status"] == "skipped" for record in records)
    print(f"Prepared {len(configs)} Phase-2 jobs; {blocked} blocked; {skipped} skipped: {batch}")
    if args.run_all:
        run_all(configs, args.estimated_vram_mib, args.gpu)
        summarize(batch)


if __name__ == "__main__":
    main()
