#!/usr/bin/env python3
"""Inventory MFM results, prepare verified HCLT jobs, and optionally launch them."""

import argparse
import fcntl
import hashlib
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
from uuid import uuid4

import yaml

from run_mfm_data import eligible_gpus, gpu_inventory
from train_mfm_three_seeds import gpu_candidates, gpu_process_groups

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
DEFAULT_INPUT = ROOT / "outputs/pretrain/mfm/main results"
SOURCE = ROOT / "src/flow2pc/pretrain/models/mfm/_source"
ADAPTERS = ROOT / "src/flow2pc/pretrain/models/mfm"
SUPPORTED = {"gom", "beijing", "knot", "cell_tracking", "st"}
# Fixed from the saved teacher held-out W1 for each ST fold. The held-out
# observations are used for selection and are not an independent test.
ST_BEST_SEED_BY_HELDOUT = {1: 42, 2: 456}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_identity(source):
    result = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=False)
    return {"files": {str(p.relative_to(source)): sha(p) for p in sorted((source / "mfm").rglob("*.py"))},
            "adapter_files": {name: sha(ADAPTERS / name) for name in
                              ("snapshots.py", "snapshot_native.py", "model.py", "adapter.py")},
            "revision": result.stdout.strip() if result.returncode == 0 else None}


def snapshot_record(pair_path, source):
    run = pair_path.parent
    record = {"kind": "snapshot", "run": str(run), "status": "blocked", "reasons": []}
    try:
        pair = json.loads(pair_path.read_text())
        binding = pair["binding"]
        record.update(profile=binding["profile"], seed=binding["args"]["seed_current"],
                      model_times=binding["model_times"], observed_indices=binding["observed_indices"],
                      data_root=binding["prepared_path"], snapshot_identity=binding["snapshot_identity"],
                      source_revision=binding["source"].get("revision"),
                      teacher_settings={key: binding["args"].get(key) for key in
                                        ("sigma", "gamma_current", "optimal_transport_method", "dim", "whiten")})
        expected = hashlib.sha256(json.dumps(binding, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if binding.get("format") != "mfm_snapshots_v1" or pair["binding_identity"] != expected:
            record["reasons"].append("invalid teacher pair binding")
        for role in ("flow", "geopath"):
            checkpoint = run / "checkpoints" / f"{role}.pt"
            record[role] = str(checkpoint)
            if not checkpoint.is_file() or sha(checkpoint) != pair["files"][role]["sha256"]:
                record["reasons"].append(f"missing or checksum-mismatched {role} checkpoint")
        status_path = run / "status.json"
        if not status_path.is_file() or json.loads(status_path.read_text()).get("status") != "complete":
            record["reasons"].append("teacher run is not recorded complete")
        manifest_path = Path(binding["prepared_path"]) / "manifest.json"
        if not manifest_path.is_file():
            record["reasons"].append("checkpoint-bound prepared dataset manifest missing")
        else:
            manifest = json.loads(manifest_path.read_text())
            record.update(heldout_indices=manifest.get("heldout_indices"),
                          physical_times=manifest.get("physical_times"),
                          physical_time_units=manifest.get("physical_time_units"),
                          time_transform=manifest.get("time_transform"),
                          normalization=manifest.get("normalization"), split_protocol=manifest.get("split_protocol"))
            if manifest.get("identity") != binding["snapshot_identity"]:
                record["reasons"].append("prepared dataset identity mismatch")
        if binding["source"] != source_identity(source):
            if binding["profile"] == "gom" and binding["args"]["seed_current"] == 42:
                from flow2pc.pretrain.models.mfm.legacy_compat import gom_seed42

                try:
                    record["source_compatibility"] = gom_seed42.audit(
                        pair_path, record["flow"], record["geopath"], source, binding["prepared_path"])
                except (OSError, ValueError, KeyError, TypeError) as error:
                    record["reasons"].append(f"GoM compatibility audit failed: {error}")
            elif binding["profile"] == "st" and record.get("heldout_indices") == [2]:
                from flow2pc.pretrain.models.mfm.legacy_compat import st_fold2

                try:
                    record["source_compatibility"] = st_fold2.audit(
                        pair_path, record["flow"], record["geopath"], source, binding["prepared_path"])
                except (OSError, ValueError, KeyError, TypeError) as error:
                    record["reasons"].append(f"ST fold-2 compatibility audit failed: {error}")
            elif binding["profile"] == "st" and record.get("heldout_indices") == [1] and record["seed"] == 42:
                from flow2pc.pretrain.models.mfm.legacy_compat import st_fold1

                try:
                    record["source_compatibility"] = st_fold1.audit(
                        pair_path, record["flow"], record["geopath"], source, binding["prepared_path"])
                except (OSError, ValueError, KeyError, TypeError) as error:
                    record["reasons"].append(f"ST fold-1 compatibility audit failed: {error}")
            else:
                record["reasons"].append("source or adapter identity differs from checkpoint; restore original source before running")
        if binding["profile"] not in SUPPORTED:
            record["reasons"].append("no verified scalar teacher validation protocol")
        if not record["reasons"]:
            record["status"] = "ready"
    except (KeyError, OSError, ValueError, TypeError) as error:
        record["reasons"].append(f"invalid or incomplete metadata: {error}")
    return record


def inventory(root, source):
    records = [snapshot_record(p, source) for p in sorted(root.rglob("teacher_pair.json"))]
    for flow in sorted(root.rglob("flow_model/*.ckpt")):
        run_id = flow.parent.parent.name
        geo = sorted((flow.parent.parent / "geopath_model").glob("*.ckpt"))
        profile = flow.relative_to(root).parts[0]
        config = next(iter((root / profile).rglob(f"run-*-{run_id}/files/config.yaml")), None)
        meta = {}
        summary = {}
        training_revision = None
        if config:
            saved = yaml.safe_load(config.read_text()) or {}
            for key in ("seed_current", "t_exclude_current", "data_type", "data_name", "dim", "whiten", "gamma_current", "sigma", "data_path"):
                meta[key] = (saved.get(key) or {}).get("value")
            summary_path = config.with_name("wandb-summary.json")
            if summary_path.is_file():
                saved_summary = json.loads(summary_path.read_text())
                summary = {"teacher_heldout_test_emd": saved_summary.get("test_EMD"),
                           "teacher_logged_validation_loss": saved_summary.get("FlowNet/val_loss_cfm"),
                           "note": "logged summary value; not necessarily the best-checkpoint validation score"}
            metadata_path = config.with_name("wandb-metadata.json")
            if metadata_path.is_file():
                training_revision = (json.loads(metadata_path.read_text()).get("git") or {}).get("commit")
        match = re.fullmatch(r"(cite|multi)(5|50|100)", profile)
        family = match.group(1) if match else "eb" if profile == "eb5" else None
        dim = int(match.group(2)) if match else 5 if family == "eb" else None
        reasons = [] if family else ["native checkpoint data and scalar teacher-selection protocol require verified reconstruction"]
        if len(geo) != 1:
            reasons.append("expected exactly one geopath checkpoint in the same native run")
        if family and (not config or meta.get("data_type") != "scrna" or meta.get("data_name") != family
                       or meta.get("dim") != dim or type(meta.get("seed_current")) is not int
                       or meta.get("t_exclude_current") not in ((1, 2, 3) if family == "eb" else (1, 2))
                       or type(meta.get("whiten")) is not bool
                       or any(type(meta.get(key)) not in (int, float) or not math.isfinite(meta[key])
                              for key in ("sigma", "gamma_current"))):
            reasons.append("missing or inconsistent native single-cell seed/fold/dataset metadata")
        if family and source.resolve() != SOURCE.resolve():
            reasons.append("native single-cell checkpoints require the bundled MFM source")
        if family and training_revision != "0bcb02154926819bb4f87dff10a6f7deba806cfa":
            reasons.append("native teacher Git source revision is missing or unreviewed")
        original = Path(meta["data_path"]) if meta.get("data_path") else None
        local_name = {"cite": "op_cite_inputs_0.h5ad", "multi": "op_train_multi_targets_0.h5ad",
                      "eb": "ebdata_v3.h5ad"}.get(meta.get("data_name"))
        local = ROOT / "data/single_cell" / local_name if local_name else None
        relative_parts = flow.relative_to(root).parts
        entry = root / profile / relative_parts[1] / "entry_config.yaml" if len(relative_parts) > 1 else None
        saved_root = None
        if entry and entry.is_file():
            entry_data = (yaml.safe_load(entry.read_text()) or {}).get("data", {})
            saved_root = entry_data.get("root")
        data_source = {"recorded_path": str(original) if original else None,
                       "recorded_path_exists": original.is_file() if original else False,
                       "local_candidate": str(local) if local and local.is_file() else None,
                       "saved_entry_data_root": saved_root,
                       "entry_data_root_matches_local": (
                           (ROOT / saved_root).resolve() == local.parent.resolve()
                           if saved_root and local else None),
                       "original_hash": None,
                       "hash_note": "no original content hash found in inspected run metadata"}
        if family and (not local or not local.is_file()):
            reasons.append("authorized local single-cell H5AD input is missing")
        records.append({"kind": "native", "run": str(flow.parent.parent), "flow": str(flow),
                        "geopath": str(geo[0]) if len(geo) == 1 else None,
                        "profile": profile, "seed": meta.get("seed_current"),
                        "heldout_index": meta.get("t_exclude_current"), "metadata": meta,
                        "training_source_revision": training_revision,
                        "data_source": data_source, "teacher_summary": summary,
                        "status": "blocked" if reasons else "ready", "reasons": reasons})
    return records


def enable_legacy_mse_pairs(records, source):
    """Audit the two pinned seed-42 native pairs for observed-row MSE selection."""
    from flow2pc.pretrain.models.mfm.legacy_compat import lidar, sphere

    for record in records:
        legacy = {"lidar": lidar, "sphere": sphere}.get(record.get("profile"))
        if legacy is None or record.get("kind") != "native":
            continue
        if Path(record["flow"]).resolve() != legacy.FLOW_CHECKPOINT:
            continue
        try:
            compatibility = legacy.inspect(record["flow"], record["geopath"], legacy.DATA_ROOT, source)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as error:
            record["reasons"].append(f"Pinned seed-42 compatibility audit failed: {error}")
            continue
        record.update(kind="legacy_snapshot", status="ready", reasons=[], seed=42,
                      data_root=compatibility["snapshot"]["prepared_path"],
                      source_compatibility={"mode": legacy.MODE},
                      legacy_compatibility=compatibility,
                      historical_limit=compatibility.get("historical_limit")
                      or compatibility.get("source", {}).get("historical_limit"))
    return records


def make_config(record, source, destination, *, wandb_mode="online", native_provenance=None):
    profile = record["profile"]
    result = {"stage": "distill", "seed": record["seed"],
            "teacher": {"name": "mfm", "checkpoint": record["flow"], "params": {
                "geopath_checkpoint": record["geopath"], "repo_path": str(source)}},
            "data": {"name": "mfm_snapshots", "root": record.get("data_root")},
            "student": {"name": "hclt", "params": {"num_latents": 64, "time_embedding_dim": 64,
                "topology": "learned", "topology_samples": 2048, "time_order": 4}},
            "distillation": {"selection_metric": "teacher_rollout", "steps": 20000, "batch_size": 128,
                "lr": 0.001, "device": "auto", "gradient_clip": 1.0, "log_every": 100,
                "validate_every": 1000, "checkpoint_every": 5000, "validation_population_metrics": False},
            "output": {"dir": str(destination)},
            "evaluation": {"enabled": True, "samples": 0, "batch_size": 128, "seed": 2026,
                "metric_space": "raw", "source_split": "all", "reference_split": "all",
                "solver": "rk4_global" if profile == "st" else "euler_fixed",
                "rollout_origin": "earliest", "ode_substeps": 100, "max_nfe": 50000},
            "wandb": {"project": "flow2pc", "mode": wandb_mode, "group": f"{profile}-mfm-hclt"}}
    if record.get("student_rollout_protocol"):
        result["distillation"]["rollout_protocol"] = record["student_rollout_protocol"]
    if record.get("source_compatibility"):
        result["teacher"]["params"]["source_compatibility"] = record["source_compatibility"]["mode"]
    if record.get("legacy_compatibility"):
        result["teacher"]["params"][f"legacy_{profile}_compatibility"] = record["legacy_compatibility"]
        result["distillation"]["source_initialization"] = "empirical"
    if profile == "gom":
        result["evaluation"]["transport_w2_population_policy"] = "full"
        result["evaluation"]["raw_coordinates_float64"] = True
    if profile == "arch":
        # Match the MMFM Arch student evaluation: full midpoint W1 from t=0.
        result["evaluation"].update(metric_space="raw", samples=0,
                                    source_split="all", reference_split="all",
                                    solver="euler_fixed", ode_substeps=100,
                                    rollout_origin="earliest")
    if record["kind"] == "native":
        if native_provenance is None:
            raise ValueError("Native single-cell configuration requires pinned run provenance")
        result["teacher"]["params"]["native_single_cell_provenance"] = native_provenance
        result["data"] = {"name": record["metadata"]["data_name"],
                          "root": record["data_source"]["local_candidate"]}
        result["distillation"]["source_initialization"] = "empirical"
        result["evaluation"].update(metric_space="teacher", rollout_origin="preceding_observed",
                                    paired_trajectory_from_initial=True)
    return result


def run_relative_path(record, input_root):
    """Keep native teacher folds and seeds distinct in output paths."""
    relative = Path(record["run"]).relative_to(input_root)
    if record["kind"] != "native" or not record.get("profile", "").startswith(("cite", "multi", "eb")):
        return Path(*relative.parts[1:])
    seed, fold = record.get("seed"), record.get("heldout_index")
    if type(seed) is not int or type(fold) is not int:
        raise ValueError("Native single-cell output requires a recorded integer seed and fold")
    return Path(f"fold-{fold}") / f"seed-{seed}" / f"teacher-{relative.name}"


def add_velocity_ode_options(parser):
    parser.add_argument("--mse-only", action="store_true",
                        help="Use method-path velocity MSE for training and observed-row checkpoint selection")
    parser.add_argument("--teacher-ode-velocity", action="store_true",
                        help="CITE5/Multi50 comparison: teacher ODE queries, velocity MSE only, ODE + direct evaluation")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--num-latents", type=int, default=None)
    parser.add_argument("--query-ode-substeps", type=int, default=16)
    parser.add_argument("--folds", nargs="+", type=int)


def velocity_ode_recipe(config, args, profile):
    """Opt-in comparison; leave existing recipes unchanged unless requested."""
    if args.steps is not None:
        config["distillation"]["steps"] = args.steps
    if args.num_latents is not None:
        config["student"]["params"]["num_latents"] = args.num_latents
    if args.mse_only:
        config["distillation"].update(objective="velocity_mse", query_sampler="method_path",
                                      selection_metric="velocity_mse", validation_scope="observed_rows")
        config["distillation"].pop("rollout_protocol", None)
        return config
    if not args.teacher_ode_velocity:
        return config
    if profile not in {"cite5", "multi50"}:
        raise ValueError("The teacher-ODE velocity comparison supports CITE5 and Multi50")
    config["student"]["params"].update(
        num_latents=args.num_latents or 64, time_embedding_dim=64,
        topology="learned", topology_samples=2048, time_order=4)
    config["distillation"].update(
        objective="velocity_mse", query_sampler="teacher_ode",
        query_ode_substeps=args.query_ode_substeps,
        steps=args.steps or 40000, batch_size=128, lr=0.001,
        gradient_clip=1.0, log_every=100, validate_every=1000,
        checkpoint_every=5000, selection_metric="velocity_mse",
        validation_scope="observed_rows", validation_batches=4,
        validation_batch_size=128, validation_population_metrics=False,
        source_initialization="empirical")
    config["evaluation"].update(
        enabled=True, samples=0, batch_size=128, seed=2026,
        metric_space="dataset", source_split="all", reference_split="all",
        solver="rk4", ode_substeps=args.query_ode_substeps,
        rollout_origin="earliest", time_indices=[1],
        paired_trajectory_from_initial=True, max_nfe=50000)
    config["wandb"]["run_name"] = f"{profile}-{config['teacher']['name']}-hclt-velocity-ode"
    return config


def validate_velocity_ode_options(parser, args):
    if (args.steps is not None and args.steps < 1
            or args.num_latents is not None and args.num_latents < 2
            or args.query_ode_substeps < 1):
        parser.error("steps/query-ode-substeps must be positive and num-latents >= 2")
    if args.teacher_ode_velocity and set(args.profiles or []) not in ({"cite5"}, {"multi50"}):
        parser.error("--teacher-ode-velocity requires --profiles cite5 or --profiles multi50")
    if args.mse_only and args.teacher_ode_velocity:
        parser.error("--mse-only and --teacher-ode-velocity are separate query recipes")


def launch(jobs, args):
    pending, running, failed = list(jobs), {}, []
    lock_dir = ROOT / "outputs/.gpu_locks/mfm"
    lock_dir.mkdir(parents=True, exist_ok=True)
    try:
        while pending or running:
            try:
                groups = gpu_process_groups() if any(task["lock"] is not None for task in running.values()) else set()
            except subprocess.TimeoutExpired:
                print("nvidia-smi process query timed out; retrying GPU check", flush=True)
                groups = set()
            for pid, task in list(running.items()):
                process, lock = task["process"], task["lock"]
                code = process.poll()
                if code is not None:
                    if lock is not None:
                        lock.close()
                    del running[pid]
                    if code:
                        failed.append((task["config"], code))
                    print(f"Finished {task['config']}: exit {code}", flush=True)
                elif lock is not None and (task["uuid"], pid) in groups:
                    if task["context_seen"] is None:
                        task["context_seen"] = time.monotonic()
                    if time.monotonic() - task["context_seen"] >= 30:
                        lock.close()
                        task["lock"] = None
            if pending:
                try:
                    available = gpu_inventory()
                except subprocess.TimeoutExpired:
                    print("nvidia-smi inventory timed out; retrying GPU check", flush=True)
                    time.sleep(args.poll_seconds)
                    continue
                selected = [index for index in eligible_gpus(args.gpus, available) if int(index) != 3]
                if not selected:
                    raise ValueError("No eligible GPU after excluding physical GPU 3")
                candidates = gpu_candidates(selected, available, running, workers_per_gpu=args.workers_per_gpu,
                                            min_free_gb=args.min_free_gb, busy=set())
                for index in candidates:
                    if not pending:
                        break
                    uuid = available[index]["uuid"]
                    lock = (lock_dir / (re.sub(r"[^A-Za-z0-9_-]", "_", uuid) + ".launch.lock")).open("a")
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        lock.close()
                        continue
                    try:
                        fresh = gpu_inventory().get(index, {})
                    except subprocess.TimeoutExpired:
                        print(f"nvidia-smi recheck timed out for GPU {index}; retrying later", flush=True)
                        lock.close()
                        continue
                    if (int(index) == 3 or fresh.get("uuid") != uuid
                            or fresh.get("free_mib", 0) < args.min_free_gb * 1024):
                        lock.close()
                        continue
                    config = pending.pop(0)
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, MFM_SELECTED_GPU=uuid)
                    try:
                        process = subprocess.Popen([sys.executable, str(ROOT / "main.py"), "--config", config],
                                                   cwd=ROOT, env=env, start_new_session=True)
                    except BaseException:
                        lock.close()
                        raise
                    running[process.pid] = {"process": process, "lock": lock, "uuid": uuid, "index": index,
                                            "context_seen": None, "config": config}
                    print(f"Started {config} on GPU {index}", flush=True)
            if pending or running:
                time.sleep(args.poll_seconds)
    finally:
        for task in running.values():
            if task["process"].poll() is None:
                os.killpg(task["process"].pid, signal.SIGTERM)
                task["process"].wait()
            if task["lock"] is not None:
                task["lock"].close()
    if failed:
        raise SystemExit(f"Failed jobs: {failed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--source-root", type=Path, default=SOURCE)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/distill/phase 1/mfm",
                        help="Parent directory for per-dataset output directories")
    parser.add_argument("--profiles", nargs="+", help="Only include these dataset profiles")
    parser.add_argument("--seeds", nargs="+", type=int, help="Only include these seeds")
    parser.add_argument("--st-best-per-fold", action="store_true",
                        help="Restrict ST snapshots to the recorded best seed of each fold")
    parser.add_argument("--cell-tracking-full-mask", action="store_true",
                        help="Use the reviewed six-frame full-mask MFM selector for Cell Tracking")
    parser.add_argument("--prepare", action="store_true", help="Write inventory and configs in a new batch directory")
    parser.add_argument("--launch", action="store_true", help="Prepare and launch verified jobs")
    parser.add_argument("--expected-runs", type=int, help="Require exactly this many verified jobs")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online",
                        help="W&B mode for generated configs (default: online)")
    parser.add_argument("--gpus", default="auto")
    parser.add_argument("--min-free-gb", type=float, default=4.0)
    parser.add_argument("--workers-per-gpu", type=int, default=1, help="0 removes the local concurrency cap")
    parser.add_argument("--poll-seconds", type=int, default=20)
    add_velocity_ode_options(parser)
    args = parser.parse_args()
    validate_velocity_ode_options(parser, args)
    if not math.isfinite(args.min_free_gb) or args.min_free_gb <= 0 or args.workers_per_gpu < 0 or args.poll_seconds < 1:
        parser.error("Invalid GPU scheduling options")
    source, root = args.source_root.expanduser().resolve(), args.input.expanduser().resolve()
    if not (source / "mfm").is_dir() or not root.is_dir():
        parser.error("Input directory and MFM source root must exist")
    records = inventory(root, source)
    if args.mse_only:
        records = enable_legacy_mse_pairs(records, source)
    if args.profiles:
        records = [r for r in records if r.get("profile") in args.profiles]
    if args.seeds:
        records = [r for r in records if r.get("seed", r.get("metadata", {}).get("seed_current")) in args.seeds]
    if args.folds:
        records = [r for r in records if r.get("heldout_index", (r.get("heldout_indices") or [None])[0]) in args.folds]
    if args.st_best_per_fold:
        records = [r for r in records if r.get("profile") == "st"
                   and r.get("heldout_indices") in ([1], [2])
                   and r.get("seed") == ST_BEST_SEED_BY_HELDOUT[r["heldout_indices"][0]]]
    if args.cell_tracking_full_mask:
        for record in records:
            if record.get("profile") == "cell_tracking":
                record["student_rollout_protocol"] = "cell_tracking_full_mask"
    if not (args.prepare or args.launch):
        print(json.dumps(records, indent=2, allow_nan=False))
        return
    if args.expected_runs is not None:
        ready = sum(record["status"] == "ready" for record in records)
        if args.expected_runs < 1 or ready != args.expected_runs:
            parser.error(f"Expected {args.expected_runs} verified jobs, found {ready}; inspect the inventory without --prepare/--launch")
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    output_root = args.output_root.expanduser().resolve()
    batches, grouped, jobs, data_hashes = {}, {}, [], {}
    native_source, native_reference_audit = None, None
    for record in records:
        relative = Path(record["run"]).relative_to(root)
        profile = record.get("profile") or relative.parts[0]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", profile):
            raise ValueError(f"Invalid dataset profile: {profile!r}")
        if profile not in batches:
            batch = output_root / profile / batch_id
            batch.mkdir(parents=True, exist_ok=False)
            batches[profile], grouped[profile] = batch, []
        batch = batches[profile]
        grouped[profile].append(record)
        if record["status"] != "ready":
            continue
        run_path = run_relative_path(record, root)
        destination = batch / "runs" / run_path / "hclt"
        path = batch / "configs" / run_path / "hclt.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        provenance = None
        if record["kind"] == "native":
            data_path = Path(record["data_source"]["local_candidate"]).resolve()
            if str(data_path) not in data_hashes:
                print(f"Hashing authorized single-cell input: {data_path}", flush=True)
                data_hashes[str(data_path)] = sha(data_path)
            if native_source is None:
                from flow2pc.distill.runner import (
                    NATIVE_SINGLE_CELL_RUNTIME_FILES,
                    audit_reference_source,
                )

                native_reference_audit = audit_reference_source(record.get("training_source_revision"), source)
                native_source = source_identity(source)
                native_source["runtime_files"] = {
                    name: sha(ROOT / name) for name in NATIVE_SINGLE_CELL_RUNTIME_FILES}
            provenance = {"format": "mfm_native_single_cell_v1",
                "family": record["metadata"]["data_name"], "dim": record["metadata"]["dim"],
                "seed": record["seed"], "heldout_index": record["heldout_index"],
                "teacher_settings": {key: record["metadata"].get(key) for key in ("whiten", "sigma", "gamma_current")},
                "flow_sha256": sha(Path(record["flow"])), "geopath_sha256": sha(Path(record["geopath"])),
                "data_path": str(data_path), "data_sha256": data_hashes[str(data_path)],
                "historical_data_identity": "unverified; original data hash not present in inspected run metadata",
                "teacher_source_revision": record.get("training_source_revision"),
                "reference_source_audit": native_reference_audit,
                "historical_source_identity": "unverified; native checkpoint has no saved source-file hashes",
                "current_source": native_source}
            record["native_single_cell_provenance"] = provenance
        config = make_config(record, source, destination, wandb_mode=args.wandb_mode,
                             native_provenance=provenance)
        path.write_text(yaml.safe_dump(velocity_ode_recipe(config, args, profile), sort_keys=False))
        record["config"] = str(path)
        jobs.append(str(path))
    for profile, batch in batches.items():
        (batch / "inventory.json").write_text(json.dumps(grouped[profile], indent=2, allow_nan=False) + "\n")
        print(f"{profile} inventory: {batch / 'inventory.json'}", flush=True)
    print(f"Prepared {len(jobs)} jobs; {len(records) - len(jobs)} blocked.", flush=True)
    if args.expected_runs is not None and len(jobs) != args.expected_runs:
        raise SystemExit(f"Expected {args.expected_runs} prepared jobs, found {len(jobs)}; refusing launch")
    if args.launch:
        if not jobs:
            raise SystemExit("No verified jobs to launch; inspect the inventory files for blocking reasons")
        launch(jobs, args)


if __name__ == "__main__":
    main()
