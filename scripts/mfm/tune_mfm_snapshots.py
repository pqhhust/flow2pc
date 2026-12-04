#!/usr/bin/env python3
"""Tune MFM snapshots; EB PCA-5 uses the native three-fold protocol."""

import argparse
import csv
import fcntl
import json
import math
import os
import re
import signal
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

import yaml

from tune_mfm_knot import TRIALS, write_summary
from run_mfm_data import eligible_gpus, gpu_inventory

ROOT = Path(__file__).resolve().parents[2]
PROFILES = ("st", "beijing", "cell_tracking", "gom", "eb_pca5", "eb_pca50", "eb_phate2")
NATIVE_EB = "eb_pca5"
# Optional native settings supplied by an EB-specific sweep entry point.
EB_NATIVE_OVERRIDES = {}
# Optional per-trial native settings for snapshot-specific sweeps.
SNAPSHOT_NATIVE_OVERRIDES = {}
sys.path.insert(0, str(ROOT / "src"))


def busy_gpu_uuids():
    """Treat GPUs with visible compute processes as busy, regardless of utilization."""
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=10,
    )
    busy = set()
    for line in result.stdout.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 2 or not fields[0] or not fields[1].isdigit():
            raise ValueError(f"Unexpected nvidia-smi compute process row: {line!r}")
        busy.add(fields[0])
    return busy


def check_tracking_full_mask(run_dir):
    """Require the post-training six-frame diagnostic before ranking a trial."""
    status = json.loads((run_dir / "eval/status.json").read_text())
    report = json.loads((run_dir / "eval/cell_tracking_full_mask.json").read_text())
    pair = json.loads((run_dir / "teacher_pair.json").read_text())
    rows = report.get("per_frame", [])
    frames = [0, 24, 49, 74, 99, 114]
    valid_rows = (len(rows) == len(frames) and all(
        type(row.get("w1")) in (int, float) and math.isfinite(row["w1"])
        and type(row.get("prediction_count")) is int and row["prediction_count"] == report.get("source_count")
        and type(row.get("reference_count")) is int and row["reference_count"] > 0
        for row in rows))
    if (status.get("status") != "complete" or report.get("format") != "mfm_cell_tracking_full_mask_v1"
            or report.get("snapshot_identity") != pair["binding"]["snapshot_identity"]
            or report.get("flow_sha256") != pair["files"]["flow"]["sha256"]
            or report.get("frame_indices") != frames or report.get("scored_indices") != frames[1:]
            or [row.get("index") for row in rows] != frames or not valid_rows
            or type(report.get("mean_w1")) not in (int, float) or not math.isfinite(report["mean_w1"])
            or not math.isclose(report["mean_w1"], sum(row["w1"] for row in rows[1:]) / 5, rel_tol=1e-9, abs_tol=1e-9)):
        raise ValueError("Missing, failed or incompatible six-frame full-mask evaluation")
    return report


def evaluate(run_dir, device, steps):
    import numpy as np
    import torch
    from flow2pc.data.mfm_snapshots import load
    from flow2pc.evaluation.ode import emd
    from flow2pc.evaluation.mfm_datasets import plot_gom_trajectories
    from flow2pc.pretrain.models.mfm.snapshots import load_teacher

    binding = json.loads((run_dir / "teacher_pair.json").read_text())["binding"]
    config = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
    teacher = load_teacher({
        "checkpoint_path": str(run_dir / "checkpoints/flow.pt"),
        "geopath_checkpoint": str(run_dir / "checkpoints/geopath.pt"),
        "repo_path": config["model"]["params"]["source_root"],
    }, device)
    data = load({"data_dir": binding["prepared_path"]},
                {"teacher_metadata": {"snapshot_identity": binding["snapshot_identity"]}})
    if binding["profile"] == "gom":
        plot_gom_trajectories(teacher, data, binding["model_times"], run_dir, device, steps)
        return evaluate_gom_w2(teacher, data, binding, device, steps)
    state = data.validation_marginals[0].to(device)
    mean = torch.as_tensor(data.normalization["mean"], dtype=torch.float64)
    scale = torch.as_tensor(data.normalization["scale"], dtype=torch.float64)
    points = []
    order = 2 if binding["profile"] == "beijing" else 1
    metric_key = f"w{order}"
    times = binding["model_times"]
    with torch.no_grad():
        for index, (left, right) in enumerate(zip(times[:-1], times[1:]), start=1):
            dt = (right - left) / steps
            for step in range(steps):
                state = state + dt * teacher.velocity(state, left + step * dt)
                if not torch.isfinite(state).all():
                    raise FloatingPointError(f"Nonfinite rollout at time index {index}")
            if index in data.heldout_indices:
                continue
            predicted = state.cpu().double() * scale + mean
            target = data.validation_marginals[index].double() * scale + mean
            points.append({"index": index, "model_time": right,
                           metric_key: emd(target, predicted, order=order)})
    if not points:
        raise ValueError("No observed validation marginals to score")
    return {
        "metric": f"uniform_mass_euclidean_w{order}",
        "scope": "validation rows at observed times; not independent test or temporal holdout",
        "coordinate_space": "original units after reversing saved normalization",
        "source_count": len(data.validation_marginals[0]),
        "steps_per_interval": steps,
        "snapshot_identity": binding["snapshot_identity"],
        "effective_batch_size": binding["effective_batch_size"],
        f"mean_{metric_key}": float(np.mean([point[metric_key] for point in points])),
        f"final_{metric_key}": points[-1][metric_key],
        "per_time": points,
    }


def evaluate_gom_w2(teacher, data, binding, device, steps):
    """Rank on observed validation rows; report temporal holdouts separately."""
    import numpy as np
    import torch
    from flow2pc.evaluation.ode import emd

    times = binding["model_times"]
    mean = torch.as_tensor(data.normalization["mean"], dtype=torch.float64)
    scale = torch.as_tensor(data.normalization["scale"], dtype=torch.float64)

    def advance(state, left, right):
        dt = (right - left) / steps
        for step in range(steps):
            state = state + dt * teacher.velocity(state, left + step * dt)
            if not torch.isfinite(state).all():
                raise FloatingPointError("Nonfinite GoM W2 rollout")
        return state

    def distance(target, prediction):
        return emd(target.cpu().double() * scale + mean,
                   prediction.cpu().double() * scale + mean, order=2)

    rest, holdouts = [], []
    with torch.no_grad():
        state = data.validation_marginals[0].to(device)
        for index, (left, right) in enumerate(zip(times[:-1], times[1:], strict=True), start=1):
            state = advance(state, left, right)
            if index not in data.heldout_indices:
                rest.append({"index": index, "model_time": right,
                             "w2": distance(data.validation_marginals[index], state)})
        state = data.marginals[0].to(device)
        for index, (left, right) in enumerate(zip(times[:-1], times[1:], strict=True), start=1):
            state = advance(state, left, right)
            if index in data.heldout_indices:
                holdouts.append({"index": index, "model_time": right, "source_index": 0,
                                 "w2": distance(data.test_marginals[index], state)})
    if not rest or not holdouts:
        raise ValueError("GoM requires observed validation and held-out times")
    return {
        "metric": "uniform_mass_euclidean_w2",
        "coordinate_space": "original units after reversing saved normalization",
        "selection_scope": "validation rows at observed times; excludes initial time and temporal holdouts",
        "holdout_scope": "full heldout marginal, continuous rollout from full initial marginal; diagnostic only",
        "steps_per_interval": steps,
        "snapshot_identity": binding["snapshot_identity"],
        "effective_batch_size": binding["effective_batch_size"],
        "validation_source_count": len(data.validation_marginals[0]),
        "mean_w2": float(np.mean([point["w2"] for point in rest])),
        "final_w2": rest[-1]["w2"],
        "holdout_mean_w2": float(np.mean([point["w2"] for point in holdouts])),
        "rest_per_time": rest,
        "holdout_per_time": holdouts,
    }


def write_gom_summary(sweep, results):
    results.sort(key=lambda row: row["mean_w2"])
    (sweep / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    fields = ["trial", "sigma", "gamma_current", "patience", "mean_w2", "final_w2",
              "holdout_mean_w2", *(f"holdout_{i}_w2" for i in (1, 3, 5, 7)),
              *(f"rest_{i}_w2" for i in (2, 4, 6, 8)), "effective_batch_size", "run_dir"]
    with (sweep / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", nargs="*", metavar="PROFILE")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--st-heldout-index", type=int, choices=(1, 2), default=1)
    parser.add_argument("--gpus", default="auto", help="auto or comma-separated physical GPU indices/UUIDs")
    parser.add_argument("--min-free-gb", type=float, default=4.0)
    parser.add_argument("--require-idle", action="store_true",
                        help="Only schedule GPUs without visible compute processes")
    parser.add_argument("--poll-seconds", type=int, default=20)
    parser.add_argument("--steps", type=int, default=100, help="Euler steps per interval for snapshot validation; native EB uses its fixed 100 test steps")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/pretrain/mfm")
    parser.add_argument("--trial", nargs="+", choices=[trial[0] for trial in TRIALS])
    parser.add_argument("--profile-trials", action="append", default=[], metavar="PROFILE=TRIAL,TRIAL",
                        help="Select trials separately per profile; specify once per profile")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--evaluate-only", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--native-only", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if 'cell_tracking' in args.profiles and args.seed != 42:
        parser.error('cell_tracking uses the recorded ALI ten-point snapshot for seed 42 only')
    if args.steps < 1 or args.epochs < 1 or not 0 <= args.seed < 2**32 or not 0 < args.min_free_gb < float("inf") or args.poll_seconds < 1:
        parser.error("steps and epochs must be positive; seed must be in [0, 2**32)")
    if args.native_only:
        from flow2pc.pretrain.models.mfm.trainer import prepare, run

        config = yaml.safe_load(args.native_only.read_text())
        resolved = prepare(config)
        group_index = resolved["command"].index("--wandb_group") + 1
        resolved["command"][group_index] = "eb_pca5-mfm"
        run(resolved)
        return
    if args.evaluate_only:
        run_dir = args.evaluate_only.resolve()
        report = evaluate(run_dir, "cuda:0", args.steps)
        filename = "validation_rollout_w2.json" if report["metric"] == "uniform_mass_euclidean_w2" else "validation_rollout_w1.json"
        (run_dir / filename).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return
    if not args.profiles:
        parser.error("Provide at least one dataset profile")
    if invalid := set(args.profiles) - set(PROFILES):
        parser.error(f"Unknown profiles: {', '.join(sorted(invalid))}; choose from {', '.join(PROFILES)}")
    if len(set(args.profiles)) != len(args.profiles):
        parser.error("Profiles must be unique")
    if args.trial and args.profile_trials:
        parser.error("--trial and --profile-trials cannot be combined")
    selections = {}
    trial_names = {trial[0] for trial in TRIALS}
    for selection in args.profile_trials:
        profile, separator, names = selection.partition("=")
        selected = names.split(",")
        if not separator or profile not in args.profiles or profile in selections or not set(selected) <= trial_names:
            parser.error(f"Invalid or duplicate profile trial selection: {selection}")
        selections[profile] = set(selected)
    if selections and set(selections) != set(args.profiles):
        parser.error("--profile-trials must specify every requested profile")
    chosen_by_profile = {
        profile: [trial for trial in TRIALS if trial[0] in selections[profile]] if selections
        else [trial for trial in TRIALS if not args.trial or trial[0] in args.trial]
        for profile in args.profiles
    }
    data_root = args.data_root.expanduser().resolve()
    st_root = data_root / ("ali_protocol" if args.st_heldout_index == 1 else "ali_protocol_st_holdout_t4")
    jobs, results, sweeps = [], {}, {}
    for profile in args.profiles:
        if profile == NATIVE_EB:
            source = data_root / "single_cell/ebdata_v3.h5ad"
            if not source.is_file():
                parser.error(f"Missing native EB input: {source}")
            for name, sigma, gamma, patience in chosen_by_profile[profile]:
                print(f"{profile} seed={args.seed} {name}: native folds [1, 2, 3], sigma={sigma}, gamma={gamma}, patience={patience}, overrides={EB_NATIVE_OVERRIDES.get(name, {})}", flush=True)
            continue
        if profile == "st":
            for name, sigma, gamma, patience in chosen_by_profile[profile]:
                print(f"st seed={args.seed} {name}: sigma={sigma}, gamma={gamma}, patience={patience}; rank heldout EMD", flush=True)
            continue
        profile_root = ROOT / 'data/cell_tracking_ali10' if profile == 'cell_tracking' else data_root
        path = profile_root / profile / f"seed{args.seed}" / "manifest.json"
        if not path.is_file():
            if profile == 'cell_tracking':
                parser.error(f'Missing {path}; prepare it with scripts/mfm/prepare_cell_tracking_ali_subset.py and the ALI manifest')
            parser.error(f"Missing {path}; prepare it with: python -m flow2pc.data.prepare_mfm {profile} --seed {args.seed} --data-root {data_root}")
        manifest = json.loads(path.read_text())
        if manifest.get("profile") != profile or manifest.get("split_seed") != args.seed:
            parser.error(f"Prepared snapshot profile/seed mismatch: {path}")
        if profile == 'cell_tracking' and manifest.get('split_protocol') != 'cell_tracking_ali_subset_v1':
            parser.error(f'Expected ALI ten-point snapshot: {path}')
        for name, sigma, gamma, patience in chosen_by_profile[profile]:
            print(f"{profile} seed={args.seed} {name}: sigma={sigma}, gamma={gamma}, patience={patience}, overrides={SNAPSHOT_NATIVE_OVERRIDES.get(name, {})}", flush=True)
    if args.dry_run:
        return

    if "st" in args.profiles:
        from flow2pc.data.mfm_snapshots import prepare_dataset
        template = yaml.safe_load((ROOT / "configs/pretrain/mfm/mfm_st.yaml").read_text())
        prepare_dataset("st", st_root, args.seed,
                        ROOT / "src/flow2pc/pretrain/models/mfm/_source",
                        st_native_root=template["data"]["params"]["st_native_root"],
                        st_heldout_index=args.st_heldout_index)

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    for profile in args.profiles:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        sweep_name = 'cell_tracking' if profile == 'cell_tracking' else f'{profile}_tuning'
        sweep = args.output_root.expanduser().resolve() / sweep_name / f"{stamp}-{uuid4().hex[:8]}"
        config_dir = sweep / "configs"
        config_dir.mkdir(parents=True, exist_ok=False)
        config_root = ROOT / "configs/pretrain/mfm"
        template_path = config_root / f'mfm_{profile}.yaml'
        template = yaml.safe_load(template_path.read_text())
        results[profile] = []
        sweeps[profile] = sweep
        print(f"Sweep output: {sweep}", flush=True)
        for name, sigma, gamma, patience in chosen_by_profile[profile]:
            if profile == NATIVE_EB:
                native_template = template["model"]["params"]["native"]
                for fold in (1, 2, 3):
                    native = dict(native_template, t_exclude=[fold], gammas=[gamma], seeds=[args.seed],
                                  sigma=sigma, patience=patience, patience_geopath=patience,
                                  epochs=args.epochs,
                                  # Keep the original tuning baseline independent of
                                  # the paper-settings native pretraining recipe.
                                  hidden_dims_geopath=[64, 64, 64],
                                  hidden_dims_flow=[64, 64, 64],
                                  geopath_optimizer="adam", flow_optimizer="adamw",
                                  geopath_lr=0.0001, flow_lr=0.001, batch_size=128)
                    native.update(EB_NATIVE_OVERRIDES.get(name, {}))
                    native_path = config_dir / f"{name}_t{fold}_native.yaml"
                    native_path.write_text(yaml.safe_dump(native, sort_keys=False))
                    config = yaml.safe_load(yaml.safe_dump(template))
                    run_dir = sweep / name / f"t{fold}"
                    config["seed"] = args.seed
                    config["model"]["params"]["config_path"] = str(native_path)
                    config["model"]["params"].pop("native", None)
                    config["data"]["root"] = str(data_root / "single_cell")
                    config["output"]["dir"] = str(run_dir)
                    config_path = config_dir / f"{name}_t{fold}.yaml"
                    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
                    jobs.append(dict(profile=profile, name=name, sigma=sigma, gamma=gamma,
                                     patience=patience, fold=fold, run_dir=run_dir, config_path=config_path,
                                     log_path=config_dir / f"{name}_t{fold}.log"))
                continue
            config = yaml.safe_load(yaml.safe_dump(template))
            run_dir = sweep / name
            config["seed"] = args.seed
            profile_root = ROOT / 'data/cell_tracking_ali10' if profile == 'cell_tracking' else (st_root if profile == 'st' else data_root)
            config["data"]["root"] = str(profile_root / profile / f"seed{args.seed}")
            if profile == "st":
                config["data"]["params"]["st_heldout_index"] = args.st_heldout_index
            native = config["model"]["params"]["native"]
            native["sigma"], native["gamma_current"] = sigma, gamma
            native.update(SNAPSHOT_NATIVE_OVERRIDES.get(name, {}))
            config["model"]["params"]["source_root"] = str(ROOT / "src/flow2pc/pretrain/models/mfm/_source")
            config["training"].update(device="cuda:0", epochs=args.epochs,
                                      patience_geopath=patience, patience_flow=patience)
            config["output"]["dir"] = str(run_dir)
            config["wandb"].update(mode=args.wandb, group=f"{profile}-mfm",
                                   run_name=f"{profile}-tune-{name}-{stamp}")
            config_path = config_dir / f"{name}.yaml"
            config_path.write_text(yaml.safe_dump(config, sort_keys=False))
            jobs.append(dict(profile=profile, name=name, sigma=sigma, gamma=gamma,
                             patience=patience, run_dir=run_dir, config_path=config_path))

    lock_dir = ROOT / "outputs/.gpu_locks/mfm"
    lock_dir.mkdir(parents=True, exist_ok=True)
    running, failed = {}, []
    last_wait_notice = 0.0
    try:
        while jobs or running:
            for index, task in list(running.items()):
                code = task["process"].poll()
                if code is None:
                    continue
                job = task["job"]
                if code == 0 and task["stage"] == "train" and job["profile"] == "cell_tracking":
                    try:
                        check_tracking_full_mask(job["run_dir"])
                    except (OSError, ValueError, KeyError, TypeError) as error:
                        task["lock"].close()
                        del running[index]
                        failed.append((job["profile"], job["name"], f"full-mask evaluation: {error}", 1))
                        print(f"Failed {failed[-1]}", flush=True)
                        continue
                if code == 0 and task["stage"] == "train" and job["profile"] not in (NATIVE_EB, "st"):
                    command = [sys.executable, str(Path(__file__).resolve()), "--evaluate-only",
                               str(job["run_dir"]), "--steps", str(args.steps)]
                    task["process"] = subprocess.Popen(command, cwd=ROOT, env=task["env"], start_new_session=True)
                    task["stage"] = "evaluation"
                    print(f"Evaluating {job['profile']} {job['name']} on GPU {index}", flush=True)
                    continue
                task["lock"].close()
                del running[index]
                if task.get("log"):
                    task["log"].close()
                if code:
                    failed.append((job["profile"], job["name"], task["stage"], code))
                    print(f"Failed {failed[-1]}", flush=True)
                    continue
                if job["profile"] == NATIVE_EB:
                    log = job["log_path"].read_text(errors="replace")
                    log = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", log)
                    matches = re.findall(r"^\s*test_EMD\s+([-+0-9.eE]+)\s*$", log, re.MULTILINE)
                    if len(matches) != 1 or not math.isfinite(float(matches[0])):
                        failed.append((job["profile"], job["name"], f"fold {job['fold']}: missing or invalid test_EMD in {job['log_path']}", 1))
                        print(f"Failed {failed[-1]}", flush=True)
                        continue
                    score = float(matches[0])
                    fold_result = {"fold": job["fold"], "test_EMD": score, "run_dir": str(job["run_dir"])}
                    job["run_dir"].mkdir(parents=True, exist_ok=True)
                    (job["run_dir"] / "tuning_result.json").write_text(json.dumps(fold_result, indent=2) + "\n")
                    results[job["profile"]].append({**fold_result, "trial": job["name"], "sigma": job["sigma"],
                                                    "gamma_current": job["gamma"], "patience": job["patience"]})
                    completed = results[job["profile"]]
                    rows = []
                    for trial in chosen_by_profile[job["profile"]]:
                        folds = sorted((entry for entry in completed if entry["trial"] == trial[0]), key=lambda entry: entry["fold"])
                        if [entry["fold"] for entry in folds] != [1, 2, 3]:
                            continue
                        rows.append({"trial": trial[0], "sigma": trial[1], "gamma_current": trial[2],
                                     "patience": trial[3], "test_EMD_t1": folds[0]["test_EMD"],
                                     "test_EMD_t2": folds[1]["test_EMD"], "test_EMD_t3": folds[2]["test_EMD"],
                                     "mean_test_EMD": sum(entry["test_EMD"] for entry in folds) / 3,
                                     "run_dir": str(sweeps[job["profile"]] / trial[0])})
                        if EB_NATIVE_OVERRIDES:
                            rows[-1]["native_overrides"] = json.dumps(EB_NATIVE_OVERRIDES.get(trial[0], {}), sort_keys=True)
                    rows.sort(key=lambda row: row["mean_test_EMD"])
                    sweep = sweeps[job["profile"]]
                    (sweep / "summary.json").write_text(json.dumps({"metric": "native test_EMD, mean over temporal holdouts 1, 2, 3", "selection_note": "Holdouts are used for tuning, not an independent test", "results": rows}, indent=2, allow_nan=False) + "\n")
                    if rows:
                        with (sweep / "summary.csv").open("w", newline="") as handle:
                            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                            writer.writeheader()
                            writer.writerows(rows)
                    print(f"Finished {job['profile']} {job['name']} fold {job['fold']}: native test_EMD={score:.6f}", flush=True)
                    continue
                if job["profile"] == "st":
                    try:
                        report = json.loads((job["run_dir"] / "eval/metrics.json").read_text())
                        status = json.loads((job["run_dir"] / "eval/status.json").read_text())
                        score = report["teacher_heldout_emd"]
                        if status["status"] != "complete" or not isinstance(score, (int, float)) or not math.isfinite(score):
                            raise ValueError("invalid or incomplete heldout EMD")
                    except (OSError, ValueError, KeyError, TypeError) as error:
                        failed.append(("st", job["name"], f"evaluation: {error}", 1))
                        print(f"Failed {failed[-1]}", flush=True)
                        continue
                    row = {"trial": job["name"], "sigma": job["sigma"],
                           "gamma_current": job["gamma"], "patience": job["patience"],
                           "heldout_emd": score, "run_dir": str(job["run_dir"])}
                    results["st"].append(row)
                    rows = sorted(results["st"], key=lambda item: item["heldout_emd"])
                    sweep = sweeps["st"]
                    (sweep / "summary.json").write_text(json.dumps({
                        "metric": "teacher_heldout_emd", "selection_note": "Heldout time used for tuning; not an independent test",
                        "results": rows}, indent=2, allow_nan=False) + "\n")
                    with (sweep / "summary.csv").open("w", newline="") as handle:
                        writer = csv.DictWriter(handle, fieldnames=list(row))
                        writer.writeheader()
                        writer.writerows(rows)
                    print(f"Finished st {job['name']}: heldout EMD={score:.6f}", flush=True)
                    continue
                if job["profile"] == "gom":
                    report = json.loads((job["run_dir"] / "validation_rollout_w2.json").read_text())
                    row = {"trial": job["name"], "sigma": job["sigma"], "gamma_current": job["gamma"],
                           "patience": job["patience"], "mean_w2": report["mean_w2"],
                           "final_w2": report["final_w2"], "holdout_mean_w2": report["holdout_mean_w2"],
                           "effective_batch_size": report["effective_batch_size"], "run_dir": str(job["run_dir"])}
                    row.update({f"holdout_{p['index']}_w2": p["w2"] for p in report["holdout_per_time"]})
                    row.update({f"rest_{p['index']}_w2": p["w2"] for p in report["rest_per_time"]})
                    results[job["profile"]].append(row)
                    write_gom_summary(sweeps[job["profile"]], results[job["profile"]])
                    print(f"Finished gom {job['name']}: validation W2={report['mean_w2']:.6f}; "
                          f"holdout mean W2={report['holdout_mean_w2']:.6f}", flush=True)
                    for group, key in (("holdout", "holdout_per_time"), ("rest", "rest_per_time")):
                        print(f"  {group}: " + ", ".join(f"{p['index']}={p['w2']:.6f}" for p in report[key]), flush=True)
                    continue
                metric_key = "w2" if job["profile"] == "beijing" else "w1"
                report = json.loads((job["run_dir"] / f"validation_rollout_{metric_key}.json").read_text())
                row = {"trial": job["name"], "sigma": job["sigma"],
                    "gamma_current": job["gamma"], "patience": job["patience"],
                    f"mean_{metric_key}": report[f"mean_{metric_key}"], f"final_{metric_key}": report[f"final_{metric_key}"],
                    "effective_batch_size": report["effective_batch_size"], "run_dir": str(job["run_dir"])}
                if job["profile"] == "cell_tracking":
                    full = check_tracking_full_mask(job["run_dir"])
                    row["full_mask_mean_w1"] = full["mean_w1"]
                    row.update({f"full_mask_w1_frame_{point['index']}": point["w1"]
                                for point in full["per_frame"]})
                if job["profile"] == "beijing":
                    row["rest_mean_w2"] = report["mean_w2"]
                    row.update({f"rest_{point['index']}_w2": point["w2"] for point in report["per_time"]})
                if SNAPSHOT_NATIVE_OVERRIDES:
                    row.update(SNAPSHOT_NATIVE_OVERRIDES.get(job["name"], {}))
                results[job["profile"]].append(row)
                if SNAPSHOT_NATIVE_OVERRIDES or metric_key == "w2" or job["profile"] == "cell_tracking":
                    rows = sorted(results[job["profile"]], key=lambda value: value[f"mean_{metric_key}"])
                    sweep = sweeps[job["profile"]]
                    (sweep / "summary.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
                    fields = list(dict.fromkeys(key for item in rows for key in item))
                    with (sweep / "summary.csv").open("w", newline="") as handle:
                        writer = csv.DictWriter(handle, fieldnames=fields)
                        writer.writeheader()
                        writer.writerows(rows)
                else:
                    write_summary(sweeps[job["profile"]], results[job["profile"]])
                print(f"Finished {job['profile']} {job['name']}: mean {metric_key.upper()}={report[f'mean_{metric_key}']:.6f}", flush=True)
            if jobs and not failed:
                inventory = gpu_inventory()
                busy = busy_gpu_uuids() if args.require_idle else set()
                for index in sorted(eligible_gpus(args.gpus, inventory),
                                    key=lambda key: inventory[key]["free_mib"], reverse=True):
                    if (not jobs or index in running or inventory[index]["free_mib"] < args.min_free_gb * 1024
                            or inventory[index]["uuid"] in busy):
                        continue
                    uuid = inventory[index]["uuid"]
                    lock = (lock_dir / (re.sub(r"[^A-Za-z0-9_-]", "_", uuid) + ".lock")).open("a")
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
                    job = jobs.pop(0)
                    job_env = dict(env, CUDA_VISIBLE_DEVICES=uuid, MFM_SELECTED_GPU=uuid)
                    log_file = None
                    if job["profile"] == NATIVE_EB:
                        job_env["WANDB_MODE"] = args.wandb
                        log_file = job["log_path"].open("w")
                    entry = ROOT / ('scripts/mfm/train_cell_tracking.py' if job['profile'] == 'cell_tracking' else 'main.py')
                    command = ([sys.executable, str(Path(__file__).resolve()), "--native-only", str(job["config_path"])]
                               if log_file else [sys.executable, str(entry), "--config", str(job["config_path"])])
                    try:
                        process = subprocess.Popen(command,
                                                   cwd=ROOT, env=job_env, start_new_session=True,
                                                   stdout=log_file, stderr=subprocess.STDOUT if log_file else None)
                    except BaseException:
                        if log_file:
                            log_file.close()
                        lock.close()
                        raise
                    running[index] = dict(process=process, lock=lock, job=job, env=job_env, stage="train", log=log_file)
                    print(f"Started {job['profile']} {job['name']} fold={job.get('fold', '-')} on GPU {index} ({uuid})", flush=True)
            if failed and not running:
                break
            if jobs or running:
                if jobs and not running and time.monotonic() - last_wait_notice >= 60:
                    idle = " and no visible compute processes" if args.require_idle else ""
                    print(f"Waiting for a GPU with {args.min_free_gb:g} GiB free{idle}; {len(jobs)} trials pending", flush=True)
                    last_wait_notice = time.monotonic()
                time.sleep(args.poll_seconds)
    finally:
        for task in running.values():
            process = task["process"]
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait()
            task["lock"].close()
            if task.get("log"):
                task["log"].close()
    if failed:
        raise SystemExit(f"Failed trials: {failed}; {len(jobs)} jobs not started")
    for sweep in sweeps.values():
        print(f"Ranked summary: {sweep / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
