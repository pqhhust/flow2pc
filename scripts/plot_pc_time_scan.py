#!/usr/bin/env python3
"""Frozen velocity-only ST diagnostic at arbitrary times; GPU 1 only.

Writes population overlays and W1 curves without training or altering checkpoints.
--dry-run inspects metadata only: no Torch, CUDA, inference, or output writes.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.dont_write_bytecode = True

from flow2pc.utils.gpu_budget import PHYSICAL_GPU  # noqa: E402


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("alicfm", "otpfm"), default="alicfm")
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--time-points", type=int, default=11,
                        help="Uniform times including 0 and 1; original observation times are also included")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--student-ode", action="store_true",
                        help="Also compare student ODE from the same empirical source; slower")
    parser.add_argument("--mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 20 <= args.samples <= 2048 or not 2 <= args.time_points <= 101:
        parser.error("Use 20..2048 samples and 2..101 uniform time points")
    if not 1 <= args.batch_size <= 128 or not 0 <= args.seed < 2**31:
        parser.error("Use batch size 1..128 and a nonnegative 31-bit seed")
    args.output_dir = (args.output_dir or Path(
        "/data/lthung/flow2pc/diagnostics/velocity-only-time-scan-v2-gpu1"
    ) / args.method / "st").resolve()
    return args


def plan(args):
    import yaml

    catalog = ROOT / "configs/selected_students_velocity_only.yaml"
    entry = yaml.safe_load(catalog.read_text())["students"][args.method]["st"]
    checkpoint = Path(entry["checkpoint"])
    run = checkpoint.parents[1]
    manifest = json.loads((run / "manifest.json").read_text())
    status = json.loads((run / "status.json").read_text())
    if manifest["objective"] != "teacher_velocity_MSE_only":
        raise ValueError("This diagnostic requires the selected pure velocity-only student")
    if status["status"] != "complete" or status["best_step"] != entry["checkpoint_step"]:
        raise ValueError("Selected checkpoint and completed run disagree")
    if digest(checkpoint) != entry["checkpoint_sha256"]:
        raise ValueError("Selected student checkpoint hash changed")
    if manifest["teacher_sha256"] != entry["teacher_sha256"]:
        raise ValueError("Student catalog and teacher binding disagree")
    original = manifest["dataset"]["model_times"]
    if manifest["dataset"]["dim"] != 2 or original[0] != 0 or original[-1] != 1:
        raise ValueError("This plot requires the existing 2D ST profile on model time [0,1]")
    times = sorted({round(i / (args.time_points - 1), 12)
                    for i in range(args.time_points)} | set(original))
    inputs = [run, Path(entry["teacher_checkpoint"]).parents[1]]
    if any(args.output_dir == p or args.output_dir.is_relative_to(p) for p in inputs):
        raise ValueError("Diagnostic output must be outside the frozen model runs")
    return entry, manifest, {
        "method": args.method, "dataset": "st", "objective": manifest["objective"],
        "student_checkpoint": str(checkpoint), "student_sha256": entry["checkpoint_sha256"],
        "teacher_checkpoint": entry["teacher_checkpoint"], "teacher_sha256": entry["teacher_sha256"],
        "checkpoint_step": entry["checkpoint_step"], "samples": args.samples,
        "model_times": times, "original_observation_model_times": original,
        "source_split": "all", "reference_split": "all_at_observed_times_only",
        "metric": "full-dimensional W1 in raw ST coordinates",
        "rollout_origin": "earliest empirical population; frozen teacher ODE reference",
        "solver": "dopri5", "tolerance": 1e-5, "max_nfe": 10000,
        "student_ode": args.student_ode, "seed": args.seed,
        "physical_gpu": PHYSICAL_GPU, "combined_project_budget_bytes": 16 * 10**9,
        "worker_allocator_limit_bytes": 2 * 10**9,
        "output_dir": str(args.output_dir), "script_sha256": digest(__file__),
        "interpretation": "teacher-relative diagnostic at intermediate times; no interpolated real observations; not a replacement benchmark",
    }


def project_vram(uuid, worker_pid=None):
    """Count this worker and other visible processes belonging to this repo/user."""
    report = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
        "--format=csv,noheader,nounits",
    ], text=True, timeout=10)
    total = 0
    for row in csv.reader(report.splitlines()):
        if len(row) != 3 or row[0].strip() != uuid:
            continue
        pid = int(row[1].strip())
        proc = Path("/proc") / str(pid)
        belongs = pid == worker_pid
        try:
            if proc.stat().st_uid == os.getuid():
                cwd = (proc / "cwd").resolve()
                command = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
                belongs = belongs or cwd == ROOT or cwd.is_relative_to(ROOT) or str(ROOT) in command
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
        if belongs:
            used = row[2].strip()
            if not used.isdigit():
                raise ValueError("Cannot measure project worker VRAM")
            total += int(used) * 2**20
    return total


def controller(args, spec):
    info = subprocess.check_output([
        "nvidia-smi", f"--id={PHYSICAL_GPU}", "--query-gpu=uuid,memory.free",
        "--format=csv,noheader,nounits",
    ], text=True, timeout=10).strip().split(",")
    uuid, free_mib = info[0].strip(), int(info[1].strip())
    if free_mib * 2**20 < 4 * 10**9 or project_vram(uuid) > 12 * 10**9:
        raise ValueError(f"GPU {PHYSICAL_GPU} lacks the reserved 4 GB headroom within the project's 16 GB budget; retry later")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "PYTHONUNBUFFERED": "1",
           "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
           "FLOW2PC_BUDGET_GPU_UUID": uuid,
           "FLOW2PC_CUDA_MEMORY_LIMIT_BYTES": str(2 * 10**9),
           "FLOW2PC_CUDA_TOTAL_BUDGET_BYTES": str(16 * 10**9)}
    log = args.output_dir / "worker.log"
    print(f"GPU {PHYSICAL_GPU} only; {len(spec['model_times'])} times; log: {log}", flush=True)
    peak = 0
    with log.open("w") as handle:
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                  *sys.argv[1:], "--worker"], cwd=ROOT, env=env,
                                 stdout=handle, stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                peak = max(peak, project_vram(uuid, child.pid))
                if peak > 16 * 10**9:
                    raise RuntimeError(f"Combined project usage exceeded 16 GB on GPU {PHYSICAL_GPU}; stopping this diagnostic only")
                time.sleep(1)
        except BaseException as error:
            (args.output_dir / "status.json").write_text(json.dumps(
                {"status": "interrupted", "error": str(error)}, indent=2))
            raise
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            (args.output_dir / "memory_budget.json").write_text(json.dumps(
                {"physical_gpu": PHYSICAL_GPU, "project_peak_observed_bytes": peak,
                 "project_budget_bytes": 16 * 10**9,
                 "note": "Torch ceiling plus polled process-VRAM guard; not hardware isolation"}, indent=2))
    if child.returncode:
        (args.output_dir / "status.json").write_text(json.dumps(
            {"status": "failed", "worker_exit_code": child.returncode, "log": str(log)}, indent=2))
        raise RuntimeError(f"Diagnostic failed; inspect {log}")
    print(f"Complete: {args.output_dir}", flush=True)


def figures(output, times, clouds, rows, method):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    teacher = clouds["teacher"]
    low, high = teacher.min(axis=(0, 1)), teacher.max(axis=(0, 1))
    margin = np.maximum(high - low, 1) * .1
    media = {}
    for zoom in (False, True):
        fig, axes = plt.subplots((len(times) + 3) // 4, 4,
                                 figsize=(16, 3.8 * ((len(times) + 3) // 4)), squeeze=False)
        for i, (t, ax) in enumerate(zip(times, axes.flat)):
            direct = clouds["direct_pc"][i]
            ax.scatter(direct[:, 1], direct[:, 0], s=7, alpha=.35, color="tab:orange", label="Direct PC")
            ax.scatter(teacher[i, :, 1], teacher[i, :, 0], s=7, alpha=.65, color="tab:blue", label="Teacher ODE")
            if zoom:
                outside = np.mean(np.any((direct < low - margin) | (direct > high + margin), axis=1))
                ax.set_xlim(low[1] - margin[1], high[1] + margin[1])
                ax.set_ylim(low[0] - margin[0], high[0] + margin[0])
                title = f"t={t:.3g}; PC outside window: {outside:.1%}"
            else:
                title = f"t={t:.3g}; W1(PC,teacher)={rows[i]['direct_pc_vs_teacher_w1']:.1f}"
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("raw x coordinate")
            ax.set_ylabel("raw y coordinate")
            ax.set_aspect("equal", adjustable="box")
        for ax in list(axes.flat)[len(times):]:
            ax.set_visible(False)
        axes.flat[0].legend(fontsize=8)
        subtitle = "fixed teacher window; display-only cropping, metrics use ALL points" if zoom else "full sampled range in every panel"
        fig.suptitle(f"{method.upper()} / ST — velocity-only student, frozen weights\n{subtitle}")
        fig.tight_layout(rect=(0, 0, 1, .95))
        name = "direct_pc_teacher_window.png" if zoom else "direct_pc_across_time.png"
        fig.savefig(output / name, dpi=160)
        plt.close(fig)
        media[name.removesuffix(".png")] = str(output / name)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(times, [r["direct_pc_vs_teacher_w1"] for r in rows], "o-", label="Direct PC versus teacher ODE")
    if "student_ode" in clouds:
        ax.plot(times, [r["student_ode_vs_teacher_w1"] for r in rows], "s-", label="Student ODE versus teacher ODE")
    ax.set(xlabel="model-normalized time", ylabel="W1 in raw ST coordinates",
           title=f"{method.upper()} / ST — teacher fidelity across time")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "w1_across_time.png", dpi=160)
    plt.close(fig)
    media["w1_across_time"] = str(output / "w1_across_time.png")
    return media


def worker(args, entry, manifest, spec):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != os.environ.get("FLOW2PC_BUDGET_GPU_UUID"):
        raise ValueError(f"Run through this script's GPU-{PHYSICAL_GPU} controller")
    import numpy as np
    import torch
    from flow2pc.experiments.adapters import load_pair
    from flow2pc.evaluation.ode import emd, fixed_subset, raw_coordinates, rollout
    from flow2pc.evaluation.runner import population
    from flow2pc.utils.checkpoint import atomic_json
    from flow2pc.utils.gpu_budget import apply_worker_memory_limit
    from flow2pc.utils.tracking import LocalLogger

    torch.set_num_threads(2)
    apply_worker_memory_limit("cuda:0")
    output = args.output_dir
    atomic_json(output / "status.json", {"status": "running"})
    atomic_json(output / "protocol.json", spec)
    selection = {"checkpoint": entry["checkpoint"], "checkpoint_step": entry["checkpoint_step"],
                 "run_dir": str(Path(entry["checkpoint"]).parents[1]), "teacher_sha256": entry["teacher_sha256"]}
    config = {"device": "cuda:0", "teacher": {"name": args.method, "checkpoint": entry["teacher_checkpoint"]}}
    teacher, student, dataset = load_pair(config, selection)
    parameter = next(student.parameters())
    times = spec["model_times"]
    grid = torch.tensor(times, dtype=torch.float32)
    settings = {"batch_size": args.batch_size, "solver": spec["solver"],
                "tolerance": spec["tolerance"], "max_nfe": spec["max_nfe"], "ode_steps": 100}
    source = fixed_subset(population(dataset, 0, "all"), args.samples, args.seed)
    path, teacher_nfe = rollout(teacher, source, grid, settings)
    clouds = {"teacher": raw_coordinates(path, dataset.preprocessing).numpy()}
    nfe = {"teacher": teacher_nfe, "direct_pc": 0}
    if args.student_ode:
        path, nfe["student_ode"] = rollout(student, source, grid, settings, student=True)
        clouds["student_ode"] = raw_coordinates(path, dataset.preprocessing).numpy()
    actual_samples = len(source)
    logger = LocalLogger(output, {"stage": "evaluate", "experiment": "pc_time_scan",
        "protocol": spec, "logging": {"project": "flow2pc", "mode": args.mode,
        "name": f"st-{args.method}-velocity-only-pc-time-scan"}})
    try:
        rows, draws = [], []
        original = np.array(dataset.metadata.model_times)
        for i, t in enumerate(times):
            generator = torch.Generator(device=parameter.device).manual_seed(args.seed + 100000 + i)
            with torch.no_grad():
                values = student.sample(actual_samples, parameter.new_tensor(t), generator)
                raw = raw_coordinates(values.cpu(), dataset.preprocessing)
            if not torch.isfinite(raw).all():
                raise FloatingPointError(f"Nonfinite direct PC sample at t={t}")
            draws.append(raw.numpy())
            row = {"model_time": t, "physical_time": float(np.interp(
                       t, original, dataset.metadata.physical_times)),
                   "samples": actual_samples,
                   "direct_pc_vs_teacher_w1": emd(raw, torch.from_numpy(clouds["teacher"][i])),
                   "student_ode_vs_teacher_w1": None, "observation_index": None,
                   "teacher_vs_real_w1": None, "direct_pc_vs_real_w1": None}
            if args.student_ode:
                row["student_ode_vs_teacher_w1"] = emd(torch.from_numpy(clouds["student_ode"][i]),
                                                        torch.from_numpy(clouds["teacher"][i]))
            matches = np.flatnonzero(np.isclose(original, t, rtol=0, atol=1e-8))
            if len(matches):
                index = int(matches[0])
                real = raw_coordinates(fixed_subset(population(dataset, index, "all"),
                                       args.samples, args.seed + index + 1), dataset.preprocessing)
                row.update(observation_index=index,
                           teacher_vs_real_w1=emd(real, torch.from_numpy(clouds["teacher"][i])),
                           direct_pc_vs_real_w1=emd(real, raw))
            rows.append(row)
            logger.log({"time_scan/" + k: v for k, v in row.items()})
            print(f"t={t:.6g}: W1(direct PC,teacher)={row['direct_pc_vs_teacher_w1']:.6g}", flush=True)
        clouds["direct_pc"] = np.stack(draws)
        with (output / "by_time.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        media = figures(output, times, clouds, rows, args.method)
        atomic_json(output / "results.json", {"protocol": spec, "nfe": nfe, "by_time": rows, "media": media})
        if logger.run is not None:
            import wandb
            with logger.remote("time-scan plots"):
                logger.run.log({"time_scan/" + key: wandb.Image(path) for key, path in media.items()})
        atomic_json(output / "status.json", {"status": "complete"})
    finally:
        logger.close()


def main():
    args = cli()
    entry, manifest, spec = plan(args)
    if args.dry_run:
        print(json.dumps({"dry_run": True, **spec}, indent=2))
    elif args.worker:
        worker(args, entry, manifest, spec)
    else:
        controller(args, spec)


if __name__ == "__main__":
    main()
