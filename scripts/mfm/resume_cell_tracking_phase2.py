#!/usr/bin/env python3
"""Resume the failed Cell Tracking MFM Phase-2 run with an ULP-safe time draw.

The MFM adapter is source-hash-bound by the teacher checkpoints, so this
run-specific launcher leaves it untouched. It clamps only an out-of-interval
rounding result to the nearest representable time inside the same interval.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / (
    "outputs/distill/phase2/20261202T154625Z-69740ce5/mfm/cell_tracking/"
    "20261129T084701Z-3898d97b/runs/hclt/lambda-0.5"
)
RUN_CONFIG = ROOT / (
    "outputs/distill/phase2/20261202T154625Z-69740ce5/configs/mfm/cell_tracking/"
    "20261129T084701Z-3898d97b/runs/hclt/lambda-0.5.yaml"
)
OUTPUT_STEPS = 30_000
EXPECTED_CHECKPOINT_STEP = 19_000
FREE_THRESHOLD_MIB = 2_048
REPOSITORY_VRAM_LIMIT_MIB = 16_384


def _gpu_info(index: int) -> tuple[str, int, int]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    for line in result.stdout.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) == 4 and int(fields[0]) == index:
            return fields[1], int(fields[2]), int(fields[3])
    raise RuntimeError(f"Physical GPU index {index} was not found by nvidia-smi")


def _check_gpu(index: int, expected_uuid: str, reserve_mib: int) -> None:
    uuid, free_mib, total_mib = _gpu_info(index)
    if uuid != expected_uuid:
        raise RuntimeError(
            f"GPU {index} changed UUID ({expected_uuid} -> {uuid}); choose a GPU again"
        )
    if free_mib < FREE_THRESHOLD_MIB:
        raise RuntimeError(
            f"GPU {index} has {free_mib} MiB free; need at least {FREE_THRESHOLD_MIB} MiB"
        )
    used_mib = _repository_vram_used_mib(uuid)
    if used_mib + reserve_mib > REPOSITORY_VRAM_LIMIT_MIB:
        raise RuntimeError(
            f"GPU {index}: current used {used_mib} MiB + reserved {reserve_mib} MiB "
            f"would exceed {REPOSITORY_VRAM_LIMIT_MIB} MiB"
        )


def _repository_vram_used_mib(gpu_uuid: str) -> int:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    used_mib = 0
    for line in result.stdout.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 3 or fields[0] != gpu_uuid:
            continue
        pid, memory_mib = int(fields[1]), int(fields[2])
        proc = Path("/proc") / str(pid)
        if not proc.exists():
            continue
        try:
            command = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                errors="replace"
            )
            cwd = str((proc / "cwd").resolve())
        except (OSError, PermissionError) as error:
            raise RuntimeError(
                f"Cannot identify GPU process {pid}; refusing an unsafe VRAM estimate"
            ) from error
        if str(ROOT) in command or cwd == str(ROOT) or str(ROOT) in cwd:
            used_mib += memory_mib
    return used_mib


def _write_without_duplicates(run_dir: Path, checkpoint_step: int) -> list[Path]:
    """Back up logs and drop rows after the resumable checkpoint before append."""
    csv_path = run_dir / "metrics.csv"
    jsonl_path = run_dir / "metrics.jsonl"

    with csv_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
        fields = list(rows[0]) if rows else []
    if "step" not in fields:
        raise RuntimeError(f"No step column in {csv_path}")
    kept_csv = [row for row in rows if int(row["step"]) <= checkpoint_step]
    latest_csv_step = max((int(row["step"]) for row in rows), default=-1)
    if latest_csv_step != 19_200:
        raise RuntimeError(f"Expected metrics through step 19200, got {latest_csv_step}")

    kept_jsonl = []
    jsonl_rows = jsonl_path.read_text().splitlines()
    jsonl_steps = []
    for raw in jsonl_rows:
        row = json.loads(raw)
        step = row.get("step")
        if type(step) is not int:
            raise RuntimeError(f"Unexpected metrics record without integer step in {jsonl_path}")
        jsonl_steps.append(step)
        if step <= checkpoint_step:
            kept_jsonl.append(raw)
    if max(jsonl_steps, default=-1) != 19_200:
        raise RuntimeError("Expected metrics.jsonl through step 19200")

    backups = []
    for path in (csv_path, jsonl_path):
        backup = path.with_name(path.name + ".pre_resume_backup")
        if backup.exists():
            raise RuntimeError(f"Refusing to overwrite existing backup: {backup}")
        shutil.copy2(path, backup)
        backups.append(backup)

    for path, writer in (
        (csv_path, lambda stream: _write_csv(stream, fields, kept_csv)),
        (jsonl_path, lambda stream: stream.write("\n".join(kept_jsonl) + "\n")),
    ):
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="", dir=run_dir, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            writer(temporary)
        os.replace(temporary_path, path)
    return backups


def _write_csv(stream, fields, rows):
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)


def _install_ulp_safe_sampler_patch():
    import torch
    from flow2pc.pretrain.models.mfm.adapter import MetricPathSampler

    original_sample = MetricPathSampler.sample

    @torch.no_grad()
    def sample(self, x0, x1, left, right, *, time=None, noise=None):
        if time is None:
            # Preserve the sampler's original RNG call, dtype, and uniform draw.
            time = torch.rand(len(x0), device=x0.device, dtype=x0.dtype) * (right - left) + left

            tolerance = torch.finfo(time.dtype).eps * max(abs(left), abs(right), 1.0)
            if bool(((time < left - tolerance) | (time > right + tolerance)).any()):
                raise ValueError("MFM sample time exceeded its interval beyond rounding tolerance")

            lower = x0.new_tensor(left)
            upper = x0.new_tensor(right)
            if float(lower.item()) < left:
                lower = torch.nextafter(lower, x0.new_tensor(float("inf")))
            if float(upper.item()) > right:
                upper = torch.nextafter(upper, x0.new_tensor(float("-inf")))
            if float(lower.item()) > float(upper.item()):
                raise ValueError("No representable model time lies inside the MFM interval")
            time = torch.maximum(torch.minimum(time, upper), lower)
        return original_sample(self, x0, x1, left, right, time=time, noise=noise)

    MetricPathSampler.sample = sample


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-index", type=int, required=True, help="physical GPU index")
    parser.add_argument(
        "--reserve-mib", type=int, default=4_096,
        help="conservative VRAM reservation for this continuation (default: 4096 MiB)",
    )
    args = parser.parse_args()
    if args.gpu_index < 0 or not 0 < args.reserve_mib <= REPOSITORY_VRAM_LIMIT_MIB:
        parser.error("GPU index and reserve must be positive and within the 16 GiB limit")

    run_dir = RUN_DIR.resolve()
    config_path = run_dir / "config.json"
    checkpoint_path = run_dir / "checkpoints/last.pt"
    status_path = run_dir / "status.json"
    if not config_path.is_file() or not checkpoint_path.is_file() or not status_path.is_file():
        raise RuntimeError("Expected run config, status, or last checkpoint is missing")
    status = json.loads(status_path.read_text())
    if status.get("status") != "failed" or "Global sampling times" not in status.get("error", ""):
        raise RuntimeError(f"Run is not stopped by the expected sampler error: {status}")

    saved = json.loads(config_path.read_text())
    experiment = saved.get("experiment", {})
    training = experiment.get("training", {})
    if (
        experiment.get("dataset", {}).get("name") != "mfm_snapshots"
        or training.get("objective") != "velocity_observed_nll"
        or training.get("steps") != OUTPUT_STEPS
        or Path(training.get("output_dir", "")).resolve() != run_dir
        or training.get("observed_nll_weight") != 0.5
    ):
        raise RuntimeError("Saved config does not match the intended Cell Tracking run")
    if checkpoint_path.stat().st_size == 0:
        raise RuntimeError("last.pt is empty")

    initial_uuid, _, _ = _gpu_info(args.gpu_index)
    _check_gpu(args.gpu_index, initial_uuid, args.reserve_mib)
    os.environ["CUDA_VISIBLE_DEVICES"] = initial_uuid

    sys.path.insert(0, str(ROOT / "src"))
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint_step = int(checkpoint.get("step", -1))
    if checkpoint_step != EXPECTED_CHECKPOINT_STEP:
        raise RuntimeError(
            f"Expected last.pt at step {EXPECTED_CHECKPOINT_STEP}, got {checkpoint_step}"
        )
    if checkpoint.get("training_config") != experiment:
        raise RuntimeError("last.pt training config differs from the saved run config")

    if not RUN_CONFIG.is_file():
        raise RuntimeError(f"Original Phase-2 config is missing: {RUN_CONFIG}")
    resume_document = yaml.safe_load(RUN_CONFIG.read_text())
    if (
        resume_document.get("distillation", {}).get("steps") != OUTPUT_STEPS
        or resume_document.get("distillation", {}).get("observed_nll_weight") != 0.5
        or Path(resume_document.get("output", {}).get("dir", "")).resolve() != run_dir
    ):
        raise RuntimeError("Generated Phase-2 config differs from the failed run")

    resume_config = run_dir / "resume_config.yaml"
    provenance_path = run_dir / "resume_fix_provenance.json"
    if resume_config.exists() or provenance_path.exists():
        raise RuntimeError("Resume files already exist; inspect them before attempting another resume")
    _install_ulp_safe_sampler_patch()
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    backups = _write_without_duplicates(run_dir, checkpoint_step)
    resume_document["distillation"]["resume_checkpoint"] = str(checkpoint_path)
    try:
        resume_config.write_text(yaml.safe_dump(resume_document, sort_keys=False))
        provenance_path.write_text(json.dumps({
            "status_before_resume": status,
            "resume_checkpoint": str(checkpoint_path),
            "resume_checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            "resume_step": checkpoint_step,
            "metrics_last_step_before_resume": 19_200,
            "runtime_fix": "clamp only rounding-sized MFM time overshoots to the nearest representable time inside the same interval",
            "random_draw": "same torch.rand shape, dtype and device as the original sampler; no extra RNG draw",
            "source_hashes_preserved": "MFM adapter and teacher source files are unchanged",
            "launcher_sha256": script_hash,
            "gpu_index": args.gpu_index,
            "gpu_uuid": initial_uuid,
            "reserved_vram_mib": args.reserve_mib,
        }, indent=2) + "\n")
        print(f"GPU {args.gpu_index} UUID {initial_uuid}; resuming from step {checkpoint_step}/{OUTPUT_STEPS}")
        print("Preserved pre-resume logs:", ", ".join(str(path) for path in backups))

        # Recheck the physical device and launch conditions immediately before run.
        _check_gpu(args.gpu_index, initial_uuid, args.reserve_mib)
    except BaseException:
        for original, backup in zip(
            (run_dir / "metrics.csv", run_dir / "metrics.jsonl"), backups
        ):
            shutil.copy2(backup, original)
            backup.unlink()
        resume_config.unlink(missing_ok=True)
        provenance_path.unlink(missing_ok=True)
        raise
    from flow2pc.cli import main as cli_main

    sys.argv = ["main.py", "--config", str(resume_config)]
    return int(cli_main())


if __name__ == "__main__":
    raise SystemExit(main())
