#!/usr/bin/env python3
"""Inspect or launch remaining Phase-1 ST distillation runs (MMFM ST / MFM ST t2).

Default mode inspects status and prints commands without launching.
Pass --launch and --estimated-vram-mib to run on a single selected physical GPU
under the repository's 16 GiB combined VRAM cap and 2 GiB free-memory launch floor.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parents[3]
PHASE1_ROOT = ROOT / "outputs/distill/phase 1"

_phase2_spec = importlib.util.spec_from_file_location(
    "flow2pc_distill_phase2_gpu", ROOT / "scripts/distill_phase2.py"
)
_phase2 = importlib.util.module_from_spec(_phase2_spec)
_phase2_spec.loader.exec_module(_phase2)


ST_JOBS = (
    {
        "name": "mmfm/st (fold-2, seed-42)",
        "method": "mmfm",
        "config": PHASE1_ROOT / "mmfm/st/20261201T171423Z-575b8334/configs/fold-2/seed-42/hclt.yaml",
        "output_dir": PHASE1_ROOT / "mmfm/st/20261201T171423Z-575b8334/runs/fold-2/seed-42/hclt",
        "required_files": (
            ROOT / "outputs/pretrain/mmfm/main results/st/checkpoints/best.pt",
        ),
        "required_dirs": (
            ROOT / "data/st_holdout2/st/seed42",
        ),
        "extra_overrides": (
            "distillation.selection_metric=velocity_mse",
            "distillation.validation_scope=observed_rows",
        ),
    },
    {
        "name": "mfm/st (st_t2, seed-42)",
        "method": "mfm",
        "config": PHASE1_ROOT / "mfm/st/20261129T084701Z-3898d97b/configs/st_t2/seed-42/hclt.yaml",
        "output_dir": PHASE1_ROOT / "mfm/st/20261129T084701Z-3898d97b/runs/st_t2/seed-42/hclt",
        "required_files": (
            ROOT / "outputs/pretrain/mfm/main results/st/st_t2/seed-42/checkpoints/flow.pt",
            ROOT / "outputs/pretrain/mfm/main results/st/st_t2/seed-42/checkpoints/geopath.pt",
        ),
        "required_dirs": (
            ROOT / "data/ali_protocol_st_holdout_t4/st/seed42",
        ),
    },
)


def inspect_job(job):
    config = job["config"]
    output_dir = job["output_dir"]
    status_file = output_dir / "status.json"
    if status_file.is_file():
        try:
            saved = json.loads(status_file.read_text())
        except (OSError, ValueError):
            saved = {}
        if saved.get("status") == "complete" and (output_dir / "evaluation.json").is_file():
            return "complete", []
    if output_dir.exists() and any(output_dir.iterdir()):
        return "blocked", [f"output directory already exists and is not complete: {output_dir}"]

    reasons = []
    if not config.is_file():
        reasons.append(f"missing config: {config}")
    for path in job["required_files"]:
        if not path.is_file():
            reasons.append(f"missing required file: {path}")
    for path in job["required_dirs"]:
        if not path.is_dir():
            reasons.append(f"missing required directory: {path}")
    if reasons:
        return "blocked", reasons

    # Sanity-check that the config parses cleanly without modifying scientific settings.
    raw = yaml.safe_load(config.read_text())
    if not isinstance(raw, dict) or raw.get("stage") != "distill":
        return "blocked", [f"unexpected config format: {config}"]
    return "ready", []


def build_command(job, *, python_exe):
    cmd = [
        python_exe,
        str(ROOT / "main.py"),
        "--config",
        str(job["config"]),
        "--set",
        f"output.dir={job['output_dir']}",
    ]
    for override in job.get("extra_overrides", ()):
        cmd.extend(["--set", override])
    return cmd


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=("mmfm", "mfm", "all"),
        default="all",
        help="Which Phase-1 ST job(s) to inspect or launch (default: all)",
    )
    parser.add_argument(
        "--gpu",
        default="auto",
        help="Single physical GPU index, UUID, or 'auto' (default: auto)",
    )
    parser.add_argument(
        "--estimated-vram-mib",
        type=int,
        default=None,
        help=f"Required with --launch: estimated VRAM in MiB (1..{_phase2.CAP_MIB})",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable for main.py (default: current interpreter)",
    )
    parser.add_argument(
        "--launch",
        action="store_true",
        help="Actually launch ready ST job(s); omit for dry-run inspection",
    )
    args = parser.parse_args(argv)

    selected = [job for job in ST_JOBS if args.method in ("all", job["method"])]
    ready_jobs = []
    for job in selected:
        state, reasons = inspect_job(job)
        print(f"[{state.upper()}] {job['name']}")
        if reasons:
            for reason in reasons:
                print(f"  - {reason}")
        elif state == "ready":
            cmd = build_command(job, python_exe=args.python)
            print(f"  config: {job['config']}")
            print(f"  output: {job['output_dir']}")
            print(f"  cmd:    {' '.join(repr(part) if ' ' in part else part for part in cmd)}")
            ready_jobs.append((job, cmd))

    if not args.launch:
        print("\nDry-run only. Re-run with --launch --estimated-vram-mib <MiB> [--gpu <idx|uuid|auto>] to execute.")
        return 0

    if args.estimated_vram_mib is None or not 1 <= args.estimated_vram_mib <= _phase2.CAP_MIB:
        parser.error(f"--launch requires --estimated-vram-mib in [1, {_phase2.CAP_MIB}]")

    if not ready_jobs:
        print("No ready ST jobs to launch.")
        return 1

    # Pin this launcher invocation to exactly one resolved physical GPU.
    rows = _phase2.gpu_inventory()
    selected_index = _phase2.select_gpu(rows, args.gpu)
    selected_uuid = rows[selected_index]["uuid"]
    print(f"Selected physical GPU {selected_index} ({selected_uuid}) for this invocation.", flush=True)

    for job, cmd in ready_jobs:
        print(f"\nStarting {job['name']}...", flush=True)
        _phase2.run_on_gpu(cmd, args.estimated_vram_mib, selected_uuid)
        print(f"Finished {job['name']}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
