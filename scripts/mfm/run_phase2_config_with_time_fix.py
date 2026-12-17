#!/usr/bin/env python3
"""Run one prepared MFM Phase-2 config with the audited rounding guard."""

import hashlib
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from resume_cell_tracking_phase2 import _install_ulp_safe_sampler_patch


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: run_phase2_config_with_time_fix.py CONFIG.yaml")
    config_path = Path(sys.argv[1]).resolve()
    config = yaml.safe_load(config_path.read_text())
    if config.get("stage") != "distill" or config.get("teacher", {}).get("name") != "mfm":
        raise ValueError("This launcher accepts only prepared MFM distillation configs")
    run_dir = Path(config["output"]["dir"]).resolve()
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Run output already exists: {run_dir}")
    _install_ulp_safe_sampler_patch()
    from flow2pc.cli import main as cli_main

    try:
        return cli_main(["--config", str(config_path)])
    finally:
        if run_dir.is_dir():
            fix_script = Path(__file__).with_name("resume_cell_tracking_phase2.py")
            (run_dir / "sampling_time_fix.json").write_text(json.dumps({
                "launcher": str(Path(__file__).resolve()),
                "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "time_fix_source": str(fix_script),
                "time_fix_source_sha256": hashlib.sha256(fix_script.read_bytes()).hexdigest(),
                "behavior": "Clamp only rounding-sized MFM path time overshoots within the same interval",
            }, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
