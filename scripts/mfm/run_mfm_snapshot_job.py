#!/usr/bin/env python3
"""Prepare one snapshot dataset and launch its MFM training job."""

import subprocess
import yaml
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    if len(sys.argv) != 4:
        raise SystemExit("Usage: run_mfm_snapshot_job.py PROFILE SEED ENTRY_CONFIG")
    profile, seed, config = sys.argv[1:]
    if profile == "cell_tracking":
        raise SystemExit("Cell tracking requires the recorded ALI10 snapshot; use "
                         "python main.py --config configs/pretrain/mfm/mfm_cell_tracking.yaml")
    data_root = ROOT / "data"
    subprocess.run([
        sys.executable, "-m", "flow2pc.data.prepare_mfm", profile,
        "--seed", seed, "--data-root", str(data_root),
        "--catalog-root", str(ROOT / "data"), "--source-root",
        str(ROOT / "src/flow2pc/pretrain/models/mfm/_source"),
        *(["--knot-samples-per-time", "10"] if profile == "knot" else []),
    ], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / "main.py"), "--config", config],
                   cwd=ROOT, check=True)
    if profile == "beijing":
        entry = yaml.safe_load(Path(config).read_text())
        subprocess.run([sys.executable, str(ROOT / "scripts/mfm/evaluate_mfm_beijing_w2.py"),
                        entry["output"]["dir"], "--device", entry["training"]["device"]],
                       cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
