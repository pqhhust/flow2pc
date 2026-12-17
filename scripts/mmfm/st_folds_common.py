"""Shared ST fold validation and command construction for MMFM launchers."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from flow2pc.data.mfm_snapshots import read_manifest
from flow2pc.utils.mfm_source import fingerprint

SNAPSHOTS = {1: ROOT / "data/st/seed42", 2: ROOT / "data/st_holdout2/st/seed42"}
CONFIGS = {1: ROOT / "configs/pretrain/mmfm/mmfm_st.yaml",
           2: ROOT / "configs/pretrain/mmfm/mmfm_st_holdout2.yaml"}


def command(config, overrides):
    result = [sys.executable, str(ROOT / "main.py"), "--config", str(config)]
    for key, value in overrides.items():
        result.extend(["--set", f"{key}={json.dumps(value)}"])
    return result


def ensure_snapshots(folds, *, dry_run=False):
    """Use the existing MMFM ST split for U3 and the same protocol for U4."""
    baseline = read_manifest(SNAPSHOTS[1])
    if (baseline["profile"] != "st" or baseline["heldout_indices"] != [1]
            or baseline["split_seed"] != 42
            or baseline["split_protocol"] != "independent_rows_90_10_observed_only"
            or baseline["normalization"]["fit_scope"] != "observed_training_rows_only"):
        raise ValueError("ST fold 1 does not use the expected existing MMFM snapshot protocol")
    for record in baseline["source_files"]:
        if fingerprint(record["path"]) != record["sha256"]:
            raise ValueError(f"ST source changed: {record['path']}")
    if 2 not in folds:
        return
    path = SNAPSHOTS[2]
    if not (path / "manifest.json").is_file():
        if path.exists():
            raise ValueError(f"Incomplete ST fold-2 snapshot; preserve it and resolve: {path}")
        prepare = [sys.executable, "-m", "flow2pc.data.prepare_mfm", "st",
                   "--st-heldout-index", "2", "--data-root", str(ROOT / "data/st_holdout2"),
                   "--catalog-root", str(ROOT / "data")]
        print("PREPARE " + shlex.join(prepare), flush=True)
        if dry_run:
            return
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT / "src"), os.getenv("PYTHONPATH")))))
        subprocess.run(prepare, cwd=ROOT, env=env, check=True)
    fold = read_manifest(path)
    if (fold["profile"] != "st" or fold["heldout_indices"] != [2]
            or fold["source_files"] != baseline["source_files"]
            or fold["labels"] != baseline["labels"]
            or fold["model_times"] != baseline["model_times"]
            or fold["split_seed"] != baseline["split_seed"]
            or fold["split_protocol"] != baseline["split_protocol"]
            or fold["normalization"]["fit_scope"] != "observed_training_rows_only"):
        raise ValueError(f"ST fold 2 is incompatible with fold 1: {path}")
