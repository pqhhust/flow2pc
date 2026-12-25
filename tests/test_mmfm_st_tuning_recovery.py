"""Contracts for recovery of previously scored ST tuning checkpoints."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/mmfm"))
spec = importlib.util.spec_from_file_location("recover_st_tuning", ROOT / "scripts/mmfm/recover_st_tuning.py")
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)


def test_recovery_requires_score_bound_to_checkpoint_and_observed_times(tmp_path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    report = {
        "fold": 1, "checkpoint_sha256": recovery.sha256(checkpoint), "snapshot_identity": "snapshot",
        "metric": "uniform_mass_euclidean_w1", "solver": "euler", "steps_per_interval": 16,
        "scope": "observed validation rows, excluding initial and held-out slides",
        "coordinate_space": "raw aligned (y,x) coordinates", "mean_w1": 3.0,
        "per_time": [{"index": 2, "w1": 2.0}, {"index": 3, "w1": 4.0}],
    }
    path = tmp_path / "score.json"
    path.write_text(json.dumps(report))
    assert recovery.checked_score(path, 1, checkpoint, "snapshot") == report
    checkpoint.write_bytes(b"different checkpoint")
    with pytest.raises(ValueError, match="Incompatible validation report"):
        recovery.checked_score(path, 1, checkpoint, "snapshot")
    report["checkpoint_sha256"] = recovery.sha256(checkpoint)
    report["per_time"][0]["index"] = 1
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Incompatible validation report"):
        recovery.checked_score(path, 1, checkpoint, "snapshot")
