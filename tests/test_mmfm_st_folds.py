"""ST snapshot fold contracts; these tests do not start training."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from flow2pc.data import mfm_snapshots
from flow2pc.evaluation.metric_flow import _rollout_batch


def test_st_u4_snapshot_keeps_holdout_out_of_split_and_scaler(tmp_path, monkeypatch):
    clouds = [np.full((10, 2), i, dtype=np.float64) for i in range(4)]
    info = {"labels": ["U2", "U3", "U4", "U5"], "physical_times": [2, 3, 4, 5],
            "physical_time_units": "ordered_slide_indices; not measured elapsed time",
            "model_times": [0., 1 / 3, 2 / 3, 1.], "time_transform": "ordinal_snapshot_index_to_unit_interval",
            "source_files": [], "provenance": {}, "has_trajectory_ids": False}
    monkeypatch.setattr(mfm_snapshots, "read_source", lambda *args, **kwargs: (clouds, info, None, None))
    path = mfm_snapshots.prepare_dataset("st", tmp_path, 42, tmp_path, st_heldout_index=2)
    manifest = mfm_snapshots.read_manifest(path)
    assert manifest["heldout_indices"] == [2]
    assert manifest["normalization"]["fit_time_indices"] == [0, 1, 3]
    assert manifest["normalization"]["fit_scope"] == "observed_training_rows_only"
    assert manifest["normalization"]["mean"] == [4 / 3, 4 / 3]
    assert not len(np.load(path / "2_train.npy"))
    assert not len(np.load(path / "2_validation.npy"))
    with pytest.raises(ValueError, match="Prepared profile differs"):
        mfm_snapshots.prepare_dataset("st", tmp_path, 42, tmp_path, st_heldout_index=1)


def test_mmfm_st_fold_configs_keep_same_training_recipe():
    root = Path(__file__).resolve().parents[1] / "configs/pretrain/mmfm"
    first = yaml.safe_load((root / "mmfm_st.yaml").read_text())
    second = yaml.safe_load((root / "mmfm_st_holdout2.yaml").read_text())
    assert first["model"] == second["model"]
    assert first["training"] == second["training"]
    assert first["seed"] == second["seed"] == 42
    assert first["data"]["root"] != second["data"]["root"]
    assert first["data"]["params"] == second["data"]["params"] == {"profile": "st"}


def test_adaptive_output_grid_preserves_observation_times(monkeypatch):
    captured = {}

    def odeint(function, initial, times, **kwargs):
        captured["times"] = times
        return torch.stack([initial + t for t in times])

    monkeypatch.setitem(sys.modules, "torchdiffeq", SimpleNamespace(odeint=odeint))
    times = torch.tensor([0., 1 / 3, 1.])
    result = _rollout_batch(lambda x, t: x, torch.zeros(2, 2), times,
                            {"solver": "dopri5", "output_grid_points": 101})
    assert len(captured["times"]) == 201
    torch.testing.assert_close(captured["times"][[0, 100, 200]], times)
    torch.testing.assert_close(result[:, 0, 0], times)
