"""GoM holdout scores use a continuous initial-marginal rollout."""
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_gom_holdouts_do_not_restart_at_observed_marginals(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/mfm"))
    runner = importlib.import_module("tune_mfm_snapshots")
    point = lambda value: torch.tensor([[value]], dtype=torch.float32)
    data = SimpleNamespace(
        marginals=[point(0), point(1), point(10), point(10), point(10)],
        validation_marginals=[point(0), point(1), point(10), point(10), point(10)],
        test_marginals=[point(0), point(1), point(10), point(10), point(10)],
        heldout_indices=[1, 3], normalization={"mean": [0], "scale": [1]},
    )
    binding = {"model_times": [0, .25, .5, .75, 1], "observed_indices": [0, 2, 4],
               "snapshot_identity": "fixture", "effective_batch_size": 1}
    teacher = SimpleNamespace(velocity=lambda state, time: torch.zeros_like(state))
    report = runner.evaluate_gom_w2(teacher, data, binding, "cpu", 2)
    assert [row["source_index"] for row in report["holdout_per_time"]] == [0, 0]
    assert report["holdout_per_time"][1]["w2"] == pytest.approx(10)
