"""Contracts for MMFM cell tracking's MFM-style evaluation."""

from types import SimpleNamespace

import torch

from flow2pc.evaluation import metric_flow
from flow2pc.evaluation import mfm_test_emd as test_emd


def test_cell_tracking_validation_and_overlay_use_distinct_populations(monkeypatch, tmp_path):
    frames = [torch.full((3, 2), float(i)) for i in range(115)]
    validation = [frame[:2] for frame in frames]
    data = SimpleNamespace(times=torch.linspace(0, 1, 115, dtype=torch.float64),
                           heldout_indices=[], marginals=frames,
                           validation_marginals=validation,
                           normalization={"mean": [1., 2.], "scale": [2., 3.]},
                           source_info={"snapshots_sha256": "snapshot"})
    observed = {}

    def rollout(velocity, source, times, settings):
        observed["rollout"] = (len(source), len(times), settings)
        return torch.stack(validation)

    def distance(real, predicted):
        assert torch.equal(real, predicted)
        return 0.0

    def overlay(teacher, dataset, **kwargs):
        observed["overlay"] = (len(dataset.marginals[0]), kwargs["steps"], kwargs["batch_size"])
        return ["teacher_overlay.png"]

    monkeypatch.setattr(metric_flow, "_rollout", rollout)
    monkeypatch.setattr(metric_flow, "emd", distance)
    monkeypatch.setattr(test_emd, "_cell_tracking_plot", overlay)
    teacher = SimpleNamespace(velocity=lambda x, t: x)
    report = metric_flow._evaluate_mmfm_cell_tracking(teacher, data, {}, "cpu", tmp_path)
    assert observed["rollout"] == (2, 115, {"solver": "euler_fixed", "ode_substeps": 100, "batch_size": 2})
    assert observed["overlay"] == (3, 100, 512)
    assert report["validation_mean_w1"] == 0
    assert report["test_EMD"] is None
    assert (tmp_path / "validation_rollout_w1.json").is_file()
