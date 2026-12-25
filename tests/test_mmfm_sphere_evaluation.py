"""Sphere teacher evaluation contract; run only with explicit authorization."""

from types import SimpleNamespace

import pytest
import torch

from flow2pc.evaluation import metric_flow
from flow2pc.utils import mfm_source


def test_sphere_uses_all_samples_and_mfm_rollouts(monkeypatch, tmp_path):
    import matplotlib.pyplot as plt

    frames = [torch.tensor([[1., 0., 0.], [0., 1., 0.]]),
              torch.ones(3, 3), torch.zeros(4, 3)]
    data = SimpleNamespace(marginals=frames, validation_marginals=frames,
                           heldout_indices=[1], times=torch.tensor([0., .5, 1.]),
                           normalization={})
    teacher = SimpleNamespace(metadata={"dataset_profile": {"args": {"whiten": False}}},
                              velocity=lambda x, t: torch.ones_like(x))
    seen = {}

    def distance(real, predicted):
        seen["populations"] = (len(real), len(predicted))
        assert torch.allclose(predicted, frames[0] + .5, atol=1e-5)
        return 0.75

    def plot(marginals, trajectory, time_steps, filename, n_samples):
        seen["plot"] = ([len(x) for x in marginals], trajectory.shape, time_steps, n_samples)
        assert torch.allclose(trajectory[-1], frames[0] + 1, atol=1e-5)
        return [plt.figure() for _ in range(4)]

    monkeypatch.setattr(metric_flow, "emd", distance)
    monkeypatch.setattr(mfm_source, "source_module", lambda *args: SimpleNamespace(
        plot_sphere=plot, __file__=__file__))
    report = metric_flow._evaluate_mmfm_sphere(teacher, data, {"samples": 1}, "cpu", tmp_path)
    assert seen["populations"] == (3, 2)
    assert seen["plot"] == ([2, 3, 4], (101, 2, 3), [0, 2], 100)
    assert report["test_EMD"] == 0.75
    assert report["mean_distance_from_sphere"] == pytest.approx((2.75 ** .5) - 1, abs=1e-5)
