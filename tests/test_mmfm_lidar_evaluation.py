"""MMFM LiDAR evaluation contract; run only with explicit authorization."""

from types import SimpleNamespace

import pytest
import torch

from flow2pc.evaluation import metric_flow
from flow2pc.utils import mfm_source


def test_lidar_plot_uses_validation_and_inverse_scene_normalization(monkeypatch, tmp_path):
    source = torch.tensor([[0., 0., 0.], [1., 1., 1.]])
    terrain = [torch.tensor([[0., 1., 2.]]), torch.tensor([[2., 1., 0.]])]
    data = SimpleNamespace(
        times=torch.tensor([0., 1.]), heldout_indices=[],
        validation_marginals=[source, torch.empty(0, 3)], metric_marginals=terrain,
        normalization={"mean": [10., 20., 30.], "scale": [2., 3., 4.]},
        source_info={"snapshots_sha256": "scene-identity"},
    )
    teacher = SimpleNamespace(velocity=lambda x, t: torch.ones_like(x))
    seen = {}

    def plot(ax, cloud, xs):
        seen["cloud"] = cloud
        seen["paths"] = xs

    monkeypatch.setattr(mfm_source, "source_module", lambda *args: SimpleNamespace(
        plot_lidar=plot, __file__=__file__))
    report = metric_flow._evaluate_mmfm_lidar(teacher, data, {"batch_size": 1}, "cpu", tmp_path)
    mean, scale = torch.tensor([10., 20., 30.]), torch.tensor([2., 3., 4.])
    assert torch.allclose(seen["cloud"], torch.cat(terrain) * scale + mean)
    assert seen["paths"].shape == (2, 101, 3)
    assert torch.allclose(seen["paths"][:, 0], source * scale + mean)
    assert torch.allclose(seen["paths"][:, -1], (source + 1) * scale + mean, atol=1e-4)
    assert report["protocol"]["source_count"] == 2
    assert report["protocol"]["terrain_count"] == 2
    assert report["protocol"]["dataset_identity"] == "scene-identity"
    assert "test_EMD" not in report
    assert (tmp_path / "lidar_interpolant.png").is_file()


def test_lidar_rejects_missing_terrain():
    data = SimpleNamespace(times=torch.tensor([0., 1.]), heldout_indices=[],
                           validation_marginals=[torch.ones(2, 3)])
    with pytest.raises(ValueError, match="terrain geometry"):
        metric_flow._evaluate_mmfm_lidar(None, data, {}, "cpu", None)
