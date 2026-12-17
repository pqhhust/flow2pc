import numpy as np
import pytest
import torch

pytest.importorskip("ot")
from flow2pc.evaluation.wasserstein import distance


@pytest.mark.parametrize("order", [1, 2])
def test_identical_and_shifted_empirical(order):
    x = torch.tensor([[0.0], [2.0]])
    assert distance(x, x.flip(0), order=order)["value"] == pytest.approx(0)
    assert distance(x, x + 3, order=order)["value"] == pytest.approx(3)


def test_analytic_orders():
    x, y = [[0.0], [0.0]], [[0.0], [2.0]]
    assert distance(x, y, order=1)["value"] == pytest.approx(1)
    assert distance(x, y, order=2)["value"] == pytest.approx(np.sqrt(2))


def test_seeded_gaussian_translation():
    x = np.random.default_rng(42).normal(size=(64, 2))
    assert distance(x, x + [3, 4], order=2)["value"] == pytest.approx(5)
    assert distance(x, x + [3, 4], order=2) == distance(x, x + [3, 4], order=2)


def test_sinkhorn_and_validation():
    result = distance([[0.0], [1.0]], [[0.0], [1.0]], order=2, solver="sinkhorn")
    assert result["interpretation"] == "regularized_plan_transport_cost_root"
    assert np.isfinite(result["value"])
    with pytest.raises(ValueError):
        distance([[float('nan')]], [[0.0]], order=1)
    with pytest.raises(MemoryError):
        distance([[0.0]], [[0.0]], order=1, max_memory_bytes=1)
