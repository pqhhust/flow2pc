from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip('ot')
from flow2pc.evaluation.wasserstein import distance
from flow2pc.evaluation.wasserstein_source import evaluate


class Student:
    def eval(self):
        return self

    def sample(self, count, time):
        return torch.zeros(count, 2) + time


class Teacher:
    def velocity(self, values, time):
        return torch.ones_like(values)


def test_evaluation_times_counts_and_order():
    data = SimpleNamespace(source_info={'profile': 'sphere'}, dim=2,
                           times=torch.tensor([0., 0.5, 1.]),
                           observed_indices=[0, 1, 2], heldout_indices=[],
                           train_marginals=[torch.zeros(8, 2)] * 3,
                           normalization={})
    settings = dict(samples=4, seed=42, batch_size=2, solver='exact',
                    regularization=0.1, tolerance=1e-9, max_iterations=10000,
                    max_memory_bytes=1000000)
    rows = evaluate(Teacher(), Student(), data, settings, 'cpu', {})
    assert [r['model_time'] for r in rows] == [0., 0.5, 1.]
    assert all(r['samples'] == 4 and r['order'] == 1 and r['value'] == pytest.approx(0) for r in rows)
    assert rows == evaluate(Teacher(), Student(), data, settings, 'cpu', {})


def test_different_variance_1d():
    # Quantiles of centered Gaussians converge to their W2 variance formula.
    from scipy.stats import norm
    x = norm.ppf((np.arange(1000) + 0.5) / 1000)[:, None]
    assert distance(x, 2*x, order=2, max_iterations=1000000)['value'] == pytest.approx(1, abs=0.005)
