"""Contracts for EB PCA5 direct-W1 tuning; these tests are not run automatically."""

from types import SimpleNamespace

import pytest
import torch

from flow2pc.distill.mfm_mmfm_direct_sampling import validation_protocol


@pytest.mark.parametrize("holdout", [1, 2, 3])
def test_eb_pca5_direct_protocol_uses_preceding_observed_marginal(holdout):
    marginals = [torch.full((600, 5), float(index)) for index in range(5)]
    data = SimpleNamespace(
        dim=5, times=torch.linspace(0, 1, 5), heldout_indices=[holdout],
        observed_indices=[index for index in range(5) if index != holdout],
        marginals=marginals,
        train_marginals=[values[:0] if index == holdout else values[:500]
                         for index, values in enumerate(marginals)],
        source_info={"profile": "eb_pca5", "labels": [f"Day {index}" for index in range(5)],
                     "time_transform": "ordinal_snapshot_index_to_unit_interval"},
    )
    teacher = SimpleNamespace(metadata={"method": "mmfm"})
    protocol = validation_protocol(data, teacher, {"seed": 42, "direct_validation_samples": 512},
                                   {"metric_space": "dataset", "batch_size": 128})
    assert protocol["time_indices"] == [holdout]
    assert protocol["source_index"] == holdout - 1
    assert protocol["model_times"] == [0, 0.25, 0.5, 0.75, 1]
    assert protocol["physical_time_labels"] == [f"Day {index}" for index in range(5)]
    assert protocol["space"] == "benchmark_standardized_5D"
