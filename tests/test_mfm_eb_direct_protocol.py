"""Native MFM EB-5D direct-W1 protocol contracts."""

from types import SimpleNamespace

import pytest
import torch

from flow2pc.distill.mfm_mmfm_direct_sampling import validation_protocol


@pytest.mark.parametrize("holdout", [1, 2, 3])
def test_native_eb_direct_protocol_uses_bound_teacher_and_previous_observation(holdout):
    marginals = [torch.full((600, 5), float(index)) for index in range(5)]
    data = SimpleNamespace(
        dim=5, times=torch.linspace(0, 1, 5), heldout_indices=[holdout],
        observed_indices=[index for index in range(5) if index != holdout],
        marginals=marginals,
        train_marginals=[values[:0] if index == holdout else values[:500]
                         for index, values in enumerate(marginals)],
        source_info={"dataset": "eb", "labels": [f"Day {index}" for index in range(5)],
                     "time_transform": "ordinal_snapshot_index_to_unit_interval"},
    )
    training = {"seed": 42, "direct_validation_samples": 512}
    evaluation = {"metric_space": "teacher", "batch_size": 128}
    teacher = SimpleNamespace(metadata={"native_single_cell_provenance": {"family": "eb"}})
    protocol = validation_protocol(data, teacher, training, evaluation)
    assert protocol["method"] == "mfm"
    assert protocol["time_indices"] == [holdout]
    assert protocol["source_index"] == holdout - 1
    assert protocol["model_times"] == [0, 0.25, 0.5, 0.75, 1]
    assert protocol["space"] == "teacher_input_coordinates"

    unbound = SimpleNamespace(metadata={})
    with pytest.raises(ValueError, match="bound MMFM teacher or native MFM"):
        validation_protocol(data, unbound, training, evaluation)
