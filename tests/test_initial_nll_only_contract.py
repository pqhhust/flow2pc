"""Retired objectives must fail rather than silently become velocity-only runs.

Do not execute without explicit test authorization.
"""

from pathlib import Path

import pytest

from flow2pc.utils.config import load_config
from flow2pc.utils.experiment import ExperimentConfig
from flow2pc.utils.mfm_mmfm_config import validate_config, validate_resume_training

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("method", ["alicfm", "otpfm"])
@pytest.mark.parametrize("override", [
    "distillation.observed_nll_weight=1.5",
    "distillation.observed_nll_validation_scope=observed_rows",
    "distillation.objective=observed_nll_only",
    "distillation.objective=velocity_observed_nll",
    "distillation.init_checkpoint=/tmp/phase1/best.pt",
    "distillation.checkpoint_selection=validation_nll",
])
def test_ali_otp_reject_retired_density_objectives(method, override):
    path = ROOT / f"configs/distill/{method}/source_anchor/{method}_st_hclt.yaml"
    with pytest.raises(ValueError):
        load_config(path, [override])


@pytest.mark.parametrize("objective", ["observed_nll_only", "velocity_observed_nll"])
def test_metric_distillation_rejects_retired_objectives(objective):
    config = ExperimentConfig(
        teacher={"name": "metric_flow", "checkpoint_path": "flow.pt",
                 "options": {"geopath_checkpoint": "geopath.pt"}},
        dataset={"name": "mfm_snapshots"}, student={"pc_structure": "hclt"},
        training={"objective": objective}, evaluation={"enabled": False},
    )
    with pytest.raises(ValueError, match="velocity_mse only"):
        validate_config(config)


def test_metric_resume_cannot_drop_a_historical_density_term():
    checkpoint = {"training_config": {"training": {
        "objective": "velocity_mse", "observed_nll_weight": 1.5,
    }}}
    with pytest.raises(ValueError, match="retired all-time NLL"):
        validate_resume_training(checkpoint, {"objective": "velocity_mse"})
