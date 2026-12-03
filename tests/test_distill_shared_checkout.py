"""Shared-checkout routing and checkpoint selection regressions; run on request."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from flow2pc.distill import runner, sampling
from flow2pc.utils.experiment import ExperimentConfig
from flow2pc.utils.mfm_mmfm_config import validate_config


@pytest.mark.parametrize("method", ["metric_flow", "mmfm"])
def test_shared_runner_selects_rollout_best_instead_of_velocity_best(tmp_path, monkeypatch, method):
    from flow2pc.distill import rollout_validation

    config = ExperimentConfig(
        teacher={"name": method, "checkpoint_path": "flow.pt", "options": (
            {"checkpoint_sha256": "a" * 64} if method == "mmfm"
            else {"geopath_checkpoint": "geo.pt"})},
        dataset={"name": "mfm_snapshots"}, student={"pc_structure": "gaussian"},
        training={"steps": 2, "batch_size": 4, "device": "cpu", "output_dir": str(tmp_path),
                  "selection_metric": "teacher_rollout", "validate_every": 1,
                  "validation_population_metrics": False},
        evaluation={"enabled": False}, wandb={"mode": "disabled"}, task="distill",
    )
    frames = [torch.zeros(8, 2), torch.ones(8, 2)]
    data = SimpleNamespace(train_marginals=frames, validation_marginals=frames,
        observed_indices=[0, 1], heldout_indices=[], times=torch.tensor([0., 1.]),
        source_info={}, normalization={}, split_indices={})
    teacher = SimpleNamespace(model=torch.nn.Identity().eval(), metadata={},
        path_sampler=SimpleNamespace(network=torch.nn.Identity()))
    module = rollout_validation
    protocol = {"selection": "teacher_rollout_metric", "method": method}
    seen = []

    def make_protocol(*args, **kwargs):
        seen.append(args)
        return protocol

    def forbidden(*args, **kwargs):
        raise AssertionError("Wrong method's rollout validator")

    velocity_scores, rollout_scores = iter([1., 2.]), iter([5., 3.])
    monkeypatch.setattr(module, "validation_protocol", make_protocol)
    monkeypatch.setattr(module, "validate_rollout", lambda *args: (next(rollout_scores), {1: 0.}))
    monkeypatch.setattr(runner, "load_resources", lambda *args: (teacher, data))
    monkeypatch.setattr(runner, "_identity", lambda *args: {})
    monkeypatch.setattr(runner, "student_config", lambda *args: {
        "name": "gaussian", "dim": 2, "num_components": 3, "time_order": 2})
    monkeypatch.setattr(runner, "validate_metric", lambda *args: next(velocity_scores))
    monkeypatch.setattr(runner, "sample_mmfm_batch" if method == "mmfm" else "sample_mfm_batch",
        lambda *args: sampling.DistillationBatch(torch.zeros(4, 2), torch.full((4,), .5),
                                                target_velocity=torch.ones(4, 2)))
    runner.run(config)
    selected = torch.load(tmp_path / "checkpoints/best.pt", weights_only=False)
    assert selected["step"] == 2  # Higher velocity error, lower rollout score.
    assert selected["best_validation_loss"] == 3.
    assert selected["validation_protocol"] == protocol
    assert len(seen[0]) == (3 if method == "mmfm" else 2)
    if method == "mmfm":
        assert seen[0][2] is config.evaluation


def test_mmfm_requires_valid_checkpoint_pin_and_checks_it_before_loading(tmp_path):
    options = {"checkpoint_sha256": "a" * 64}
    config = ExperimentConfig(teacher={"name": "mmfm", "checkpoint_path": str(tmp_path / "teacher.pt"),
                                      "options": options},
                              dataset={"name": "mfm_snapshots"},
                              training={"selection_metric": "teacher_rollout"})
    validate_config(config)
    (tmp_path / "teacher.pt").write_bytes(b"changed checkpoint")
    with pytest.raises(ValueError, match="changed since configuration"):
        runner.load_resources(config, "cpu")
    options.pop("checkpoint_sha256")
    with pytest.raises(ValueError, match="pinned checkpoint_sha256"):
        validate_config(config)


def test_every_distillation_wrapper_uses_main_checkout():
    root = Path(__file__).resolve().parents[1]
    for method in ("mfm", "mmfm"):
        for path in (root / "scripts" / method / "distill").glob("*.sh"):
            content = path.read_text()
            assert "outputs/.runtime" not in content, path
            assert "prepare_runtime.py" not in content, path


def test_cell_tracking_wrapper_protocol_is_opt_in_and_keeps_generic_selection():
    from flow2pc.distill.rollout_validation import validation_protocol

    times = torch.linspace(0, 1, 115)
    data = SimpleNamespace(source_info={"profile": "cell_tracking"}, dim=2,
        times=times, marginals=[torch.zeros(2, 2)] * 115,
        observed_indices=list(range(115)), heldout_indices=[])
    teacher = SimpleNamespace(metadata={"format": "mfm_snapshots_v1", "model_times": times.tolist()})
    generic = validation_protocol(data, teacher)
    full = validation_protocol(data, teacher, cell_tracking_full_mask=True)
    assert generic["source"] == "initial_validation_marginal"
    assert generic["time_indices"] == list(range(1, 115))
    assert full["source"] == "full_initial_mask"
    assert full["time_indices"] == [24, 49, 74, 99, 114]
    assert full["steps_per_interval"] == 100


def test_st_fold1_reconstruction_proves_checkpoint_bound_content_without_runtime():
    import hashlib
    from flow2pc.pretrain.models.mfm.legacy_compat import st_fold1 as st_fold1_compat

    root = Path(__file__).resolve().parents[1]
    current = (root / "src/flow2pc/pretrain/models/mfm/snapshots.py").read_text()
    reconstructed = st_fold1_compat.historical_snapshot_content(current)
    assert hashlib.sha256(reconstructed.encode()).hexdigest() == st_fold1_compat.HISTORICAL_ADAPTERS["snapshots.py"]
    # The only reviewed differences are in prepare/run; loader code is exact.
    assert reconstructed[reconstructed.index("def load_teacher("):] == current[current.index("def load_teacher("):]
    assert st_fold1_compat.PAIRS.keys() == {42}
