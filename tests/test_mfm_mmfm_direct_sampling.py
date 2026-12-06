"""Pilot contracts; do not execute without an explicit test request."""

import copy
import json
from types import SimpleNamespace

import pytest
import torch

from flow2pc.distill import mfm_mmfm_direct_sampling as direct, runner, sampling
from flow2pc.utils.experiment import ExperimentConfig
from flow2pc.utils.mfm_mmfm_config import validate_config, validate_resume_training


class Density(torch.nn.Module):
    def __init__(self, dim=5):
        super().__init__()
        self.mean = torch.nn.Parameter(torch.zeros(dim))
        self.seen = []

    def log_prob(self, values, time):
        self.seen.append((values.detach().clone(), float(time)))
        return -(values - self.mean).square().sum(1) / 2

    def sample(self, count, time):
        return self.mean + torch.randn(count, len(self.mean))


def dataset(dim=5):
    frames = [torch.full((7 + i, dim), float(i)) for i in range(4)]
    return SimpleNamespace(dim=dim, source_info={"profile": f"multi{dim}"}, normalization={},
        times=torch.tensor([0., 1 / 3, 2 / 3, 1.]), marginals=frames,
        observed_indices=[0, 2, 3], heldout_indices=[1],
        train_marginals=[frames[0], frames[1][:0], frames[2], frames[3]],
        validation_marginals=frames, split_indices={})


def protocol(data):
    return direct.validation_protocol(data,
        SimpleNamespace(metadata={"native_single_cell_provenance": {"family": "multi"}}),
        {"seed": 42, "direct_validation_samples": 5},
        {"metric_space": "teacher", "solver": "euler_fixed", "ode_substeps": 100, "batch_size": 3})


def test_direct_validation_is_reproducible_without_velocity_or_rollout(monkeypatch):
    data, model = dataset(), Density().train()
    contract = protocol(data)
    calls = []

    def forbidden(*args, **kwargs):
        raise AssertionError("Direct validation cannot use an ODE")

    def distance(reference, samples):
        calls.append((reference.clone(), samples.clone()))
        return float((reference.mean(0) - samples.mean(0)).abs().sum())

    monkeypatch.setattr(direct, "_rollout", forbidden)
    monkeypatch.setattr(direct, "emd", distance)
    model.velocity = forbidden
    state = torch.get_rng_state()
    first = direct.validate_direct(model, data, contract, "cpu")
    second = direct.validate_direct(model, data, contract, "cpu")
    assert first == second and model.training
    assert torch.equal(torch.get_rng_state(), state)
    assert len(calls) == 6 and all(len(a) == len(b) == 5 for a, b in calls)
    for (a, b), (c, d) in zip(calls[:3], calls[3:]):
        assert torch.equal(a, c) and torch.equal(b, d)


def test_mmfm_protocol_retains_saved_solver_defaults_and_benchmark_units():
    contract = direct.validation_protocol(dataset(), SimpleNamespace(metadata={"method": "mmfm"}),
        {"seed": 42, "direct_validation_samples": 5},
        {"metric_space": "dataset", "ode_substeps": 16})
    assert contract["method"] == "mmfm"
    assert contract["teacher_solver"]["solver"] == "rk4"
    assert contract["teacher_solver"]["ode_substeps"] == 16
    assert contract["space"] == "benchmark_standardized_5D"
    assert contract["metric_statistics_scope"] == "all_marginals_including_holdout"


def test_sphere_direct_protocol_scores_midpoint(monkeypatch):
    frames = [torch.full((5000, 3), float(i)) for i in range(3)]
    identity = "sphere-snapshot"
    data = SimpleNamespace(dim=3, times=torch.tensor([0., 0.5, 1.]),
        marginals=frames, train_marginals=[frames[0], frames[1][:0], frames[2]],
        observed_indices=[0, 2], heldout_indices=[1], normalization={},
        source_info={"format": "mfm_snapshots_v1", "profile": "sphere",
            "split_seed": 42, "heldout_indices": [1],
            "time_transform": "ordinal_snapshot_index_to_unit_interval",
            "physical_times": None, "has_trajectory_ids": False,
            "identity": identity, "snapshots_sha256": identity,
            "normalization": {"fit_scope": "identity"}})
    teacher = SimpleNamespace(metadata={"method": "mmfm",
        "dataset_profile": {"profile": "sphere"}, "dataset_config": {"seed": 42},
        "dataset_identity": {"heldout_indices": [1],
                             "source_info": {"snapshots_sha256": identity}}})
    monkeypatch.setattr(direct, "_metric_transform", lambda *args: (lambda x: x, "raw_feature_coordinates"))
    contract = direct.validation_protocol(data, teacher, {"seed": 42, "direct_validation_samples": 512},
        {"metric_space": "dataset", "solver": "euler_fixed", "ode_substeps": 100})
    assert contract["selection"] == "direct_w1" and contract["time_indices"] == [1]
    assert contract["source_index"] == 0 and contract["reference_count"] == 5000


@pytest.mark.parametrize("dim", [50, 100])
def test_mmfm_direct_validation_accepts_multi_high_dimensions(dim, monkeypatch):
    data, model = dataset(dim), Density(dim)
    contract = direct.validation_protocol(data, SimpleNamespace(metadata={"method": "mmfm"}),
        {"seed": 42, "direct_validation_samples": 5},
        {"metric_space": "dataset", "ode_substeps": 16, "batch_size": 3})
    assert contract["source_index"] == 0 and contract["time_indices"] == [1]
    assert contract["space"] == "raw_feature_coordinates"
    assert contract["source_count"] == 7 and contract["reference_count"] == 8

    def distance(reference, predicted):
        assert reference.shape == predicted.shape == (5, dim)
        return float((reference.mean(0) - predicted.mean(0)).abs().mean())

    monkeypatch.setattr(direct, "emd", distance)
    score, report = direct.validate_direct(model, data, contract, "cpu")
    assert score >= 0 and len(report["replicates"]) == 3
    with pytest.raises(FloatingPointError, match="dimension differs"):
        direct.validate_direct(Density(), data, contract, "cpu")


def test_fold2_uses_day3_source_and_day4_target_for_validation_and_rollout(monkeypatch, tmp_path):
    data, model = dataset(), Density()
    data.heldout_indices, data.observed_indices = [2], [0, 1, 3]
    data.train_marginals = [data.marginals[0], data.marginals[1], data.marginals[2][:0], data.marginals[3]]
    contract = protocol(data)
    assert contract["source_index"] == 1 and contract["time_indices"] == [2]
    assert contract["source_count"] == 8 and contract["reference_count"] == 9
    sampled_times, rollouts = [], []
    monkeypatch.setattr(direct, "REPO_ROOT", tmp_path)

    def samples(student, count, time, batch_size, seed, device):
        sampled_times.append(float(time))
        return torch.full((count, 5), 2.)

    def rollout(velocity, source, times, settings):
        rollouts.append((source.clone(), times.clone()))
        return torch.stack((source, source + 1))

    def distance(reference, predicted):
        assert torch.all(reference == 2) and torch.all(predicted == 2)
        return 0.

    monkeypatch.setattr(direct, "_sample", samples)
    monkeypatch.setattr(direct, "_rollout", rollout)
    monkeypatch.setattr(direct, "emd", distance)
    direct.validate_direct(model, data, contract, "cpu")
    report = direct.compare_full(model, SimpleNamespace(velocity=None), data, contract, {},
        {"teacher_baseline_dir": str(tmp_path / "teacher")}, "cpu", tmp_path / "run")
    assert report["time_index"] == 2
    assert all(t == pytest.approx(2 / 3) for t in sampled_times)
    assert len(rollouts) == 1 and torch.equal(rollouts[0][0], data.marginals[1])
    torch.testing.assert_close(rollouts[0][1], data.times[[1, 2]])
    data.train_marginals[2] = data.marginals[2]
    with pytest.raises(ValueError, match="no training rows"):
        protocol(data)


def test_full_comparison_keeps_unequal_populations_and_reuses_teacher(monkeypatch, tmp_path):
    data, model = dataset(), Density()
    contract = protocol(data)
    monkeypatch.setattr(direct, "REPO_ROOT", tmp_path)
    rollout_calls, distances = [], []

    def rollout(velocity, source, times, settings):
        rollout_calls.append((source.clone(), times.clone(), settings))
        return torch.stack((source, source + .25))

    def distance(reference, predicted):
        distances.append((len(reference), len(predicted)))
        return float((reference.mean(0) - predicted.mean(0)).abs().sum())

    monkeypatch.setattr(direct, "_rollout", rollout)
    monkeypatch.setattr(direct, "emd", distance)
    evaluation = {"metric_space": "teacher", "teacher_baseline_dir": str(tmp_path / "teacher_baseline")}
    teacher = SimpleNamespace(velocity=lambda x, t: x)
    for trial in ("first", "second"):
        report = direct.compare_full(model, teacher, data, contract, {"teacher": "same"},
                                     evaluation, "cpu", tmp_path / trial)
        assert report["reference_count"] == 8 and report["source_count"] == 7
        assert len(report["student_direct"]["replicates"]) == 3
        assert report["student_minus_teacher"] == pytest.approx(
            report["student_direct"]["mean_w1"] - report["teacher"]["w1"])
    assert len(rollout_calls) == 1
    assert torch.equal(rollout_calls[0][0], data.marginals[0])
    assert rollout_calls[0][2]["solver"] == "euler_fixed"
    assert rollout_calls[0][2]["ode_substeps"] == 100
    assert distances == [(8, 7)] * 7  # One teacher plus three direct draws per trial.
    with pytest.raises(ValueError, match="cache provenance"):
        direct.compare_full(model, teacher, data, contract, {"teacher": "different"},
                            evaluation, "cpu", tmp_path / "third")


def config():
    return ExperimentConfig(teacher={"name": "mmfm", "checkpoint_path": "teacher.pt",
        "options": {"checkpoint_sha256": "a" * 64}}, dataset={"name": "mfm_snapshots"},
        student={"pc_structure": "hclt"}, training={
            "objective": "velocity_mse",
            "selection_metric": "direct_w1", "validation_scope": "observed_rows",
            "validation_population_metrics": False, "steps": 40000},
        evaluation={"enabled": False, "metric_space": "dataset"})


def test_direct_config_and_resume_bind_objective_and_seeds():
    settings = config()
    validate_config(settings)
    checkpoint = {"training_config": {"training": copy.deepcopy(settings.training)}}
    validate_resume_training(checkpoint, settings.training)
    for key, value in (("objective", "unsupported"),
                       ("direct_validation_seeds", [10, 11, 12])):
        with pytest.raises(ValueError, match="Resume"):
            validate_resume_training(checkpoint, {**settings.training, key: value})


@pytest.mark.parametrize("method", ["mmfm", "metric_flow"])
def test_runner_uses_direct_selection_and_preserves_best_on_resume(tmp_path, monkeypatch, method):
    settings = config()
    settings.teacher["name"] = method
    if method == "metric_flow":
        settings.teacher["options"] = {"geopath_checkpoint": "geo.pt"}
    settings.training.update(steps=2, batch_size=4, device="cpu", output_dir=str(tmp_path), validate_every=1)
    data = dataset()
    teacher = SimpleNamespace(model=torch.nn.Linear(5, 5).eval().requires_grad_(False),
        path_sampler=SimpleNamespace(network=torch.nn.Identity()), metadata={})
    teacher_before = copy.deepcopy(teacher.model.state_dict())
    monkeypatch.setattr(runner, "load_resources", lambda *args: (teacher, data))
    monkeypatch.setattr(runner, "_identity", lambda *args: {})
    monkeypatch.setattr(runner, "student_config", lambda *args: {
        "name": "gaussian", "dim": 5, "num_components": 3, "time_order": 2})
    monkeypatch.setattr(direct, "validation_protocol", lambda *args: {"selection": "direct_w1"})
    velocity_scores, direct_scores = iter([1., 2., 3.]), iter([5., 3., 4.])
    monkeypatch.setattr(runner, "validate_metric", lambda *args: next(velocity_scores))
    monkeypatch.setattr(direct, "validate_direct", lambda *args: (next(direct_scores), {}))
    monkeypatch.setattr(runner, "sample_mmfm_batch" if method == "mmfm" else "sample_mfm_batch",
        lambda *args: sampling.DistillationBatch(torch.zeros(4, 5), torch.full((4,), .5),
                                                target_velocity=torch.ones(4, 5)))
    runner.run(settings)
    selected = torch.load(tmp_path / "checkpoints/best.pt", weights_only=False)
    assert selected["step"] == 2 and selected["best_validation_loss"] == 3.
    assert selected["best_step"] == 2
    assert all(torch.equal(value, teacher_before[key]) for key, value in teacher.model.state_dict().items())
    settings.training.update(steps=3, resume_checkpoint=str(tmp_path / "checkpoints/last.pt"))
    runner.run(settings)
    resumed = torch.load(tmp_path / "checkpoints/last.pt", weights_only=False)
    assert resumed["step"] == 3 and resumed["best_step"] == 2
    retained = torch.load(tmp_path / "checkpoints/best.pt", weights_only=False)
    assert retained["step"] == 2 and retained["best_validation_loss"] == 3.


def test_pinned_teacher_scores_are_reused_without_rollout(tmp_path):
    path = tmp_path / "evaluation.json"
    path.write_text(json.dumps({"by_time": {"1": {"teacher_ode_emd": 0.25},
                                             "2": {"teacher_ode_emd": 0.75}}}))
    from flow2pc.utils.checkpoint import sha256
    evaluation = {"phase1_teacher_report": str(path),
                  "phase1_teacher_report_sha256": sha256(path)}
    protocol = {"selection": "direct_w1", "time_indices": [1, 2]}
    result = direct._phase1_baseline(evaluation, protocol)
    assert result["w1"] == pytest.approx(0.5)
    assert result["per_time_w1"] == {"1": 0.25, "2": 0.75}
    path.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        direct._phase1_baseline(evaluation, protocol)



@pytest.mark.parametrize("method", ["mfm", "mmfm"])
def test_cite_direct_uses_temporal_holdout_without_training_rows(method):
    data = dataset()
    data.source_info["profile"] = "cite5"
    teacher = SimpleNamespace(metadata=(
        {"method": "mmfm"} if method == "mmfm"
        else {"native_single_cell_provenance": {"family": "cite"}}))
    selected = direct.validation_protocol(
        data, teacher, {"seed": 42, "direct_validation_samples": 5,
                        "selection_metric": "direct_w1"},
        {"metric_space": "teacher", "solver": "euler_fixed", "ode_substeps": 100,
         "batch_size": 3})
    assert selected["profile"] == "cite5"
    assert selected["time_indices"] == [1]
    assert selected["source_index"] == 0
    assert len(data.train_marginals[1]) == 0



@pytest.mark.parametrize("method", ["mfm", "mmfm"])
def test_cell_tracking_direct_protocol_uses_five_validation_frames(method):
    frames = [torch.zeros(4, 2) for _ in range(115)]
    data = SimpleNamespace(dim=2, source_info={"profile": "cell_tracking"},
        normalization={}, times=torch.linspace(0, 1, 115), marginals=frames,
        validation_marginals=frames, observed_indices=list(range(115)), heldout_indices=[])
    teacher = SimpleNamespace(metadata=({"method": "mmfm"} if method == "mmfm"
                                    else {"format": "mfm_snapshots_v1"}))
    selected = direct.validation_protocol(data, teacher,
        {"selection_metric": "direct_w1", "direct_validation_samples": 4},
        {"metric_space": "dataset", "batch_size": 4})
    assert selected["time_indices"] == [24, 49, 74, 99, 114]
    assert selected["population_split"] == "validation"

