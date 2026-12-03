"""Pilot contracts; do not execute without an explicit test request."""

import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
import yaml

from flow2pc.distill import mfm_mmfm_direct_sampling as direct, objectives as observed_nll, runner, sampling
from flow2pc.utils.experiment import ExperimentConfig
from flow2pc.utils.mfm_mmfm_config import validate_config, validate_resume_training


def test_phase2_nll_only_config_requires_explicit_objective_and_direct_selection():
    config = ExperimentConfig(
        teacher={"name": "metric_flow", "checkpoint_path": "flow.pt",
                 "options": {"geopath_checkpoint": "geopath.pt"}},
        dataset={"name": "mfm_snapshots"}, student={"pc_structure": "hclt"},
        training={"objective": "observed_nll_only", "init_checkpoint": "phase1/best.pt",
                  "init_checkpoint_sha256": "a" * 64,
                  "selection_metric": "direct_w1", "validation_scope": "observed_rows",
                  "validation_population_metrics": False},
        evaluation={"enabled": False, "metric_space": "dataset"},
    )
    validate_config(config)
    config.training.update(objective="velocity_observed_nll", observed_nll_weight=1.5)
    validate_config(config)
    config.training.pop("observed_nll_weight")
    config.training["objective"] = "velocity_mse"
    with pytest.raises(ValueError, match="init_checkpoint requires observed NLL"):
        validate_config(config)


def test_phase2_preflight_rejects_teacher_solver_or_population_drift(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/distill_phase2.py"
    spec = importlib.util.spec_from_file_location("distill_phase2_preflight", script)
    phase2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(phase2)
    monkeypatch.setattr(phase2, "_identity", lambda teacher, data: {"data": "same"})
    monkeypatch.setattr(direct, "_metric_transform", lambda data, protocol: (None, "raw"))
    report = {"space": "raw", "times": [0.0, 0.5],
              "protocol": {"primary_distance": "emd_w1", "settings": {
                  "source_split": "all", "reference_split": "all",
                  "solver": "euler_fixed", "ode_substeps": 100}},
              "by_time": {"1": {"source_index": 0, "reference_count": 3,
                                "teacher_ode_emd": 0.25}}}
    (tmp_path / "evaluation.json").write_text(json.dumps(report))
    data = SimpleNamespace(times=torch.tensor([0.0, 0.5]),
                           marginals=[torch.zeros(2, 1), torch.zeros(3, 1)])
    protocol = {"selection": "direct_w1", "time_indices": [1], "source_index": 0,
                "teacher_solver": {"solver": "euler_fixed", "ode_substeps": 100}}
    result = phase2.match_phase1_teacher(tmp_path, {"identity": {"data": "same"}},
                                         object(), data, protocol)
    assert result["metric"] == "w1"
    protocol["teacher_solver"]["solver"] = "dopri5"
    with pytest.raises(ValueError, match="solver"):
        phase2.match_phase1_teacher(tmp_path, {"identity": {"data": "same"}},
                                    object(), data, protocol)
    protocol["teacher_solver"].update(solver="euler_fixed", ode_substeps=100)
    report["protocol"]["settings"]["reference_split"] = "validation"
    (tmp_path / "evaluation.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="full source/reference"):
        phase2.match_phase1_teacher(tmp_path, {"identity": {"data": "same"}},
                                    object(), data, protocol)


def test_phase2_gpu_poll_keeps_unreadable_pid_in_memory_budget(monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/distill_phase2.py"
    spec = importlib.util.spec_from_file_location("distill_phase2_gpu_poll", script)
    phase2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(phase2)
    monkeypatch.setattr(phase2.subprocess, "check_output",
                        lambda *args, **kwargs: "123, GPU-selected, 900\n")

    original_read_bytes = Path.read_bytes

    def read_bytes(path):
        if str(path) == "/proc/123/cmdline":
            raise FileNotFoundError("PID exited after nvidia-smi snapshot")
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    assert phase2.repo_gpu_processes("GPU-selected") == {123: 900}


def test_phase2_uses_pinned_phase1_teacher_scores_without_rollout(tmp_path):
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


def test_observed_nll_per_dimension_has_gradient_and_rejects_nonfinite_rows():
    model = Density(dim=2)
    values = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    loss = observed_nll.observed_nll_per_dimension(model, values, 0.25)
    torch.testing.assert_close(loss, values.square().sum(1).mean() / 4)
    loss.backward()
    assert model.mean.grad is not None and model.mean.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="nonfinite"):
        observed_nll.observed_nll_per_dimension(model, torch.tensor([[float("nan"), 0.0]]), 0.25)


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


def test_observed_nll_never_reads_holdout_and_restores_dedicated_rng():
    data, model = dataset(), Density()
    data.marginals[1].fill_(float("nan"))
    rng = torch.Generator().manual_seed(30042)
    global_state = torch.get_rng_state()
    seen = set()
    for _ in range(20):
        state = rng.get_state()
        loss, index = observed_nll.training_observed_nll(model, data, 4, "cpu", rng)
        replay = torch.Generator()
        replay.set_state(state)
        repeated, repeated_index = observed_nll.training_observed_nll(model, data, 4, "cpu", replay)
        assert index == repeated_index and torch.equal(loss, repeated)
        values, time = model.seen[-1]
        assert time == pytest.approx(float(data.times[index]))
        assert torch.all(values == index)
        expected = (values - model.mean).square().sum(1).mean() / (2 * 5)
        torch.testing.assert_close(loss, expected)
        seen.add(index)
    assert seen == {0, 2, 3}
    assert torch.equal(torch.get_rng_state(), global_state)
    loss.backward()
    assert model.mean.grad is not None and torch.isfinite(model.mean.grad).all()
    data.observed_indices = [0, 1, 2]
    with pytest.raises(ValueError, match="non-heldout"):
        observed_nll.training_observed_nll(model, data, 4, "cpu", rng)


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


def test_sphere_direct_protocol_and_observed_nll_exclude_midpoint(monkeypatch):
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
    density = Density(3)
    for _ in range(8):
        _, index = observed_nll.training_observed_nll(density, data, 8, "cpu", torch.Generator().manual_seed(_))
        assert index in (0, 2)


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


def test_fold2_observed_nll_excludes_the_new_holdout():
    data, model = dataset(), Density()
    data.heldout_indices, data.observed_indices = [2], [0, 1, 3]
    data.train_marginals = [data.marginals[0], data.marginals[1], data.marginals[2][:0], data.marginals[3]]
    rng = torch.Generator().manual_seed(30042)
    seen = set()
    for _ in range(30):
        loss, index = observed_nll.training_observed_nll(model, data, 4, "cpu", rng)
        assert index != 2 and torch.isfinite(loss)
        seen.add(index)
    assert seen == {0, 1, 3}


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


def config(weight=0.5):
    return ExperimentConfig(teacher={"name": "mmfm", "checkpoint_path": "teacher.pt",
        "options": {"checkpoint_sha256": "a" * 64}}, dataset={"name": "mfm_snapshots"},
        student={"pc_structure": "hclt"}, training={
            "objective": "velocity_observed_nll", "observed_nll_weight": weight,
            "selection_metric": "direct_w1", "validation_scope": "observed_rows",
            "validation_population_metrics": False, "steps": 40000},
        evaluation={"enabled": False, "metric_space": "dataset"})


@pytest.mark.parametrize("weight", [0, 0.1, 0.5, 1])
def test_pilot_config_and_resume_bind_objective_and_seeds(weight):
    settings = config(weight)
    validate_config(settings)
    checkpoint = {"training_config": {"training": copy.deepcopy(settings.training)}}
    validate_resume_training(checkpoint, settings.training)
    for key, value in (("observed_nll_weight", weight + 1), ("objective", "velocity_mse"),
                       ("direct_validation_seeds", [10, 11, 12])):
        with pytest.raises(ValueError, match="Resume"):
            validate_resume_training(checkpoint, {**settings.training, key: value})
    settings.training["observed_nll_weight"] = float("nan")
    with pytest.raises(ValueError, match="nonnegative"):
        validate_config(settings)


@pytest.mark.parametrize("method", ["mmfm", "metric_flow"])
@pytest.mark.parametrize("weight", [0, 0.5])
def test_runner_uses_direct_selection_and_preserves_nll_rng(tmp_path, monkeypatch, method, weight):
    settings = config(weight)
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
    initial_rng = torch.Generator().manual_seed(30042).get_state()
    assert torch.equal(selected["observed_nll_rng"], initial_rng) == (weight == 0)
    assert all(torch.equal(value, teacher_before[key]) for key, value in teacher.model.state_dict().items())
    # The saved RNG restores the next supervised batch exactly.
    replay = torch.Generator()
    replay.set_state(selected["observed_nll_rng"])
    next_loss, next_index = observed_nll.training_observed_nll(Density(), data, 4, "cpu", replay)
    replay.set_state(selected["observed_nll_rng"])
    repeated, repeated_index = observed_nll.training_observed_nll(Density(), data, 4, "cpu", replay)
    assert next_index == repeated_index and torch.equal(next_loss, repeated)
    expected_rng = replay.get_state() if weight else selected["observed_nll_rng"]
    settings.training.update(steps=3, resume_checkpoint=str(tmp_path / "checkpoints/last.pt"))
    runner.run(settings)
    resumed = torch.load(tmp_path / "checkpoints/last.pt", weights_only=False)
    assert resumed["step"] == 3 and resumed["best_step"] == 2
    assert torch.equal(resumed["observed_nll_rng"], expected_rng)
    retained = torch.load(tmp_path / "checkpoints/best.pt", weights_only=False)
    assert retained["step"] == 2 and retained["best_validation_loss"] == 3.


def launcher_module():
    path = Path(__file__).resolve().parents[1] / "scripts/tune_multi5_direct.py"
    spec = importlib.util.spec_from_file_location("direct_pilot_launcher_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_summary_ranks_validation_not_final_full_w1(tmp_path):
    launcher = launcher_module()
    jobs = []
    for number, validation, full in ((1, 1., 9.), (2, 2., 1.)):
        run = tmp_path / f"trial-{number}"
        (run / "checkpoints").mkdir(parents=True)
        best = run / "checkpoints/best.pt"
        best.write_bytes(b"fixture")
        config_path = tmp_path / f"config-{number}.yaml"
        config_path.write_text("fixture")
        contract = {"selection": "direct_w1", "samples": 512, "seeds": launcher.VALIDATION_SEEDS,
                    "report_seeds": launcher.REPORT_SEEDS, "source_count": 7, "reference_count": 8}
        (run / "status.json").write_text(json.dumps({"status": "complete", "best_selection_score": validation,
                                                    "selection_protocol": contract}))
        report = {"method": "mfm", "selection_protocol": contract, "best_selection_score": validation,
                  "checkpoint_sha256": launcher.sha(best), "source_count": 7, "reference_count": 8,
                  "teacher": {"w1": 4., "sample_count": 7}, "checkpoint_step": 1000,
                  "student_direct": {"mean_w1": full, "std_w1": 0., "replicates": [
                      {"seed": s, "sample_count": 7, "reference_count": 8} for s in launcher.REPORT_SEEDS]},
                  "student_minus_teacher": full - 4.}
        (run / "evaluation.json").write_text(json.dumps(report))
        jobs.append({"run": str(run), "method": "mfm", "nll_weight": number,
                     "config": str(config_path), "config_sha256": launcher.sha(config_path)})
    (tmp_path / "sweep_manifest.json").write_text(json.dumps({"method": "mfm", "jobs": jobs}))
    summary = launcher.summarize(tmp_path, write=False)
    assert summary["best"]["run"] == jobs[0]["run"]
    assert summary["all_trials_complete"]

    # A completed run cannot enter the ranking if its full-point report was
    # made with fewer source points than the bound selection protocol.
    report_path = Path(jobs[0]["run"]) / "evaluation.json"
    incomplete = json.loads(report_path.read_text())
    incomplete["source_count"] -= 1
    report_path.write_text(json.dumps(incomplete))
    summary = launcher.summarize(tmp_path, write=False)
    assert summary["trials"][0]["status"] == "invalid"
    assert summary["best"]["run"] == jobs[1]["run"]
    assert not summary["all_trials_complete"]


@pytest.mark.parametrize("profile,dim", [("multi50", 50), ("multi100", 100)])
def test_multi_direct_trial_keeps_teacher_and_full_point_evaluation(tmp_path, profile, dim):
    launcher = launcher_module()
    teacher = {"name": "mfm", "checkpoint": f"{profile}/flow.ckpt",
               "params": {"geopath_checkpoint": f"{profile}/geopath.ckpt"}}
    template = {"seed": 42, "teacher": teacher, "data": {"name": "multi", "root": "input.h5ad"},
                "student": {"name": "hclt", "params": {}}, "distillation": {},
                "evaluation": {"metric_space": "teacher", "solver": "euler_fixed", "samples": 0},
                "output": {}, "wandb": {}}
    config = launcher.trial_config(template, "mfm", tmp_path / profile, 1.5, 40000,
                                   fold=1, num_latents=dim, profile=profile)
    assert config["teacher"] == teacher
    assert config["distillation"]["selection_metric"] == "direct_w1"
    assert config["distillation"]["observed_nll_weight"] == 1.5
    assert config["evaluation"]["enabled"] and config["evaluation"]["samples"] == 0
    assert config["evaluation"]["teacher_baseline_dir"].startswith(str(tmp_path / profile))
    assert config["wandb"]["group"] == f"{profile}-mfm-hclt"


def test_multi50_multi100_prepare_keeps_teacher_bindings_separate(tmp_path, monkeypatch):
    launcher = launcher_module()
    monkeypatch.setattr(launcher, "launchers", lambda: (object(), object()))
    monkeypatch.setattr("flow2pc.utils.metric_config.prepare", lambda config: None)

    def fake_template(base, args, batch, folds, profile):
        teacher = {"name": "mfm", "checkpoint": f"{profile}/flow.ckpt",
                   "params": {"geopath_checkpoint": f"{profile}/geopath.ckpt"}}
        template = {"seed": 42, "teacher": teacher, "data": {"name": "multi", "root": "input.h5ad"},
                    "student": {"name": "hclt", "params": {}}, "distillation": {},
                    "evaluation": {"metric_space": "teacher", "samples": 0},
                    "output": {}, "wandb": {}}
        return {1: template}, [{"profile": profile, "seed": 42, "heldout_index": 1,
                                "status": "ready"}]

    monkeypatch.setattr(launcher, "mfm_template", fake_template)
    monkeypatch.setattr(sys, "argv", ["tune_multi5_direct.py", "--prepare", "--methods", "mfm",
                                      "--profiles", "multi50", "multi100", "--fold", "1",
                                      "--num-latents", "64", "128", "--nll-weights",
                                      "0.5", "1", "1.5", "2", "--steps", "40000",
                                      "--output-root", str(tmp_path)])
    launcher.main()
    for profile in ("multi50", "multi100"):
        batches = list((tmp_path / "mfm-source-nll" / "tuning" / profile).iterdir())
        assert len(batches) == 1
        manifest = json.loads((batches[0] / "sweep_manifest.json").read_text())
        assert manifest["dataset"] == profile and len(manifest["jobs"]) == 8
        for job in manifest["jobs"]:
            config = yaml.safe_load(Path(job["config"]).read_text())
            assert config["teacher"]["checkpoint"] == f"{profile}/flow.ckpt"
            assert config["wandb"]["group"] == f"{profile}-mfm-hclt"
            assert config["distillation"]["steps"] == 40000
