"""Initial-density sweep contracts; execute only with explicit test authorization."""

import csv
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from flow2pc.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def launcher(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("run_source_nll_pilot")


def test_balanced_initial_grid_preserves_protocol_and_repeats_exactly(monkeypatch, tmp_path):
    pilot = launcher(monkeypatch)
    args = pilot.parser().parse_args([
        "--method", "alicfm", "--datasets", "st", "cite100", "--preset-subdir", "intensive",
        "--weights", ".1", "1", "--learning-rates", ".001", ".003",
        "--latents", "128", "256", "--time-features", "16", "32",
        "--step-budgets", "20000", "--configs-per-dataset", "8", "--output-root", str(tmp_path),
    ])
    runs = pilot.build_runs(args)
    assert len(runs) == len({r.output for r in runs}) == 16
    assert [r.name for r in runs] == [r.name for r in pilot.build_runs(args)]
    assert [r.dataset for r in runs] == ["st", "cite100"] * 8
    for dataset in ("st", "cite100"):
        selected = [r for r in runs if r.dataset == dataset]
        first_round = selected[:4]
        assert {(r.config["distillation"]["source_nll_weight"], r.config["distillation"]["lr"])
                for r in first_round} == {(.1, .001), (.1, .003), (1., .001), (1., .003)}
        original = load_config(ROOT / f"configs/distill/alicfm/source_anchor/alicfm_{dataset}_hclt.yaml")
        for run in selected:
            cfg = run.config
            assert cfg["teacher"] == original["teacher"]
            assert cfg["evaluation"] == original["evaluation"]
            assert cfg["distillation"]["sampler"] == original["distillation"]["sampler"]
            assert cfg["distillation"]["checkpoint_selection"] == "validation_objective"
            assert cfg["distillation"]["source_nll_validation"] is True
            assert "observed_nll_weight" not in cfg["distillation"]
            assert "init_checkpoint" not in cfg["distillation"]
    assert not tmp_path.exists() or not list(tmp_path.iterdir())


def test_source_frontier_never_compares_weighted_losses_or_test_distance(monkeypatch, tmp_path):
    pilot = launcher(monkeypatch)
    args = pilot.parser().parse_args([
        "--method", "alicfm", "--datasets", "st", "--preset-subdir", "intensive",
        "--weights", ".1", "1", "3", "--configs-per-dataset", "3", "--output-root", str(tmp_path),
    ])
    runs = pilot.build_runs(args)
    # Candidate 2 has the lowest weighted score/test W1 but is dominated on both validation components.
    for run, mse, nll, score, distance in zip(runs, [.1, .2, .3], [2., 1., 3.], [1., 2., -100.], [10., 20., .001]):
        run.status = "complete"
        run.state = dict(best_step=1000, best_selection_score=score,
                         best_velocity_selection_score=mse, best_source_nll_per_dimension=nll)
        run.metrics = dict(direct_pc_emd_heldout=distance, teacher_ode_emd_heldout=100.)
    pilot.summary(args, runs, [], "complete")
    saved = json.loads((tmp_path / "alicfm/st/validation_frontier.json").read_text())
    assert {r["run"] for r in saved["candidates"]} == {runs[0].name, runs[1].name}
    rows = list(csv.DictReader((tmp_path / "summary.csv").open()))
    assert float(rows[0]["validation_velocity_mse"]) == .1
    assert float(rows[0]["source_validation_nll_at_selected_checkpoint"]) == 2.
    assert rows[0]["source_validation_nll_at_velocity_best"] == ""


@pytest.mark.parametrize("direct_only", [False, True])
def test_initial_combined_trainer_selects_both_components_and_restores_them(monkeypatch, tmp_path, direct_only):
    import torch
    from flow2pc.distill import runner
    from flow2pc.distill.sampling import DistillationBatch

    class Density(torch.nn.Module):
        dim = 1

        def __init__(self):
            super().__init__()
            self.mean = torch.nn.Parameter(torch.tensor(1.5))

        def log_prob(self, values, time):
            assert float(time) == 0.
            return -(values[:, 0] - self.mean).square() / 2

        def velocity(self, values, time):
            return self.mean.expand_as(values)

    teacher = torch.nn.Linear(1, 1).eval().requires_grad_(False)
    teacher.manifest = {"method": "alicfm"}
    teacher.velocity = lambda x, t, context=None: torch.full_like(x, 2.)
    teacher_path = tmp_path / "teacher.pt"
    teacher_path.write_bytes(b"frozen")
    values = torch.ones(8, 1)
    data = SimpleNamespace(dim=1, observed=[0, 1],
        metadata=SimpleNamespace(name="fixture", model_times=[0., 1.]),
        contract=lambda: {"name": "fixture", "dim": 1},
        get_marginal=lambda i, split: SimpleNamespace(materialize=lambda: values))
    config = dict(stage="distill", seed=0, teacher={"checkpoint": str(teacher_path)},
        student={"name": "hclt", "params": {"num_latents": 2, "time_embedding_dim": 2}},
        output={"dir": str(tmp_path / "run")}, logging={"mode": "disabled", "project": "flow2pc"},
        evaluation={"enabled": False}, distillation=dict(device="cpu", steps=2, lr=.01,
            batch_size=4, validation_batches=1, validation_batch_size=4, source_nll_weight=1.5,
            checkpoint_selection="validation_objective", validation_population_metrics=False,
            validate_every=1, checkpoint_every=1, log_every=1, resume=True))
    monkeypatch.setattr(runner, "prepare", lambda cfg: (teacher, data, "border_ot"))
    monkeypatch.setattr(runner, "build_student", lambda *a, **kw: Density())
    monkeypatch.setattr(runner, "initialize_source", lambda *a: None)
    monkeypatch.setattr(runner, "prepare_validation", lambda *a: ({}, 1.))
    monkeypatch.setattr(runner, "sample_batch", lambda *a, **kw:
                        DistillationBatch(values[:4], torch.ones(4) * .5))
    source_scores, velocity_scores = iter([3., 2., 0.]), iter([.1, .2])
    monkeypatch.setattr(runner, "validate_source_density", lambda *a: next(source_scores))
    monkeypatch.setattr(runner, "validate", lambda *a: {"selection_score": next(velocity_scores)})
    evaluated = []
    if direct_only:
        from flow2pc.evaluation import metric_flow, runner as historical

        config["evaluation"] = {"enabled": True, "direct_pc_only": True}

        def forbidden(*a, **kw):
            raise AssertionError("Direct-only training completion must skip historical ODE evaluation")

        def population(student, teacher, view, settings, device, output):
            assert settings["direct_pc_only"] is True
            evaluated.append(student.mean.item())
            output.mkdir(parents=True, exist_ok=True)
            (output / "comparison.png").touch()
            (output / "media.json").write_text(json.dumps({"comparison": str(output / "comparison.png")}))
            return {"evaluation_mode": "direct_pc_only", "direct_pc_emd_mean": 1., "by_time": {}}

        monkeypatch.setattr(historical, "evaluate", forbidden)
        monkeypatch.setattr(metric_flow, "from_ali_dataset", lambda data: data)
        monkeypatch.setattr(metric_flow, "evaluate", population)
    selected_path = runner._run_ali(config)
    selected = torch.load(selected_path, weights_only=True)
    assert selected["step"] == selected["best_step"] == 2
    assert selected["best_selection_score"] == pytest.approx(.2)
    assert selected["best_velocity_selection_score"] == pytest.approx(.2)
    assert selected["best_source_nll_per_dimension"] == 0.
    assert selected["binding"]["objective"] == "teacher_velocity_MSE_plus_initial_NLL"
    assert "initial-time validation NLL" in selected["binding"]["source_density_protocol"]["checkpoint_selection"]
    # Completed resume must restore velocity and density components with no extra updates/validation.
    def forbid_reinitialization(*args):
        raise AssertionError("Resume must preserve the saved density weights")

    monkeypatch.setattr(runner, "initialize_source", forbid_reinitialization)
    assert runner._run_ali(config) == selected_path
    status = json.loads((selected_path.parents[1] / "status.json").read_text())
    assert status["best_velocity_selection_score"] == pytest.approx(.2)
    assert status["best_source_nll_per_dimension"] == 0.
    if direct_only:
        assert evaluated == [selected["state_dict"]["mean"].item()] * 2
        metrics = json.loads((selected_path.parents[1] / "eval/metrics.json").read_text())
        assert metrics["checkpoint_step"] == 2
        assert metrics["evaluation_mode"] == "direct_pc_only"
