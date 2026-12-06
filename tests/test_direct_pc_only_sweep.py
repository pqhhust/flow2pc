"""Direct-only evaluation/resume regressions; run only with test authorization."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flow2pc.evaluation import metric_flow
from flow2pc.evaluation.config import resolve_evaluation


def test_direct_only_config_is_explicit_boolean_and_preserves_old_defaults():
    assert "direct_pc_only" not in resolve_evaluation({})
    assert resolve_evaluation({"direct_pc_only": True})["direct_pc_only"] is True
    for value in (1, "true", None):
        with pytest.raises(ValueError, match="direct_pc_only"):
            resolve_evaluation({"direct_pc_only": value})


def test_direct_only_never_integrates_and_preserves_full_mode_samples(monkeypatch, tmp_path):
    from test_distill_selection_and_metrics import Student, dataset

    monkeypatch.setattr(metric_flow, "emd", lambda real, pred, **kw:
                        float((real.mean(0) - pred.mean(0)).norm()))
    student = Student()
    teacher = SimpleNamespace(velocity=lambda x, t: torch.zeros_like(x))
    settings = {"samples": 4, "batch_size": 2, "ode_substeps": 1, "seed": 123}
    full = metric_flow.evaluate(student, teacher, dataset(), settings, "cpu", tmp_path / "full")

    def forbidden(*args, **kwargs):
        raise AssertionError("Direct-only mode must not query any ODE field")

    monkeypatch.setattr(metric_flow, "_rollout", forbidden)
    monkeypatch.setattr(student, "velocity", forbidden)
    teacher.velocity = forbidden
    direct = metric_flow.evaluate(student, teacher, dataset(),
                                  {**settings, "direct_pc_only": True}, "cpu", tmp_path / "direct")
    assert direct["evaluation_mode"] == "direct_pc_only"
    assert direct["direct_pc_emd_mean"] == full["direct_pc_emd_mean"]
    assert not any("ode" in key for key in direct if key != "evaluation_mode")
    with np.load(tmp_path / "full/trajectories.npz") as a, np.load(tmp_path / "direct/trajectories.npz") as b:
        assert np.array_equal(a["direct_pc"], b["direct_pc"])
        assert np.array_equal(a["reference_1"], b["reference_1"])
        assert "teacher_ode" not in b and "student_ode" not in b
    assert (tmp_path / "direct/comparison.png").is_file()
    assert json.loads((tmp_path / "direct/media.json").read_text())


def test_direct_only_sweep_keeps_run_identity_training_and_ranks_direct_pc(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    pilot = importlib.import_module("run_source_nll_pilot")
    flags = ["--method", "alicfm", "--datasets", "st", "--preset-subdir", "intensive",
             "--weights", ".1", "1", "--configs-per-dataset", "2", "--output-root", str(tmp_path)]
    full_args = pilot.parser().parse_args(flags)
    direct_args = pilot.parser().parse_args([*flags, "--direct-pc-only"])
    full, direct = pilot.build_runs(full_args), pilot.build_runs(direct_args)
    assert [r.name for r in full] == [r.name for r in direct]
    for a, b in zip(full, direct):
        assert a.output == b.output
        assert a.config["distillation"] == b.config["distillation"]
        assert pilot.batch.scientific_config(a.config) == pilot.batch.scientific_config(b.config)
        assert b.config["evaluation"]["direct_pc_only"] is True
    for run, mse, nll, score, distance in zip(direct, [.1, .2], [2., 1.], [-100., 100.], [20., 10.]):
        run.status = "complete"
        run.state = dict(best_step=20000, best_selection_score=score,
                         best_velocity_selection_score=mse, best_source_nll_per_dimension=nll)
        run.metrics = dict(direct_pc_emd_heldout=distance, evaluation_mode="direct_pc_only")
    pilot.summary(direct_args, direct, [], "complete")
    ranking = json.loads((tmp_path / "alicfm/st/best_direct_pc.json").read_text())
    assert ranking["best"][0]["run"] == direct[1].name
    assert ranking["selection_metric"] == "direct_pc_emd_heldout"
    assert ranking["retrospective"] is True


def test_direct_only_completion_is_not_mistaken_for_full_ode_completion(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    launcher = importlib.import_module("run_otpfm_distill_parallel")
    config = {"stage": "distill", "teacher": {"name": "alicfm"},
              "distillation": {"steps": 20000}, "evaluation": {"direct_pc_only": True}}
    run = launcher.Run("st", "fixture", config, tmp_path)
    (tmp_path / "checkpoints").mkdir()
    for name in ("best.pt", "last.pt"):
        (tmp_path / "checkpoints" / name).write_bytes(b"metadata-only-fixture")
    (tmp_path / "resolved_config.yaml").touch()
    (tmp_path / "eval/population").mkdir(parents=True)
    (tmp_path / "eval/comparison.png").touch()
    documents = {
        "status.json": dict(status="complete", steps=20000, best_step=1000, best_selection_score=.1),
        "manifest.json": dict(teacher_sha256="teacher", legacy_metadata_sha256=None, generator_sha256=None),
        "eval/metrics.json": dict(checkpoint_step=1000, evaluation_mode="direct_pc_only"),
        "eval/population/evaluation.json": dict(checkpoint_step=1000, evaluation_mode="direct_pc_only"),
        "eval/media.json": dict(comparison=str(tmp_path / "eval/comparison.png")),
    }
    for name, value in documents.items():
        (tmp_path / name).write_text(json.dumps(value))
    monkeypatch.setattr(launcher, "teacher_identity", lambda c: ("alicfm", "teacher", None, None))
    monkeypatch.setattr(launcher, "load_config", lambda path: config)
    launcher.inspect_run(run)
    assert run.status == "complete"
    config["evaluation"]["direct_pc_only"] = False
    launcher.inspect_run(run)
    assert run.status == "pending"
