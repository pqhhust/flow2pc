"""Contracts for the second remaining-7 sweep; run only with test authorization."""

import importlib.util
import json
from pathlib import Path

import pytest

from flow2pc.distill.runner import metric_validation_due
from flow2pc.utils.mfm_mmfm_config import validate_resume_training


def launcher():
    path = Path(__file__).resolve().parents[1] / "scripts/run_mfm_mmfm_source_nll.py"
    spec = importlib.util.spec_from_file_location("remaining7_v2_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_grid_has_52_unique_trials_and_expected_boundaries():
    module = launcher()
    rows = [(m, p, t) for m, p in module.REMAINING_7_TARGETS
            for t in module.remaining_7_v2_trials(m, p)]
    assert len(rows) == 52
    assert len({(m, p, t["weight"], t["lr"]) for m, p, t in rows}) == 52
    for method, profile, trial in rows:
        assert trial["steps"] == 10000
        assert trial["min_selection_step"] == 250
        assert trial["num_latents"] == 64 and trial["time_embedding_dim"] == 32
        if profile in ("beijing", "gom", "lidar", "sphere"):
            assert trial["lr"] == 3e-4
            assert trial["weight"] in (0.05, 0.1, 0.25, 0.5)
    assert module.remaining_7_v2_trials("mfm", "cite50") == []
    with pytest.raises(ValueError, match="250"):
        module.remaining_7_v2_trials("mfm", "arch", steps_override=100)


def test_validation_schedule_and_default_compatibility():
    settings = {"early_validate_every": 250, "early_validate_until": 2000,
                "validate_every": 1000}
    assert [s for s in range(1, 3501) if metric_validation_due(s, 3500, settings)] == [
        1, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 3000, 3500]
    assert [s for s in range(1, 2001) if metric_validation_due(s, 2000, {})] == [1, 1000, 2000]


def test_resume_rejects_changed_early_validation_schedule():
    old = {"objective": "velocity_mse", "early_validate_until": 2000,
           "early_validate_every": 250, "validate_initial": True}
    checkpoint = {"training_config": {"training": old}}
    validate_resume_training(checkpoint, {**old, "steps": 40000})
    with pytest.raises(ValueError, match="early_validate_until"):
        validate_resume_training(checkpoint, {**old, "early_validate_until": 0})


def test_v2_ranking_ignores_report_metric(tmp_path):
    module = launcher()
    jobs = []
    for index, (validation, report) in enumerate(((0.2, 0.9), (0.3, 0.1))):
        run = tmp_path / str(index)
        run.mkdir()
        (run / "status.json").write_text(json.dumps({"status": "complete", "best_selection_score": validation}))
        (run / "evaluation.json").write_text(json.dumps({"checkpoint_step": 250,
            "student_direct": {"mean_w2": report}, "teacher": {"w2": 0.4}}))
        jobs.append({"method": "mfm", "profile": "beijing", "fold": "holdouts-2-5-8-11",
            "seed": 42, "num_latents": 64, "source_nll_weight": 0.1,
            "steps": 10000, "lr": 3e-4, "run": str(run), "config": "unused"})
    (tmp_path / "sweep_manifest.json").write_text(json.dumps({"ranking_metric": "validation", "jobs": jobs}))
    result = module.summarize_batch(tmp_path, write=False)
    best = next(iter(result["best_by_dataset"].values()))["best"]
    assert best["run"] == str(tmp_path / "0")
