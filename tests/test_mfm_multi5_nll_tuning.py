"""Tuning must rank loss-selected checkpoints by heldout direct-PC W1."""

import importlib.util
import json
from pathlib import Path


def load_tuner(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/mfm/nll/tune_multi5.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("test_multi5_nll_tuner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ranking_uses_direct_w1_not_validation_loss_and_is_per_fold(tmp_path, monkeypatch):
    tuner = load_tuner(monkeypatch)
    jobs = []
    for fold, trial, weight, loss, direct in (
        (1, "a", 0.1, 0.1, 5.0), (1, "b", 5.0, 0.9, 1.0),
        (2, "a", 0.1, 0.2, 0.7), (2, "b", 5.0, 0.8, 2.0),
    ):
        run = tmp_path / f"f{fold}-{trial}"
        (run / "checkpoints").mkdir(parents=True)
        (run / "checkpoints/best.pt").write_bytes(b"test checkpoint")
        (run / "status.json").write_text(json.dumps({
            "status": "complete", "best_selection_score": loss,
            "selection_protocol": {"selection": "velocity_source_nll", "weight": 1.0,
                                   "training_weight": weight},
        }))
        (run / "evaluation.json").write_text(json.dumps({
            "heldout_indices": [fold], "space": "teacher_input_coordinates",
            "checkpoint_step": 1000, "direct_pc_emd_heldout": direct,
        }))
        jobs.append({"fold": fold, "seed": 42, "trial": trial, "nll_weight": weight,
                     "run": str(run), "num_latents": 64, "learning_rate": 0.001})
    (tmp_path / "sweep_manifest.json").write_text(json.dumps({
        "jobs": jobs, "folds": [1, 2], "selection_nll_weight": 1.0,
        "checkpoint_selection": "common validation loss", "trial_ranking": "direct W1",
    }))
    summary = tuner.summarize(tmp_path, write=False)
    assert summary["best_by_fold"]["1"]["best"]["trial"] == "b"
    assert summary["best_by_fold"]["2"]["best"]["trial"] == "a"
    assert summary["best_by_fold"]["1"]["all_trials_complete"]


def test_missing_evaluation_does_not_produce_a_winner(tmp_path, monkeypatch):
    tuner = load_tuner(monkeypatch)
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints/best.pt").write_bytes(b"test checkpoint")
    (run / "status.json").write_text(json.dumps({
        "status": "complete", "best_selection_score": 0.2,
        "selection_protocol": {"selection": "velocity_source_nll", "weight": 1.0,
                               "training_weight": 1.0},
    }))
    (tmp_path / "sweep_manifest.json").write_text(json.dumps({
        "jobs": [{"fold": 1, "seed": 42, "trial": "a", "nll_weight": 1.0, "run": str(run)}],
        "folds": [1], "selection_nll_weight": 1.0,
        "checkpoint_selection": "loss", "trial_ranking": "direct W1",
    }))
    summary = tuner.summarize(tmp_path, write=False)
    assert summary["best_by_fold"]["1"]["best"] is None
    assert not summary["best_by_fold"]["1"]["all_trials_complete"]
