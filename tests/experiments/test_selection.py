"""One EMD-selected saved student, bound to one exact frozen teacher."""

import json
from pathlib import Path

import pytest

from flow2pc.experiments.selection import digest, select_student


@pytest.fixture
def experiment(tmp_path):
    teacher = tmp_path / "teacher/checkpoints/last.pt"
    teacher.parent.mkdir(parents=True)
    teacher.write_bytes(b"teacher-fixture")
    teacher.parent.parent.joinpath("manifest.json").write_text(json.dumps({
        "method": "alicfm", "checkpoint_sha256": digest(teacher),
        "checkpoint_relpath": "checkpoints/last.pt", "dataset": {"name": "beijing"},
    }))
    config = {"teacher": {"name": "alicfm", "checkpoint": str(teacher)}, "dataset": "beijing",
              "selection": {"student_roots": [str(tmp_path / "students")], "metric": "auto"}}

    def candidate(name, score, *, teacher_sha=None, report_step=10, space="raw", validation_score=None, seed=0):
        folder = tmp_path / "students" / name
        (folder / "checkpoints").mkdir(parents=True)
        (folder / "eval/population").mkdir(parents=True)
        (folder / "checkpoints/best.pt").write_bytes(b"selected-weights")
        (folder / "resolved_config.yaml").write_text("stage: distill\n")
        (folder / "manifest.json").write_text(json.dumps({
            "artifact_type": "student", "teacher_sha256": teacher_sha or digest(teacher),
            "legacy_metadata_sha256": None, "generator_sha256": None,
            "dataset": {"name": "beijing", "dim": 1}, "seed": seed,
            "settings": {"validation_scope": "heldout_times", "validation_batches": 4,
                         "validation_batch_size": 128}, "sampler": "border_ot",
            "validation_protocol": {"time_indices": [1], "selection": "mean_velocity_MSE"},
        }))
        (folder / "status.json").write_text(json.dumps({"status": "complete", "best_step": 10,
                                                       "best_selection_score": validation_score}))
        (folder / "eval/population/evaluation.json").write_text(json.dumps({
            "checkpoint_step": report_step, "student_ode_emd_heldout": score,
            "teacher_ode_emd_heldout": 2., "direct_pc_emd_heldout": 100 - score,
            "heldout_indices": [1], "space": space, "protocol": {"origin": "earliest"},
        }))
        return folder

    return config, candidate


def test_selection_uses_ode_emd_and_rejects_wrong_teacher_or_report(experiment):
    config, candidate = experiment
    candidate("worse", 4)
    chosen = candidate("best", 2)
    candidate("foreign", .01, teacher_sha="other-teacher")
    candidate("wrong-step", .001, report_step=5)
    selected = select_student(config)
    assert selected["checkpoint"] == str(chosen / "checkpoints/best.pt")
    assert selected["candidate_count"] == 2
    assert len(selected["rejected"]) == 2
    assert selected["metric"] == "student_ode_emd_heldout"


def test_incomparable_emd_units_cannot_be_ranked(experiment):
    config, candidate = experiment
    candidate("raw", 3)
    candidate("standardized", .1, space="standardized")
    with pytest.raises(ValueError, match="protocols/units differ"):
        select_student(config)


def test_launch_pin_keeps_selection_fixed_when_another_candidate_completes(experiment):
    config, candidate = experiment
    chosen = candidate("first", 3)
    config["selection"]["pinned_checkpoint"] = str(chosen / "checkpoints/best.pt")
    candidate("finished-later", 2)
    selected = select_student(config)
    assert Path(selected["run_dir"]) == chosen
    assert selected["candidate_count"] == 2


def test_single_cell_profiles_use_saved_family_and_dimension(experiment):
    config, candidate = experiment
    candidate("single-cell", 3)
    manifest_path = Path(config["teacher"]["checkpoint"]).parent.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["dataset"] = {"name": "cite", "dim": 50}
    manifest_path.write_text(json.dumps(manifest))
    config["dataset"] = "cite50"
    assert select_student(config)["score"] == 3
    config["dataset"] = "cite100"
    with pytest.raises(ValueError, match="dataset differs"):
        select_student(config)


def test_mse_selection_ignores_emd_ranking_and_records_unfinished_sweep(experiment):
    config, candidate = experiment
    config["selection"]["metric"] = "validation_selection_score"
    chosen = candidate("mse-winner", 100., validation_score=.01)
    candidate("emd-winner", 1., validation_score=.2)
    root = Path(config["selection"]["student_roots"][0])
    (root / "selected_student.json").write_text(json.dumps({
        "teacher_sha256": digest(config["teacher"]["checkpoint"]), "planned": 100,
    }))
    selected = select_student(config)
    assert selected["checkpoint"] == str(chosen / "checkpoints/best.pt")
    assert selected["score"] == .01
    assert selected["teacher_emd"] == 2.
    assert selected["selection_final"] is False
    assert selected["selection_cohorts"][0]["eligible_completed"] == 2


def test_mse_selection_rejects_incomparable_validation_queries(experiment):
    config, candidate = experiment
    config["selection"]["metric"] = "validation_selection_score"
    candidate("seed0", 5., validation_score=.01, seed=0)
    candidate("seed1", 1., validation_score=.001, seed=1)
    with pytest.raises(ValueError, match="protocols/units differ"):
        select_student(config)


def test_mse_launch_pin_survives_new_completed_candidate(experiment):
    config, candidate = experiment
    config["selection"]["metric"] = "validation_selection_score"
    chosen = candidate("first", 5., validation_score=.02)
    config["selection"]["pinned_checkpoint"] = str(chosen / "checkpoints/best.pt")
    candidate("later", 1., validation_score=.001)
    assert select_student(config)["checkpoint"] == config["selection"]["pinned_checkpoint"]


@pytest.mark.parametrize("value", [None, -1., float("nan"), float("inf")])
def test_missing_or_invalid_validation_score_is_not_replaced_by_emd(experiment, value):
    config, candidate = experiment
    config["selection"]["metric"] = "validation_selection_score"
    candidate("invalid", .001, validation_score=value)
    with pytest.raises(ValueError, match="No completed, teacher-matched candidate"):
        select_student(config)


def combined_candidate(candidate, name="combined", *, weight=1.5):
    folder = candidate(name, 3., validation_score=.05 - weight * .4)
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["settings"].update(checkpoint_selection="validation_objective", source_nll_weight=weight)
    manifest["source_density_protocol"] = {"time_index": 0, "model_time": 0., "validation_split": "val"}
    path.write_text(json.dumps(manifest))
    path = folder / "status.json"
    state = json.loads(path.read_text())
    state.update(checkpoint_selection="validation_objective", source_nll_weight=weight,
                 best_velocity_selection_score=.05, best_source_nll_per_dimension=-.4)
    path.write_text(json.dumps(state))
    return folder


def test_signed_combined_objective_and_pin_provenance(experiment):
    config, candidate = experiment
    chosen = combined_candidate(candidate)
    config["selection"].update(metric="validation_objective",
                               pinned_checkpoint=str(chosen / "checkpoints/best.pt"))
    selected = select_student(config)
    assert selected["score"] == pytest.approx(-.55)
    assert selected["teacher_emd"] == 2.
    assert "explicit pinned" in selected["across_runs_selection"]
    assert "combined validation" in selected["within_run_selection"]


def test_combined_score_cannot_be_mislabeled_as_velocity_mse(experiment):
    config, candidate = experiment
    combined_candidate(candidate)
    config["selection"]["metric"] = "validation_selection_score"
    with pytest.raises(ValueError, match="request validation_objective explicitly"):
        select_student(config)


def test_combined_score_must_match_saved_components(experiment):
    config, candidate = experiment
    folder = combined_candidate(candidate)
    path = folder / "status.json"
    state = json.loads(path.read_text())
    state["best_selection_score"] = -10.
    path.write_text(json.dumps(state))
    config["selection"]["metric"] = "validation_objective"
    with pytest.raises(ValueError, match="disagrees with its MSE/NLL"):
        select_student(config)


def test_combined_scores_with_different_weights_are_not_ranked(experiment):
    config, candidate = experiment
    combined_candidate(candidate, "weight1", weight=1.)
    combined_candidate(candidate, "weight2", weight=2.)
    config["selection"]["metric"] = "validation_objective"
    with pytest.raises(ValueError, match="protocols/units differ"):
        select_student(config)


@pytest.mark.parametrize("metric,teacher_metric", [
    ("direct_pc_emd_heldout", "teacher_ode_emd_heldout"),
    ("direct_pc_emd_mean", "teacher_ode_emd_mean"),
    ("direct_pc_w2_heldout", "teacher_ode_w2_heldout"),
    ("direct_pc_w2_mean", "teacher_ode_w2_mean"),
])
def test_direct_selection_uses_requested_distance_and_records_initial_nll_checkpoint(experiment, metric, teacher_metric):
    config, candidate = experiment
    first = candidate("ode-winner", 1.)
    chosen = candidate("pc-winner", 3.)
    for folder, distance in ((first, 5.), (chosen, 2.)):
        path = folder / "eval/population/evaluation.json"
        report = json.loads(path.read_text())
        report.update({metric: distance, teacher_metric: 1.5})
        path.write_text(json.dumps(report))
        path = folder / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["settings"].update(checkpoint_selection="validation_objective", source_nll_weight=1.)
        path.write_text(json.dumps(manifest))
        path = folder / "status.json"
        state = json.loads(path.read_text())
        state.update(checkpoint_selection="validation_objective", best_selection_score=-.4)
        path.write_text(json.dumps(state))
    config["selection"]["metric"] = metric
    selected = select_student(config)
    assert selected["checkpoint"] == str(chosen / "checkpoints/best.pt")
    assert selected["score"] == 2.
    assert selected["teacher_emd"] == 1.5
    assert selected["teacher_reference_metric"] == teacher_metric
    assert "direct-PC" in selected["across_runs_selection"]
    assert "initial NLL" in selected["within_run_selection"]


def test_hash_pinned_student_cannot_be_silently_replaced(experiment):
    config, candidate = experiment
    folder = candidate("pinned", 1.)
    path = folder / "checkpoints/best.pt"
    config["selection"].update(pinned_checkpoint=str(path), pinned_checkpoint_sha256=digest(path))
    assert select_student(config)["checkpoint"] == str(path)
    path.write_bytes(b"different weights")
    with pytest.raises(ValueError, match="SHA256 changed"):
        select_student(config)
