"""Recovered evaluation behavior. These definitions require explicit test execution."""

import numpy as np
import pytest
import torch
from torch import nn

from flow2pc.data.temporal import SpatialTranscriptomics
from flow2pc.evaluation.config import resolve_evaluation
from flow2pc.evaluation.ode import emd, rollout
from flow2pc.evaluation.runner import evaluate


class ConstantField(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_parameter(
            "anchor", nn.Parameter(torch.zeros(1), requires_grad=False)
        )
        self.manifest = {"method": "fixture", "checkpoint_sha256": "constant-field"}

    def velocity(self, values, time):
        return torch.ones_like(values)

    def ode_velocity(self, time, values):
        return self.velocity(values, time)


def test_emd_uses_population_matching_and_euclidean_cost():
    cloud = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    assert emd(cloud, cloud.flip(0)) == 0
    assert abs(emd(cloud, cloud + torch.tensor([0.0, 2.0])) - 2.0) < 1e-10


def test_teacher_student_rollouts_use_identical_source_particles_and_times():
    model = ConstantField()
    source, times = torch.randn(5, 2), torch.tensor([0.0, 1 / 3, 2 / 3, 1.0])
    settings = resolve_evaluation({"solver": "rk4", "batch_size": 2, "ode_steps": 7})
    teacher, nfe = rollout(model, source, times, settings)
    student, student_nfe = rollout(model, source, times, settings, student=True)
    torch.testing.assert_close(teacher, source[None] + times[:, None, None])
    torch.testing.assert_close(student, teacher, rtol=0, atol=0)
    assert nfe == student_nfe


def test_st_evaluation_saves_clean_he_comparison_and_teacher_reference(tmp_path):
    from PIL import Image

    directory = tmp_path / "spatial_transcriptomics/aligned"
    (directory / "aligned_spots").mkdir(parents=True)
    (directory / "ref_U5_warped_images").mkdir()
    for slide in range(2, 6):
        cloud = np.tile([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0]], (3, 1))
        np.savetxt(
            directory / f"aligned_spots/U{slide}_tumor_coordinates.csv",
            cloud,
            delimiter=",",
        )
        Image.fromarray(np.zeros((12, 12, 3), dtype=np.uint8)).save(
            directory / f"ref_U5_warped_images/U{slide}_aligned_to_U5.tif"
        )
    dataset = SpatialTranscriptomics(
        name="st", root=tmp_path, seed=3, params={"heldout_index": 1}
    )
    settings = resolve_evaluation(
        {
            "enabled": True,
            "solver": "rk4",
            "num_samples": 4,
            "metric_samples": 4,
            "ode_steps": 4,
        }
    )
    teacher = ConstantField()
    result = evaluate(teacher, dataset, settings, tmp_path / "teacher/eval")
    comparison = evaluate(
        teacher,
        dataset,
        settings,
        tmp_path / "student/eval",
        student=ConstantField(),
        reference_dir=tmp_path / "teacher/eval",
    )
    assert result["teacher_heldout_emd"] == comparison["teacher_heldout_emd"]
    assert comparison["student_heldout_emd"] == comparison["teacher_heldout_emd"]
    assert comparison["teacher_student_max_paired_rmse_raw"] == 0
    for name in (
        "st_he_overlay.png",
        "teacher_overlay.png",
        "student_overlay.png",
        "metrics.json",
        "media.json",
        "marginal_metrics.csv",
        "predictions.pt",
    ):
        assert (tmp_path / "student/eval" / name).is_file()


@pytest.mark.parametrize("metric_space", ("historical", "raw"))
def test_whitened_single_cell_evaluation_accepts_empty_heldout_splits(
    tmp_path, metric_space
):
    import h5py

    from flow2pc.data.real.single_cell import SingleCell
    from flow2pc.evaluation.figures import save_figures

    directory = tmp_path / "single_cell"
    directory.mkdir()
    with h5py.File(directory / "op_cite_inputs_0.h5ad", "w") as handle:
        handle.create_dataset("obsm/X_pca", data=np.arange(240, dtype=np.float32).reshape(48, 5))
        handle.create_dataset("obs/day", data=np.repeat([2, 3, 4, 7], 12))
    dataset = SingleCell(
        name="cite", root=tmp_path, seed=42,
        params={"dim": 5, "heldout_index": 1, "normalise": True,
                "whiten": True, "preprocessing_protocol": "native_all"},
    )
    for split in ("train", "val"):
        empty = dataset.get_marginal(1, split).materialize()
        assert empty.shape == (0, 5)
        assert empty.dtype == torch.float32
    paths = torch.stack([
        dataset.get_marginal(index, "all").materialize()[:8]
        for index in range(4)
    ])
    files = save_figures(
        dataset, paths, None, tmp_path, {"metric_space": metric_space}
    )
    assert files["teacher_marginals"].is_file()

    # A student comparison also inverts full [time, cells, features] paths for
    # paired raw-coordinate errors. Teacher-only figures use 2D slices instead.
    output = tmp_path / "student_eval"
    settings = resolve_evaluation({
        "enabled": True, "solver": "rk4", "num_samples": 8,
        "metric_samples": 8, "batch_size": 4, "ode_steps": 4,
        "metric_space": metric_space,
    })
    result = evaluate(
        ConstantField(), dataset, settings, output,
        student=ConstantField(), checkpoint_step=7,
    )
    assert result["teacher_student_max_paired_rmse_raw"] == 0
    assert result["student_mean_emd"] == result["teacher_mean_emd"]
    assert result["checkpoint_step"] == 7
    for filename in ("metrics.json", "media.json", "comparison_marginals.png"):
        assert (output / filename).is_file()

def test_main_result_phase1_recipes_use_requested_full_population_protocols(tmp_path):
    import json

    from scripts.mmfm import distill_main_results as mmfm

    teacher_run = tmp_path / "teacher"
    teacher_run.mkdir()
    (teacher_run / "resolved_config.json").write_text(json.dumps({
        "evaluation": {"samples": 128, "source_split": "validation",
                       "reference_split": "validation", "metric_space": "dataset"}}))
    for profile in ("gom", "beijing", "cell_tracking", "st", "lidar"):
        record = {"profile": profile, "run": str(teacher_run), "seed": 42,
                  "checkpoint": str(teacher_run / "best.pt"),
                  "checkpoint_sha256": "a" * 64, "dataset": "mfm_snapshots",
                  "data_root": str(tmp_path / "data")}
        evaluation = mmfm.make_config(record, tmp_path / profile, wandb_mode="disabled")["evaluation"]
        assert (evaluation["samples"], evaluation["source_split"],
                evaluation["reference_split"]) == (0, "all", "all")
        if profile in ("gom", "beijing"):
            assert evaluation["transport_w2_population_policy"] == "full"
        if profile == "st":
            assert (evaluation["metric_space"], evaluation["solver"],
                    evaluation["ode_substeps"], evaluation["rollout_origin"]) == (
                    "raw", "rk4_global", 100, "earliest")

    mfm_record = {"kind": "snapshot", "profile": "arch", "seed": 42,
                  "flow": str(tmp_path / "flow.pt"),
                  "geopath": str(tmp_path / "geopath.pt"), "data_root": str(tmp_path / "data")}
    arch = mmfm._launcher.make_config(mfm_record, tmp_path, tmp_path / "arch",
                                     wandb_mode="disabled")["evaluation"]
    assert (arch["samples"], arch["source_split"], arch["reference_split"],
            arch["metric_space"], arch["solver"], arch["ode_substeps"]) == (
            0, "all", "all", "raw", "euler_fixed", 100)


def test_phase1_teacher_settings_match_student_script_overrides():
    from flow2pc.evaluation.pretrain_phase1 import pretrain_settings_for, settings_for
    from scripts.reevaluate_phase1 import settings_for as student_settings

    saved = {"samples": 128, "time_indices": [1], "source_split": "validation",
             "reference_split": "validation", "metric_space": "dataset"}
    for method, profile in (("mmfm", "gom"), ("mmfm", "beijing"),
                            ("mmfm", "st"), ("mmfm", "cell_tracking"),
                            ("mfm", "arch"), ("mfm", "cite5")):
        teacher = settings_for(method, profile, saved)
        assert teacher == student_settings(method, profile, saved)
        assert (teacher["samples"], teacher["source_split"], teacher["reference_split"]) == (0, "all", "all")
        assert "time_indices" not in teacher
    assert settings_for("mmfm", "gom", saved)["transport_w2_population_policy"] == "full"
    assert (settings_for("mmfm", "gom", saved)["solver"],
            settings_for("mmfm", "gom", saved)["ode_substeps"]) == ("euler_fixed", 100)
    assert settings_for("mmfm", "st", saved)["solver"] == "rk4_global"
    assert settings_for("mfm", "arch", saved)["solver"] == "euler_fixed"
    assert pretrain_settings_for("mmfm", "cell_tracking", {"seed": 1234, "solver": "rk4"}) == (
        student_settings("mmfm", "cell_tracking", {"seed": 2026, "batch_size": 128,
                                                     "metric_space": "dataset", "solver": "euler_fixed",
                                                     "ode_substeps": 100, "rollout_origin": "earliest"}))
    assert pretrain_settings_for("mfm", "cite5", {}, native=True)["metric_space"] == "teacher"
    assert pretrain_settings_for("mfm", "st", {})["solver"] == "rk4_global"


def test_teacher_phase1_uses_shared_ode_evaluator_without_student(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from flow2pc.evaluation import metric_flow, pretrain_phase1
    from flow2pc.pretrain.models.mmfm import adapter

    checkpoint = tmp_path / "checkpoints/best.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"checkpoint")
    data = SimpleNamespace(source_info={"profile": "gom"})
    teacher = SimpleNamespace(metadata={"dataset_profile": {"profile": "gom"},
                                        "dataset_identity": {"id": "bound"}})
    monkeypatch.setattr(adapter, "load_teacher", lambda options, device: teacher)
    monkeypatch.setattr(adapter, "load_teacher_data", lambda loaded: data)
    captured = {}

    def evaluate(student, loaded, loaded_data, settings, device, destination):
        captured.update(student=student, teacher=loaded, data=loaded_data,
                        settings=settings, destination=destination)
        return {"protocol": {"settings": settings}, "by_time": {}}

    monkeypatch.setattr(metric_flow, "evaluate", evaluate)
    report = pretrain_phase1.evaluate_teacher("mmfm", checkpoint, tmp_path / "new-eval",
                                              saved_settings={"samples": 128}, device="cpu")
    assert captured["student"] is None
    assert captured["teacher"] is teacher and captured["data"] is data
    assert captured["settings"]["samples"] == 0
    assert captured["settings"]["transport_w2_population_policy"] == "full"
    assert report["checkpoint_sha256"] and report["evaluation_protocol"] == "phase1_full_population_v1"


def test_pretrain_reevaluation_has_separate_teacher_inventory(monkeypatch, tmp_path):
    import json

    from scripts import reevaluate_pretrain

    run = tmp_path / "mmfm/main results/gom"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints/best.pt").write_bytes(b"teacher")
    (run / "status.json").write_text(json.dumps({"status": "complete"}))
    (run / "resolved_config.json").write_text(json.dumps({"evaluation": {"seed": 1234}}))
    monkeypatch.setattr(reevaluate_pretrain, "PRETRAIN", tmp_path)
    records = reevaluate_pretrain.inventory()
    assert len(records) == 1
    assert records[0]["role"] == "teacher"
    assert records[0]["status"] == "ready"
    assert records[0]["settings"]["seed"] == 2026
