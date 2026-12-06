"""Config/queue guards; no model work is allowed during previews."""

from pathlib import Path

import pytest

from flow2pc.experiments import parallel
from flow2pc.utils.config import load_config

ROOT = Path(__file__).resolve().parents[2]


def test_all_e3_1_configs_are_evaluation_only_and_have_one_teacher():
    presets = list((ROOT / "configs/experiments/e3_1").rglob("*.yaml"))
    assert presets
    for path in presets:
        config = load_config(path)
        assert config["stage"] == "evaluate"
        assert config["experiment"] == "e3_1"
        assert config["logging"]["project"] == "flow2pc"
        assert config["evaluation"]["levels"] == [.5, .7, .9, .95]
        assert "distillation" not in config and "training" not in config
    with pytest.raises(ValueError, match="stage: evaluate"):
        load_config(presets[0], ["stage=pretrain"])


def test_dry_run_does_not_query_gpu_start_workers_or_write_files(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Metadata preview must not perform runtime work")

    monkeypatch.setattr(parallel, "gpu_inventory", forbidden)
    monkeypatch.setattr(parallel.ExperimentQueue, "run", forbidden)
    monkeypatch.setattr(parallel, "select_student", lambda config: {
        "checkpoint": str(tmp_path / "best.pt"), "run_dir": str(tmp_path / "student"),
        "teacher_sha256": "fixture", "score": 1.,
    })
    output = tmp_path / "preview"
    assert parallel.main(["--dry-run", "--methods", "alicfm", "--datasets", "beijing",
                          "--output-root", str(output)]) == 0
    assert not output.exists()


def test_st_uses_velocity_validation_winner_and_full_heldout_population():
    for method in ("alicfm", "otpfm"):
        config = load_config(ROOT / f"configs/experiments/e3_1/{method}/{method}_st_hclt.yaml")
        assert config["selection"]["metric"] == "validation_selection_score"
        assert config["selection"]["student_roots"] == [
            f"/data/lthung/flow2pc/distill/student-sweep-100/{method}/st"]
        assert config["evaluation"]["time_indices"] == [1]
        assert config["evaluation"]["reference_split"] == "test"
        assert config["evaluation"]["source_split"] == "all"
        assert config["evaluation"]["hdr_representation"] == "full"
        assert config["output"]["dir"].endswith(f"/st-mse-v1/{method}/st")


def test_both_e3_phases_share_one_metadata_only_budgeted_queue(tmp_path, monkeypatch, capsys):
    import json
    from flow2pc.experiments import selection

    def forbidden(*args, **kwargs):
        raise AssertionError("Preview must not query GPUs or start experiment workers")

    monkeypatch.setattr(parallel, "gpu_inventory", forbidden)
    monkeypatch.setattr(parallel.ExperimentQueue, "run", forbidden)
    monkeypatch.setattr(selection, "teacher_contract", lambda source: ({"dataset": {"dim": 2}}, None))
    monkeypatch.setattr(parallel, "select_student", lambda config: {
        "checkpoint": config["selection"]["pinned_checkpoint"], "teacher_sha256": "fixture",
        "score": .01,
        "metric": config["selection"]["metric"],
    })
    output = tmp_path / "preview"
    assert parallel.main(["--experiment", "e3_all", "--preset-subdir", "velocity_only",
                          "--datasets", "st", "--output-root", str(output), "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["gpus"] == "1"
    assert preview["max_parallel"] == 4
    assert preview["gpu_memory_budget_gb"] == 16
    assert preview["worker_allocator_limit_bytes"] == 2_500_000_000
    assert len(preview["runs"]) == 4
    assert len({row["output"] for row in preview["runs"]}) == 4
    assert not output.exists()


def test_worker_memory_cap_precedes_runner_import(monkeypatch):
    from types import SimpleNamespace
    from flow2pc import experiments
    from flow2pc.utils import gpu_budget

    calls = []
    monkeypatch.setattr(gpu_budget, "apply_worker_memory_limit", lambda device: calls.append(("cap", device)))

    def module(name):
        calls.append(("import", name))
        return SimpleNamespace(run=lambda config: calls.append(("run", config["experiment"])))

    monkeypatch.setattr(experiments, "import_module", module)
    experiments.run({"device": "cuda:0", "experiment": "e3_2"})
    assert calls == [("cap", "cuda:0"), ("import", "flow2pc.experiments.e3_2.runner"), ("run", "e3_2")]


def test_velocity_only_presets_pin_all_phase_one_students_and_keep_core_protocols():
    import yaml

    catalog = yaml.safe_load((ROOT / "configs/selected_students_velocity_only.yaml").read_text())["students"]
    assert sum(len(entries) for entries in catalog.values()) == 30
    counts = {}
    for phase in ("e3_1", "e3_2"):
        paths = list((ROOT / f"configs/experiments/{phase}").glob("*/velocity_only/*.yaml"))
        counts[phase] = len(paths)
        for path in paths:
            config = load_config(path)
            method, dataset = config["teacher"]["name"], config["dataset"]
            entry = catalog[method][dataset]
            assert entry["objective"] == "teacher_velocity_MSE_only"
            assert entry["source_nll_weight"] == 0
            assert config["selection"]["pinned_checkpoint"] == entry["checkpoint"]
            assert config["selection"]["pinned_checkpoint_sha256"] == entry["checkpoint_sha256"]
            assert config["selection"]["metric"] == "validation_selection_score"
            assert config["evaluation"]["student_inference"] == "direct_pc"
            if phase == "e3_2":
                assert dataset not in ("beijing", "knot")
            if dataset.startswith(("cite", "multi")):
                assert config["evaluation"]["query_mode"] == "feature_queries"
            if dataset == "lidar":
                assert config["evaluation"]["reference_split"] == "val"
            if phase == "e3_1" and dataset in ("sphere", "lidar"):
                assert config["evaluation"]["hdr_representation"] == "full"
    assert counts == {"e3_1": 30, "e3_2": 26}


def test_legacy_tracking_conditional_preflight_reads_teacher_bound_dimension(tmp_path, monkeypatch):
    import json
    from flow2pc.experiments import selection

    run = tmp_path / "student"
    run.mkdir()
    manifest = {"teacher_sha256": "fixture", "dataset": {"name": "cell_tracking", "dim": 2}}
    path = run / "manifest.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(selection, "teacher_contract", lambda source: ({"dataset": {"name": "cell_tracking"}}, None))
    monkeypatch.setattr(parallel, "select_student", lambda config: {
        "run_dir": str(run), "teacher_sha256": "fixture", "checkpoint": str(run / "best.pt"),
    })
    config = {"experiment": "e3_2", "dataset": "cell_tracking",
              "teacher": {"legacy_metadata": "historical.json"},
              "evaluation": {"observed_masks": [[0], [1]]}}
    task = parallel.Task("cell_tracking", "fixture", config, tmp_path / "evaluation")
    parallel.inspect(task)
    assert task.status == "pending"
    manifest["teacher_sha256"] = "different teacher"
    path.write_text(json.dumps(manifest))
    parallel.inspect(task)
    assert task.status == "blocked"
    assert "Legacy dimension metadata differs" in task.error
