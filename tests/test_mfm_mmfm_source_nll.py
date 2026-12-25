"""Contracts for opt-in MFM/MMFM initial-time source-NLL + velocity-MSE distillation.

Do not execute without explicit test authorization.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from flow2pc.distill import mfm_mmfm_direct_sampling as direct
from flow2pc.distill import runner
from flow2pc.utils.config import load_config
from flow2pc.utils.experiment import ExperimentConfig
from flow2pc.utils.mfm_mmfm_config import validate_config, validate_resume_training

ROOT = Path(__file__).resolve().parents[1]


def _load_launcher():
    spec = importlib.util.spec_from_file_location(
        "flow2pc_test_mfm_mmfm_source_nll_launcher",
        ROOT / "scripts/run_mfm_mmfm_source_nll.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _base_direct_config(**training_overrides):
    training = {
        "objective": "velocity_mse",
        "source_nll_weight": 1.5,
        "source_nll_validation": True,
        "selection_metric": "direct_w1",
        "validation_scope": "observed_rows",
        "validation_population_metrics": False,
        "source_initialization": "empirical",
        "seed": 42,
        "steps": 4,
        "batch_size": 4,
        "lr": 0.001,
        **training_overrides,
    }
    return ExperimentConfig(
        teacher={
            "name": "mmfm",
            "checkpoint_path": "teacher.pt",
            "options": {"checkpoint_sha256": "a" * 64},
        },
        dataset={"name": "mfm_snapshots", "data_dir": "data/cite5/seed42"},
        student={"pc_structure": "hclt", "num_latents": 8, "time_embedding_dim": 8},
        training=training,
        evaluation={
            "enabled": False,
            "metric_space": "dataset",
            "teacher_baseline_dir": "/tmp/baseline",
        },
        wandb={"mode": "disabled"},
        task="distill",
    )


def test_schema_accepts_opt_in_source_nll_with_direct_w1():
    validate_config(_base_direct_config(source_nll_weight=0.0))
    validate_config(_base_direct_config(source_nll_weight=2.0))
    validate_config(_base_direct_config(source_nll_weight=5))


@pytest.mark.parametrize("bad_weight", [-0.1, float("nan"), float("inf"), True, "1.0"])
def test_schema_rejects_invalid_source_nll_weight(bad_weight):
    with pytest.raises(ValueError, match="source_nll_weight"):
        validate_config(_base_direct_config(source_nll_weight=bad_weight))


def test_schema_rejects_source_nll_validation_without_weight():
    cfg = _base_direct_config()
    cfg.training.pop("source_nll_weight")
    with pytest.raises(ValueError, match="source_nll_validation"):
        validate_config(cfg)


def test_schema_rejects_source_nll_with_teacher_ode_queries():
    cfg = ExperimentConfig(
        teacher={
            "name": "metric_flow",
            "checkpoint_path": "flow.pt",
            "options": {"geopath_checkpoint": "geo.pt"},
        },
        dataset={"name": "mfm_snapshots"},
        student={"pc_structure": "hclt"},
        training={
            "objective": "velocity_mse",
            "query_sampler": "teacher_ode",
            "selection_metric": "velocity_mse",
            "validation_scope": "observed_rows",
            "source_nll_weight": 1.0,
        },
        evaluation={"enabled": False},
    )
    with pytest.raises(ValueError, match="pure velocity MSE"):
        validate_config(cfg)


def test_anchored_metric_run_queries_only_initial_time_and_resumes_cleanly(tmp_path, monkeypatch):
    dim = 5
    frames = [torch.randn(16, dim) + float(i) for i in range(4)]
    data = SimpleNamespace(
        dim=dim,
        sample_shape=(dim,),
        source_info={"profile": "multi5", "format": "mfm_snapshots_v1"},
        normalization={},
        split_indices={},
        times=torch.tensor([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]),
        marginals=frames,
        observed_indices=[0, 2, 3],
        heldout_indices=[1],
        train_marginals=[frames[0], frames[1][:0], frames[2], frames[3]],
        validation_marginals=[frames[0][:8], frames[1], frames[2][:8], frames[3][:8]],
    )
    teacher = SimpleNamespace(
        model=torch.nn.Identity().eval(),
        metadata={"method": "mmfm"},
        velocity=lambda x, t: torch.zeros_like(x),
        path_sampler=SimpleNamespace(
            sample=lambda d, b, dev, **kw: (
                torch.full((b,), 0.5, device=dev),
                torch.zeros((b, dim), device=dev),
                None,
            )
        ),
    )

    seen_log_prob_times = []
    original_build = runner.build_student_from_config

    def tracked_build(model_cfg):
        student = original_build(model_cfg)
        orig_log_prob = student.log_prob

        def spy_log_prob(values, time):
            seen_log_prob_times.append(float(time))
            return orig_log_prob(values, time)

        student.log_prob = spy_log_prob
        return student

    monkeypatch.setattr(runner, "load_resources", lambda *args: (teacher, data))
    monkeypatch.setattr(runner, "_identity", lambda *args: {"stub": True})
    monkeypatch.setattr(runner, "build_student_from_config", tracked_build)
    monkeypatch.setattr(
        direct,
        "validate_direct",
        lambda student, d, proto, dev: (0.25, {"mean": 0.25, "std": 0.0, "replicates": [], "space": "stub"}),
    )
    monkeypatch.setattr(
        direct,
        "validation_protocol",
        lambda d, t, tr, ev: {"selection": "direct_w1", "time_indices": [1]},
    )

    out = tmp_path / "run"
    cfg = _base_direct_config(
        output_dir=str(out),
        device="cpu",
        steps=2,
        validate_every=1,
        checkpoint_every=2,
        log_every=1,
        source_nll_weight=1.5,
    )
    runner.run(cfg)

    assert seen_log_prob_times and all(t == 0.0 for t in seen_log_prob_times)
    assert (out / "source_density_initial.json").is_file()
    header = (out / "metrics.csv").read_text().splitlines()[0]
    assert header == ",".join(runner.SOURCE_NLL_DIRECT_FIELDS)

    last_ckpt = torch.load(out / "checkpoints/last.pt", map_location="cpu", weights_only=False)
    assert "source_rng" in last_ckpt
    assert last_ckpt["source_density_protocol"]["weight"] == 1.5
    assert last_ckpt["source_density_protocol"]["time_index"] == 0
    assert "source_nll_weight" not in last_ckpt  # never emit legacy top-level key

    # Resume with mismatched source_nll_weight must fail cleanly.
    with pytest.raises(ValueError, match="source_nll_weight"):
        validate_resume_training(last_ckpt, {**cfg.training, "source_nll_weight": 2.0})
    with pytest.raises(ValueError, match="source_nll_weight"):
        validate_resume_training(
            last_ckpt,
            {k: v for k, v in cfg.training.items() if k != "source_nll_weight"},
        )

    # Resume with matching source_nll_weight continues cleanly to step 4.
    resumed = _base_direct_config(
        output_dir=str(out),
        device="cpu",
        steps=4,
        validate_every=2,
        checkpoint_every=2,
        log_every=1,
        source_nll_weight=1.5,
        resume_checkpoint=str(out / "checkpoints/last.pt"),
    )
    runner.run(resumed)
    final_ckpt = torch.load(out / "checkpoints/last.pt", map_location="cpu", weights_only=False)
    assert final_ckpt["step"] == 4


def test_launcher_defaults_and_gpu1_policy(tmp_path):
    launcher = _load_launcher()
    assert launcher.default_weights_for_profile("st") == (0.5, 1.0, 1.5, 2.0)
    assert launcher.default_weights_for_profile("cite5") == (0.5, 1.0, 1.5, 2.0)
    assert launcher.default_weights_for_profile("cite50") == (1.0, 2.0, 3.0, 5.0)
    assert launcher.default_weights_for_profile("multi100") == (1.0, 2.0, 3.0, 5.0)
    assert max(launcher.DEFAULT_LOW_DIM_WEIGHTS) <= 2.0
    assert max(launcher.DEFAULT_HIGH_DIM_WEIGHTS) <= 5.0
    assert launcher.expand_profiles("mfm", ["cite5", "eb", "st"]) == ["cite5", "eb5", "st"]
    assert launcher.expand_profiles("mmfm", ["cite5", "eb", "st"]) == ["cite5", "eb_pca5", "st"]

    parser = launcher.build_parser()
    bad_gpu = parser.parse_args(["--gpu", "0"])
    with pytest.raises(ValueError, match="GPU 1"):
        launcher._validate_gpu_options(bad_gpu)

    bad_budget = parser.parse_args(["--gpu", "1", "--gpu-memory-budget-gb", "20"])
    with pytest.raises(ValueError, match="16"):
        launcher._validate_gpu_options(bad_budget)

    # Verify generated MMFM ST and MFM ST configs pass load_config schema check.
    mmfm_st = launcher.make_trial_config(
        {
            "method": "mmfm",
            "profile": "st",
            "fold": 1,
            "seed": 42,
            "checkpoint": "/tmp/best.pt",
            "checkpoint_sha256": "b" * 64,
            "dataset": "mfm_snapshots",
            "data_root": "/tmp/data/st/seed42",
        },
        source_root=ROOT / "src/flow2pc/pretrain/models/mfm/_source",
        destination=tmp_path / "run_mmfm_st",
        baseline_dir=tmp_path / "baseline_mmfm_st",
        weight=2.0,
        num_latents=64,
        steps=40000,
        batch_size=128,
        lr=0.001,
        wandb_mode="offline",
    )
    cfg_path = tmp_path / "mmfm_st.yaml"
    cfg_path.write_text(yaml.safe_dump(mmfm_st, sort_keys=False))
    stage, resolved = load_config(cfg_path)
    assert stage == "distill"
    assert resolved.training["source_nll_weight"] == 2.0
    assert resolved.training["selection_metric"] == "direct_w1"
    assert resolved.wandb["group"] == "st-mmfm-hclt"
    # Fractional weights must produce distinct YAML filenames (never drop ".5" via with_suffix).
    filenames = {f"lambda-{launcher._weight_tag(w)}.yaml" for w in (0.5, 1.0, 1.5, 2.0)}
    assert filenames == {"lambda-0.5.yaml", "lambda-1.yaml", "lambda-1.5.yaml", "lambda-2.yaml"}


def test_remaining_v2_preset_matrix_and_schema(tmp_path):
    launcher = _load_launcher()
    # Promoted 5D datasets must be excluded from remaining-v2.
    for promoted_pair in (
        ("mfm", "eb5"),
        ("mfm", "multi5"),
        ("mfm", "cite5"),
        ("mmfm", "multi5"),
        ("mmfm", "cite5"),
    ):
        assert launcher.remaining_v2_trials(*promoted_pair) == []

    total = 0
    seen_paths = set()
    for method, profile in launcher.REMAINING_V2_TARGETS:
        trials = launcher.remaining_v2_trials(method, profile)
        assert trials
        total += len(trials)
        assert all(t["weight"] <= 30.0 for t in trials)
        for t in trials:
            if profile == "st" or (method == "mmfm" and profile == "eb_pca5"):
                assert t["steps"] == 60000
            elif method == "mfm" and profile in launcher.HIGH_DIM_PROFILES:
                assert t["steps"] == 60000
            elif method == "mmfm" and profile in launcher.HIGH_DIM_PROFILES:
                assert t["steps"] == (60000 if t["weight"] > 5.0 else 40000)
            rel = launcher._trial_rel_path(method, profile, 1, 42, t, extended_layout=True)
            assert rel not in seen_paths
            seen_paths.add(rel)

    assert len(launcher.REMAINING_V2_TARGETS) == 11
    assert total == 68

    # Verify a non-default remaining-v2 MMFM high-dim config passes load_config schema check.
    cfg = launcher.make_trial_config(
        {
            "method": "mmfm",
            "profile": "cite100",
            "fold": 1,
            "seed": 42,
            "checkpoint": "/tmp/best.pt",
            "checkpoint_sha256": "c" * 64,
            "dataset": "mfm_snapshots",
            "data_root": "/tmp/data/cite100/seed42",
        },
        source_root=ROOT / "src/flow2pc/pretrain/models/mfm/_source",
        destination=tmp_path / "run_mmfm_cite100",
        baseline_dir=tmp_path / "baseline_mmfm_cite100",
        weight=10.0,
        num_latents=128,
        steps=40000,
        batch_size=128,
        lr=3e-4,
        wandb_mode="offline",
        time_embedding_dim=32,
        gradient_clip=1.0,
    )
    cfg_path = tmp_path / "mmfm_cite100.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    stage, resolved = load_config(cfg_path)
    assert stage == "distill"
    assert resolved.student["num_latents"] == 128
    assert resolved.student["time_embedding_dim"] == 32
    assert resolved.training["lr"] == 3e-4
    assert resolved.training["source_nll_weight"] == 10.0
    assert resolved.wandb["group"] == "cite100-mmfm-hclt"
    assert "tdim32" in resolved.wandb["run_name"]
    assert "lr0.0003" in resolved.wandb["run_name"]


def test_remaining_v2_per_job_vram_limits_support_16_workers():
    launcher = _load_launcher()
    budget = 16 * 10**9
    base_alloc = launcher._allocator_bytes_for_workers(16.0, 16)
    base_slot = max(10**9, budget // 16)
    assert launcher._job_vram_limits({"num_latents": 64}, budget, base_alloc, base_slot) == (10**9, 10**9)
    assert launcher._job_vram_limits({"num_latents": 128}, budget, base_alloc, base_slot) == (2 * 10**9, 2 * 10**9)


def test_summarize_batch_flags_step1_and_tracks_best_trained_gt1(tmp_path):
    import json

    launcher = _load_launcher()
    batch_dir = tmp_path / "batch"
    batch_dir.mkdir()
    run1 = batch_dir / "runs/step1"
    run2 = batch_dir / "runs/step30k"
    for rdir, step, w1 in ((run1, 1, 1.20), (run2, 30000, 1.28)):
        rdir.mkdir(parents=True)
        (rdir / "status.json").write_text(json.dumps({"status": "complete", "best_selection_score": w1 + 0.1}))
        (rdir / "evaluation.json").write_text(
            json.dumps(
                {
                    "checkpoint_step": step,
                    "student_direct": {"mean_w1": w1, "std_w1": 0.01},
                    "teacher": {"w1": 1.31},
                    "student_minus_teacher": w1 - 1.31,
                }
            )
        )
    manifest = {
        "jobs": [
            {
                "method": "mmfm",
                "profile": "eb_pca5",
                "fold": 1,
                "seed": 42,
                "num_latents": 64,
                "time_embedding_dim": 32,
                "lr": 3e-4,
                "gradient_clip": 1.0,
                "source_nll_weight": 4.0,
                "steps": 60000,
                "run": str(run1),
                "config": str(batch_dir / "c1.yaml"),
            },
            {
                "method": "mmfm",
                "profile": "eb_pca5",
                "fold": 1,
                "seed": 42,
                "num_latents": 64,
                "time_embedding_dim": 32,
                "lr": 3e-4,
                "gradient_clip": 1.0,
                "source_nll_weight": 8.0,
                "steps": 60000,
                "run": str(run2),
                "config": str(batch_dir / "c2.yaml"),
            },
        ]
    }
    (batch_dir / "sweep_manifest.json").write_text(json.dumps(manifest))
    report = launcher.summarize_batch(batch_dir, write=True)
    entry = report["best_by_dataset"]["mmfm/eb_pca5/fold-1"]
    assert entry["best"]["checkpoint_step"] == 1
    assert entry["best"]["step1_only"] is True
    assert entry["best_trained_step_gt1"]["checkpoint_step"] == 30000
    assert entry["best_trained_step_gt1"]["step1_only"] is False
    assert (batch_dir / "summary.csv").is_file()


def test_remaining_v3_preset_three_runs_per_dataset_and_schema(tmp_path):
    launcher = _load_launcher()
    # All 7 promoted pairs in main_results must be excluded from remaining-v3.
    for promoted_pair in (
        ("mfm", "eb5"),
        ("mfm", "multi5"),
        ("mfm", "cite5"),
        ("mfm", "st"),
        ("mmfm", "multi5"),
        ("mmfm", "cite5"),
        ("mmfm", "eb_pca5"),
    ):
        assert launcher.remaining_v3_trials(*promoted_pair) == []

    assert len(launcher.REMAINING_V3_TARGETS) == 9
    total = 0
    seen_paths = set()
    for method, profile in launcher.REMAINING_V3_TARGETS:
        trials = launcher.remaining_v3_trials(method, profile)
        assert len(trials) == 3
        total += len(trials)
        for t in trials:
            assert t["min_selection_step"] == 1000
            assert t["lr_schedule"] == "cosine"
            assert t["min_lr_ratio"] == 0.05
            rel = launcher._trial_rel_path(method, profile, 1, 42, t, extended_layout=True)
            assert rel not in seen_paths
            seen_paths.add(rel)
    assert total == 27

    sample_trial = launcher.remaining_v3_trials("mmfm", "cite50")[0]
    cfg = launcher.make_trial_config(
        {
            "method": "mmfm",
            "profile": "cite50",
            "fold": 1,
            "seed": 42,
            "checkpoint": "/tmp/best.pt",
            "checkpoint_sha256": "d" * 64,
            "dataset": "mfm_snapshots",
            "data_root": "/tmp/data/cite50/seed42",
        },
        source_root=ROOT / "src/flow2pc/pretrain/models/mfm/_source",
        destination=tmp_path / "run_mmfm_cite50_v3",
        baseline_dir=tmp_path / "baseline_mmfm_cite50_v3",
        weight=sample_trial["weight"],
        num_latents=sample_trial["num_latents"],
        steps=sample_trial["steps"],
        batch_size=sample_trial["batch_size"],
        lr=sample_trial["lr"],
        wandb_mode="offline",
        time_embedding_dim=sample_trial["time_embedding_dim"],
        gradient_clip=sample_trial["gradient_clip"],
        min_selection_step=sample_trial["min_selection_step"],
        lr_schedule=sample_trial["lr_schedule"],
        min_lr_ratio=sample_trial["min_lr_ratio"],
    )
    cfg_path = tmp_path / "mmfm_cite50_v3.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    stage, resolved = load_config(cfg_path)
    assert stage == "distill"
    assert resolved.training["min_selection_step"] == 1000
    assert resolved.training["lr_schedule"] == "cosine"
    assert resolved.training["min_lr_ratio"] == 0.05
    assert resolved.training["batch_size"] == 256
    assert resolved.wandb["group"] == "cite50-mmfm-hclt"


def test_remaining_v4_preset_three_runs_per_dataset_and_schema(tmp_path):
    launcher = _load_launcher()
    for promoted_pair in (
        ("mfm", "eb5"),
        ("mfm", "multi5"),
        ("mfm", "cite5"),
        ("mfm", "st"),
        ("mmfm", "multi5"),
        ("mmfm", "cite5"),
        ("mmfm", "eb_pca5"),
    ):
        assert launcher.remaining_v4_trials(*promoted_pair) == []

    assert len(launcher.REMAINING_V4_TARGETS) == 9
    expected_weights = {
        ("mfm", "cite50"): [60.0, 85.0, 70.0],
        ("mfm", "cite100"): [60.0, 85.0, 70.0],
        ("mfm", "multi50"): [40.0, 50.0, 45.0],
        ("mfm", "multi100"): [40.0, 50.0, 45.0],
        ("mmfm", "cite50"): [8.0, 12.0, 7.5],
        ("mmfm", "cite100"): [8.0, 12.0, 7.5],
        ("mmfm", "multi50"): [8.0, 12.0, 7.5],
        ("mmfm", "multi100"): [8.0, 12.0, 7.5],
        ("mmfm", "st"): [0.055, 0.075, 0.06],
    }
    total = 0
    seen_paths = set()
    for method, profile in launcher.REMAINING_V4_TARGETS:
        trials = launcher.remaining_v4_trials(method, profile)
        assert len(trials) == 3
        assert [t["weight"] for t in trials] == expected_weights[(method, profile)]
        total += len(trials)
        for t in trials:
            assert t["min_selection_step"] == 1000
            if (method, profile) == ("mmfm", "st"):
                assert t["lr_schedule"] == "constant"
                assert t["min_lr_ratio"] == 0.0
                assert t["steps"] == 80000
            else:
                assert t["lr_schedule"] == "cosine"
                assert t["min_lr_ratio"] == 0.1
                assert t["steps"] == 60000
            rel = launcher._trial_rel_path(method, profile, 1, 42, t, extended_layout=True)
            assert rel not in seen_paths
            seen_paths.add(rel)
    assert total == 27

    for method, profile in (("mfm", "cite50"), ("mmfm", "st")):
        sample_trial = launcher.remaining_v4_trials(method, profile)[2]
        record = (
            {
                "method": "mmfm",
                "profile": "st",
                "fold": 1,
                "seed": 42,
                "checkpoint": "/tmp/best.pt",
                "checkpoint_sha256": "d" * 64,
                "dataset": "mfm_snapshots",
                "data_root": "/tmp/data/st/seed42",
            }
            if method == "mmfm"
            else {
                "method": "mfm",
                "profile": "cite50",
                "kind": "native",
                "fold": 1,
                "seed": 42,
                "flow": "/tmp/flow_model/epoch=1.ckpt",
                "geopath": "/tmp/geopath_model/epoch=1.ckpt",
                "metadata": {"data_name": "cite", "dim": 50},
                "data_source": {"local_candidate": "/tmp/cite.h5ad"},
            }
        )
        prov = (
            {
                "format": "mfm_native_single_cell_v1",
                "family": "cite",
                "dim": 50,
                "seed": 42,
                "heldout_index": 1,
                "teacher_settings": {"whiten": False, "sigma": 0.1, "gamma_current": 0.2},
                "flow_sha256": "a" * 64,
                "geopath_sha256": "b" * 64,
                "data_path": "/tmp/cite.h5ad",
                "data_sha256": "c" * 64,
                "current_source": {"files": {}, "adapter_files": {}, "revision": "r", "runtime_files": {}},
            }
            if method == "mfm"
            else None
        )
        cfg = launcher.make_trial_config(
            record,
            source_root=ROOT / "src/flow2pc/pretrain/models/mfm/_source",
            destination=tmp_path / f"run_{method}_{profile}_v4",
            baseline_dir=tmp_path / f"baseline_{method}_{profile}_v4",
            weight=sample_trial["weight"],
            num_latents=sample_trial["num_latents"],
            steps=sample_trial["steps"],
            batch_size=sample_trial["batch_size"],
            lr=sample_trial["lr"],
            wandb_mode="offline",
            native_provenance=prov,
            time_embedding_dim=sample_trial["time_embedding_dim"],
            gradient_clip=sample_trial["gradient_clip"],
            min_selection_step=sample_trial["min_selection_step"],
            lr_schedule=sample_trial["lr_schedule"],
            min_lr_ratio=sample_trial["min_lr_ratio"],
        )
        cfg_path = tmp_path / f"{method}_{profile}_v4.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        stage, resolved = load_config(cfg_path)
        assert stage == "distill"
        assert resolved.training["min_selection_step"] == 1000
        assert resolved.wandb["group"] == f"{profile}-{method}-hclt"


def test_remaining_v5_preset_three_runs_per_dataset_and_schema(tmp_path):
    launcher = _load_launcher()
    for promoted_pair in (
        ("mfm", "eb5"),
        ("mfm", "multi5"),
        ("mfm", "cite5"),
        ("mfm", "st"),
        ("mmfm", "multi5"),
        ("mmfm", "cite5"),
        ("mmfm", "eb_pca5"),
    ):
        assert launcher.remaining_v5_trials(*promoted_pair) == []

    assert len(launcher.REMAINING_V5_TARGETS) == 9
    expected_weights = {
        ("mfm", "cite50"): [95.0, 80.0, 110.0],
        ("mfm", "cite100"): [95.0, 80.0, 110.0],
        ("mfm", "multi50"): [55.0, 50.0, 65.0],
        ("mfm", "multi100"): [55.0, 50.0, 65.0],
        ("mmfm", "cite50"): [9.0, 8.0, 10.0],
        ("mmfm", "cite100"): [9.0, 8.0, 10.0],
        ("mmfm", "multi50"): [9.0, 10.0, 8.0],
        ("mmfm", "multi100"): [9.0, 10.0, 8.0],
        ("mmfm", "st"): [0.065, 0.08, 0.05],
    }
    total = 0
    seen_paths = set()
    for method, profile in launcher.REMAINING_V5_TARGETS:
        trials = launcher.remaining_v5_trials(method, profile)
        assert len(trials) == 3
        assert [t["weight"] for t in trials] == expected_weights[(method, profile)]
        total += len(trials)
        for t in trials:
            assert t["min_selection_step"] == 1000
            if (method, profile) == ("mmfm", "st"):
                assert t["steps"] == 80000
                assert t["batch_size"] == 128
                assert t["time_embedding_dim"] in (16, 20)
                if t["lr_schedule"] == "constant":
                    assert t["min_lr_ratio"] == 0.0
                else:
                    assert t["lr_schedule"] == "cosine"
                    assert t["min_lr_ratio"] == 0.25
            elif method == "mfm":
                assert t["steps"] == 75000
                assert t["gradient_clip"] == 50.0
                assert t["batch_size"] == 256
                assert t["lr_schedule"] == "cosine"
                assert t["min_lr_ratio"] == 0.1
            else:
                assert t["steps"] == 60000
                assert t["gradient_clip"] == 10.0
                assert t["batch_size"] == 256
                assert t["lr_schedule"] == "cosine"
                assert t["min_lr_ratio"] == 0.1
            rel = launcher._trial_rel_path(method, profile, 1, 42, t, extended_layout=True)
            assert rel not in seen_paths
            seen_paths.add(rel)
    assert total == 27

    for method, profile in (("mfm", "multi50"), ("mmfm", "cite100"), ("mmfm", "st")):
        sample_trial = launcher.remaining_v5_trials(method, profile)[0]
        record = (
            {
                "method": "mmfm",
                "profile": profile,
                "fold": 1,
                "seed": 42,
                "checkpoint": "/tmp/best.pt",
                "checkpoint_sha256": "e" * 64,
                "dataset": "mfm_snapshots",
                "data_root": f"/tmp/data/{profile}/seed42",
            }
            if method == "mmfm"
            else {
                "method": "mfm",
                "profile": profile,
                "kind": "native",
                "fold": 1,
                "seed": 42,
                "flow": "/tmp/flow_model/epoch=1.ckpt",
                "geopath": "/tmp/geopath_model/epoch=1.ckpt",
                "metadata": {"data_name": "multi", "dim": 50},
                "data_source": {"local_candidate": "/tmp/multi.h5ad"},
            }
        )
        prov = (
            {
                "format": "mfm_native_single_cell_v1",
                "family": "multi",
                "dim": 50,
                "seed": 42,
                "heldout_index": 1,
                "teacher_settings": {"whiten": False, "sigma": 0.1, "gamma_current": 0.2},
                "flow_sha256": "a" * 64,
                "geopath_sha256": "b" * 64,
                "data_path": "/tmp/multi.h5ad",
                "data_sha256": "c" * 64,
                "current_source": {"files": {}, "adapter_files": {}, "revision": "r", "runtime_files": {}},
            }
            if method == "mfm"
            else None
        )
        cfg = launcher.make_trial_config(
            record,
            source_root=ROOT / "src/flow2pc/pretrain/models/mfm/_source",
            destination=tmp_path / f"run_{method}_{profile}_v5",
            baseline_dir=tmp_path / f"baseline_{method}_{profile}_v5",
            weight=sample_trial["weight"],
            num_latents=sample_trial["num_latents"],
            steps=sample_trial["steps"],
            batch_size=sample_trial["batch_size"],
            lr=sample_trial["lr"],
            wandb_mode="offline",
            native_provenance=prov,
            time_embedding_dim=sample_trial["time_embedding_dim"],
            gradient_clip=sample_trial["gradient_clip"],
            min_selection_step=sample_trial["min_selection_step"],
            lr_schedule=sample_trial["lr_schedule"],
            min_lr_ratio=sample_trial["min_lr_ratio"],
        )
        cfg_path = tmp_path / f"{method}_{profile}_v5.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        stage, resolved = load_config(cfg_path)
        assert stage == "distill"
        assert resolved.training["min_selection_step"] == 1000
        assert resolved.wandb["group"] == f"{profile}-{method}-hclt"


def test_min_selection_step_skips_step1_hijack_and_cosine_lr_resumes(tmp_path, monkeypatch):
    dim = 5
    frames = [torch.randn(16, dim) + float(i) for i in range(4)]
    data = SimpleNamespace(
        dim=dim,
        sample_shape=(dim,),
        source_info={"profile": "multi5", "format": "mfm_snapshots_v1"},
        normalization={},
        split_indices={},
        times=torch.tensor([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]),
        marginals=frames,
        observed_indices=[0, 2, 3],
        heldout_indices=[1],
        train_marginals=[frames[0], frames[1][:0], frames[2], frames[3]],
        validation_marginals=[frames[0][:8], frames[1], frames[2][:8], frames[3][:8]],
    )
    teacher = SimpleNamespace(
        model=torch.nn.Identity().eval(),
        metadata={"method": "mmfm"},
        velocity=lambda x, t: torch.zeros_like(x),
        path_sampler=SimpleNamespace(
            sample=lambda d, b, dev, **kw: (
                torch.full((b,), 0.5, device=dev),
                torch.zeros((b, dim), device=dev),
                None,
            )
        ),
    )
    # Step 1 returns artificially low score 0.10; steps 2 and 4 return 0.50 and 0.40.
    scores = iter([0.10, 0.50, 0.40])
    monkeypatch.setattr(runner, "load_resources", lambda *args: (teacher, data))
    monkeypatch.setattr(runner, "_identity", lambda *args: {"stub": True})
    monkeypatch.setattr(
        direct,
        "validate_direct",
        lambda student, d, proto, dev: (
            next(scores),
            {"mean": 0.4, "std": 0.0, "replicates": [], "space": "stub"},
        ),
    )
    monkeypatch.setattr(
        direct,
        "validation_protocol",
        lambda d, t, tr, ev: {"selection": "direct_w1", "time_indices": [1]},
    )

    with pytest.raises(ValueError, match="min_selection_step"):
        validate_config(_base_direct_config(steps=4, min_selection_step=5))
    with pytest.raises(ValueError, match="min_lr_ratio"):
        validate_config(_base_direct_config(lr_schedule="constant", min_lr_ratio=0.05))

    out = tmp_path / "run_guarded"
    cfg = _base_direct_config(
        output_dir=str(out),
        device="cpu",
        steps=2,
        validate_every=2,
        checkpoint_every=2,
        log_every=1,
        min_selection_step=2,
        lr_schedule="cosine",
        min_lr_ratio=0.05,
    )
    runner.run(cfg)
    best_ckpt = torch.load(out / "checkpoints/best.pt", map_location="cpu", weights_only=False)
    assert best_ckpt["step"] == 2
    assert best_ckpt["best_validation_loss"] == 0.50
    assert "scheduler_state_dict" in best_ckpt

    resumed = _base_direct_config(
        output_dir=str(out),
        device="cpu",
        steps=4,
        validate_every=2,
        checkpoint_every=2,
        log_every=1,
        min_selection_step=2,
        lr_schedule="cosine",
        min_lr_ratio=0.05,
        resume_checkpoint=str(out / "checkpoints/last.pt"),
    )
    runner.run(resumed)
    best_after = torch.load(out / "checkpoints/best.pt", map_location="cpu", weights_only=False)
    assert best_after["step"] == 4
    assert best_after["best_validation_loss"] == 0.40
