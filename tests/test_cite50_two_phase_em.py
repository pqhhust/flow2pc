"""Unit tests for the standalone MFM CITE-50 two-phase Soft-EM script."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts/mfm") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts/mfm"))

import run_cite50_two_phase_em as two_phase
from flow2pc.distill.objectives import source_nll_per_dimension
from flow2pc.distill.student import build_student, initialize_snapshot_source
from flow2pc.utils.checkpoint import sha256


def _make_synthetic_hclt(dim: int = 8, num_latents: int = 8, time_embedding_dim: int = 16):
    parents = [-1] + [(i - 1) // 2 for i in range(1, dim)]
    return build_student(
        parents,
        {
            "num_latents": num_latents,
            "time_embedding_dim": time_embedding_dim,
            "time_feature_seed": 42,
        },
        time_order=4,
    )


def _make_unwhitened_mixture(n: int = 256, dim: int = 8, seed: int = 7) -> torch.Tensor:
    rng = torch.Generator().manual_seed(seed)
    half = n // 2
    cluster_a = 12.0 + 1.5 * torch.randn(half, dim, generator=rng)
    cluster_b = -8.0 + 0.8 * torch.randn(n - half, dim, generator=rng)
    return torch.cat([cluster_a, cluster_b], dim=0)


def test_source_em_monotonic_likelihood_and_zero_sine():
    student = _make_synthetic_hclt(dim=8, num_latents=8, time_embedding_dim=16)
    data_x0 = _make_unwhitened_mixture(n=256, dim=8, seed=7)
    initialize_snapshot_source(student, data_x0, torch.Generator().manual_seed(123))

    prior_mean = data_x0.double().mean(dim=0)
    prior_second = data_x0.double().square().mean(dim=0)

    # Exact EM without pseudocount guarantees monotonic non-increasing NLL.
    nlls = [float(source_nll_per_dimension(student, data_x0, model_time=0.0))]
    for _ in range(10):
        two_phase.run_source_em_step(
            student,
            data_x0,
            prior_mean,
            prior_second,
            model_time=0.0,
            batch_size=64,
            pseudocount=0.0,
            min_std=0.05,
        )
        # All sine coefficients must stay identically zero after M-step at t=0.
        assert torch.allclose(
            student.mean_coefficients[..., 1::2],
            torch.zeros_like(student.mean_coefficients[..., 1::2]),
            atol=1e-7,
        )
        assert torch.allclose(
            student.log_scale_coefficients[..., 1::2],
            torch.zeros_like(student.log_scale_coefficients[..., 1::2]),
            atol=1e-7,
        )
        nlls.append(float(source_nll_per_dimension(student, data_x0, model_time=0.0)))

    for earlier, later in zip(nlls, nlls[1:]):
        assert later <= earlier + 1e-5
    assert nlls[-1] < nlls[0] - 0.1


def test_exact_t0_boundary_lock_preserves_p0_and_learns_velocity():
    torch.manual_seed(0)
    student = _make_synthetic_hclt(dim=6, num_latents=6, time_embedding_dim=16)
    data_x0 = _make_unwhitened_mixture(n=128, dim=6, seed=9)
    initialize_snapshot_source(student, data_x0, torch.Generator().manual_seed(11))

    prior_mean = data_x0.double().mean(dim=0)
    prior_second = data_x0.double().square().mean(dim=0)
    for _ in range(5):
        two_phase.run_source_em_step(
            student,
            data_x0,
            prior_mean,
            prior_second,
            model_time=0.0,
            batch_size=64,
            pseudocount=0.1,
            min_std=0.05,
        )

    t0 = torch.tensor(0.0)
    with torch.no_grad():
        log_prob_before = student.log_prob(data_x0, t0).clone()
        root_before = student.root_logits.clone()
        trans_before = student.transition_logits.clone()

    boundary = two_phase.capture_t0_boundary(student, model_time=0.0)
    trainable = two_phase.freeze_t0_tree_weights(student)
    optimizer = torch.optim.AdamW(trainable, lr=0.05, weight_decay=0.01)

    # Synthetic constant target velocity at t > 0
    x_query = data_x0[:64].clone()
    t_query = torch.linspace(0.15, 0.95, 64)
    target_v = torch.full_like(x_query, 2.5)

    losses = []
    for _ in range(25):
        student.train()
        optimizer.zero_grad(set_to_none=True)
        pred_v = student.velocity(x_query, t_query)
        loss = (pred_v - target_v).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        two_phase.project_t0_boundary(student, boundary)
        losses.append(float(loss.detach()))

    assert losses[-1] < losses[0]
    assert torch.equal(student.root_logits, root_before)
    assert torch.equal(student.transition_logits, trans_before)
    assert two_phase.boundary_max_drift(student, boundary) < 1e-5
    with torch.no_grad():
        log_prob_after = student.log_prob(data_x0, t0)
    assert torch.allclose(log_prob_after, log_prob_before, atol=1e-4, rtol=1e-4)


def test_phase1_checkpoint_verification(tmp_path: Path):
    ckpt = tmp_path / "best.pt"
    identity = {"method": "mfm", "flow": "abc", "checkout_runtime_sha256": {"a": "1"}}
    student_settings = {"pc_structure": "hclt", "num_latents": 64}
    torch.save(
        {
            "model_type": "metric_pc_distill",
            "model_config": {"name": "hclt"},
            "student_settings": student_settings,
            "state_dict": {},
            "step": 10,
            "validation_protocol": {"selection": two_phase.PHASE1_SELECTION_TAG},
            "identity": identity,
        },
        ckpt,
    )
    digest = sha256(ckpt)

    payload, verified_sha = two_phase.load_phase1_checkpoint(
        ckpt,
        digest,
        expected_identity={"method": "mfm", "flow": "abc", "checkout_runtime_sha256": {"a": "2"}},
        expected_student_settings=student_settings,
    )
    assert verified_sha == digest
    assert payload["step"] == 10

    with pytest.raises(ValueError, match="SHA256"):
        two_phase.load_phase1_checkpoint(
            ckpt,
            "0" * 64,
            expected_identity=identity,
            expected_student_settings=student_settings,
        )

    with pytest.raises(ValueError, match="student_settings"):
        two_phase.load_phase1_checkpoint(
            ckpt,
            digest,
            expected_identity=identity,
            expected_student_settings={"pc_structure": "hclt", "num_latents": 128},
        )


def test_gpu1_policy_enforcement():
    fake_inventory = {
        "0": {"uuid": "GPU-0000", "free": 40000},
        "1": {"uuid": "GPU-1111", "free": 12000},
    }
    index, uuid, free = two_phase.resolve_physical_gpu_1(fake_inventory)
    assert (index, uuid, free) == ("1", "GPU-1111", 12000)

    # Allowed when GPU 1 has >= 2 GiB free and combined repo usage <= 16 GiB
    ok, _ = two_phase.can_launch_on_gpu1(
        expected_uuid="GPU-1111",
        estimated_vram_mib=4096,
        min_free_mib=2048,
        starting_reserved_mib=0,
        inventory_rows=fake_inventory,
        repo_usage_mib=8000,
    )
    assert ok is True

    # Blocked if combined repo VRAM + starting reservation exceeds 16,384 MiB
    ok, reason = two_phase.can_launch_on_gpu1(
        expected_uuid="GPU-1111",
        estimated_vram_mib=4096,
        min_free_mib=2048,
        starting_reserved_mib=4096,
        inventory_rows=fake_inventory,
        repo_usage_mib=9000,
    )
    assert ok is False
    assert "cap exceeded" in reason

    # Blocked if GPU 1 free VRAM is below 2,048 MiB floor
    low_free = {"1": {"uuid": "GPU-1111", "free": 1500}}
    ok, reason = two_phase.can_launch_on_gpu1(
        expected_uuid="GPU-1111",
        estimated_vram_mib=1024,
        min_free_mib=2048,
        inventory_rows=low_free,
        repo_usage_mib=0,
    )
    assert ok is False
    assert "free VRAM too low" in reason

    # Blocked if min_free_mib tries to bypass the 2 GiB floor
    with pytest.raises(ValueError, match="min_free_mib"):
        two_phase.can_launch_on_gpu1(
            expected_uuid="GPU-1111",
            estimated_vram_mib=1024,
            min_free_mib=512,
            inventory_rows=fake_inventory,
            repo_usage_mib=0,
        )


def test_phase1_resume_checkpoint_selection_and_em_equivalence(tmp_path: Path):
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    torch.save({"step": 0, "best_validation_loss": 2.93}, ckpt_dir / "last.pt")
    torch.save({"step": 93, "best_validation_loss": 2.73}, ckpt_dir / "best.pt")

    selected, resume_payload, best_payload = two_phase._select_phase1_resume_checkpoint(tmp_path)
    assert selected.name == "best.pt"
    assert resume_payload["step"] == 93
    assert best_payload["step"] == 93

    torch.save({"step": 96, "best_validation_loss": 2.73}, ckpt_dir / "last.pt")
    selected, resume_payload, best_payload = two_phase._select_phase1_resume_checkpoint(tmp_path)
    assert selected.name == "last.pt"
    assert resume_payload["step"] == 96
    assert best_payload["step"] == 93

    # Exact equivalence: 8 uninterrupted EM steps == 4 steps + reload + 4 steps
    data_x0 = _make_unwhitened_mixture(n=128, dim=6, seed=13)
    prior_mean = data_x0.double().mean(dim=0)
    prior_second = data_x0.double().square().mean(dim=0)

    uninterrupted = _make_synthetic_hclt(dim=6, num_latents=6, time_embedding_dim=16)
    resumed = _make_synthetic_hclt(dim=6, num_latents=6, time_embedding_dim=16)
    initialize_snapshot_source(uninterrupted, data_x0, torch.Generator().manual_seed(55))
    resumed.load_state_dict(uninterrupted.state_dict(), strict=True)

    for _ in range(8):
        two_phase.run_source_em_step(
            uninterrupted, data_x0, prior_mean, prior_second, batch_size=64
        )
    for _ in range(4):
        two_phase.run_source_em_step(
            resumed, data_x0, prior_mean, prior_second, batch_size=64
        )
    mid_state = {k: v.clone() for k, v in resumed.state_dict().items()}
    reloaded = _make_synthetic_hclt(dim=6, num_latents=6, time_embedding_dim=16)
    reloaded.load_state_dict(mid_state, strict=True)
    for _ in range(4):
        two_phase.run_source_em_step(
            reloaded, data_x0, prior_mean, prior_second, batch_size=64
        )

    for key, tensor in uninterrupted.state_dict().items():
        assert torch.allclose(reloaded.state_dict()[key], tensor, atol=1e-7, rtol=1e-7)


def test_trim_metrics_after_step_and_resume_cli(tmp_path: Path):
    csv_path = tmp_path / "metrics.csv"
    jsonl_path = tmp_path / "metrics.jsonl"
    csv_path.write_text("step,val\n0,2.9\n1,2.8\n2,2.7\n")
    jsonl_path.write_text('{"step": 0, "val": 2.9}\n{"step": 1, "val": 2.8}\n{"step": 2, "val": 2.7}\n')

    # Already aligned at step 2: no backups created
    assert two_phase._trim_metrics_after_step(tmp_path, 2) == []
    assert csv_path.read_text().splitlines() == ["step,val", "0,2.9", "1,2.8", "2,2.7"]

    # Trailing step 2 removed with backups when resuming at step 1
    backups = two_phase._trim_metrics_after_step(tmp_path, 1)
    assert len(backups) == 2
    assert all(path.is_file() for path in backups)
    assert csv_path.read_text().splitlines() == ["step,val", "0,2.9", "1,2.8"]
    assert len(jsonl_path.read_text().splitlines()) == 2

    parser = two_phase.build_arg_parser()
    parsed = parser.parse_args(["--launch", str(tmp_path), "--resume"])
    assert parsed.resume is True
    assert parsed.launch == tmp_path
