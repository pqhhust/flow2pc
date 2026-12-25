"""Unit tests for the standalone MFM two-phase Source-NLL script."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts/mfm") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts/mfm"))

import run_two_phase_source_nll as tp_nll
import run_cite50_two_phase_em as tp_base
from flow2pc.distill.objectives import source_nll_per_dimension
from flow2pc.distill.student import build_student, initialize_snapshot_source
from flow2pc.utils.checkpoint import sha256


def _make_synthetic_hclt(dim: int = 6, num_latents: int = 8, time_embedding_dim: int = 16):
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


def _make_mixture(n: int = 160, dim: int = 6, seed: int = 7) -> torch.Tensor:
    rng = torch.Generator().manual_seed(seed)
    half = n // 2
    a = 6.0 + 1.0 * torch.randn(half, dim, generator=rng)
    b = -5.0 + 0.7 * torch.randn(n - half, dim, generator=rng)
    return torch.cat([a, b], dim=0)


def test_phase1_adamw_source_nll_reduces_nll_and_preserves_zero_sine():
    torch.manual_seed(0)
    student = _make_synthetic_hclt(dim=6, num_latents=8, time_embedding_dim=16)
    x0 = _make_mixture(n=160, dim=6, seed=7)
    initialize_snapshot_source(student, x0, torch.Generator().manual_seed(123))

    nll_before = float(source_nll_per_dimension(student, x0, model_time=0.0))
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.02, weight_decay=0.01)
    scheduler = tp_nll.build_warmup_cosine_scheduler(
        optimizer, total_steps=40, warmup_steps=5, min_lr_ratio=0.1
    )
    rng = torch.Generator().manual_seed(99)
    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        rows = torch.randint(len(x0), (64,), generator=rng)
        loss = source_nll_per_dimension(student, x0[rows], model_time=0.0)
        loss.backward()
        optimizer.step()
        scheduler.step()

    nll_after = float(source_nll_per_dimension(student, x0, model_time=0.0))
    assert nll_after < nll_before - 0.1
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


def test_differential_lr_and_warmup_cosine_schedule():
    student = _make_synthetic_hclt(dim=4, num_latents=4, time_embedding_dim=8)
    optimizer, scheduler, trainable = tp_nll.build_phase2_optimizer_and_scheduler(
        student,
        lr=1e-3,
        tree_lr_scale=0.1,
        weight_decay=0.01,
        total_steps=100,
        warmup_steps=10,
        min_lr_ratio=0.05,
    )
    assert len(trainable) == 4
    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[0]["name"] == "leaf"
    assert optimizer.param_groups[1]["name"] == "tree"
    assert pytest.approx(optimizer.param_groups[0]["lr"], rel=1e-6) == 1e-3 * 0.1
    assert pytest.approx(optimizer.param_groups[1]["lr"], rel=1e-6) == 1e-4 * 0.1

    for _ in range(9):
        optimizer.step()
        scheduler.step()
    assert pytest.approx(optimizer.param_groups[0]["lr"], rel=1e-6) == 1e-3
    assert pytest.approx(optimizer.param_groups[1]["lr"], rel=1e-6) == 1e-4

    for _ in range(91):
        optimizer.step()
        scheduler.step()
    assert pytest.approx(optimizer.param_groups[0]["lr"], rel=1e-5) == 1e-3 * 0.05
    assert pytest.approx(optimizer.param_groups[1]["lr"], rel=1e-5) == 1e-4 * 0.05


def test_t0_grad_damping_preserves_orthogonal_component():
    torch.manual_seed(1)
    student = _make_synthetic_hclt(dim=4, num_latents=4, time_embedding_dim=8)
    phi_hat = tp_nll.compute_normalized_t0_basis(student, model_time=0.0)
    assert pytest.approx(float(phi_hat.norm()), rel=1e-6) == 1.0

    orig_mean_grad = torch.randn_like(student.mean_coefficients)
    orig_scale_grad = torch.randn_like(student.log_scale_coefficients)
    student.mean_coefficients.grad = orig_mean_grad.clone()
    student.log_scale_coefficients.grad = orig_scale_grad.clone()

    # alpha = 1.0 must be an exact no-op
    tp_nll.damp_t0_leaf_gradients(student, phi_hat, scale=1.0)
    assert torch.equal(student.mean_coefficients.grad, orig_mean_grad)
    assert torch.equal(student.log_scale_coefficients.grad, orig_scale_grad)

    # alpha = 0.25 scales only the parallel component along phi_hat
    alpha = 0.25
    tp_nll.damp_t0_leaf_gradients(student, phi_hat, scale=alpha)
    for orig, damped in (
        (orig_mean_grad, student.mean_coefficients.grad),
        (orig_scale_grad, student.log_scale_coefficients.grad),
    ):
        par_orig = torch.einsum("dhp,p->dh", orig, phi_hat)
        par_damped = torch.einsum("dhp,p->dh", damped, phi_hat)
        assert torch.allclose(par_damped, alpha * par_orig, atol=1e-6)
        orth_orig = orig - par_orig[:, :, None] * phi_hat
        orth_damped = damped - par_damped[:, :, None] * phi_hat
        assert torch.allclose(orth_damped, orth_orig, atol=1e-6)


def test_observed_direct_w1_excludes_heldout_and_handles_small_val():
    torch.manual_seed(2)
    student = _make_synthetic_hclt(dim=2, num_latents=4, time_embedding_dim=8)
    small_val = [
        torch.randn(16, 2),
        torch.full((16, 2), float("nan")),  # heldout t=1: must never be touched
        torch.randn(18, 2),
        torch.randn(20, 2),
    ]
    data = SimpleNamespace(
        dim=2,
        times=torch.tensor([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]),
        observed_indices=[0, 2, 3],
        heldout_indices=[1],
        validation_marginals=small_val,
        normalization={},
        source_info={"profile": "st"},
    )
    score, details = tp_nll.validate_observed_direct_w1(
        student,
        data,
        {"metric_space": "raw", "raw_coordinates_float64": True},
        torch.device("cpu"),
        samples=512,
        seeds=(1234, 1235),
        batch_size=32,
    )
    assert score >= 0.0
    assert details["observed_indices"] == [0, 2, 3]
    assert set(details["per_time"].keys()) == {"0", "2", "3"}
    assert details["space"] == "raw_feature_coordinates"


def test_phase1_checkpoint_verification_rejects_mismatch(tmp_path: Path):
    ckpt = tmp_path / "best.pt"
    identity = {"flow": "a", "geopath": "b", "data": "c", "split": {}, "normalization": {}, "heldout": [1]}
    student_settings = {"pc_structure": "hclt", "num_latents": 8}
    torch.save(
        {
            "model_type": "metric_pc_distill",
            "validation_protocol": {"selection": tp_nll.PHASE1_SELECTION_TAG},
            "identity": identity,
            "student_settings": student_settings,
            "state_dict": {},
            "model_config": {},
        },
        ckpt,
    )
    digest = sha256(ckpt)
    payload, actual_sha = tp_nll.load_phase1_checkpoint(
        ckpt, digest, expected_identity=identity, expected_student_settings=student_settings
    )
    assert actual_sha == digest
    assert payload["model_type"] == "metric_pc_distill"

    with pytest.raises(ValueError, match="SHA256 mismatch"):
        tp_nll.load_phase1_checkpoint(
            ckpt, "0" * 64, expected_identity=identity, expected_student_settings=student_settings
        )
    with pytest.raises(ValueError, match="student_settings"):
        tp_nll.load_phase1_checkpoint(
            ckpt, digest, expected_identity=identity, expected_student_settings={"num_latents": 16}
        )


def test_gpu1_policy_reused_and_enforced():
    rows = {
        "0": {"uuid": "GPU-0000", "free": 24000},
        "1": {"uuid": "GPU-1111", "free": 12000},
    }
    idx, uuid, free = tp_base.resolve_physical_gpu_1(rows)
    assert (idx, uuid, free) == ("1", "GPU-1111", 12000)

    ok, _ = tp_base.can_launch_on_gpu1(
        expected_uuid="GPU-1111",
        estimated_vram_mib=4096,
        min_free_mib=2048,
        starting_reserved_mib=4096,
        inventory_rows=rows,
        repo_usage_mib=4096,
    )
    assert ok is True

    # Exceeds 16,384 MiB combined cap
    ok_cap, reason_cap = tp_base.can_launch_on_gpu1(
        expected_uuid="GPU-1111",
        estimated_vram_mib=4096,
        min_free_mib=2048,
        starting_reserved_mib=4096,
        inventory_rows=rows,
        repo_usage_mib=9000,
    )
    assert ok_cap is False
    assert "cap" in reason_cap.lower()

    # Below 2,048 MiB free floor
    with pytest.raises(ValueError):
        tp_base.can_launch_on_gpu1(
            expected_uuid="GPU-1111",
            estimated_vram_mib=4096,
            min_free_mib=1024,
            inventory_rows=rows,
            repo_usage_mib=0,
        )
