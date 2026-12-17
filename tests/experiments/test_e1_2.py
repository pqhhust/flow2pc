"""E1.2 unit tests; run only with explicit test authorization."""

import csv
import math

import pytest
import torch

from flow2pc.experiments.config import resolve as resolve_experiment_config
from flow2pc.experiments.e1_2.adapters import StudentVelocityAdapter
from flow2pc.experiments.e1_2.config import resolve as resolve_e1_2_config
from flow2pc.experiments.e1_2.metrics import (
    TABLE_COLUMNS,
    VelocityPair,
    compute_endpoint_rmse,
    compute_rel_l2_velocity,
    compute_trajectory_rmse,
    evaluate_pairs,
    format_summary_table,
    rk4_integrate,
    run_dummy_demo,
)
from flow2pc.pc.gaussian_pc import TimeDependentGaussianPC


def test_rk4_integrate_exact_on_polynomial_and_exponential_ode():
    # Cubic polynomial ODE: dx/dt = 3 t^2 -> x(t) = x0 + t^3 (RK4 is exact up to fp precision).
    x0 = torch.tensor([[1.0, -2.0], [0.5, 3.0]], dtype=torch.float64)
    times = torch.linspace(0.0, 1.0, 21, dtype=torch.float64)
    traj_poly = rk4_integrate(lambda x, t: torch.full_like(x, 3.0 * (float(t) ** 2)), x0, times)
    assert traj_poly.shape == (21, 2, 2)
    expected_poly = x0[None, :, :] + (times**3)[:, None, None]
    assert torch.allclose(traj_poly, expected_poly, atol=1e-12, rtol=1e-12)

    # Exponential ODE: dx/dt = 0.5 * x -> x(1) = x0 * exp(0.5).
    times_exp = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    traj_exp = rk4_integrate(lambda x, t: 0.5 * x, x0, times_exp, batch_size=1)
    expected_end = x0 * math.exp(0.5)
    assert torch.allclose(traj_exp[-1], expected_end, atol=1e-10, rtol=1e-10)


def test_metrics_exact_analytical_values():
    # Constant velocity: v_src = [2, 0], v_pc = [2, 1] -> diff = [0, 1]
    # Rel-L2 = ||[0, 1]|| / ||[2, 0]|| = 1 / 2 = 0.5
    # Trajectories on t_k = k/K: x_pc(t_k) - x_src(t_k) = [0, t_k]
    # Trajectory RMSE over k=1..K: sqrt(mean_k(t_k^2 / D)) with D=2
    # Endpoint RMSE at t_K=1: sqrt(1^2 / 2) = 1 / sqrt(2)
    k_steps = 10
    pair = VelocityPair(
        name="MFM → Flow2PC",
        teacher=lambda x, t: torch.tensor([2.0, 0.0], dtype=x.dtype, device=x.device).expand_as(x),
        student=lambda x, t: torch.tensor([2.0, 1.0], dtype=x.dtype, device=x.device).expand_as(x),
    )

    def x0_sampler(n: int, seed: int) -> torch.Tensor:
        return torch.zeros((n, 2), dtype=torch.float64)

    res = evaluate_pairs(
        [pair],
        x0_sampler,
        seeds=(0,),
        n_samples=16,
        rk4_steps=k_steps,
        t_start=0.0,
        t_end=1.0,
    )
    row = res["per_seed"][0]
    expected_rel_l2 = 0.5
    t_grid = [k / k_steps for k in range(1, k_steps + 1)]
    expected_traj_rmse = math.sqrt(sum(t * t for t in t_grid) / (k_steps * 2))
    expected_end_rmse = math.sqrt(0.5)

    assert row["rel_l2_velocity"] == pytest.approx(expected_rel_l2, rel=1e-12, abs=1e-12)
    assert row["trajectory_rmse"] == pytest.approx(expected_traj_rmse, rel=1e-12, abs=1e-12)
    assert row["endpoint_rmse"] == pytest.approx(expected_end_rmse, rel=1e-12, abs=1e-12)


def test_identical_teacher_and_student_gives_zero_error():
    field = lambda x, t: -0.3 * x + math.sin(math.pi * float(t))
    pair = VelocityPair(name="ALI-CFM → Flow2PC", teacher=field, student=field)
    res = evaluate_pairs(
        [pair],
        lambda n, s: torch.randn((n, 3), generator=torch.Generator().manual_seed(s), dtype=torch.float64),
        seeds=(0, 1),
        n_samples=32,
        rk4_steps=20,
    )
    for row in res["per_seed"]:
        assert row["rel_l2_velocity"] == pytest.approx(0.0, abs=1e-15)
        assert row["trajectory_rmse"] == pytest.approx(0.0, abs=1e-15)
        assert row["endpoint_rmse"] == pytest.approx(0.0, abs=1e-15)


def test_multi_marginal_times_and_by_time_output():
    pair = VelocityPair(
        name="MMFM → Flow2PC",
        teacher=lambda x, t: torch.ones_like(x),
        student=lambda x, t: torch.full_like(x, 2.0),
    )
    # Difference at time t is t in every coordinate -> RMSE(t) = t exactly.
    marginals = [0.25, 0.5, 0.75, 1.0]
    res = evaluate_pairs(
        [pair],
        lambda n, s: torch.zeros((n, 2), dtype=torch.float64),
        seeds=(0, 1),
        n_samples=10,
        rk4_steps=10,
        marginal_times=marginals,
        endpoint_mode="marginals",
    )
    assert len(res["by_time"]) == len(marginals)
    for row, expected_t in zip(res["by_time"], marginals):
        assert row["model_time"] == pytest.approx(expected_t)
        assert row["marginal_rmse_mean"] == pytest.approx(expected_t, abs=1e-12)
    assert res["summary"][0]["marginal_rmse_mean"] == pytest.approx(sum(marginals) / len(marginals), abs=1e-12)
    assert res["summary"][0]["endpoint_rmse_mean"] == pytest.approx(1.0, abs=1e-12)


def test_dummy_demo_pipeline_and_csv_outputs(tmp_path):
    results = run_dummy_demo(
        n_samples=64,
        rk4_steps=20,
        seeds=(0, 1, 2, 3, 4),
        dim=2,
        marginal_times=(0.25, 0.5, 0.75, 1.0),
        output_dir=tmp_path,
        print_table=False,
    )
    assert len(results["table"]) == 4
    assert list(results["table"][0].keys()) == list(TABLE_COLUMNS)
    expected_pairs = [
        "MFM → Flow2PC",
        "MMFM → Flow2PC",
        "OTP-FM → Flow2PC",
        "ALI-CFM → Flow2PC",
    ]
    assert [row["Source → Reconfiguration"] for row in results["table"]] == expected_pairs
    for row in results["table"]:
        assert "±" in row["Rel-L2 Velocity ↓"]
        assert "±" in row["Trajectory RMSE ↓"]
        assert "±" in row["Endpoint RMSE ↓"]

    rendered = format_summary_table(results["table"])
    for col in TABLE_COLUMNS:
        assert col in rendered

    for filename in ("table.csv", "summary.csv", "by_time.csv", "per_seed.csv"):
        path = tmp_path / filename
        assert path.is_file()
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) > 0


def test_e1_2_config_allows_four_teachers_without_affecting_e3(tmp_path):
    resolved_eval = resolve_e1_2_config({})
    assert resolved_eval["seeds"] == [0, 1, 2, 3, 4]
    assert resolved_eval["n_samples"] == 1000
    assert resolved_eval["rk4_steps"] == 100
    assert resolved_eval["coordinate_space"] == "raw"
    assert resolved_eval["endpoint_mode"] == "final"

    teacher_ckpt = tmp_path / "teachers" / "run" / "checkpoints" / "teacher.pt"
    student_ckpt = tmp_path / "students" / "run" / "checkpoints" / "student.pt"
    for method in ("mfm", "mmfm"):
        raw = {
            "stage": "evaluate",
            "experiment": "e1_2",
            "dataset": "arch",
            "teacher": {"name": method, "checkpoint": str(teacher_ckpt)},
            "selection": {"pinned_checkpoint": str(student_ckpt)},
            "output": {"dir": str(tmp_path / "out")},
        }
        cfg = resolve_experiment_config(raw, tmp_path)
        assert cfg["teacher"]["name"] == method

    # E3.1 still rejects MFM/MMFM as before.
    with pytest.raises(ValueError, match="ALI-CFM and OTP-FM"):
        resolve_experiment_config(
            {
                "stage": "evaluate",
                "experiment": "e3_1",
                "dataset": "arch",
                "teacher": {"name": "mfm", "checkpoint": str(teacher_ckpt)},
                "selection": {"student_roots": [str(tmp_path / "students")]},
                "output": {"dir": str(tmp_path / "out")},
            },
            tmp_path,
        )


def test_student_velocity_adapter_with_gaussian_pc():
    student = TimeDependentGaussianPC(num_components=3, dim=2)
    student.eval()
    adapter = StudentVelocityAdapter(student, device="cpu", batch_size=5)

    x = torch.randn((12, 2), dtype=torch.float32)
    actual = adapter.velocity(x, 0.4)
    with torch.no_grad():
        expected = student.velocity(x, torch.tensor(0.4, dtype=torch.float32))
    assert actual.shape == (12, 2)
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)
