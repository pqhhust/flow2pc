"""E1.1 unit tests; run only with explicit test authorization."""

import csv
import math

import numpy as np
import pytest
import torch

from flow2pc.experiments.config import resolve as resolve_experiment_config
from flow2pc.experiments.e1_1.adapters import Flow2PCStudentAdapter
from flow2pc.experiments.e1_1.config import resolve as resolve_e1_1_config
from flow2pc.experiments.e1_1.metrics import (
    EM_DASH,
    TABLE_COLUMNS,
    compute_nll,
    compute_w1,
    compute_w2,
    evaluate_models,
    format_summary_table,
    run_gaussian_demo,
)
from flow2pc.pc.gaussian_pc import TimeDependentGaussianPC


def test_w1_and_w2_exact_on_known_translation():
    base = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float32)
    shift = torch.tensor([3.0, 4.0], dtype=torch.float32)
    shifted = base + shift
    # For a rigid translation by (3, 4), both W1 and W2 equal ||(3, 4)||_2 = 5.0.
    assert compute_w1(base, shifted) == pytest.approx(5.0, abs=1e-9)
    assert compute_w2(base, shifted) == pytest.approx(5.0, abs=1e-9)


def test_nll_exact_gaussian_and_teacher_missing_log_prob():
    class _Student:
        name = "ALI-CFM + Flow2PC"

        def sample(self, n, t, seed):
            return torch.zeros((n, 2), dtype=torch.float64)

        def log_prob(self, x, t):
            # Standard 2D normal: log p(x) = -0.5 * ||x||^2 - log(2*pi)
            return -0.5 * x.square().sum(dim=-1) - math.log(2.0 * math.pi)

    class _TeacherNoLogProb:
        name = "ALI-CFM"

        def sample(self, n, t, seed):
            return torch.zeros((n, 2), dtype=torch.float64)

    class _TeacherNoneLogProb(_TeacherNoLogProb):
        def log_prob(self, x, t):
            return None

    x = torch.tensor([[0.0, 0.0], [1.0, -1.0]], dtype=torch.float64)
    expected = float(np.mean([math.log(2.0 * math.pi), 1.0 + math.log(2.0 * math.pi)]))
    assert compute_nll(_Student(), x, 0.5) == pytest.approx(expected, rel=1e-9)
    assert compute_nll(_TeacherNoLogProb(), x, 0.5) is None
    assert compute_nll(_TeacherNoneLogProb(), x, 0.5) is None


def test_gaussian_demo_pipeline_and_csv_outputs(tmp_path):
    results = run_gaussian_demo(
        n_samples=64,
        seeds=(0, 1, 2, 3, 4),
        times=(0.25, 0.75),
        dim=2,
        output_dir=tmp_path,
        print_table=False,
    )
    assert len(results["table"]) == 8
    assert list(results["table"][0].keys()) == list(TABLE_COLUMNS)
    for row in results["table"]:
        assert "±" in row["W1 ↓"]
        assert "±" in row["W2 ↓"]
        if "+ Flow2PC" in row["Method"]:
            assert "±" in row["NLL ↓"]
        else:
            assert row["NLL ↓"] == EM_DASH

    rendered = format_summary_table(results["table"])
    for col in TABLE_COLUMNS:
        assert col in rendered

    for filename in ("table.csv", "summary.csv", "by_time.csv", "per_seed.csv"):
        path = tmp_path / filename
        assert path.is_file()
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) > 0


def test_e1_1_config_allows_four_teachers_without_affecting_e3(tmp_path):
    resolved_eval = resolve_e1_1_config({})
    assert resolved_eval["seeds"] == [0, 1, 2, 3, 4]
    assert resolved_eval["n_samples"] == 0
    assert resolved_eval["student_inference"] == "one_step"

    for method in ("mfm", "mmfm"):
        raw = {
            "stage": "evaluate",
            "experiment": "e1_1",
            "dataset": "arch",
            "teacher": {"name": method, "checkpoint": str(tmp_path / "teacher.pt")},
            "selection": {"pinned_checkpoint": str(tmp_path / "student.pt")},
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
                "teacher": {"name": "mfm", "checkpoint": str(tmp_path / "teacher.pt")},
                "selection": {"student_roots": [str(tmp_path / "students")]},
                "output": {"dir": str(tmp_path / "out")},
            },
            tmp_path,
        )


def test_student_adapter_raw_nll_includes_preprocessing_jacobian():
    class _DummyDataset:
        dim = 2
        preprocessing = {"shift": [1.5, -2.0], "scale": [2.0, 0.5]}

    student = TimeDependentGaussianPC(dim=2, num_components=3, hidden_dim=8)
    student.eval()
    adapter = Flow2PCStudentAdapter("alicfm", student, _DummyDataset(), batch_size=16)

    samples = adapter.sample(16, 0.5, seed=0)
    assert samples.shape == (16, 2)
    assert torch.isfinite(samples).all()

    # Verify log_prob in raw coordinates equals model log_prob(z) - sum(log(scale)).
    shift = torch.tensor([1.5, -2.0], dtype=torch.float64)
    scale = torch.tensor([2.0, 0.5], dtype=torch.float64)
    z = ((samples - shift) / scale).to(dtype=torch.float32)
    t_tensor = torch.tensor(0.5, dtype=torch.float32)
    with torch.no_grad():
        expected = student.log_prob(z, t_tensor).double() - torch.log(scale).sum()
    actual = adapter.log_prob(samples, 0.5)
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)
