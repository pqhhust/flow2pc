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
    assert resolved_eval["student_inference"] == "direct_pc"
    with pytest.raises(ValueError, match="one_step is not implemented"):
        resolve_e1_1_config({"student_inference": "one_step"})
    with pytest.raises(ValueError, match="must be direct_pc"):
        resolve_e1_1_config({"student_inference": "ode"})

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

    student = TimeDependentGaussianPC(dim=2, num_components=3)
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


def test_e1_1_teacher_kde_config_defaults_and_validation():
    assert resolve_e1_1_config({})["teacher_kde_bank_sizes"] == []
    assert resolve_e1_1_config({"teacher_kde_bank_sizes": [1000, 10000]})["teacher_kde_bank_sizes"] == [
        1000,
        10000,
    ]
    for bad in ([10000, 1000], [1000, 1000], [1], [1.5], "1000"):
        with pytest.raises(ValueError, match="teacher_kde_bank_sizes"):
            resolve_e1_1_config({"teacher_kde_bank_sizes": bad})


def test_teacher_kde_full_log_prob_matches_explicit_formula():
    from flow2pc.experiments.e1_1.teacher_kde import kde_full_log_prob

    gen = torch.Generator().manual_seed(0)
    bank = torch.randn((50, 3), generator=gen, dtype=torch.float64) * torch.tensor([1.0, 3.0, 0.5])
    x = torch.randn((7, 3), generator=gen, dtype=torch.float64)
    m, d = bank.shape
    h = m ** (-1.0 / (d + 4)) * (bank.std(dim=0, correction=1) + 1e-6)
    z = (x[:, None, :] - bank[None, :, :]) / h
    expected = (
        torch.logsumexp(-0.5 * z.square().sum(-1), dim=-1)
        - math.log(m)
        - (0.5 * math.log(2.0 * math.pi) + torch.log(h)).sum()
    )
    # Chunking must not change the result.
    actual = kde_full_log_prob(x, bank, chunk=3)
    assert torch.allclose(actual, expected, atol=1e-10, rtol=1e-10)


def test_teacher_kde_rows_score_same_real_rows_and_insert_after_teacher():
    from flow2pc.experiments.e1_1.teacher_kde import (
        evaluate_teacher_kde_nll,
        format_kde_name,
        merge_after_teacher,
    )

    dim = 2
    calls = []

    class _Teacher:
        name = "MFM"

        def sample(self, n, t, seed):
            gen = torch.Generator().manual_seed(1000 * seed + n)
            return torch.randn((n, dim), generator=gen, dtype=torch.float64)

    def real_sampler(n, t, seed):
        calls.append((n, t, seed))
        gen = torch.Generator().manual_seed(seed)
        return torch.randn((400, dim), generator=gen, dtype=torch.float64)

    result = evaluate_teacher_kde_nll(
        _Teacher(),
        real_sampler,
        [0.5],
        [0, 1, 2],
        [200, 5000],
        n_samples=0,
        physical_times=[3.0],
        time_indices=[1],
        source_pool_size=300,
    )
    assert format_kde_name("MFM", 1000) == "MFM + KDE (1k)"
    assert [r["Method"] for r in result["table"]] == ["MFM + KDE (200)", "MFM + KDE (5k)"]
    assert all(r["W1 ↓"] == EM_DASH and r["W2 ↓"] == EM_DASH for r in result["table"])
    assert calls == [(0, 0.5, 0), (0, 0.5, 1), (0, 0.5, 2)]
    assert {r["kde_max_unique_initial_states"] for r in result["per_seed"]} == {200, 300}

    # Teacher and real data share N(0, I): KDE NLL approaches the true entropy D/2*log(2*pi*e).
    entropy = 0.5 * dim * math.log(2.0 * math.pi * math.e)
    big = [r for r in result["summary"] if r["kde_bank_size"] == 5000][0]
    assert abs(big["nll_mean"] - entropy) < 0.25

    base_table = [{"Method": "MFM"}, {"Method": "MFM + Flow2PC"}]
    merged = merge_after_teacher(base_table, result["table"], "MFM", "Method")
    assert [r["Method"] for r in merged] == [
        "MFM",
        "MFM + KDE (200)",
        "MFM + KDE (5k)",
        "MFM + Flow2PC",
    ]
    assert format_summary_table(merged).count("\n") == 5


class _ExactGaussianStudent:
    """Deterministic exact density; samples depend on the seed."""

    name = "MFM + Flow2PC"

    def sample(self, n, t, seed):
        gen = torch.Generator().manual_seed(100 + seed)
        return torch.randn((n, 2), generator=gen, dtype=torch.float64)

    def log_prob(self, x, t):
        return -0.5 * x.square().sum(dim=-1) - math.log(2.0 * math.pi)


class _NoDensityTeacher:
    name = "MFM"

    def sample(self, n, t, seed):
        gen = torch.Generator().manual_seed(200 + seed)
        return torch.randn((n, 2), generator=gen, dtype=torch.float64)

    def log_prob(self, x, t):
        return None


def test_seed_invariant_real_rows_report_nll_without_std():
    pool = torch.randn((64, 2), generator=torch.Generator().manual_seed(7), dtype=torch.float64)

    def fixed_real(n, t, seed):
        return pool.clone()

    result = evaluate_models(
        [_NoDensityTeacher(), _ExactGaussianStudent()],
        fixed_real,
        [0.25, 0.75],
        seeds=[0, 1, 2],
        n_samples=0,
        time_indices=[1, 2],
    )
    student = [r for r in result["summary"] if r["method"] == "MFM + Flow2PC"][0]
    assert student["nll_seed_invariant"] is True
    assert student["nll_std"] is None
    assert student["nll_mean"] is not None and "±" not in student["nll_formatted"]
    assert student["nll_formatted"] == f"{student['nll_mean']:.4f}"
    # W1/W2 keep their (model-sampling) seed std.
    assert student["w1_std"] is not None and "±" in student["w1_formatted"]
    teacher = [r for r in result["summary"] if r["method"] == "MFM"][0]
    assert teacher["nll_formatted"] == EM_DASH
    assert all(r["nll_seed_invariant"] for r in result["by_time"])
    student_by_time = [r for r in result["by_time"] if r["method"] == "MFM + Flow2PC"]
    assert all(r["nll_std"] is None and "±" not in r["nll_formatted"] for r in student_by_time)
    table = {r["Method"]: r for r in result["table"]}
    assert "±" not in table["MFM + Flow2PC"]["NLL ↓"]


def test_resampled_real_rows_keep_nll_std():
    def varying_real(n, t, seed):
        gen = torch.Generator().manual_seed(seed)
        return torch.randn((64, 2), generator=gen, dtype=torch.float64)

    result = evaluate_models(
        [_ExactGaussianStudent()],
        varying_real,
        [0.5],
        seeds=[0, 1, 2],
        n_samples=64,
    )
    student = result["summary"][0]
    assert student["nll_seed_invariant"] is False
    assert student["nll_std"] is not None and student["nll_std"] > 0
    assert "±" in student["nll_formatted"]


def test_teacher_initial_sampling_audit_matches_pool_size():
    from flow2pc.experiments.e1_1.adapters import ODETeacherAdapter

    adapter = ODETeacherAdapter.__new__(ODETeacherAdapter)
    adapter.source_pool = torch.zeros((10, 2))
    assert adapter.initial_sampling(10) == "without_replacement"
    assert adapter.initial_sampling(11) == "with_replacement"
    # _initial_batch follows the same rule: no duplicates when the pool suffices.
    adapter.source_pool = torch.arange(10, dtype=torch.float64)[:, None]
    batch = adapter._initial_batch(10, 0.5, 0)
    assert len(torch.unique(batch)) == 10
    assert len(adapter._initial_batch(25, 0.5, 0)) == 25
