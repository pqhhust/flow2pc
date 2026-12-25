"""E2.1 Marginal Query Efficiency unit tests; run only with explicit test authorization."""

from __future__ import annotations

import csv
import math

import numpy as np
import pytest
import torch

from flow2pc.experiments.config import resolve as resolve_experiment_config
from flow2pc.experiments.e2_1.adapters import Flow2PCMarginalStudent, resolve_e2_1_device
from flow2pc.experiments.e2_1.config import (
    resolve as resolve_e2_1_config,
    validate_e2_1_device_string,
)
from flow2pc.experiments.e2_1.metrics import (
    TABLE_COLUMNS,
    format_summary_table,
    generate_observation_masks,
    kde_marginal_log_prob,
    run_dummy_demo,
)
from flow2pc.experiments.pc_queries import DirectPC
from flow2pc.pc.gaussian_pc import TimeDependentGaussianPC
from flow2pc.pc.hclt_pc import TimeDependentHCLTPC


def test_kde_marginal_log_prob_matches_explicit_scott_formula_and_ignores_hidden_nans():
    gen = torch.Generator().manual_seed(42)
    x = torch.randn((11, 16), generator=gen, dtype=torch.float64)
    bank = torch.randn((75, 16), generator=gen, dtype=torch.float64) * 1.7 + 0.3
    mask = torch.zeros(16, dtype=torch.bool)
    obs_indices = [1, 4, 7, 11, 14]
    mask[obs_indices] = True

    actual = kde_marginal_log_prob(x, bank, mask)
    assert actual.shape == (11,)

    # Explicit reference formula from Section 2 of E2.1 specification.
    x_obs = x[:, mask]
    s_obs = bank[:, mask]
    m_count, obs_dim = s_obs.shape
    sigma = s_obs.std(dim=0, correction=1) + 1e-6
    h = (m_count ** (-1.0 / (obs_dim + 4))) * sigma
    diff = (x_obs[:, None, :] - s_obs[None, :, :]) / h[None, None, :]
    exponent = -0.5 * diff.square().sum(dim=-1)
    expected = (
        -math.log(m_count)
        - torch.log(math.sqrt(2.0 * math.pi) * h).sum()
        + torch.logsumexp(exponent, dim=-1)
    )
    assert torch.allclose(actual, expected, atol=1e-11, rtol=1e-11)

    # Corrupting unobserved columns U with NaNs or huge values must not affect x_O density.
    x_corrupted = x.clone()
    bank_corrupted = bank.clone()
    x_corrupted[:, ~mask] = float("nan")
    bank_corrupted[:, ~mask] = 1e30
    actual_corrupted = kde_marginal_log_prob(x_corrupted, bank_corrupted, mask)
    assert torch.allclose(actual_corrupted, expected, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize(
    "pc_factory",
    [
        lambda: TimeDependentHCLTPC(
            parents=[-1, 0, 1, 0],
            num_latents=6,
            time_order=3,
            sum_layer="dense",
            leaf_distribution="gaussian",
        ),
        lambda: TimeDependentHCLTPC(
            parents=[-1, 0, 1, 2],
            num_latents=4,
            time_order=3,
            sum_layer="monarch",
            leaf_distribution="gaussian-mixture",
            leaf_components=3,
        ),
        lambda: TimeDependentGaussianPC(num_components=5, dim=4, time_order=3),
    ],
)
def test_flow2pc_marginal_student_matches_direct_pc_with_affine_preprocessing(pc_factory):
    torch.manual_seed(7)
    pc = pc_factory().double()
    pc.eval()
    prep = {"shift": [1.2, -0.8, 0.5, -2.0], "scale": [2.0, 0.5, 1.5, 0.25]}

    student = Flow2PCMarginalStudent("alicfm", pc, dim=4, preprocessing=prep)
    direct = DirectPC(
        pc,
        prep,
        center=np.zeros(4, dtype=np.float64),
        scale=np.ones(4, dtype=np.float64),
        chunk=16,
    )

    x_raw = torch.randn((9, 4), dtype=torch.float64)
    obs_coords = [0, 2]
    mask = torch.tensor([True, False, True, False], dtype=torch.bool)
    t_val = 0.65

    actual = student.marginal_log_prob(x_raw, mask, t_val)
    expected_np = direct.at(t_val).marginal_log_prob(x_raw[:, obs_coords].numpy(), obs_coords)
    expected = torch.from_numpy(expected_np).to(dtype=torch.float64)
    assert torch.allclose(actual, expected, atol=1e-9, rtol=1e-9)

    # Unobserved columns U can contain NaN without affecting the single-forward marginalization.
    x_nan_hidden = x_raw.clone()
    x_nan_hidden[:, ~mask] = float("nan")
    actual_nan_hidden = student.marginal_log_prob(x_nan_hidden, mask, t_val)
    assert torch.allclose(actual_nan_hidden, expected, atol=1e-9, rtol=1e-9)


def test_flow2pc_marginal_matches_1d_numerical_quadrature():
    torch.manual_seed(19)
    pc = TimeDependentHCLTPC(
        parents=[-1, 0, 1],
        num_latents=5,
        time_order=2,
        sum_layer="dense",
        leaf_distribution="gaussian",
    ).double()
    pc.eval()
    prep = {"shift": [0.4, -0.3, 1.1], "scale": [1.3, 0.8, 1.7]}
    student = Flow2PCMarginalStudent("mfm", pc, dim=3, preprocessing=prep)

    t_val = 0.5
    x_point = torch.tensor([[0.7, 0.0, 1.4]], dtype=torch.float64)
    mask_obs = torch.tensor([True, False, True], dtype=torch.bool)
    exact_marginal_lp = float(student.marginal_log_prob(x_point, mask_obs, t_val).item())

    # Numerically integrate p_t(x_0, x_1, x_2) over hidden coordinate x_1 in [-12, 12].
    grid_u = torch.linspace(-12.0, 12.0, 4001, dtype=torch.float64)
    du = float((grid_u[1] - grid_u[0]).item())
    x_grid = x_point.expand(len(grid_u), 3).clone()
    x_grid[:, 1] = grid_u
    full_mask = torch.ones(3, dtype=torch.bool)
    joint_lp = student.marginal_log_prob(x_grid, full_mask, t_val)
    quadrature_lp = float((torch.logsumexp(joint_lp, dim=0) + math.log(du)).item())

    assert exact_marginal_lp == pytest.approx(quadrature_lp, abs=1e-6)


def test_generate_observation_masks_ratios_uniqueness_and_determinism():
    masks_a = generate_observation_masks(16, ratios=(0.25, 0.50, 0.75), masks_per_ratio=5, seed=3)
    masks_b = generate_observation_masks(16, ratios=(0.25, 0.50, 0.75), masks_per_ratio=5, seed=3)
    masks_c = generate_observation_masks(16, ratios=(0.25, 0.50, 0.75), masks_per_ratio=5, seed=4)

    assert len(masks_a) == 15
    for (ra, ma), (rb, mb) in zip(masks_a, masks_b):
        assert ra == rb
        assert torch.equal(ma, mb)
    assert any(not torch.equal(ma, mc) for (_, ma), (_, mc) in zip(masks_a, masks_c))

    expected_counts = {0.25: 4, 0.50: 8, 0.75: 12}
    for ratio, expected_obs in expected_counts.items():
        group = [m for r, m in masks_a if abs(r - ratio) < 1e-12]
        assert len(group) == 5
        tuples = set()
        for m in group:
            assert int(m.sum().item()) == expected_obs
            tuples.add(tuple(m.tolist()))
        assert len(tuples) == 5


def test_dummy_16d_gmm_pipeline_and_csv_outputs(tmp_path):
    results = run_dummy_demo(
        dim=16,
        n_samples=64,
        seeds=(0, 1),
        times=(0.5, 1.0),
        kde_bank_sizes=(128, 512),
        mask_ratios=(0.25, 0.50, 0.75),
        masks_per_ratio=2,
        query_batch_size=32,
        warmup_iters=2,
        pc_kind="hclt",
        device="cpu",
        output_dir=tmp_path,
        print_table=False,
    )

    assert len(results["table"]) == 12
    assert list(results["table"][0].keys()) == list(TABLE_COLUMNS)
    expected_methods = [
        "MFM + KDE (128)",
        "MFM + KDE (512)",
        "MFM + Flow2PC",
        "MMFM + KDE (128)",
        "MMFM + KDE (512)",
        "MMFM + Flow2PC",
        "OTP-FM + KDE (128)",
        "OTP-FM + KDE (512)",
        "OTP-FM + Flow2PC",
        "ALI-CFM + KDE (128)",
        "ALI-CFM + KDE (512)",
        "ALI-CFM + Flow2PC",
    ]
    assert [row["Method"] for row in results["table"]] == expected_methods

    summary_by_method = {row["method"]: row for row in results["summary"]}
    for backbone in ("MFM", "MMFM", "OTP-FM", "ALI-CFM"):
        nll_small = summary_by_method[f"{backbone} + KDE (128)"]["marginal_nll_mean"]
        nll_large = summary_by_method[f"{backbone} + KDE (512)"]["marginal_nll_mean"]
        nll_pc = summary_by_method[f"{backbone} + Flow2PC"]["marginal_nll_mean"]
        assert nll_pc < nll_large < nll_small
        assert summary_by_method[f"{backbone} + KDE (512)"]["speedup_formatted"] == "1.00 ± 0.00×"

    rendered = format_summary_table(results["table"])
    for col in TABLE_COLUMNS:
        assert col in rendered

    for filename in ("table.csv", "summary.csv", "by_ratio.csv", "by_time.csv", "per_seed.csv"):
        path = tmp_path / filename
        assert path.is_file()
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) > 0


def test_e2_1_config_and_gpu1_device_policy(tmp_path, monkeypatch):
    resolved_eval = resolve_e2_1_config({})
    assert resolved_eval["seeds"] == [0, 1, 2, 3, 4]
    assert resolved_eval["kde_bank_sizes"] == [1000, 10000]
    assert resolved_eval["mask_ratios"] == [0.25, 0.50, 0.75]
    assert resolved_eval["masks_per_ratio"] == 5
    assert resolved_eval["query_batch_size"] == 256
    assert resolved_eval["warmup_iters"] == 20

    teacher_ckpt = tmp_path / "teachers" / "run" / "checkpoints" / "teacher.pt"
    student_ckpt = tmp_path / "students" / "run" / "checkpoints" / "student.pt"
    for method in ("mfm", "mmfm", "otpfm", "alicfm"):
        raw = {
            "stage": "evaluate",
            "experiment": "e2_1",
            "dataset": "cite50",
            "teacher": {"name": method, "checkpoint": str(teacher_ckpt)},
            "selection": {"pinned_checkpoint": str(student_ckpt)},
            "output": {"dir": str(tmp_path / "out" / method)},
        }
        cfg = resolve_experiment_config(raw, tmp_path)
        assert cfg["teacher"]["name"] == method

    # E3.1 still restricts teachers to ALI-CFM and OTP-FM.
    with pytest.raises(ValueError, match="ALI-CFM and OTP-FM"):
        resolve_experiment_config(
            {
                "stage": "evaluate",
                "experiment": "e3_1",
                "dataset": "cite50",
                "teacher": {"name": "mfm", "checkpoint": str(teacher_ckpt)},
                "selection": {"student_roots": [str(tmp_path / "students")]},
                "output": {"dir": str(tmp_path / "out_e3")},
            },
            tmp_path,
        )

    # GPU-1 policy guards.
    with pytest.raises(ValueError, match="physical GPU 1"):
        validate_e2_1_device_string("cuda:7")
    with pytest.raises(ValueError, match="physical GPU 1"):
        validate_e2_1_device_string("cuda:2")

    assert resolve_e2_1_device("cpu") == "cpu"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    if torch.cuda.is_available():
        with pytest.raises(ValueError, match="physical GPU 1"):
            resolve_e2_1_device("cuda:0")


def test_exhaustive_masks_enumerate_all_subsets_and_drop_repeated_sizes():
    masks_5d = generate_observation_masks(5, ratios=(0.25, 0.50, 0.75), seed=0, mode="exhaustive")
    again = generate_observation_masks(5, ratios=(0.25, 0.50, 0.75), seed=9, mode="exhaustive")
    sizes = {}
    for ratio, mask in masks_5d:
        sizes.setdefault(ratio, set()).add(tuple(mask.nonzero().flatten().tolist()))
    # |O| = 1, round(2.5) = 2, round(3.75) = 4 -> C(5,1) + C(5,2) + C(5,4) masks, all distinct.
    assert {r: len(s) for r, s in sizes.items()} == {0.25: 5, 0.5: 10, 0.75: 5}
    assert all({len(o) for o in s} == {n} for s, n in zip(sizes.values(), (1, 2, 4)))
    assert [m.tolist() for _, m in masks_5d] == [m.tolist() for _, m in again]

    # D = 2: every ratio maps to |O| = 1, so only the first ratio survives.
    masks_2d = generate_observation_masks(2, ratios=(0.25, 0.50, 0.75), mode="exhaustive")
    assert [r for r, _ in masks_2d] == [0.25, 0.25]
    with pytest.raises(ValueError, match="mask mode"):
        generate_observation_masks(5, mode="bogus")


def test_kde_bandwidth_count_uses_distinct_rows_in_scott_factor():
    from flow2pc.experiments.e2_1.metrics import count_unique_rows

    gen = torch.Generator().manual_seed(1)
    unique_bank = torch.randn((40, 3), generator=gen, dtype=torch.float64)
    bank = unique_bank.repeat(5, 1)  # deterministic ODE banks repeat reused source states
    x = torch.randn((6, 3), generator=gen, dtype=torch.float64)
    mask = torch.tensor([True, False, True])
    assert count_unique_rows(bank) == 40

    s_obs, x_obs = bank[:, mask], x[:, mask]
    sigma = s_obs.std(dim=0, correction=1) + 1e-6
    h = 40 ** (-1.0 / (2 + 4)) * sigma
    z = (x_obs[:, None, :] - s_obs[None, :, :]) / h
    expected = (
        torch.logsumexp(-0.5 * z.square().sum(-1), dim=-1)
        - math.log(len(bank))
        - (0.5 * math.log(2.0 * math.pi) + torch.log(h)).sum()
    )
    actual = kde_marginal_log_prob(x, bank, mask, bandwidth_count=40)
    assert torch.allclose(actual, expected, atol=1e-10, rtol=1e-10)
    nominal = kde_marginal_log_prob(x, bank, mask)
    assert not torch.allclose(actual, nominal)


def test_e2_1_cold_latency_includes_bank_generation_and_new_config_options():
    results = run_dummy_demo(
        dim=4,
        n_samples=32,
        seeds=(0, 1),
        times=(0.5,),
        kde_bank_sizes=(64, 128),
        mask_ratios=(0.25, 0.50),
        masks_per_ratio=2,
        query_batch_size=16,
        warmup_iters=1,
        pc_kind="gaussian",
        device="cpu",
        output_dir=None,
        print_table=False,
    )
    assert list(results["table"][0].keys()) == list(TABLE_COLUMNS)
    for row in results["summary"]:
        if "+ KDE" in row["method"]:
            assert row["bank_generation_ms_mean"] > 0.0
            assert row["cold_latency_ms_per_query_mean"] > row["latency_ms_per_query_mean"]
        else:
            assert row["bank_generation_ms_mean"] == 0.0
            assert row["cold_latency_ms_per_query_mean"] == pytest.approx(row["latency_ms_per_query_mean"])
        if row["method"].endswith("KDE (128)"):
            assert row["cold_speedup_formatted"] == "1.00 ± 0.00×"
            assert row["time_to_first_batch_speedup_formatted"] == "1.00 ± 0.00×"

    # Unamortized ODE bank time per time point and time-to-first-batch (one bank + one batch).
    for row in results["per_seed"]:
        assert row["bank_generation_ms_per_time"] == pytest.approx(
            row["bank_generation_ms"] / row["n_times"]
        )
        assert row["time_to_first_batch_ms"] == pytest.approx(
            row["bank_generation_ms_per_time"] + row["latency_ms_per_batch"]
        )
        if "+ KDE" in row["method"]:
            assert row["bank_generation_ms_per_time"] > 0.0
            assert row["time_to_first_batch_ms"] > row["latency_ms_per_batch"]
        else:
            assert row["bank_generation_ms_per_time"] == 0.0
            assert row["time_to_first_batch_ms"] == pytest.approx(row["latency_ms_per_batch"])
    for row in results["by_time"]:
        if "+ KDE" in row["method"]:
            assert row["bank_generation_ms_mean"] > 0.0
        else:
            assert row["bank_generation_ms_mean"] == 0.0

    resolved = resolve_e2_1_config({})
    assert resolved["mask_mode"] == "random" and resolved["kde_bandwidth_count"] == "nominal"
    resolved = resolve_e2_1_config({"mask_mode": "exhaustive", "kde_bandwidth_count": "unique"})
    assert resolved["mask_mode"] == "exhaustive" and resolved["kde_bandwidth_count"] == "unique"
    with pytest.raises(ValueError, match="mask_mode"):
        resolve_e2_1_config({"mask_mode": "all"})
    with pytest.raises(ValueError, match="kde_bandwidth_count"):
        resolve_e2_1_config({"kde_bandwidth_count": "auto"})
