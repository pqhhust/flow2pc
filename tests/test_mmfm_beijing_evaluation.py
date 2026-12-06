"""Beijing teachers use a shared initial-population evaluation."""

from types import SimpleNamespace

import torch

from flow2pc.evaluation import figures, metric_flow, mfm_datasets as beijing


def test_beijing_uses_one_full_initial_rollout_and_shared_w2(monkeypatch, tmp_path):
    frames = [torch.full((744 if i == 0 else 700 + i, 1), float(i)) for i in range(13)]
    holdouts = [2, 5, 8, 11]
    data = SimpleNamespace(marginals=frames, heldout_indices=holdouts,
                           observed_indices=[i for i in range(13) if i not in holdouts],
                           times=torch.linspace(0, 1, 13),
                           normalization={"mean": [10.], "scale": [2.]},
                           source_info={"labels": list(map(str, range(13))), "snapshots_sha256": "id"})
    teacher = SimpleNamespace(model=torch.nn.Linear(1, 1),
                              velocity=lambda x, t: torch.zeros_like(x))
    calls = []

    def rollout(model, source, times, settings):
        calls.append((source.clone(), times.clone(), settings.copy()))
        return torch.stack([source] * len(times)), 7

    def distance(target, prediction, *, order):
        if order == 2:
            assert len(target) == len(prediction)
        return float((target.mean() - prediction.mean()).abs())

    monkeypatch.setattr(beijing, "rollout", rollout)
    monkeypatch.setattr(beijing, "emd", distance)
    monkeypatch.setattr(figures, "save_figures", lambda *args: {})
    result = metric_flow._evaluate_mmfm_beijing(teacher, data, {}, "cpu", tmp_path)

    assert len(calls) == 1
    assert torch.equal(calls[0][0], frames[0])
    assert torch.equal(calls[0][1], data.times)
    assert calls[0][2]["solver"] == "dopri5"
    assert calls[0][2]["tolerance"] == 1e-5
    assert calls[0][2]["batch_size"] == 128
    for i in holdouts:
        row = result["holdouts"][str(i)]
        assert row["source_index"] == 0
        assert row["source_count"] == 744
        assert row["target_count"] == len(frames[i])
        assert row["test_EMD_raw"] == 2 * row["test_EMD"]
    assert len(result["by_time"]) == 13
    assert result["teacher_ode_nfe"] == 7
    assert result["teacher_ode_w2_heldout"] == result["test_EMD_raw"]
