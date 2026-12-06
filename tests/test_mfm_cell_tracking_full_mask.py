"""Contracts for MFM's six-frame, full-mask tracking diagnostic."""

from types import SimpleNamespace

import pytest
import torch

from flow2pc.evaluation import mfm_datasets as tracking


def test_student_full_mask_validation_receives_tensor_time(monkeypatch):
    from flow2pc.distill import rollout_validation as selection

    data = SimpleNamespace(marginals=[torch.zeros((2, 2)) for _ in range(115)],
                           heldout_indices=[], normalization={"mean": [0., 0.], "scale": [1., 1.]})
    protocol = {"source": "full_initial_mask", "frame_indices": list(tracking.FRAMES),
                "time_indices": list(tracking.FRAMES[1:]),
                "model_times": [i / 114 for i in range(115)],
                "steps_per_interval": 100, "batch_size": 512}
    monkeypatch.setattr(tracking, "emd", lambda *args: 1.)

    class Student:
        def velocity(self, state, time):
            assert isinstance(time, torch.Tensor) and time.ndim == 0
            assert time.device == state.device and time.dtype == state.dtype
            return torch.zeros_like(state)

    score, by_time = selection.validate_rollout(Student(), data, protocol, "cpu", 2)
    assert score == 1.
    assert by_time == {index: 1. for index in tracking.FRAMES[1:]}


def test_full_mask_rollout_and_metric_use_the_same_six_populations(monkeypatch):
    frames = [torch.zeros((3 + i % 2, 2)) for i in range(115)]
    source = torch.tensor([[0., 0.], [1., 1.], [2., 2.], [3., 3.], [4., 4.]])
    frames[0] = source
    data = SimpleNamespace(marginals=frames, heldout_indices=[],
                           normalization={"mean": [10., 20.], "scale": [2., 3.]})
    counts = []

    def distance(reference, prediction):
        counts.append((len(reference), len(prediction)))
        return float(reference.shape[0])

    monkeypatch.setattr(tracking, "emd", distance)
    teacher = SimpleNamespace(velocity=lambda x, t: torch.ones_like(x))
    times = torch.linspace(0, 1, 115, dtype=torch.float64).tolist()
    rows, paths, references = tracking.evaluate_populations(
        teacher, data, times, device="cpu", batch_size=2, steps=2)

    assert [row["index"] for row in rows] == [0, 24, 49, 74, 99, 114]
    assert [row["reference_count"] for row in rows] == [len(frames[i]) for i in tracking.FRAMES]
    assert counts == [(len(frames[i]), len(source)) for i in tracking.FRAMES]
    assert all(len(path) == len(source) for path in paths)
    for index, path in zip(tracking.FRAMES, paths, strict=True):
        expected = (source.double() + times[index]) * torch.tensor([2., 3.]) + torch.tensor([10., 20.])
        torch.testing.assert_close(path, expected, atol=1e-6, rtol=1e-6)
    assert len(references[-1]) == len(frames[114])


def test_tracking_rollout_rejects_temporal_holdouts():
    data = SimpleNamespace(marginals=[torch.zeros((2, 2))] * 115, heldout_indices=[24])
    with pytest.raises(ValueError, match="no temporal holdouts"):
        tracking.evaluate_populations(None, data, [i / 114 for i in range(115)],
                                      device="cpu", batch_size=1, steps=1)


def test_report_averages_only_noninitial_frames_and_keeps_legacy_file(monkeypatch, tmp_path):
    import json

    (tmp_path / "status.json").write_text(json.dumps({"status": "complete"}))
    (tmp_path / "teacher_pair.json").write_text(json.dumps({
        "binding": {"profile": "cell_tracking", "snapshot_identity": "snapshot",
                    "prepared_path": "unused", "model_times": [i / 114 for i in range(115)]},
        "files": {"flow": {"sha256": "flow"}},
    }))
    (tmp_path / "resolved_config.yaml").write_text("model:\n  params:\n    source_root: unused\n")
    (tmp_path / "eval").mkdir()
    legacy = tmp_path / "eval" / "test_emd.json"
    legacy.write_text('{"legacy": true}')
    data = SimpleNamespace(marginals=[torch.zeros((2, 2))] * 115, heldout_indices=[],
                           normalization={"mean": [0., 0.], "scale": [1., 1.]})
    monkeypatch.setattr(tracking, "load", lambda *args: data)
    monkeypatch.setattr(tracking, "load_teacher", lambda *args: SimpleNamespace(
        velocity=lambda x, t: torch.zeros_like(x)))
    values = iter([99., 1., 2., 3., 4., 5.])
    monkeypatch.setattr(tracking, "emd", lambda *args: next(values))

    report = tracking.evaluate_run(tmp_path, batch_size=1, steps=1, render_plots=False)
    assert report["mean_w1"] == 3.
    assert report["scored_indices"] == [24, 49, 74, 99, 114]
    assert report["test_EMD"] is None
    assert legacy.read_text() == '{"legacy": true}'
    assert json.loads((tmp_path / "eval/cell_tracking_full_mask.json").read_text()) == report
