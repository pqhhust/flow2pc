"""Completion launcher contracts; run only when tests are explicitly authorized."""

import importlib.util
from pathlib import Path

import pytest


def launcher():
    path = Path(__file__).resolve().parents[1] / "scripts/mfm/finish_multi5_direct.py"
    spec = importlib.util.spec_from_file_location("mfm_direct_completion_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("requested", ["auto", "0,3,5", "GPU-zero,GPU-three,GPU-five"])
def test_gpu3_is_excluded_by_physical_index_even_when_selected_by_uuid(monkeypatch, requested):
    module = launcher()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    inventory = {str(i): {"uuid": u, "free_mib": 8000}
                 for i, u in ((0, "GPU-zero"), (3, "GPU-three"), (5, "GPU-five"))}
    assert module.selected_gpus(requested, inventory) == ["0", "5"]
    for forbidden in ("3", "GPU-three"):
        with pytest.raises(ValueError, match="No permitted GPUs"):
            module.selected_gpus(forbidden, inventory)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-three,GPU-five")
    assert module.selected_gpus("auto", inventory) == ["5"]


def test_launch_lock_and_lifetime_slot_cannot_be_acquired_twice(tmp_path):
    module = launcher()
    path = tmp_path / "GPU-a.launch.lock"
    first = module.try_lock(path)
    assert first is not None
    try:
        assert module.try_lock(path) is None
    finally:
        first.close()
    second = module.try_lock(path)
    assert second is not None
    second.close()


def test_completed_ode_rejects_an_old_checkpoint_report(tmp_path):
    module = launcher()
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints/best.pt").write_bytes(b"current")
    job = {"run": str(run), "fold": 1, "nll_weight": 1}
    protocol = {"time_indices": [1], "source_index": 0, "source_sha256": "source",
                "teacher_solver": {"solver": "euler_fixed"}}
    report = {"method": "mfm", "checkpoint_sha256": module.sha(run / "checkpoints/best.pt"),
              "teacher_data_identity": {}, "reference_sha256": "reference", "selection_protocol": protocol,
              "source_count": 7, "reference_count": 8}
    module.write(run / "status.json", {"status": "complete"})
    module.write(run / "evaluation.json", report)
    ode = run / "ode_evaluation/example/evaluation.json"
    module.write(ode.parent / "status.json", {"status": "complete"})
    (ode.parent / "student_ode_points.pt").write_bytes(b"points")
    result = {"checkpoint_sha256": "old", "teacher_data_identity": {}, "source_index": 0, "target_index": 1,
              "source_sha256": "source", "reference_sha256": "reference", "student_ode_w1": 1.,
              "solver": protocol["teacher_solver"], "observed_nll_weight": 1,
              "source_count": 7, "reference_count": 8}
    module.write(ode, result)
    assert module.completed_ode(job) is None
    module.write(ode, {**result, "checkpoint_sha256": report["checkpoint_sha256"]})
    assert module.completed_ode(job) == ode
    (run / "checkpoints/best.pt").write_bytes(b"changed")
    assert module.completed_ode(job) is None
