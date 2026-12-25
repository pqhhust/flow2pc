"""GPU launch coordination tests; run only when explicitly requested."""

import fcntl
import importlib.util
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mfm_data_launcher", ROOT / "scripts/mfm/run_mfm_data.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)

finish_spec = importlib.util.spec_from_file_location(
    "mmfm_finish_main_results", ROOT / "scripts/mmfm/finish_main_results.py")
finish = importlib.util.module_from_spec(finish_spec)
finish_spec.loader.exec_module(finish)


def test_prepared_cell_tracking_start_accepts_only_rollout_recipe(tmp_path, monkeypatch):
    monkeypatch.setattr(finish, "ROOT", tmp_path)
    monkeypatch.setattr(finish, "OUTPUT", tmp_path / "outputs/distill/mmfm")
    batch_id = "20261130T025225Z-a3dea4ac"
    batch = finish.OUTPUT / "cell_tracking" / batch_id
    config = batch / "configs/all-times/seed-42/hclt.yaml"
    run = batch / "runs/all-times/seed-42/hclt"
    config.parent.mkdir(parents=True)
    recipe = {
        "teacher": {"name": "mmfm", "checkpoint": str(
            tmp_path / "outputs/pretrain/mmfm/main results/cell_tracking/checkpoints/best.pt")},
        "distillation": {"steps": 20000, "objective": "velocity_mse",
                         "query_sampler": "method_path", "selection_metric": "teacher_rollout",
                         "validation_scope": "dataset"},
        "output": {"dir": str(run)},
    }
    config.write_text(yaml.safe_dump(recipe))
    (batch / "inventory.json").write_text(json.dumps([
        {"status": "ready", "profile": "cell_tracking", "config": str(config)}]))
    assert finish.jobs(batch_id, start=True) == [("cell_tracking", config, run)]
    recipe["distillation"]["selection_metric"] = "velocity_mse"
    config.write_text(yaml.safe_dump(recipe))
    with pytest.raises(ValueError, match="recipe does not match"):
        finish.jobs(batch_id, start=True)
    with pytest.raises(ValueError, match="GPU 7"):
        finish.check_selection("4", "GPU-test")


def test_fresh_cell_tracking_launch_refuses_existing_run(tmp_path, monkeypatch):
    monkeypatch.setattr(finish, "LOCKS", tmp_path / "locks")
    monkeypatch.setattr(finish, "gpu_seven", lambda: ("GPU-test", 8192))
    monkeypatch.setattr(finish, "memory_budget", lambda *_: 0)
    monkeypatch.setattr(finish, "live_config_pids", lambda *_: [])
    config = tmp_path / "config.yaml"
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        finish.launch_one(config, run, "GPU-test", "20261130T025225Z-a3dea4ac",
                          3072, 2048, [], start=True)


def test_shared_launch_can_use_gpu_with_existing_exclusive_run(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "gpu_inventory", lambda: {"7": {"uuid": "GPU-test", "free_mib": 4096}})
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    lock_dir = tmp_path / "outputs/.gpu_locks/mfm"
    lock_dir.mkdir(parents=True)
    with (lock_dir / "GPU-test.lock").open("a") as existing:
        fcntl.flock(existing, fcntl.LOCK_EX | fcntl.LOCK_NB)
        index, uuid, launch_lock = launcher.reserve_gpu(
            SimpleNamespace(gpus="auto", min_free_gb=2, gpu_poll_seconds=1), shared=True,
        )
        try:
            assert (index, uuid) == ("7", "GPU-test")
            assert Path(launch_lock.name).name == "GPU-test.launch.lock"
        finally:
            launch_lock.close()


def test_shared_selector_accepts_only_physical_gpu_seven(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    inventory = {"5": {"uuid": "GPU-five", "free_mib": 8192},
                 "7": {"uuid": "GPU-seven", "free_mib": 8192}}
    assert launcher.eligible_gpus("auto", inventory) == ["7"]
    assert launcher.eligible_gpus("GPU-seven", inventory) == ["7"]
    with pytest.raises(ValueError, match="GPU 7"):
        launcher.eligible_gpus("5", inventory)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    with pytest.raises(ValueError, match="GPU 7"):
        launcher.eligible_gpus("auto", inventory)


def test_launch_lock_released_after_child_allocates_gpu(tmp_path, monkeypatch):
    lock = (tmp_path / "gpu.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    process = SimpleNamespace(pid=1234, poll=lambda: None)
    monkeypatch.setattr(launcher.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(
        stdout="GPU-test, 1234\n"))
    launcher.wait_for_gpu_start(process, "GPU-test", lock)
    assert lock.closed


def test_scheduler_retries_gpu_query_timeouts_without_stopping_jobs(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("mmfm_folds", ROOT / "scripts/mmfm/run_cite_folds.py")
    scheduler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scheduler)
    monkeypatch.setattr(scheduler, "ROOT", tmp_path)
    inventory = {"0": {"uuid": "GPU-test", "free_mib": 8192}}
    queries = iter([None, inventory, None, inventory, inventory])

    def query_inventory():
        result = next(queries)
        if result is None:
            raise subprocess.TimeoutExpired("nvidia-smi", 10)
        return result

    group_calls = []

    def query_groups():
        group_calls.append(True)
        if len(group_calls) == 1:
            raise subprocess.TimeoutExpired("nvidia-smi", 10)
        return set()

    polls = iter([None, 0])
    process = SimpleNamespace(pid=1234, poll=lambda: next(polls))
    launched = []
    monkeypatch.setattr(scheduler, "gpu_inventory", query_inventory)
    monkeypatch.setattr(scheduler, "gpu_process_groups", query_groups)
    monkeypatch.setattr(scheduler, "eligible_gpus", lambda *_: ["0"])
    monkeypatch.setattr(scheduler.subprocess, "Popen", lambda *a, **k: launched.append(a) or process)
    monkeypatch.setattr(scheduler.time, "sleep", lambda _: None)
    monkeypatch.setattr(scheduler.os, "killpg", lambda *_: (_ for _ in ()).throw(AssertionError("job killed")))
    batch = tmp_path / "batch"
    jobs = [{"name": "trial", "command": ["unused"], "log": batch / "trial.log"}]
    args = SimpleNamespace(gpus="auto", min_free_gb=4, workers_per_gpu=2, poll_seconds=0.01)

    scheduler.run_jobs(jobs, batch, args)

    summary = json.loads((batch / "summary.json").read_text())
    assert len(launched) == 1
    assert summary["completed"] == [{"name": "trial", "exit_code": 0}]
    assert not summary["interrupted"]
    assert len(group_calls) == 2
