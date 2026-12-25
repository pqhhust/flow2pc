"""Budget regressions; run only with explicit test authorization."""

import sys
import subprocess
from types import SimpleNamespace

import pytest

from flow2pc.utils.gpu_budget import (
    apply_worker_memory_limit, process_memory_bytes, worker_allocation_bytes,
)
from flow2pc.utils.gpu_queue import selected_devices


def test_two_worker_limits_leave_context_headroom():
    assert worker_allocation_bytes(16, 2) == 6_000_000_000
    assert worker_allocation_bytes(16, 1) == 12_000_000_000
    assert worker_allocation_bytes(16, 4) == 2_500_000_000
    assert 4 * worker_allocation_bytes(16, 4) + 6_000_000_000 == 16_000_000_000
    assert worker_allocation_bytes(16, 8) == 1_000_000_000
    assert 8 * worker_allocation_bytes(16, 8) + 8_000_000_000 == 16_000_000_000
    for budget, slots in [(17, 2), (16, 9), (4, 2), (float("nan"), 2), (7, 4), (15, 8)]:
        with pytest.raises(ValueError):
            worker_allocation_bytes(budget, slots)


def test_single_gpu_is_explicit_and_respects_parent_visibility(monkeypatch):
    inventory = {"1": {"uuid": "GPU-one"}, "3": {"uuid": "GPU-three"}}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-one")
    assert selected_devices("1", inventory, minimum=1) == ["1"]
    with pytest.raises(ValueError, match="at least two"):
        selected_devices("1", inventory)
    with pytest.raises(ValueError, match="outside"):
        selected_devices("3", inventory, minimum=1)


def test_memory_guard_counts_only_own_workers_on_selected_uuid(monkeypatch):
    import flow2pc.utils.gpu_budget as budget

    monkeypatch.setattr(budget.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=(
        "GPU-one, 100, 1000\nGPU-one, 101, 2000\n"
        "GPU-three, 100, 9000\nGPU-one, 999, 4000\n")))
    assert process_memory_bytes("GPU-one", {100, 101}) == 3000 * 2**20


def test_companion_guard_includes_both_cohorts_but_excludes_other_projects(monkeypatch):
    import flow2pc.utils.gpu_budget as budget

    monkeypatch.setattr(budget.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=(
        "GPU-one, 100, 1000\nGPU-one, 101, 2000\n"
        "GPU-three, 100, 9000\nGPU-one, 999, 4000\n")))
    monkeypatch.setattr(budget, "_is_budgeted_worker", lambda pid, uuid: pid in {100, 101})
    assert process_memory_bytes("GPU-one", None) == 3000 * 2**20
    # A newly spawned primary worker must also be included on the next query.
    monkeypatch.setattr(budget, "_is_budgeted_worker", lambda pid, uuid: pid in {100, 101, 999})
    assert process_memory_bytes("GPU-one", None) == 7000 * 2**20


def test_companion_cannot_silently_ignore_unidentifiable_workers(monkeypatch):
    import flow2pc.utils.gpu_budget as budget

    monkeypatch.setattr(budget.subprocess, "run", lambda *a, **k:
                        SimpleNamespace(stdout="GPU-one, 100, 1000\n"))

    def unavailable(pid, uuid):
        raise RuntimeError("Cannot identify budgeted GPU worker")

    monkeypatch.setattr(budget, "_is_budgeted_worker", unavailable)
    with pytest.raises(RuntimeError, match="Cannot identify"):
        process_memory_bytes("GPU-one", None)


def test_repo_scoped_budget_includes_own_repo_and_excludes_sibling_checkout(monkeypatch, tmp_path):
    import flow2pc.utils.gpu_budget as budget

    own_repo = tmp_path / "pdtung/flow2pc"
    sibling_repo = tmp_path / "lthung/flow2pc"
    own_repo.mkdir(parents=True)
    sibling_repo.mkdir(parents=True)

    # Legacy worker without FLOW2PC_BUDGET_REPO_ROOT falls back to /proc/<pid>/cwd.
    proc_own_legacy = tmp_path / "proc/100"
    proc_own_legacy.mkdir(parents=True)
    (proc_own_legacy / "cwd").symlink_to(own_repo)
    assert budget._matches_repo_root(proc_own_legacy, {}, own_repo) is True

    # Sibling checkout under the same Unix user must be excluded.
    proc_sibling = tmp_path / "proc/200"
    proc_sibling.mkdir(parents=True)
    (proc_sibling / "cwd").symlink_to(sibling_repo)
    assert budget._matches_repo_root(proc_sibling, {}, own_repo) is False

    # Explicit FLOW2PC_BUDGET_REPO_ROOT overrides cwd lookup.
    assert budget._matches_repo_root(
        proc_sibling, {b"FLOW2PC_BUDGET_REPO_ROOT": str(own_repo).encode()}, own_repo
    ) is True
    assert budget._matches_repo_root(
        proc_own_legacy, {b"FLOW2PC_BUDGET_REPO_ROOT": str(sibling_repo).encode()}, own_repo
    ) is False

    # process_memory_bytes forwards repo_root when pids is None.
    monkeypatch.setattr(budget.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=(
        "GPU-one, 100, 1000\nGPU-one, 200, 2000\n")))
    seen_roots = []

    def fake_is_budgeted(pid, uuid, repo_root=None):
        seen_roots.append((pid, repo_root))
        return pid == 100 and repo_root == own_repo

    monkeypatch.setattr(budget, "_is_budgeted_worker", fake_is_budgeted)
    assert process_memory_bytes("GPU-one", None, repo_root=own_repo) == 1000 * 2**20
    assert seen_roots == [(100, own_repo), (200, own_repo)]


def test_companion_environment_limits_each_additional_worker_to_one_gb(tmp_path):
    from flow2pc.utils.parallel_sweep import BudgetedSweep

    args = SimpleNamespace(output_root=tmp_path, threads=2, workers_per_gpu=4,
                           gpu_memory_budget_gb=16, share_gpu_budget=True)
    queue = BudgetedSweep(args, [], repo=tmp_path, inventory=None,
                          inspect=None, report=None, archive=None)
    env = queue.environment({"uuid": "GPU-one"})
    assert env["FLOW2PC_CUDA_MEMORY_LIMIT_BYTES"] == "1000000000"
    assert env["FLOW2PC_CUDA_TOTAL_BUDGET_BYTES"] == "16000000000"


@pytest.mark.parametrize("error", [
    subprocess.TimeoutExpired("nvidia-smi", 10),
    subprocess.CalledProcessError(1, "nvidia-smi"),
    OSError("GPU monitor unavailable"),
])
def test_memory_query_failure_is_retryable_without_fabricating_usage(monkeypatch, error):
    import flow2pc.utils.gpu_budget as budget

    def unavailable(command, **kwargs):
        assert "--id=GPU-one" in command
        assert kwargs["timeout"] == 10
        raise error

    monkeypatch.setattr(budget.subprocess, "run", unavailable)
    with pytest.raises(RuntimeError, match="worker-memory query failed") as caught:
        process_memory_bytes("GPU-one", {100})
    assert caught.value.__cause__ is error


def test_unmeasurable_worker_usage_still_fails_closed(monkeypatch):
    import flow2pc.utils.gpu_budget as budget

    monkeypatch.setattr(budget.subprocess, "run", lambda *a, **k:
                        SimpleNamespace(stdout="GPU-one, 100, N/A\n"))
    with pytest.raises(ValueError, match="Cannot measure"):
        process_memory_bytes("GPU-one", {100})


def test_queue_retains_workers_and_blocks_admission_until_monitor_recovers(monkeypatch, tmp_path):
    from flow2pc.utils import parallel_sweep

    existing = SimpleNamespace(status="running")
    pending = SimpleNamespace(status="pending", not_before=0)
    reports, launches, stops = [], [], []
    inventory_calls = 0

    def inventory():
        nonlocal inventory_calls
        inventory_calls += 1
        if inventory_calls == 1:
            raise RuntimeError("worker-memory query timed out")
        return {"1": {"uuid": "GPU-one", "free": 16 * 10**9}}

    def inspect(task, retry):
        task.status = "complete"

    args = SimpleNamespace(output_root=tmp_path, min_disk_free_gb=0,
                           max_parallel=2, workers_per_gpu=2, min_free_gb=1,
                           worker_retries=0)
    queue = parallel_sweep.ParallelSweep(
        args, [existing, pending], repo=tmp_path, inventory=inventory,
        inspect=inspect, report=lambda *a: reports.append(a[-1]), archive=lambda t: None)
    queue.active.append({
        "task": existing,
        "process": SimpleNamespace(poll=lambda: None if inventory_calls < 2 else 0),
        "log": SimpleNamespace(close=lambda: None), "device": "1", "started": 0,
    })

    def launch(task, *unused):
        assert inventory_calls >= 2
        assert existing.status == "running"
        launches.append(task)
        task.status = "running"
        queue.active.append({"task": task, "process": SimpleNamespace(poll=lambda: 0),
                             "log": SimpleNamespace(close=lambda: None)})

    monkeypatch.setattr(queue, "launch", launch)
    monkeypatch.setattr(parallel_sweep.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(parallel_sweep, "stop_workers", lambda workers: stops.append(workers[:]))
    assert queue.run(["1"], None) == 0
    assert "waiting_for_gpu_monitor" in reports
    assert reports[-1] == "complete"
    assert launches == [pending] and stops == []
    assert existing.status == pending.status == "complete"


def test_allocator_limit_is_applied_before_model_work(monkeypatch):
    calls = []
    cuda = SimpleNamespace(
        get_device_properties=lambda device: SimpleNamespace(total_memory=80_000_000_000),
        set_per_process_memory_fraction=lambda fraction, device: calls.append((fraction, device)))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-one")
    monkeypatch.setenv("FLOW2PC_BUDGET_GPU_UUID", "GPU-one")
    monkeypatch.setenv("FLOW2PC_CUDA_MEMORY_LIMIT_BYTES", "6000000000")
    monkeypatch.setenv("FLOW2PC_CUDA_TOTAL_BUDGET_BYTES", "16000000000")
    result = apply_worker_memory_limit("cuda:0")
    assert calls == [(.075, 0)] and result["physical_gpu"] == 1
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-three")
    with pytest.raises(ValueError, match="visibility"):
        apply_worker_memory_limit("cuda:0")
