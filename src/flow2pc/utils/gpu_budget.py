"""Opt-in single-GPU worker limits, without importing Torch in the controller."""

import csv
import os
import subprocess
from pathlib import Path

PHYSICAL_GPU = 1


def worker_allocation_bytes(budget_gb, slots):
    """Split allocator capacity while leaving explicit non-Torch headroom.

    Preserve the previous one-to-four-worker ceilings. Five-to-eight workers
    reserve >=6 GB total and >=1 GB per worker beyond Torch allocations; the
    process-VRAM guard still monitors actual usage, including CUDA contexts.
    These reserves are planning margins, not measured per-process guarantees.
    """
    if not 4 < budget_gb <= 16 or type(slots) is not int or not 1 <= slots <= 8:
        raise ValueError(f"GPU {PHYSICAL_GPU} budget must be >4 and <=16 GB with one to eight workers")
    overhead = (max(4 * 10**9, slots * 1.5 * 10**9) if slots <= 4 else
                max(6 * 10**9, slots * 10**9))
    limit = int((budget_gb * 10**9 - overhead) // slots)
    if limit < 10**9:
        raise ValueError("Requested workers leave less than 1 GB of Torch memory each; reduce concurrency")
    return limit


def apply_worker_memory_limit(device):
    """Set the Torch allocator ceiling before teacher/student allocations.

    CUDA contexts and allocations outside Torch are not covered by this API;
    the controller separately monitors total process VRAM using nvidia-smi.
    """
    value = os.environ.get("FLOW2PC_CUDA_MEMORY_LIMIT_BYTES")
    if value is None:
        return None
    import torch

    if device not in ("cuda", "cuda:0"):
        raise ValueError("Budgeted worker must use its single visible GPU as cuda:0")
    expected = os.environ.get("FLOW2PC_BUDGET_GPU_UUID")
    if not expected or os.environ.get("CUDA_VISIBLE_DEVICES") != expected:
        raise ValueError(f"Budgeted worker GPU visibility does not match physical GPU {PHYSICAL_GPU}")
    limit = int(value)
    if not 0 < limit <= 12 * 10**9:
        raise ValueError("Invalid worker CUDA allocation limit")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(limit / total, 1.0), 0)
    return {"physical_gpu": PHYSICAL_GPU, "gpu_uuid": expected, "allocator_limit_bytes": limit,
            "sweep_budget_bytes": int(os.environ["FLOW2PC_CUDA_TOTAL_BUDGET_BYTES"]),
            "note": "Torch allocator ceiling plus controller process-VRAM guard; not hardware isolation"}


def _matches_repo_root(path, environment, repo_root):
    expected = Path(repo_root).resolve()
    declared = environment.get(b"FLOW2PC_BUDGET_REPO_ROOT")
    if declared:
        return Path(os.fsdecode(declared)).resolve() == expected
    try:
        cwd = Path(os.readlink(path / "cwd")).resolve()
    except (FileNotFoundError, ProcessLookupError):
        return False  # The queried process exited before /proc was read.
    except OSError as error:
        raise RuntimeError(f"Cannot identify budgeted GPU worker {path.name}: {error}") from error
    return cwd == expected or expected in cwd.parents


def _is_budgeted_worker(pid, gpu_uuid, repo_root=None):
    """Identify this user's budgeted workers, optionally scoped to one repository."""
    path = Path(f"/proc/{pid}")
    try:
        if path.stat().st_uid != os.getuid():
            return False
        environment = dict(item.split(b"=", 1) for item in (path / "environ").read_bytes().split(b"\0")
                           if b"=" in item)
    except (FileNotFoundError, ProcessLookupError):
        return False  # The queried process exited before /proc was read.
    except OSError as error:
        raise RuntimeError(f"Cannot identify budgeted GPU worker {pid}: {error}") from error
    if (environment.get(b"FLOW2PC_BUDGET_GPU_UUID") != gpu_uuid.encode()
            or b"FLOW2PC_CUDA_TOTAL_BUDGET_BYTES" not in environment):
        return False
    if repo_root is not None:
        return _matches_repo_root(path, environment, repo_root)
    return True


def process_memory_bytes(gpu_uuid, pids, *, repo_root=None):
    """Read process VRAM; pids=None includes all matching budgeted workers.

    Explicit PID sets retain the original per-controller behavior. Companion
    controllers use None (optionally scoped by ``repo_root``) so old and newly
    spawned workers from the same repository are counted without including
    other checkouts running under the same Unix user.
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--id={gpu_uuid}",
             "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        # Match gpu_inventory's retryable-error contract. Never substitute zero
        # or stale usage: the queue must defer admission until monitoring works.
        raise RuntimeError(f"nvidia-smi worker-memory query failed: {error}") from error
    total = 0
    for row in csv.reader(result.stdout.splitlines()):
        if len(row) != 3:
            continue
        uuid, pid, used = [v.strip() for v in row]
        if uuid != gpu_uuid or not pid.isdigit():
            continue
        pid_int = int(pid)
        if pids is None:
            matched = (
                _is_budgeted_worker(pid_int, gpu_uuid)
                if repo_root is None
                else _is_budgeted_worker(pid_int, gpu_uuid, repo_root=repo_root)
            )
        else:
            matched = pid_int in pids
        if matched:
            if not used.isdigit():
                raise ValueError("Cannot measure worker GPU memory; stopping budgeted workers")
            total += int(used) * 2**20
    return total
