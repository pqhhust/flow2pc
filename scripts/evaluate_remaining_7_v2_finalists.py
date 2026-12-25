"""Evaluate selected remaining-7-v2 checkpoints on physical GPU 1.

This runs evaluation only. It leaves training directories and checkpoints intact.
"""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

from flow2pc.utils.gpu_budget import process_memory_bytes
from flow2pc.utils.gpu_queue import gpu_inventory
from flow2pc.utils.paths import REPO_ROOT


BATCH = REPO_ROOT / "outputs/distill/source-nll-direct/remaining-7-v2/20261222T165749Z-7395e3f5"
OUTPUT = BATCH / "full_point_finalists"
GPU = "1"
BUDGET_BYTES = 16 * 10**9
ALLOCATOR_BYTES = 2 * 10**9
MIN_FREE_BYTES = 3 * 2**30
PYTHON = os.environ.get("FLOW2PC_PYTHON", "/data/nvidia/conda_envs/uffm/bin/python")


def main() -> int:
    summary = json.loads((BATCH / "summary.json").read_text())
    manifest = json.loads((BATCH / "sweep_manifest.json").read_text())
    if manifest.get("tuning_preset") != "remaining-7-v2" or len(summary["best_by_dataset"]) != 10:
        raise ValueError("Unexpected finalist batch")
    OUTPUT.mkdir(exist_ok=True)
    lock_path = REPO_ROOT / "outputs/.gpu_locks/gpu1_budget.lock"
    for key, group in summary["best_by_dataset"].items():
        row = group["best"]
        if group["completed"] != group["total"] or row is None or row["status"] != "complete":
            raise ValueError(f"Incomplete finalist group: {key}")
        checkpoint = Path(row["run"]) / "checkpoints/best.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        destination = OUTPUT.joinpath(*key.split("/"))
        destination.mkdir(parents=True, exist_ok=True)
        report = destination / "evaluation.json"
        if report.is_file():
            saved = json.loads(report.read_text())
            if Path(saved.get("checkpoint", "")).resolve() != checkpoint.resolve():
                raise ValueError(f"Report checkpoint mismatch: {report}")
            print(f"[SKIP] {key}: report exists", flush=True)
            continue
        config_path = destination / "evaluate.yaml"
        config_path.write_text(yaml.safe_dump({
            "stage": "evaluate",
            "evaluation": {"backend": row["method"], "role": "student",
                           "checkpoint": str(checkpoint), "device": "cuda:0"},
            "output": {"dir": str(destination)},
        }, sort_keys=False))
        while True:
            with lock_path.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                gpu = gpu_inventory().get(GPU)
                if gpu is None:
                    raise RuntimeError("Physical GPU 1 is unavailable")
                uuid = gpu["uuid"]
                used = process_memory_bytes(uuid, None, repo_root=REPO_ROOT)
                if gpu["free"] >= MIN_FREE_BYTES and used + ALLOCATOR_BYTES + 10**9 <= BUDGET_BYTES:
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid,
                               FLOW2PC_BUDGET_GPU_UUID=uuid,
                               FLOW2PC_BUDGET_REPO_ROOT=str(REPO_ROOT.resolve()),
                               FLOW2PC_CUDA_TOTAL_BUDGET_BYTES=str(BUDGET_BYTES),
                               FLOW2PC_CUDA_MEMORY_LIMIT_BYTES=str(ALLOCATOR_BYTES),
                               FLOW2PC_ALLOW_MFM_ADAPTER_DRIFT="1",
                               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4",
                               MKL_NUM_THREADS="4")
                    break
            print(f"[WAIT] {key}: GPU 1 has insufficient free or budgeted memory", flush=True)
            time.sleep(30)
        log_path = destination / "evaluate.log"
        print(f"[START] {key} -> {log_path}", flush=True)
        with log_path.open("a") as log:
            result = subprocess.run([PYTHON, str(Path(__file__).resolve()), "--worker",
                                     str(config_path), row["method"], row["profile"]],
                                    cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode != 0 or not report.is_file():
            raise RuntimeError(f"Evaluation failed for {key}; see {log_path}")
        print(f"[DONE] {key}", flush=True)
    rows = []
    for key, group in summary["best_by_dataset"].items():
        finalist = group["best"]
        checkpoint = Path(finalist["run"]) / "checkpoints/best.pt"
        report_path = OUTPUT.joinpath(*key.split("/")) / "evaluation.json"
        report = json.loads(report_path.read_text())
        metric = finalist["selection_metric"].removeprefix("direct_")
        if (report.get("checkpoint_step") != finalist["checkpoint_step"]
                or report.get("checkpoint_sha256") != hashlib.sha256(checkpoint.read_bytes()).hexdigest()):
            raise ValueError(f"Full-point report does not match selected checkpoint: {key}")
        rows.append({"group": key, "metric": metric,
                     "source_nll_weight": finalist["source_nll_weight"],
                     "checkpoint_step": finalist["checkpoint_step"],
                     "validation_selection_score": finalist["best_selection_score"],
                     "student_full_point": report["student_direct"][f"mean_{metric}"],
                     "student_full_point_std": report["student_direct"][f"std_{metric}"],
                     "teacher_full_point": report["teacher"].get(metric),
                     "student_minus_teacher": report.get("student_minus_teacher"),
                     "teacher_status": report["teacher"].get("status", "complete"),
                     "report": str(report_path)})
    (OUTPUT / "summary.json").write_text(json.dumps({
        "source_batch": str(BATCH),
        "note": "Selected by validation; full-point reports reuse tuning populations and are not independent tests.",
        "rows": rows,
    }, indent=2) + "\n")
    return 0


def evaluate_worker(config_path: str, method: str, profile: str) -> int:
    from flow2pc.utils.gpu_budget import apply_worker_memory_limit

    if apply_worker_memory_limit("cuda:0") is None:
        raise RuntimeError("Run this evaluator through the GPU 1 budgeted launcher")
    if (method, profile) == ("mfm", "knot"):
        # The shared full-point branch currently recognizes only MMFM Knot.
        # Its student sampling is method-independent; retain the saved MFM
        # protocol and mark its separate teacher benchmark as pending.
        from flow2pc.distill import mfm_mmfm_direct_sampling as direct

        original = direct.compare_full

        def mfm_knot_compare(student, teacher, data, protocol, teacher_identity,
                             evaluation, device, output):
            alternate = {**protocol, "method": "mmfm"}
            settings = {**evaluation, "phase1_teacher_pending_reason":
                        "Independent analytic Knot teacher baseline is unavailable"}
            report = original(student, teacher, data, alternate, teacher_identity,
                              settings, device, output)
            report["method"] = "mfm"
            report["selection_protocol"] = protocol
            return report

        direct.compare_full = mfm_knot_compare
    from flow2pc.cli import main as cli_main

    return int(cli_main(["--config", config_path]))


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        raise SystemExit(evaluate_worker(*sys.argv[2:]))
    raise SystemExit(main())
