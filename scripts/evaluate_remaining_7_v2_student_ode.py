"""Score full-population student ODE from selected remaining-7-v2 checkpoints."""

import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from statistics import fmean

from flow2pc.utils.gpu_budget import process_memory_bytes
from flow2pc.utils.gpu_queue import gpu_inventory
from flow2pc.utils.paths import REPO_ROOT

BATCH = REPO_ROOT / "outputs/distill/source-nll-direct/remaining-7-v2/20261222T165749Z-7395e3f5"
DIRECT = BATCH / "full_point_finalists"
OUTPUT = BATCH / "student_ode_finalists"
PYTHON = os.environ.get("FLOW2PC_PYTHON", "/data/nvidia/conda_envs/uffm/bin/python")
GPU = "1"
UUID_BUDGET = 16 * 10**9
ALLOCATOR = 2 * 10**9
MIN_FREE = 3 * 2**30


def evaluate_one(key: str, checkpoint_path: Path, direct_path: Path, destination: Path):
    import torch

    from flow2pc.data.metric_registry import load_dataset
    from flow2pc.distill.mfm_mmfm_direct_sampling import (
        _beijing_inputs, _gom_inputs, _inputs, tensor_identity,
    )
    from flow2pc.distill.student import build_student_from_config
    from flow2pc.evaluation.metric_flow import _metric_transform, _rollout_batch
    from flow2pc.evaluation.ode import emd
    from flow2pc.utils.checkpoint import sha256
    from flow2pc.utils.gpu_budget import apply_worker_memory_limit

    if apply_worker_memory_limit("cuda:0") is None:
        raise RuntimeError("Run this evaluator through the GPU 1 budgeted launcher")
    device = torch.device("cuda:0")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    direct = json.loads(direct_path.read_text())
    protocol = checkpoint["validation_protocol"]
    if (checkpoint_path.name != "best.pt"
            or direct["checkpoint_sha256"] != sha256(checkpoint_path)
            or direct["checkpoint_step"] != checkpoint["step"]
            or direct["selection_protocol"] != protocol
            or direct["teacher_data_identity"] != checkpoint["identity"]):
        raise ValueError("Selected checkpoint and full-point report differ")
    config = checkpoint["training_config"]
    dataset = config["dataset"]
    options = {**dataset.get("options", {}), "name": dataset["name"],
               "data_dir": dataset["data_dir"], "seed": config["training"].get("seed", 42),
               "batch_size": protocol["batch_size"]}
    data = load_dataset(options, {"teacher_metadata": checkpoint["teacher_metadata"]})
    manifest = checkpoint["data_manifest"]
    if (data.split_indices != manifest["split_indices"]
            or data.normalization != manifest["normalization"]
            or data.times.tolist() != manifest["times"]
            or data.source_info.get("snapshots_sha256") != checkpoint["identity"]["data"]):
        raise ValueError("Saved dataset identity changed")
    profile = key.split("/")[1]
    if profile == "beijing":
        source, references = _beijing_inputs(data, protocol)
        populations = {0: source, **references}
    elif profile == "gom":
        populations = {i: value for i, value in enumerate(_gom_inputs(data, protocol))}
    elif profile == "knot":
        populations = {i: value.flatten(1) for i, value in enumerate(data.marginals)}
        if protocol["time_indices"] != list(range(1, len(data.times))):
            raise ValueError("Unexpected Knot time grid")
    else:
        source, reference = _inputs(data, protocol)
        populations = {protocol["source_index"]: source,
                       protocol["time_indices"][0]: reference}
    transform, space = _metric_transform(data, protocol)
    if space != direct["space"]:
        raise ValueError("Metric coordinate space differs from full-point report")
    student = build_student_from_config(checkpoint["model_config"]).to(device)
    student.load_state_dict(checkpoint["state_dict"], strict=True)
    student.eval().requires_grad_(False)
    settings = {**config["evaluation"], **protocol["teacher_solver"]}
    targets = protocol["time_indices"]
    origins = {i: int(protocol.get("source_indices", {}).get(str(i),
                    protocol.get("source_index", 0))) for i in targets}
    if (len(data.times) != len(protocol["model_times"])
            or any(not math.isclose(float(a), float(b), abs_tol=1e-7, rel_tol=0)
                   for a, b in zip(data.times, protocol["model_times"]))):
        raise ValueError("ODE model-time grid differs from checkpoint")
    times = torch.tensor(protocol["model_times"], device=device,
                         dtype=next(iter(populations.values())).dtype)
    batch_size = int(protocol["batch_size"])
    predictions = {}
    for origin in sorted(set(origins.values())):
        indices = [i for i in targets if origins[i] == origin]
        grid = times[origin:max(indices) + 1]
        chunks = {i: [] for i in indices}
        source = populations[origin]
        with torch.no_grad():
            for number, chunk in enumerate(source.split(batch_size), 1):
                path = _rollout_batch(student.velocity, chunk.to(device), grid, settings)
                for i in indices:
                    chunks[i].append(path[i - origin].detach().cpu())
                if number == 1 or number % 10 == 0:
                    print(f"{key}: source {origin} {min(number * batch_size, len(source))}/{len(source)}", flush=True)
        for i in indices:
            predictions[i] = torch.cat(chunks[i])
    metric = protocol["selection"].removeprefix("direct_")
    order = 2 if metric == "w2" else 1
    scores = {}
    lock_path = REPO_ROOT / "outputs/.evaluation_locks/direct-full.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for i in targets:
            reference = transform(populations[i])
            predicted = transform(predictions[i])
            if str(protocol.get("population_policy", "")).startswith("first min"):
                count = min(len(reference), len(predicted))
                reference, predicted = reference[:count], predicted[:count]
            score = emd(reference, predicted, order=order)
            if not math.isfinite(score):
                raise FloatingPointError(f"Nonfinite ODE W{order} at time {i}")
            scores[str(i)] = score
            print(f"{key}: W{order} time {i} = {score:.6f}", flush=True)
    result = {"group": key, "checkpoint": str(checkpoint_path),
              "checkpoint_sha256": sha256(checkpoint_path), "checkpoint_step": checkpoint["step"],
              "full_point_report": str(direct_path), "full_point_report_sha256": sha256(direct_path),
              "metric": metric, "student_ode": fmean(scores.values()), "per_time": scores,
              "student_direct": direct["student_direct"][f"mean_{metric}"],
              "teacher_ode": direct["teacher"].get(metric),
              "source_indices": {str(i): origins[i] for i in targets},
              "source_counts": {str(i): len(populations[i]) for i in set(origins.values())},
              "reference_counts": {str(i): len(populations[i]) for i in targets},
              "population_policy": protocol.get("population_policy", "full"),
              "solver": protocol["teacher_solver"], "space": space,
              "model_times": protocol["model_times"], "physical_times": protocol.get("physical_times"),
              "note": "Full tuning populations; student ODE starts from observed source points. Not an independent test."}
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    summary = json.loads((DIRECT / "summary.json").read_text())
    if len(summary["rows"]) != 10:
        raise ValueError("Expected ten selected checkpoints")
    OUTPUT.mkdir(exist_ok=True)
    for row in summary["rows"]:
        key = row["group"]
        source = json.loads((BATCH / "summary.json").read_text())["best_by_dataset"][key]["best"]
        checkpoint = Path(source["run"]) / "checkpoints/best.pt"
        destination = OUTPUT.joinpath(*key.split("/"))
        report = destination / "evaluation.json"
        if report.exists():
            saved = json.loads(report.read_text())
            if saved.get("checkpoint_sha256") != hashlib.sha256(checkpoint.read_bytes()).hexdigest():
                raise ValueError(f"ODE report checkpoint mismatch: {key}")
            print(f"[SKIP] {key}", flush=True)
            continue
        lock_path = REPO_ROOT / "outputs/.gpu_locks/gpu1_budget.lock"
        while True:
            with lock_path.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                gpu = gpu_inventory().get(GPU)
                if gpu is None:
                    raise RuntimeError("Physical GPU 1 unavailable")
                uuid = gpu["uuid"]
                used = process_memory_bytes(uuid, None, repo_root=REPO_ROOT)
                if gpu["free"] >= MIN_FREE and used + ALLOCATOR + 10**9 <= UUID_BUDGET:
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid,
                               FLOW2PC_BUDGET_GPU_UUID=uuid,
                               FLOW2PC_BUDGET_REPO_ROOT=str(REPO_ROOT.resolve()),
                               FLOW2PC_CUDA_TOTAL_BUDGET_BYTES=str(UUID_BUDGET),
                               FLOW2PC_CUDA_MEMORY_LIMIT_BYTES=str(ALLOCATOR),
                               FLOW2PC_ALLOW_MFM_ADAPTER_DRIFT="1",
                               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
                    break
            print(f"[WAIT] {key}: GPU 1 memory", flush=True)
            time.sleep(30)
        destination.mkdir(parents=True, exist_ok=True)
        print(f"[START] {key}", flush=True)
        with (destination / "evaluate.log").open("a") as log:
            result = subprocess.run([PYTHON, str(Path(__file__).resolve()), "--worker", key,
                                     str(checkpoint), row["report"], str(destination)],
                                    cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode != 0 or not report.is_file():
            raise RuntimeError(f"ODE evaluation failed: {key}; see {destination / 'evaluate.log'}")
        print(f"[DONE] {key}", flush=True)
    rows = [json.loads((OUTPUT.joinpath(*r["group"].split("/")) / "evaluation.json").read_text())
            for r in summary["rows"]]
    (OUTPUT / "summary.json").write_text(json.dumps({"rows": rows,
        "note": "Full tuning populations; checkpoint selection used validation. Not an independent test."}, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "--worker":
        evaluate_one(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]))
    else:
        main()
