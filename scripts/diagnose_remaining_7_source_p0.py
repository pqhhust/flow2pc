"""Compare selected students' sampled p0 with observed earliest-time sources.

Uses the checkpoint-bound dataset and raw-coordinate metric protocol. This is a
tuning diagnostic, not an independent test or a teacher-source comparison.
"""

import argparse
import json
from pathlib import Path
from statistics import fmean

import torch

from flow2pc.data.metric_registry import load_dataset
from flow2pc.distill.mfm_mmfm_direct_sampling import _beijing_inputs, _gom_inputs, _inputs
from flow2pc.distill.student import build_student_from_config
from flow2pc.evaluation.metric_flow import _metric_transform, evaluation_seed
from flow2pc.evaluation.ode import emd, fixed_subset
from flow2pc.utils.checkpoint import sha256
from flow2pc.utils.gpu_budget import apply_worker_memory_limit


def diagnose(group: str, checkpoint_path: Path, destination: Path):
    if apply_worker_memory_limit("cuda:0") is None:
        raise RuntimeError("Run this diagnostic through the GPU 1 budgeted launcher")
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    protocol, config = saved["validation_protocol"], saved["training_config"]
    dataset = config["dataset"]
    options = {**dataset.get("options", {}), "name": dataset["name"],
               "data_dir": dataset["data_dir"], "seed": config["training"].get("seed", 42),
               "batch_size": protocol["batch_size"]}
    data = load_dataset(options, {"teacher_metadata": saved["teacher_metadata"]})
    manifest = saved["data_manifest"]
    if (data.split_indices != manifest["split_indices"]
            or data.normalization != manifest["normalization"]
            or data.times.tolist() != manifest["times"]
            or data.source_info.get("snapshots_sha256") != saved["identity"]["data"]):
        raise ValueError("Checkpoint-bound dataset identity changed")
    student = build_student_from_config(saved["model_config"]).to("cuda:0")
    student.load_state_dict(saved["state_dict"], strict=True)
    student.eval().requires_grad_(False)
    transform, space = _metric_transform(data, protocol)
    if space != "raw_feature_coordinates":
        raise ValueError(f"Unexpected metric space: {space}")
    # Every current remaining-7 protocol starts at earliest physical time 0.
    if float(protocol["model_times"][0]) != 0 or float(data.times[0]) != 0:
        raise ValueError("Expected earliest model time zero")
    profile = group.split("/")[1]
    if profile == "beijing":
        source, _ = _beijing_inputs(data, protocol)
    elif profile == "gom":
        source = _gom_inputs(data, protocol)[0]
    elif profile in ("lidar", "sphere"):
        source, _ = _inputs(data, protocol)
    else:
        raise ValueError(f"Unsupported source diagnostic profile: {profile}")
    source = source.flatten(1).detach().cpu()
    count = min(128, len(source))
    if count < 2:
        raise ValueError("Too few observed source points")
    metric = protocol["selection"].removeprefix("direct_")
    order = {"w1": 1, "w2": 2}[metric]
    rows = []
    for seed in (2026, 2027, 2028):
        reference = transform(fixed_subset(source, count, seed + 10001))
        with evaluation_seed(seed, torch.device("cuda:0")):
            sample = student.sample(count, torch.tensor(0.0, device="cuda:0"))
        rows.append({"seed": seed, "source_vs_student_p0": emd(
            reference, transform(sample.detach().cpu()), order=order)})
    result = {"group": group, "checkpoint": str(checkpoint_path),
              "checkpoint_sha256": sha256(checkpoint_path),
              "checkpoint_step": saved["step"], "metric": metric, "space": space,
              "model_time": 0.0, "physical_time": (
                  protocol["physical_times"][0] if protocol.get("physical_times") else None),
              "source_index": 0, "observed_count": len(source), "comparison_count": count,
              "seeds": [2026, 2027, 2028], "rows": rows,
              "mean_source_vs_student_p0": fmean(row["source_vs_student_p0"] for row in rows),
              "note": "Earliest observed source vs sampled PC p0; tuning diagnostic only."}
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    diagnose(args.group, args.checkpoint.resolve(), args.destination.resolve())
