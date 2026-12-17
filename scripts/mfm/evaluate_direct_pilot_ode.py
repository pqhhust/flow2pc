#!/usr/bin/env python3
"""Measure student ODE for a saved direct comparison, without training.

Reuses the original teacher/data identity checks, rollout implementation and
full reference population. Writes a fresh report beside the selected run.
"""

import argparse
import fcntl
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]


def evaluate_saved_comparison(args):
    """Evaluate only the frozen student against a hash-bound saved comparison.

    Teacher weights are not loaded or re-evaluated. Their existing report is
    retained; checkpoint, selection populations, preprocessing and time identities
    are checked before integrating the student with the same solver. Phase 2
    evaluates the full dataset populations, including profiles whose selection
    comparison used only validation rows.
    """
    import math
    from statistics import fmean

    import numpy as np
    import torch
    from flow2pc.data.metric_registry import load_dataset
    from flow2pc.distill.mfm_mmfm_direct_sampling import tensor_identity
    from flow2pc.distill.student import build_student_from_config
    from flow2pc.evaluation.metric_flow import _metric_transform, _rollout_batch
    from flow2pc.evaluation.ode import emd
    from flow2pc.utils.checkpoint import atomic_json, sha256

    checkpoint = args.checkpoint.resolve()
    run = checkpoint.parent.parent
    checkpoint_hash = sha256(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    report_path = args.saved_comparison.resolve()
    comparison = json.loads(report_path.read_text())
    if args.phase2:
        status = json.loads((run / "status.json").read_text())
        if (checkpoint.name != "best.pt" or status.get("status") != "complete"
                or saved.get("training_config", {}).get("training", {}).get("objective") not in ("observed_nll_only", "velocity_observed_nll")
                or saved.get("best_step") != saved.get("step")
                or comparison.get("checkpoint_sha256") != checkpoint_hash
                or comparison.get("checkpoint_step") != saved.get("step")
                or comparison.get("teacher_data_identity") != saved.get("identity")
                or comparison.get("selection_protocol") != saved.get("validation_protocol")):
            raise ValueError("Phase-2 comparison, selected checkpoint or completed run do not match")
        selected = {"checkpoint_sha256": checkpoint_hash, "checkpoint_step": saved["step"]}
    else:
        selected = json.loads((run / "selection.json").read_text())
        if checkpoint_hash != selected["checkpoint_sha256"]:
            raise ValueError("Checkpoint differs from the promoted selection")
    runtime_files = saved["identity"].get("checkout_runtime_sha256", {}) or saved["identity"].get(
        "native_single_cell_provenance", {}).get("current_source", {}).get("runtime_files", {})
    for name in ("src/flow2pc/pc/hclt_pc.py", "src/flow2pc/pc/gaussian_pc.py",
                 "src/flow2pc/distill/student.py"):
        if name in runtime_files and sha256(ROOT / name) != runtime_files[name]:
            raise ValueError(f"Student inference implementation changed: {name}")
    if saved["step"] != selected["checkpoint_step"]:
        raise ValueError("Checkpoint step differs from the promoted selection")
    if args.expected_step is not None and saved["step"] != args.expected_step:
        raise ValueError("Unexpected checkpoint step")
    protocol = saved["validation_protocol"]
    cfg = saved["training_config"]
    device = torch.device(args.device)
    if args.phase2 and device.type != "cuda":
        raise ValueError("Phase-2 evaluation must use a CUDA device")
    if device.type == "cuda":
        import subprocess
        inventory = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"
        ], text=True)
        rows = [line.split(",") for line in inventory.splitlines()]
        required = args.gpu_uuid
        if required is None:
            required = next(line[1].strip() for line in rows if line[0].strip() == "7")
        if required not in {line[1].strip() for line in rows}:
            raise ValueError(f"Selected physical GPU UUID is unavailable: {required}")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if visible != [required]:
            raise ValueError("CUDA evaluation requires only the selected physical GPU UUID")

    destination = args.output_dir or run / "ode_evaluation" / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    atomic_json(destination / "status.json", {"status": "running"})
    print(f"Output: {destination}", flush=True)
    try:
        independent = "test_bank_sha256" in comparison
        if args.phase2 and independent:
            raise ValueError("Phase-2 comparison must use its saved tuning populations")
        metadata = saved["teacher_metadata"]
        if independent:
            method = protocol.get("method", saved["identity"].get("method", "mfm"))
            if method not in ("mfm", "mmfm"):
                raise ValueError("Unsupported independent-test teacher method")
            method_report = (comparison["results"][method] if "results" in comparison
                             else comparison["methods"][method])
            expected_checkpoint = method_report.get("checkpoint_sha256", method_report.get("student_checkpoint_sha256"))
            if checkpoint_hash != expected_checkpoint:
                raise ValueError("Independent test used another student checkpoint")
            npz = report_path.parent / "test_bank.npz"
            bank_path = npz if npz.exists() else report_path.parent / "test_bank.pt"
            if sha256(bank_path) != comparison["test_bank_sha256"]:
                raise ValueError("Independent test bank file changed")
            if bank_path.suffix == ".npz":
                with np.load(bank_path, allow_pickle=False) as bank:
                    values = [torch.from_numpy(x.copy()) for x in bank["marginals"]]
                    seed = int(bank["seed"])
                    if bank["model_times"].tolist() != protocol["model_times"]:
                        raise ValueError("Independent test bank model times changed")
            else:
                bank = torch.load(bank_path, map_location="cpu", weights_only=False)
                values, seed = bank["marginals"], bank["seed"]
            if (seed != comparison["test_seed"]
                    or tensor_identity(values[0]) != comparison["source_sha256"]
                    or tensor_identity(values[1]) != comparison["reference_sha256"]):
                raise ValueError("Independent source/reference identity mismatch")
            normalization = saved["data_manifest"]["normalization"]
            if normalization["mean"] != [0.0] * values[0].shape[1] or normalization["scale"] != [1.0] * values[0].shape[1]:
                raise ValueError("Independent Arch/Sphere banks require the saved identity preprocessing")
            transform = lambda x: x.detach().cpu().double()
            space = comparison["coordinate_space"]
            targets, source_indices = [1], {1: 0}
            population_policy = "full"
        else:
            if comparison.get("checkpoint_sha256") != checkpoint_hash:
                raise ValueError("Saved comparison belongs to another checkpoint")
            options = {**cfg["dataset"].get("options", {}),
                       "name": cfg["dataset"]["name"],
                       "data_dir": cfg["dataset"]["data_dir"],
                       "seed": cfg["training"].get("seed", 42), "batch_size": 128}
            data = load_dataset(options, {"teacher_metadata": metadata})
            manifest = saved["data_manifest"]
            if (data.split_indices != manifest["split_indices"]
                    or data.normalization != manifest["normalization"]
                    or data.times.tolist() != manifest["times"]
                    or data.source_info.get("snapshots_sha256") != saved["identity"]["data"]):
                raise ValueError("Loaded dataset, split, normalization or time identity changed")
            selection_populations = (data.validation_marginals if protocol.get("population_split") == "validation"
                                     else data.marginals)
            bound_values = [x.flatten(1) for x in selection_populations]
            values = ([x.flatten(1) for x in data.marginals] if args.phase2 else bound_values)
            targets = protocol["time_indices"]
            source_indices = {i: int(protocol.get("source_indices", {}).get(str(i), protocol.get("source_index", 0))) for i in targets}
            for i in targets:
                expected = protocol.get("reference_sha256")
                expected = expected.get(str(i)) if isinstance(expected, dict) else expected
                if expected and tensor_identity(bound_values[i]) != expected:
                    raise ValueError("Reference population hash differs from selection")
            if (protocol.get("source_sha256")
                    and tensor_identity(bound_values[int(protocol.get("source_index", 0) or 0)])
                    != protocol["source_sha256"]):
                raise ValueError("Source population hash differs from selection")
            for i, expected in protocol.get("marginal_sha256", {}).items():
                if tensor_identity(bound_values[int(i)]) != expected:
                    raise ValueError("GoM marginal hash differs from selection")
            cell_tracking = protocol.get("profile") == "cell_tracking"
            transform, space = _metric_transform(data, {
                **cfg["evaluation"], **({"raw_coordinates_float64": True} if cell_tracking else {})})
            population_policy = protocol.get("population_policy", "full")

        settings = {**cfg["evaluation"], **protocol.get("teacher_solver", {})}
        cell_tracking = protocol.get("profile") == "cell_tracking"
        batch_size = protocol["batch_size"]
        model_times = protocol.get("model_times", saved["data_manifest"]["times"])
        if model_times != saved["data_manifest"]["times"]:
            raise ValueError("Saved ODE model times differ from loaded data")
        times = torch.tensor(model_times, dtype=values[0].dtype, device=device)
        student = build_student_from_config(saved["model_config"]).to(device)
        student.load_state_dict(saved["state_dict"], strict=True)
        student.eval().requires_grad_(False)
        predictions, scores = {}, {}
        # Cell Tracking, Beijing and MMFM GoM retain each intermediate teacher
        # time point; other protocols follow their source-to-target grid.
        for origin in sorted(set(source_indices.values())):
            indices = [i for i in targets if source_indices[i] == origin]
            full_grid = (cell_tracking or (protocol.get("method") == "mmfm"
                         and protocol.get("source_indices") and origin == 0)
                         or (protocol.get("selection") == "direct_w2" and origin == 0))
            grid = times[origin:max(indices) + 1] if full_grid else times[[origin, *indices]]
            chunks = [[] for _ in indices]
            source = values[origin]
            with torch.no_grad():
                for position, chunk in enumerate(source.split(batch_size), 1):
                    path = _rollout_batch(student.velocity, chunk.to(device), grid, settings)
                    for j, index in enumerate(indices):
                        position_in_grid = index - origin if full_grid else j + 1
                        chunks[j].append(path[position_in_grid].detach().cpu())
                    if position == 1 or position % 10 == 0:
                        print(f"ODE source {origin}: {min(position * batch_size, len(source))}/{len(source)}", flush=True)
            for i, parts in zip(indices, chunks):
                predictions[str(i)] = torch.cat(parts)
        torch.save(predictions, destination / "student_ode_points.pt")
        lock_path = ROOT / "outputs/.evaluation_locks/direct-full.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        print("Waiting for exact OT lock...", flush=True)
        order = 2 if protocol.get("selection") == "direct_w2" else 1
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for i in targets:
                reference, predicted = transform(values[i]), transform(predictions[str(i)])
                if population_policy.startswith("first min"):
                    count = min(len(reference), len(predicted))
                    reference, predicted = reference[:count], predicted[:count]
                scores[str(i)] = emd(reference, predicted, order=order)
                print(f"W{order} time {i}: {scores[str(i)]:.9f}", flush=True)
        score = fmean(scores.values())
        if not math.isfinite(score):
            raise FloatingPointError("Student ODE metric is not finite")
        report = {
            "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_hash,
            "checkpoint_step": saved["step"], "comparison_report": str(report_path),
            "comparison_report_sha256": sha256(report_path), "independent_test": independent,
            "population_split": "all" if args.phase2 else protocol.get("population_split", "all"),
            "comparison_population_split": protocol.get("population_split", "all"),
            "student_ode_w" + str(order): score, "per_time": scores, "space": space,
            "source_indices": source_indices, "model_times": model_times,
            "physical_times": protocol.get("physical_times"), "solver": settings["solver"],
            "solver_settings": settings, "batch_size": batch_size, "population_policy": population_policy,
            "source_sha256": {str(i): tensor_identity(values[i]) for i in set(source_indices.values())},
            "reference_sha256": {str(i): tensor_identity(values[i]) for i in targets},
            "source_count": {str(i): len(values[i]) for i in set(source_indices.values())},
            "reference_count": {str(i): len(values[i]) for i in targets},
            "prediction_sha256": {i: tensor_identity(x) for i, x in predictions.items()},
            "device": str(device), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "student_source_sha256": {name: sha256(ROOT / name) for name in (
                "src/flow2pc/pc/hclt_pc.py", "src/flow2pc/pc/gaussian_pc.py",
                "src/flow2pc/distill/student.py", "src/flow2pc/evaluation/metric_flow.py")},
            "evaluation_script_sha256": sha256(Path(__file__)),
            "note": (("Frozen student on all dataset populations; teacher/direct comparison uses the "
                      "same full populations. No training or checkpoint selection."
                      if (comparison.get("comparison_population_split") == "all"
                          or protocol.get("population_split") != "validation") else
                      "Frozen student on all dataset populations; teacher/direct values from validation-only "
                      "protocols are not population-matched. No training or checkpoint selection.")
                     if args.phase2 else
                     "Frozen student only; existing teacher report retained without reloading teacher. "
                     "No training or checkpoint selection. Same saved populations, coordinates and solver as comparison."),
        }
        atomic_json(destination / "evaluation.json", report)
        atomic_json(destination / "status.json", {"status": "complete", "score": score})
    except BaseException as error:
        atomic_json(destination / "status.json", {"status": "failed", "error": str(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--expected-step", type=int, help="Optional additional checkpoint assertion")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gpu-uuid", help="Expected physical GPU UUID for Phase-2 evaluation")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--saved-comparison", type=Path,
                        help="Evaluate frozen student only on this hash-bound main-results/test report")
    parser.add_argument("--phase2", action="store_true",
                        help="Use the selected Phase-2 best.pt and its completed direct-comparison report")
    parser.add_argument("--runtime-root", type=Path, default=ROOT,
                        help="Matching preserved checkout; all original provenance checks still apply")
    args = parser.parse_args()
    runtime = args.runtime_root.resolve()
    sys.path.insert(0, str(runtime / "src"))
    os.environ["FLOW2PC_REPO_ROOT"] = str(runtime)
    if args.phase2 and args.saved_comparison is None:
        args.saved_comparison = args.checkpoint.resolve().parent.parent / "evaluation.json"
    if args.saved_comparison is not None:
        return evaluate_saved_comparison(args)
    import torch
    from flow2pc.distill.mfm_mmfm_direct_sampling import tensor_identity, validation_protocol
    from flow2pc.distill.runner import _identity, load_resources
    from flow2pc.distill.student import build_student_from_config
    from flow2pc.evaluation.metric_flow import _metric_transform, _rollout_batch, evaluation_seed
    from flow2pc.evaluation.ode import emd
    from flow2pc.utils.checkpoint import atomic_json, atomic_path, identity, sha256
    from flow2pc.utils.experiment import ExperimentConfig
    from flow2pc.utils.mfm_mmfm_config import checkpoint_training_config, validate_config

    path = args.checkpoint.resolve()
    checkpoint_hash = sha256(path)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if args.expected_step is not None and saved.get("step") != args.expected_step:
        raise ValueError(f"Expected step {args.expected_step}, got {saved.get('step')}")
    config = ExperimentConfig(**checkpoint_training_config(saved))
    validate_config(config)
    if (config.training.get("selection_metric") != "direct_w1"
            or config.training.get("objective") != "velocity_observed_nll"
            or saved.get("best_step") != saved.get("step")):
        raise ValueError("This evaluation requires the selected observed-NLL direct-W1 checkpoint")
    direct_path = path.parent.parent / "evaluation.json"
    direct_report = json.loads(direct_path.read_text())
    if (direct_report["checkpoint_sha256"] != checkpoint_hash
            or direct_report["checkpoint_step"] != saved["step"]
            or direct_report["teacher_data_identity"] != saved["identity"]):
        raise ValueError("Original direct report does not match the requested checkpoint")
    destination = args.output_dir or path.parent.parent / "ode_evaluation" / (
        f"step-{saved['step']}-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-" + uuid4().hex[:8])
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    atomic_json(destination / "status.json", {"status": "running", "checkpoint": str(path)})
    print(f"Output: {destination}", flush=True)
    try:
        device = torch.device(args.device)
        print("Verifying teacher, source code, checkpoint and dataset identities...", flush=True)
        teacher, data = load_resources(config, device)
        if _identity(teacher, data) != saved["identity"]:
            raise ValueError("Loaded teacher/data identity differs from student checkpoint")
        protocol = validation_protocol(data, teacher, config.training, config.evaluation)
        if protocol != saved["validation_protocol"] or protocol != direct_report["selection_protocol"]:
            raise ValueError("Saved full-population protocol differs from current resources")
        source_index, target_index = protocol["source_index"], protocol["time_indices"][0]
        source, reference = data.marginals[source_index].flatten(1), data.marginals[target_index].flatten(1)
        if (tensor_identity(source) != protocol["source_sha256"]
                or tensor_identity(reference) != protocol["reference_sha256"]):
            raise ValueError("Source/holdout points differ from original full comparison")
        student = build_student_from_config(saved["model_config"]).to(device)
        student.load_state_dict(saved["state_dict"], strict=True)
        student.eval().requires_grad_(False)
        settings = {**config.evaluation, **protocol["teacher_solver"], "batch_size": protocol["batch_size"]}
        times = data.times[[source_index, target_index]].to(device=device, dtype=source.dtype)
        endpoints = []
        with torch.no_grad(), evaluation_seed(2026, device):
            for index, chunk in enumerate(source.split(protocol["batch_size"]), 1):
                points = _rollout_batch(student.velocity, chunk.to(device), times, settings)[-1]
                endpoints.append(points.detach().cpu())
                if index == 1 or index % 10 == 0:
                    print(f"Student rollout: {sum(len(x) for x in endpoints)}/{len(source)} points", flush=True)
        predicted = torch.cat(endpoints)
        if predicted.shape != source.shape or not torch.isfinite(predicted).all():
            raise FloatingPointError("Student ODE produced invalid points")
        with atomic_path(destination / "student_ode_points.pt") as temporary:
            torch.save(predicted, temporary)
        transform, space = _metric_transform(data, config.evaluation)
        lock_path = ROOT / "outputs/.evaluation_locks/direct-full.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        print("Waiting for full-population OT lock...", flush=True)
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            baseline_path = Path(config.evaluation["teacher_baseline_dir"]) / "teacher.pt"
            baseline = torch.load(baseline_path, map_location="cpu", weights_only=True)
            if (baseline["binding"]["teacher_data_identity"] != saved["identity"]
                    or baseline["binding"]["protocol"] != protocol
                    or baseline["w1"] != direct_report["teacher"]["w1"]
                    or tensor_identity(baseline["points"]) != direct_report["teacher"]["points_sha256"]
                    or identity({k: v for k, v in baseline.items() if k not in ("points", "payload_identity")})
                       != baseline["payload_identity"]):
                raise ValueError("Cached teacher baseline differs from original full comparison")
            print(f"Exact W1: {len(predicted)} student points vs {len(reference)} holdout points...", flush=True)
            score = emd(transform(reference), transform(predicted))
        report = {
            "checkpoint": str(path), "checkpoint_sha256": checkpoint_hash,
            "checkpoint_step": saved["step"], "objective": config.training["objective"],
            "observed_nll_weight": config.training["observed_nll_weight"], "student_ode_w1": score,
            "teacher_ode_w1": baseline["w1"], "student_minus_teacher": score - baseline["w1"],
            "student_direct_w1": direct_report["student_direct"], "space": space,
            "source_count": len(source), "reference_count": len(reference),
            "source_sha256": protocol["source_sha256"], "reference_sha256": protocol["reference_sha256"],
            "student_ode_points_sha256": tensor_identity(predicted),
            "teacher_baseline_sha256": sha256(baseline_path), "teacher_data_identity": saved["identity"],
            "solver": protocol["teacher_solver"], "batch_size": protocol["batch_size"],
            "source_index": source_index, "target_index": target_index, "physical_times": protocol["physical_times"],
            "evaluation_script_sha256": sha256(Path(__file__)), "runtime_root": str(runtime),
            "model_times": protocol["model_times"], "note": protocol["note"],
            "comparison": "same full observed source for teacher/student ODE; full holdout; no truncation",
        }
        atomic_json(destination / "evaluation.json", report)
        atomic_json(destination / "status.json", {"status": "complete", "student_ode_w1": score})
        print(json.dumps({"student_ode_w1": score, "teacher_ode_w1": baseline["w1"],
                          "student_direct_mean_w1": direct_report["student_direct"]["mean_w1"],
                          "output": str(destination)}, indent=2), flush=True)
    except BaseException as error:
        atomic_json(destination / "status.json", {"status": "failed", "error": str(error)})
        raise


if __name__ == "__main__":
    main()
