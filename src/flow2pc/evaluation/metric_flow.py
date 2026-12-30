"""Exact population distances for direct-PC and velocity-driven ODE predictions."""

import json
import random
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from flow2pc.evaluation.ode import emd, fixed_subset, raw_coordinates
from flow2pc.utils.checkpoint import atomic_json
from flow2pc.utils.experiment_protocols import benchmark, dataset_tag


@contextmanager
def evaluation_seed(seed, device):
    device = torch.device(device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    numpy_state, python_state = np.random.get_state(), random.getstate()
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        for index in devices:
            torch.cuda.default_generators[index].manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        try:
            yield
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)


@torch.no_grad()
def integrate(velocity, initial, times, substeps=8):
    states, values = [initial.clone()], initial.clone()
    for left, right in pairwise(times):
        h = (right - left) / substeps
        for index in range(substeps):
            t = left + index * h
            k1 = velocity(values, t)
            k2 = velocity(values + h * k1 / 2, t + h / 2)
            k3 = velocity(values + h * k2 / 2, t + h / 2)
            k4 = velocity(values + h * k3, t + h)
            values = values + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            if not torch.isfinite(values).all():
                raise FloatingPointError("Nonfinite ODE trajectory; reduce the step size")
        states.append(values.clone())
    return torch.stack(states)


def _rollout_batch(velocity, initial, times, settings):
    evaluations = 0

    def checked_velocity(x, t):
        nonlocal evaluations
        evaluations += 1
        if evaluations > int(settings.get("max_nfe", 20000)):
            raise RuntimeError("ODE function-evaluation budget exceeded")
        result = velocity(x, t)
        if not torch.isfinite(result).all():
            raise FloatingPointError("Nonfinite ODE velocity")
        return result

    if settings.get("solver") == "rk4_global":
        steps = int(settings.get("ode_substeps", 100))
        dense = torch.unique(torch.cat((torch.linspace(float(times[0]), float(times[-1]),
                                                       steps + 1, device=times.device, dtype=times.dtype),
                                       times)), sorted=True)
        path = integrate(checked_velocity, initial, dense, 1)
        return path[torch.searchsorted(dense, times)]
    if settings.get("solver", "rk4") == "euler_fixed":
        substeps = int(settings.get("ode_substeps", 16))
        states, values = [initial.clone()], initial.clone()
        for left, right in pairwise(times):
            h = (right - left) / substeps
            for index in range(substeps):
                values = values + h * checked_velocity(values, left + index * h)
            if not torch.isfinite(values).all():
                raise FloatingPointError("Nonfinite ODE trajectory; reduce the step size")
            states.append(values.clone())
        return torch.stack(states)
    if settings.get("solver", "rk4") == "rk4":
        return integrate(checked_velocity, initial, times, int(settings.get("ode_substeps", 16)))
    from torchdiffeq import odeint
    points = settings.get("output_grid_points")
    if points is not None:
        if type(points) is not int or points < 2:
            raise ValueError("output_grid_points must be an integer >= 2")
        # Intermediate output times do not force an adaptive solver's internal steps.
        dense = torch.cat([torch.linspace(left, right, points, device=times.device, dtype=times.dtype)[:-1]
                           for left, right in pairwise(times)] + [times[-1:]])
        states = odeint(lambda t, x: checked_velocity(x, t), initial, dense,
                        method=settings["solver"], rtol=settings.get("tolerance", 1e-5),
                        atol=settings.get("tolerance", 1e-5))
        return states[torch.arange(len(times), device=times.device) * (points - 1)]
    return odeint(lambda t, x: checked_velocity(x, t), initial, times,
                  method=settings["solver"], rtol=settings.get("tolerance", 1e-5),
                  atol=settings.get("tolerance", 1e-5))


def _rollout(velocity, initial, times, settings):
    # Release each batch's GPU path before starting the next one. In particular,
    # evaluating a large population must not require one equally large PC batch.
    count = int(settings.get("batch_size", 128))
    paths = [_rollout_batch(velocity, batch, times, settings).detach().cpu()
             for batch in initial.split(count)]
    return torch.cat(paths, dim=1)


def _teacher_ode_field(teacher):
    """Use the adapter's ODE interface for adaptive internal-stage queries.

    Training-time velocity(x,t) remains strict about global time. An adaptive
    solver can evaluate internal stages beyond its requested output interval;
    ALI/OTP already expose ode_velocity(t,x) to evaluate that same field there.
    """
    ode_velocity = getattr(teacher, "ode_velocity", None)
    if ode_velocity is None:
        return teacher.velocity
    return lambda x, t: ode_velocity(t, x)


def _direct_samples(student, count, time, settings):
    batch_size = int(settings.get("batch_size", 128))
    return torch.cat([
        student.sample(min(batch_size, count - start), time).flatten(1).detach().cpu()
        for start in range(0, count, batch_size)
    ])


def _population(data, index, split):
    heldout = index in data.heldout_indices
    if split == "all":
        return getattr(data, "marginals", data.validation_marginals)[index]
    if split == "train":
        return data.train_marginals[index]
    if split == "test":
        if not heldout:
            return data.validation_marginals[index][:0]
        return getattr(data, "test_marginals", data.validation_marginals)[index]
    if split != "validation":
        raise ValueError(f"Unknown population split {split!r}")
    return (getattr(data, "test_marginals", data.validation_marginals)[index]
            if heldout else data.validation_marginals[index])


def _raw(values, data, *, float64_statistics=False):
    if hasattr(data, "preprocessing"):
        return raw_coordinates(values.detach().cpu().flatten(1), data.preprocessing).double()
    norm = getattr(data, "normalization", {})
    values = values.detach().cpu().double().flatten(1)
    if "mean" in norm:
        dtype = torch.float64 if float64_statistics else None
        return values * torch.tensor(norm["scale"], dtype=dtype) + torch.tensor(norm["mean"], dtype=dtype)
    return values


def from_ali_dataset(dataset):
    """Read-only view of the existing ALI data contract for shared diagnostics."""
    from flow2pc.data.base import heldout_indices
    from flow2pc.evaluation.runner import population

    count = len(dataset.metadata.model_times)
    return SimpleNamespace(
        metadata=dataset.metadata, dim=dataset.dim, sample_shape=(dataset.dim,),
        source_info={"profile": dataset.metadata.name}, normalization={},
        preprocessing=dataset.preprocessing,
        times=torch.tensor(dataset.metadata.model_times),
        observed_indices=list(dataset.observed), heldout_indices=heldout_indices(dataset),
        marginals=[population(dataset, i, "all") for i in range(count)],
        train_marginals=[population(dataset, i, "train") for i in range(count)],
        validation_marginals=[population(dataset, i, "val") for i in range(count)],
        test_marginals=[population(dataset, i, "test") for i in range(count)],
    )


def _metric_transform(data, settings):
    tag = dataset_tag(data)
    space = settings.get("metric_space", "dataset")
    standardized = space == "teacher" or (space == "dataset" and
        (tag.startswith(("cite", "multi", "eb")) and data.dim == 5))
    if space not in ("dataset", "raw", "teacher"):
        raise ValueError("metric_space must be dataset, raw or teacher")
    if space == "teacher":
        return lambda x: x.detach().cpu().double().flatten(1), "teacher_input_coordinates"
    if standardized:
        # Paper 5D metrics use the benchmark's whitening, independently of
        # method-specific input normalization. This does not refit the teacher.
        values = torch.cat([_raw(x, data) for x in data.marginals])
        mean, scale = values.mean(0), values.std(0, unbiased=False).clamp_min(1e-12)
        return lambda x: (_raw(x, data) - mean) / scale, "benchmark_standardized_5D"
    return lambda x: _raw(x, data, float64_statistics=settings.get("raw_coordinates_float64", False)), "raw_feature_coordinates"


def _distances(real, predicted, transport, w2_policy="truncate"):
    result = {"emd": emd(real, predicted)}
    if transport:
        if w2_policy == "truncate":
            count = min(len(real), len(predicted))
            result["w2"] = emd(real[:count], predicted[:count], order=2)
        elif w2_policy == "full":
            result["w2"] = emd(real, predicted, order=2)
        else:
            raise ValueError("Unknown W2 population policy")
    return result


def _numerical_failure(error):
    return isinstance(error, FloatingPointError) or (
        isinstance(error, (RuntimeError, AssertionError)) and any(word in str(error).lower() for word in
        ("nonfinite", "non-finite", "probability tensor", "nan", "out of memory",
         "underflow in dt", "max_num_steps", "function-evaluation budget")))


@torch.no_grad()
def evaluate(student, teacher, data, settings, device, output_dir=None, *, teacher_cache=None,
             initial_population=None, save_comparison=True):
    """Both prediction modes are diagnostics; neither selects the checkpoint.

    Direct samples get separate RNG scopes so enabling them cannot change ODE
    particles, references, or subsequent training draws. Numerical failures are
    reported per prediction mode, while programming/contract errors propagate.
    An optional run-local cache reuses only deterministic frozen teacher work.
    An explicit initial_population supplies evaluation-only earliest-time
    states in saved model coordinates; default dataset sources are unchanged.
    save_comparison controls image generation only; saved metrics and sample
    arrays do not depend on this flag. direct_pc_only skips both ODE fields,
    preserving direct draws, references, distances and plotting conventions.
    """
    device = torch.device(device)
    direct_pc_only = settings.get("direct_pc_only", False)
    if type(direct_pc_only) is not bool:
        raise ValueError("direct_pc_only must be boolean")
    if direct_pc_only and student is None:
        raise ValueError("Direct-PC-only evaluation requires a student")
    if type(save_comparison) is not bool:
        raise ValueError("save_comparison must be boolean")
    samples, seed = int(settings.get("samples", 512)), int(settings.get("seed", 2026))
    if samples < 0 or int(settings.get("batch_size", 128)) < 1:
        raise ValueError("Evaluation samples must be nonnegative and batch_size positive")
    if int(settings.get("ode_substeps", 16)) < 1:
        raise ValueError("Evaluation ode_substeps must be positive")
    protocol = benchmark(data)
    if "student_selection" in settings:
        protocol["note"] = (
            "PC checkpoint selection follows the recorded student_selection; "
            "this is a distillation protocol, not a published teacher-selection rule"
        )
    if "rollout_origin" in settings:
        protocol["rollout_origin"] = settings["rollout_origin"]

    if initial_population is not None:
        if (
            protocol["rollout_origin"] != "earliest"
            or not torch.is_tensor(initial_population)
            or initial_population.ndim != 2
            or initial_population.shape[1] != data.dim
            or not len(initial_population)
            or not torch.isfinite(initial_population).all()
        ):
            raise ValueError(
                "An evaluation initial-population override needs finite "
                "[N,D] states and earliest-time rollout"
            )

    transport = protocol["dataset"] in ("gom", "beijing")
    w2_policy = settings.get("transport_w2_population_policy", "truncate")
    if w2_policy not in ("truncate", "full"):
        raise ValueError("Unknown W2 population policy")
    raw = lambda x: _raw(x, data, float64_statistics=settings.get("raw_coordinates_float64", False))
    transform, units = _metric_transform(data, settings)
    indices = list(settings.get("time_indices", range(len(data.times))))
    if (not indices or any(type(i) is not int for i in indices)
            or indices != sorted(set(indices))
            or any(i < 0 or i >= len(data.times) for i in indices)):
        raise ValueError("Invalid evaluation time_indices")
    was_training = student.training if student is not None else None
    if student is not None:
        student.eval()
    arrays, report = {}, {"schema_version": 2, "space": units, "by_time": {},
        "evaluation_mode": "direct_pc_only" if direct_pc_only else "ode_and_direct_pc",
        "times": data.times.tolist(), "heldout_indices": data.heldout_indices,
        "protocol": {**protocol, "settings": settings,
                     "emd_formula": "uniform-mass W1, Euclidean costs, full dimension",
                     "w2_formula": "sqrt(uniform-mass OT with squared Euclidean costs)",
                     "transport_w2_population_policy": w2_policy,
                     "student_selection": settings.get("student_selection", "validation_velocity_MSE_only")}}
    info = getattr(data, "source_info", {})
    if info.get("physical_times") is not None:
        report["physical_times"] = info["physical_times"]
    if info.get("physical_time_units") is not None:
        report["physical_time_units"] = info["physical_time_units"]
    if info.get("labels") is not None:
        report["time_labels"] = info["labels"]
    if info.get("time_transform") is not None:
        report["time_transform"] = info["time_transform"]
    try:
        with evaluation_seed(seed, device):
            source = (initial_population if initial_population is not None else
                      _population(data, 0, settings.get("source_split", "all")))
            if initial_population is not None:
                report["protocol"]["initial_population_override"] = {
                    "role": "explicit evaluation-only initial population in saved model coordinates",
                    "available_count": len(source), "saved_training_data_unchanged": True,
                }
            initial = fixed_subset(source, samples, seed).flatten(1).to(device)
            if not len(initial):
                raise ValueError("Evaluation source is empty")
            times = data.times.to(initial)
            arrays["times"] = times.cpu().numpy()
            paths = {}
            modes = [] if direct_pc_only else [("teacher_ode", _teacher_ode_field(teacher))]
            if student is not None and not direct_pc_only:
                modes.append(("student_ode", student.velocity))
            for name, velocity in modes:
                try:
                    if name == "teacher_ode" and teacher_cache is not None:
                        path = teacher_cache.rollout(
                            teacher, initial, times, settings,
                            lambda: _rollout(velocity, initial, times, settings),
                        )
                    else:
                        path = _rollout(velocity, initial, times, settings)
                    if not torch.isfinite(path).all():
                        raise FloatingPointError("Nonfinite ODE samples")
                    paths[name] = path
                    arrays[name] = np.stack([raw(x).numpy() for x in path])
                except (FloatingPointError, RuntimeError, AssertionError) as error:
                    if not _numerical_failure(error):
                        raise
                    report[name + "_error"] = str(error)
            direct_records = []
            paired_squared_sum, paired_elements, paired_indices = 0.0, 0, []
            direct_final = None
            for index in indices:
                pool = _population(data, index, settings.get("reference_split", "all"))
                if not len(pool):
                    raise ValueError(f"Evaluation reference {index} is empty")
                reference = fixed_subset(pool, samples, seed + index + 1)
                real = transform(reference)
                arrays[f"reference_{index}"] = raw(reference).numpy()
                row = {"heldout": index in data.heldout_indices, "reference_count": len(real)}
                predictions = {}
                for name, velocity in modes:
                    # ALI-CFM's single-cell/ST benchmark pushes the preceding
                    # observed population to each left-out time, rather than
                    # treating a full earliest-time rollout as the same score.
                    if (index in data.heldout_indices and
                            protocol["rollout_origin"] == "preceding_observed"):
                        left = max(i for i in data.observed_indices if i < index)
                        local_source = fixed_subset(_population(data, left, settings.get("source_split", "all")), samples, seed + left)
                        try:
                            local_initial = local_source.flatten(1).to(device)
                            local_times = times[[left, index]]
                            if name == "teacher_ode" and teacher_cache is not None:
                                local_path = teacher_cache.rollout(
                                    teacher, local_initial, local_times, settings,
                                    lambda: _rollout(velocity, local_initial, local_times, settings),
                                )
                            else:
                                local_path = _rollout(velocity, local_initial, local_times, settings)
                            predicted = local_path[-1]
                            if not torch.isfinite(predicted).all():
                                raise FloatingPointError("Nonfinite local ODE samples")
                        except (FloatingPointError, RuntimeError, AssertionError) as error:
                            if not _numerical_failure(error):
                                raise
                            row[name + "_error"] = str(error)
                            continue
                        row["source_index"] = left
                        arrays[f"benchmark_{name}_{index}"] = raw(predicted).numpy()
                    else:
                        if name not in paths:
                            continue
                        predicted = paths[name][index]
                        row["source_index"] = 0
                    predictions[name] = transform(predicted)
                    if name == "teacher_ode" and teacher_cache is not None:
                        distances = teacher_cache.distances(
                            teacher, real, predictions[name], transport,
                            lambda: _distances(real, predictions[name], transport, w2_policy),
                        )
                    else:
                        distances = _distances(real, predictions[name], transport, w2_policy)
                    row.update({name + "_" + key: value for key, value in distances.items()})
                if "teacher_ode" in predictions and "student_ode" in predictions:
                    difference = predictions["student_ode"] - predictions["teacher_ode"]
                    if difference.shape != predictions["teacher_ode"].shape:
                        raise ValueError("Paired ODE predictions must have identical shapes")
                    squared = difference.square()
                    row["paired_ode_mse"] = float(squared.mean())
                    row["paired_ode_rmse"] = row["paired_ode_mse"] ** 0.5
                    if index != 0:
                        paired_squared_sum += float(squared.sum())
                        paired_elements += squared.numel()
                        paired_indices.append(index)
                if student is not None:
                    try:
                        with evaluation_seed(seed + 100000 + index, device):
                            direct = _direct_samples(student, len(initial), times[index], settings)
                        if not torch.isfinite(direct).all():
                            raise FloatingPointError("Nonfinite direct PC samples")
                        row.update({"direct_pc_" + key: value for key, value in
                                    _distances(real, transform(direct), transport, w2_policy).items()})
                        if "teacher_ode" in predictions:
                            row.update({"direct_pc_teacher_" + key: value for key, value in
                                        _distances(predictions["teacher_ode"], transform(direct), transport, w2_policy).items()})
                        direct_records.append(raw(direct).numpy())
                        arrays[f"direct_pc_{index}"] = raw(direct).numpy()
                        if index == len(data.times) - 1:
                            direct_final = direct
                    except (FloatingPointError, RuntimeError) as error:
                        if not _numerical_failure(error):
                            raise
                        row["direct_pc_error"] = str(error)
                report["by_time"][str(index)] = row
            if paired_elements:
                endpoint = paired_indices[-1]
                report["paired_ode_trajectory_mse"] = paired_squared_sum / paired_elements
                report["paired_ode_trajectory_rmse"] = report["paired_ode_trajectory_mse"] ** 0.5
                report["paired_ode_endpoint_mse"] = report["by_time"][str(endpoint)]["paired_ode_mse"]
                report["paired_ode_endpoint_rmse"] = report["by_time"][str(endpoint)]["paired_ode_rmse"]
                report["paired_ode_error_protocol"] = {
                    "pairing": "teacher and student ODE from the same source points",
                    "coordinate_space": units, "time_indices": paired_indices,
                    "endpoint_index": endpoint,
                    "aggregation": "mean squared coordinate error across paired points and scored noninitial times",
                    "rollout_origin": protocol["rollout_origin"],
                }
            if (settings.get("paired_trajectory_from_initial", False)
                    and "teacher_ode" in paths and "student_ode" in paths):
                by_time, squared_sum, elements = {}, 0.0, 0
                for index in range(1, len(times)):
                    teacher_state = transform(paths["teacher_ode"][index])
                    student_state = transform(paths["student_ode"][index])
                    if teacher_state.shape != student_state.shape:
                        raise ValueError("Paired initial trajectories must have identical shapes")
                    squared = (student_state - teacher_state).square()
                    mse = float(squared.mean())
                    by_time[str(index)] = {"mse": mse, "rmse": mse ** 0.5}
                    squared_sum += float(squared.sum())
                    elements += squared.numel()
                if elements:
                    endpoint = len(times) - 1
                    report["paired_ode_trajectory_mse"] = squared_sum / elements
                    report["paired_ode_trajectory_rmse"] = report["paired_ode_trajectory_mse"] ** 0.5
                    report["paired_ode_endpoint_mse"] = by_time[str(endpoint)]["mse"]
                    report["paired_ode_endpoint_rmse"] = by_time[str(endpoint)]["rmse"]
                    report["paired_ode_initial_by_time"] = by_time
                    report["paired_ode_error_protocol"] = {
                        "pairing": "teacher and student ODE from the same initial source points",
                        "coordinate_space": units, "time_indices": list(range(1, len(times))),
                        "endpoint_index": endpoint,
                        "aggregation": "mean squared coordinate error across paired points and noninitial times",
                        "rollout_origin": "earliest",
                        "by_time_note": "initial rollout errors are in paired_ode_initial_by_time; heldout benchmark rows use the preceding observed source",
                    }
            for mode in ("teacher_ode", "student_ode", "direct_pc"):
                for metric in ("emd", "w2") if transport else ("emd",):
                    key = mode + "_" + metric
                    for label, chosen in (("mean", [i for i in indices if i != 0]),
                                          ("heldout", [i for i in indices if i in data.heldout_indices])):
                        if chosen and all(key in report["by_time"][str(i)] for i in chosen):
                            report[key + "_" + label] = float(np.mean([report["by_time"][str(i)][key] for i in chosen]))
            if len(direct_records) == len(data.times):
                arrays["direct_pc"] = np.stack(direct_records)
            if output_dir is not None:
                output = Path(output_dir)
                output.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(output / "trajectories.npz", **arrays)
                atomic_json(output / "evaluation.json", report)
                if save_comparison:
                    if (student is not None and getattr(teacher, "metadata", {}).get("method") == "mmfm"
                            and dataset_tag(data) == "arch"):
                        save_mmfm_arch_student_trajectories(student, data, output, device, seed=seed)
                    else:
                        save_figures(output)
                if settings.get("decode_images", False):
                    _decode_images(paths, direct_final, data, settings, device, output)
            return report
    finally:
        if student is not None:
            student.train(was_training)


def _decode_images(paths, direct_final, data, settings, device, output):
    """Fail clearly when retired AFHQ image decoding is requested."""
    raise ValueError(
        "AFHQ image decoding has been retired; flow2pc.evaluation.afhq is no longer available"
    )


def evaluate_checkpoint(checkpoint_path, *, output_dir=None, settings=None, device="cpu",
                        role="student", runtime_audit=False):
    if role == "teacher":
        return evaluate_teacher_checkpoint(checkpoint_path, output_dir=output_dir, device=device, settings=settings)
    if role != "student":
        raise ValueError(f"Unknown evaluation role: {role!r}")
    from flow2pc.distill.runner import (
        _identity,
        load_reevaluation_resources,
        load_resources,
        verify_student_identity,
    )
    from flow2pc.distill.student import build_student_from_config
    from flow2pc.utils.experiment import ExperimentConfig
    from flow2pc.utils.mfm_mmfm_config import checkpoint_training_config, validate_config
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("model_type") not in {"metric_pc_distill", "mmfm_pc_distill"}:
        raise ValueError("Expected an MFM- or MMFM-distilled student checkpoint")
    config = ExperimentConfig(**checkpoint_training_config(checkpoint))
    validate_config(config)
    device = torch.device(device)
    if runtime_audit:
        if config.training.get("objective", "velocity_mse") != "velocity_mse":
            raise ValueError("Runtime-audited reevaluation is limited to Phase-1 velocity-MSE checkpoints")
        if checkpoint.get("best_step", checkpoint["step"]) != checkpoint["step"]:
            raise ValueError("Phase-1 reevaluation requires the selected best checkpoint")
        teacher, data, audit = load_reevaluation_resources(config, device, checkpoint["identity"])
    else:
        teacher, data = load_resources(config, device)
        identity_audit = verify_student_identity(
            checkpoint.get("identity"), _identity(teacher, data), label="Student checkpoint",
        )
        audit = identity_audit if identity_audit["status"] != "matched" else None
    student = build_student_from_config(checkpoint["model_config"]).to(device)
    student.load_state_dict(checkpoint["state_dict"], strict=True)
    destination = Path(output_dir) if output_dir is not None else checkpoint_path.resolve().parents[1] / "reevaluation"
    if config.training.get("selection_metric") in ("direct_w1", "direct_w2"):
        from flow2pc.distill.mfm_mmfm_direct_sampling import compare_full, validation_protocol
        from flow2pc.utils.checkpoint import sha256, strict_source_provenance

        if checkpoint.get("best_step") != checkpoint["step"]:
            raise ValueError("Direct pilot comparison requires the selected best.pt weights")
        resolved = {**config.evaluation, **(settings or {})}
        protocol = validation_protocol(data, teacher, config.training, resolved)
        saved_protocol = checkpoint.get("validation_protocol")
        if protocol != saved_protocol:
            eval_only_ignored = {
                "selection_scope",
                "validation_time_indices",
                "validation_population_split",
                "validation_reference_sha256",
                "validation_reference_count",
                "validation_implementation_sha256",
                "train_source_split",
                "train_source_count",
                "train_source_sha256",
                "note",
            }
            if (isinstance(saved_protocol, dict)
                    and not strict_source_provenance()
                    and {k: v for k, v in protocol.items() if k not in eval_only_ignored}
                    == {k: v for k, v in saved_protocol.items() if k not in eval_only_ignored}):
                protocol = saved_protocol
            else:
                raise ValueError("Direct-sampling evaluation protocol differs from the selected checkpoint")
        report = compare_full(student, teacher, data, protocol, checkpoint["identity"], resolved, device, destination)
        report["checkpoint_sha256"] = sha256(checkpoint_path)
        report["best_selection_score"] = checkpoint["best_validation_loss"]
    else:
        report = evaluate(student, teacher, data, {**config.evaluation, **(settings or {})}, device, destination)
    report.update(checkpoint_step=checkpoint["step"], checkpoint=str(checkpoint_path.resolve()))
    if audit is not None:
        from flow2pc.utils.checkpoint import sha256

        report["checkpoint_sha256"] = sha256(checkpoint_path)
        report["reevaluation_runtime_audit"] = audit
    atomic_json(destination / "evaluation.json", report)
    return report


@torch.no_grad()
def save_mmfm_arch_student_trajectories(student, data, destination, device, seed=1234):
    """Use the native Arch renderer for student ODE paths from observed p0."""
    import matplotlib.pyplot as plt
    from flow2pc.utils.mfm_source import fingerprint, source_module

    if data.heldout_indices != [1] or len(data.times) != 3:
        raise ValueError("Arch trajectory plot requires the interior holdout at index 1")
    source, target = _population(data, 0, "all"), _population(data, 2, "all")
    count = min(400, len(source), len(target))
    if count < 2:
        raise ValueError("Arch trajectory plot needs at least two endpoint samples")
    rng = np.random.default_rng(seed)
    source = source[rng.choice(len(source), count, replace=False)].flatten(1)
    target = target[rng.choice(len(target), count, replace=False)].flatten(1)
    times = torch.linspace(float(data.times[0]), float(data.times[2]), 101,
                           device=device, dtype=source.dtype)
    paths = _rollout(student.velocity, source.to(device), times,
                     {"solver": "euler_fixed", "ode_substeps": 1, "batch_size": 128})
    plotting = source_module("utils")
    figure_path = Path(destination) / "arch_trajs.png"
    with evaluation_seed(seed, device):
        figure = plotting.plot_arch([_raw(source, data), _raw(target, data)],
                                    torch.stack([_raw(state, data) for state in paths]),
                                    [0, 1], str(figure_path), n_samples=count)
    plt.close(figure)
    atomic_json(Path(destination) / "arch_trajs.json", {
        "trajectory": "student velocity ODE from observed initial points",
        "solver": "euler_fixed", "steps": 100,
        "model_times": [float(data.times[0]), float(data.times[2])],
        "coordinate_space": "raw_feature_coordinates", "seed": seed,
        "samples_per_endpoint": count,
        "endpoint_points": "independently sampled observed initial and final marginals",
        "lines": "student ODE trajectories; no inferred observed pairings",
        "dataset_identity": data.source_info.get("snapshots_sha256"),
        "plot_source": plotting.__file__, "plot_source_sha256": fingerprint(plotting.__file__),
    })
    atomic_json(Path(destination) / "media.json", {"arch_trajectories": str(figure_path.resolve())})
    return figure_path


@torch.no_grad()
def save_mmfm_arch_trajectories(teacher, data, destination, device, seed=1234, checkpoint=None):
    """Plot MMFM Arch trajectories using the native MFM Arch renderer."""
    from flow2pc.utils.mfm_source import fingerprint, source_module
    import matplotlib.pyplot as plt
    from torchdyn.core import NeuralODE

    if dataset_tag(data) != "arch" or data.heldout_indices != [1] or len(data.times) != 3:
        raise ValueError("Arch trajectory plot requires the interior holdout at index 1")
    source, target = _population(data, 0, "all"), _population(data, 2, "all")
    count = min(400, len(source), len(target))
    if count < 2:
        raise ValueError("Arch trajectory plot needs at least two endpoint samples")
    class Velocity(torch.nn.Module):
        def forward(self, t, x, args=None):
            return teacher.velocity(x, t)

    times = torch.linspace(float(data.times[0]), float(data.times[2]), 101, device=device)
    node = NeuralODE(Velocity(), solver="euler", sensitivity="adjoint", atol=1e-5, rtol=1e-5)
    states = node.trajectory(source.to(device), t_span=times)
    if not torch.isfinite(states).all():
        raise FloatingPointError("Nonfinite MMFM Arch trajectory")
    trajectory = torch.stack([_raw(state, data) for state in states])
    plotting = source_module("utils")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    figure_path = destination / "arch_trajs.png"
    with evaluation_seed(seed, device):
        figure = plotting.plot_arch([_raw(source, data), _raw(target, data)], trajectory,
                                    [0, 1], str(figure_path), n_samples=400)
    plt.close(figure)
    provenance = {"checkpoint": str(Path(checkpoint).resolve()) if checkpoint else None,
                  "checkpoint_sha256": teacher.metadata["flow_sha256"],
                  "dataset_identity": data.source_info.get("snapshots_sha256"),
                  "trajectory": "MMFM velocity, torchdyn NeuralODE Euler, 101 time points",
                  "model_times": [float(data.times[0]), float(data.times[2])],
                  "source_population": len(source), "target_population": len(target),
                  "plot_samples_max": 400, "seed": seed,
                  "endpoint_points": "independently sampled source and target marginals",
                  "plot_source": plotting.__file__, "plot_source_sha256": fingerprint(plotting.__file__)}
    atomic_json(destination / "arch_trajs.json", provenance)
    return figure_path


@torch.no_grad()
def _evaluate_mmfm_sphere(teacher, data, settings, device, destination):
    """Use the native MFM Sphere test populations, Euler rollouts and renderer."""
    import matplotlib.pyplot as plt
    from flow2pc.utils.mfm_source import fingerprint, source_module

    if data.heldout_indices != [1] or len(data.times) != 3:
        raise ValueError("Sphere evaluation requires the interior holdout at index 1")
    if teacher.metadata["dataset_profile"].get("args", {}).get("whiten", False):
        raise ValueError("MFM Sphere evaluation requires unwhitened coordinates")
    source, target, endpoint = (_population(data, i, "all").flatten(1) for i in range(3))
    if min(len(source), len(target), len(endpoint)) < 1 or source.shape[1] != 3:
        raise ValueError("Sphere evaluation requires nonempty 3D marginals")
    if not torch.allclose(_raw(source, data), source.double(), rtol=1e-6, atol=1e-7):
        raise ValueError("MFM Sphere evaluation requires raw, unnormalized coordinates")

    device = torch.device(device)
    times = data.times.to(device=device, dtype=source.dtype)
    batch_size = int(settings.get("batch_size", 128))
    if batch_size < 1:
        raise ValueError("Evaluation batch_size must be positive")
    options = {"solver": "euler_fixed", "ode_substeps": 100, "batch_size": batch_size}
    midpoint = _rollout(teacher.velocity, source.to(device), times[[0, 1]], options)[-1]
    plot_times = torch.linspace(float(times[0]), float(times[2]), 101, device=device)
    trajectory = _rollout(teacher.velocity, source.to(device), plot_times,
                          {**options, "ode_substeps": 1})
    score = emd(target, midpoint)
    distance = float((torch.linalg.vector_norm(midpoint, dim=1) - 1).abs().mean())

    destination.mkdir(parents=True, exist_ok=True)
    plotting = source_module("utils")
    seed = int(settings.get("seed", 1234))
    with evaluation_seed(seed, device):
        figures = plotting.plot_sphere([source, target, endpoint], trajectory, [0, 2],
                                       str(destination / "sphere_trajs.png"), n_samples=100)
    for figure in figures:
        plt.close(figure)
    filenames = ["sphere_trajs.png", *(f"sphere_trajs_view_{i}.png" for i in (2, 3, 4))]
    atomic_json(destination / "media.json", {
        f"sphere_interpolant_view_{i}": str((destination / name).resolve())
        for i, name in enumerate(filenames, 1)
    })
    return {
        "schema_version": 2, "space": "raw_feature_coordinates",
        "times": data.times.tolist(), "heldout_indices": [1],
        "protocol": {"dataset": "sphere", "reference": "MFM Sphere test",
                     "solver": "euler_fixed", "steps": 100,
                     "source_split": "all", "reference_split": "all",
                     "plot_seed": seed, "plot_samples_max": 100,
                     "plot_source": plotting.__file__,
                     "plot_source_sha256": fingerprint(plotting.__file__)},
        "by_time": {"1": {"heldout": True, "source_index": 0,
                           "source_count": len(source), "reference_count": len(target),
                           "teacher_ode_emd": score,
                           "mean_distance_from_sphere": distance}},
        "teacher_ode_emd_heldout": score, "test_EMD": score,
        "mean_distance_from_sphere": distance, "images": filenames,
    }


@torch.no_grad()
def _evaluate_mmfm_lidar(teacher, data, settings, device, destination):
    """Render the native MFM LiDAR test view using checkpoint-bound snapshots."""
    import matplotlib.pyplot as plt
    from flow2pc.utils.mfm_source import fingerprint, source_module

    if len(data.times) != 2 or data.heldout_indices:
        raise ValueError("LiDAR evaluation requires two observed endpoints and no time holdout")
    source = data.validation_marginals[0].flatten(1)
    geometry = getattr(data, "metric_marginals", None)
    if not geometry or not len(source) or source.shape[1] != 3:
        raise ValueError("LiDAR evaluation requires 3D validation sources and terrain geometry")
    terrain = torch.cat(geometry)
    if terrain.ndim != 2 or terrain.shape[1] != 3 or not len(terrain):
        raise ValueError("LiDAR terrain geometry must be a nonempty 3D point cloud")
    if not {"mean", "scale"}.issubset(getattr(data, "normalization", {})):
        raise ValueError("LiDAR evaluation needs the saved scene normalization")
    device = torch.device(device)
    batch_size = int(settings.get("batch_size", 128))
    if batch_size < 1:
        raise ValueError("Evaluation batch_size must be positive")
    times = data.times.to(device=device, dtype=source.dtype)
    grid = torch.linspace(float(times[0]), float(times[-1]), 101, device=device)
    trajectory = _rollout(teacher.velocity, source.to(device), grid,
                          {"solver": "euler_fixed", "ode_substeps": 1,
                           "batch_size": batch_size})
    raw_trajectory = torch.stack([_raw(state, data) for state in trajectory]).transpose(0, 1).float()
    raw_terrain = _raw(terrain, data).float()
    plotting = source_module("utils")
    destination.mkdir(parents=True, exist_ok=True)
    figure_path = destination / "lidar_interpolant.png"
    fig = plt.figure(figsize=(5, 4))
    try:
        ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
        ax.view_init(elev=30, azim=-115, roll=0)
        plotting.plot_lidar(ax, raw_terrain, xs=raw_trajectory)
        fig.savefig(figure_path, dpi=300)
    finally:
        plt.close(fig)
    atomic_json(destination / "media.json", {"lidar_interpolant": str(figure_path.resolve())})
    return {
        "schema_version": 2, "space": "raw_scene_coordinates",
        "times": data.times.tolist(), "heldout_indices": [], "by_time": {},
        "protocol": {"dataset": "lidar", "reference": "MFM LiDAR test visualization",
                     "solver": "euler_fixed", "steps": 100,
                     "source_split": "checkpoint-bound validation marginal",
                     "source_count": len(source), "terrain_count": len(terrain),
                     "terrain_role": "scene geometry, not a target marginal",
                     "normalization": data.normalization,
                     "dataset_identity": data.source_info.get("snapshots_sha256"),
                     "plot_source": plotting.__file__,
                     "plot_source_sha256": fingerprint(plotting.__file__)},
        "images": ["lidar_interpolant.png"],
    }


@torch.no_grad()
def _evaluate_mmfm_cell_tracking(teacher, data, settings, device, destination):
    """Match the MFM snapshot validation rollout and microscopy overlay."""
    from flow2pc.evaluation.mfm_test_emd import _cell_tracking_plot

    if len(data.times) != 115 or data.heldout_indices:
        raise ValueError("Cell tracking requires 115 observed frames and no time holdouts")
    if not {"mean", "scale"}.issubset(getattr(data, "normalization", {})):
        raise ValueError("Cell tracking evaluation requires saved normalization")
    source = data.validation_marginals[0].flatten(1)
    if not len(source) or source.shape[1] != 2:
        raise ValueError("Cell tracking requires nonempty 2D validation samples")
    if any(not len(population) for population in data.validation_marginals):
        raise ValueError("Cell tracking validation marginals must be nonempty")
    device = torch.device(device)
    batch_size = len(source)
    times = data.times.to(device=device)
    paths = _rollout(teacher.velocity, source.to(device), times,
                     {"solver": "euler_fixed", "ode_substeps": 100,
                      "batch_size": batch_size})
    points = []
    for index in range(1, len(times)):
        value = emd(_raw(data.validation_marginals[index], data), _raw(paths[index], data))
        points.append({"index": index, "model_time": float(data.times[index]), "w1": value})
    destination.mkdir(parents=True, exist_ok=True)
    images = _cell_tracking_plot(teacher, data, times=data.times, steps=100,
                                 batch_size=512, run_dir=destination, device=device)
    validation = {
        "metric": "uniform_mass_euclidean_w1",
        "scope": "validation rows at observed times; not independent test or temporal holdout",
        "coordinate_space": "original units after reversing saved normalization",
        "source_count": len(source), "steps_per_interval": 100,
        "snapshot_identity": data.source_info.get("snapshots_sha256"),
        "rollout_batch_size": batch_size,
        "mean_w1": float(np.mean([point["w1"] for point in points])),
        "final_w1": points[-1]["w1"], "per_time": points,
    }
    atomic_json(destination / "validation_rollout_w1.json", validation)
    atomic_json(destination / "media.json", {
        "teacher_overlay": str((destination / images[0]).resolve())
    })
    return {
        "schema_version": 2, "space": "raw_feature_coordinates",
        "times": data.times.tolist(), "heldout_indices": [], "by_time": {},
        "protocol": {"dataset": "cell_tracking", "reference": "MFM snapshot evaluation",
                     "solver": "euler_fixed", "steps_per_interval": 100,
                     "validation_scope": validation["scope"],
                     "validation_source_count": len(source),
                     "overlay_source_count": len(data.marginals[0]),
                     "snapshot_identity": validation["snapshot_identity"]},
        "validation_mean_w1": validation["mean_w1"],
        "validation_final_w1": validation["final_w1"],
        "test_EMD": None, "images": images,
    }


@torch.no_grad()
def _evaluate_mmfm_cite(teacher, data, settings, device):
    """Evaluate the held-out CITE marginal with native MFM test semantics."""
    profile = teacher.metadata["dataset_profile"]["profile"]
    if profile not in ("cite5", "cite50", "cite100", "multi5", "multi50", "multi100", "eb_pca5"):
        raise ValueError("Expected a supported single-cell profile")
    allowed = (1, 2, 3) if profile == "eb_pca5" else (1, 2)
    if len(data.heldout_indices) != 1 or data.heldout_indices[0] not in allowed:
        raise ValueError("Unexpected single-cell temporal holdout")
    holdout = data.heldout_indices[0]
    source_index = holdout - 1
    source, target = data.marginals[source_index], data.marginals[holdout]
    if not len(source) or not len(target):
        raise ValueError("CITE evaluation requires nonempty marginals")
    batch_size = int(settings.get("batch_size", 128))
    if batch_size < 1:
        raise ValueError("Evaluation batch_size must be positive")
    device = torch.device(device)
    times = data.times[[source_index, holdout]].to(device=device, dtype=source.dtype)
    predicted = _rollout(teacher.velocity, source.to(device), times,
                         {"solver": "euler_fixed", "ode_substeps": 100,
                          "batch_size": batch_size})[-1]
    predicted, target = _raw(predicted, data), _raw(target, data)
    space = "raw_feature_coordinates"
    if profile in ("cite5", "multi5", "eb_pca5"):
        # Native MFM fits StandardScaler on the full dataset before splitting.
        samples = torch.cat([_raw(frame, data) for frame in data.marginals])
        mean, scale = samples.mean(0), samples.std(0, unbiased=False)
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        predicted, target = (predicted - mean) / scale, (target - mean) / scale
        space = "standardized_all_marginals_as_native_mfm"
    value = emd(target, predicted, order=1)
    return {
        "schema_version": 2, "space": space, "times": data.times.tolist(),
        "heldout_indices": [holdout],
        "protocol": {"dataset": profile, "reference": "native MFM single-cell test",
                     "metric": "uniform_mass_euclidean_w1", "solver": "euler_fixed",
                     "steps": 100, "source_split": "all", "reference_split": "all",
                     "normalization_scope": ("all_marginals_including_holdout"
                                             if profile in ("cite5", "multi5", "eb_pca5") else "raw"),
                     "dataset_identity": data.source_info.get("snapshots_sha256"),
                     "note": "MMFM uses checkpoint-bound data and validation-selected weights; MFM data and checkpoint selection may differ."},
        "by_time": {str(holdout): {"heldout": True, "source_index": source_index,
                          "source_count": len(source), "reference_count": len(target),
                          "teacher_ode_emd": value}},
        "teacher_ode_emd_heldout": value, "test_EMD": value,
    }


@torch.no_grad()
def _evaluate_mmfm_beijing(teacher, data, settings, device, destination):
    from flow2pc.evaluation.mfm_datasets import evaluate_population
    from flow2pc.evaluation.figures import save_figures

    class Teacher(torch.nn.Module):
        def __init__(self, loaded):
            super().__init__()
            self.model = loaded.model
            self.loaded = loaded

        def ode_velocity(self, time, values):
            return self.loaded.velocity(values, time)

    path, nfe, scores = evaluate_population(Teacher(teacher), data, data.times)
    scale = float(data.normalization["scale"][0])
    results = {str(row["index"]): {
        "test_EMD": row["w2"] / scale, "test_EMD_raw": row["w2"],
        "test_W1_raw": row["w1"], "baseline_EMD": row["baseline_w2"] / scale,
        "baseline_EMD_raw": row["baseline_w2"], "source_index": 0,
        "source_count": 744, "target_count": row["num_reference"],
    } for row in scores if row["held_out"]}
    by_time = {str(row["index"]): {
        "heldout": row["held_out"], "source_index": 0, "source_count": 744,
        "reference_count": row["num_reference"], "teacher_ode_emd": row["w1"],
        "teacher_ode_w2": row["w2"], "w2_num_samples": row["w2_num_samples"],
    } for row in scores}
    dataset = SimpleNamespace(metadata=SimpleNamespace(name="beijing"),
                              clouds=data.marginals, labels=data.source_info["labels"],
                              heldout_indices=data.heldout_indices,
                              preprocessing={"scale": data.normalization["scale"],
                                             "shift": data.normalization["mean"]})
    destination.mkdir(parents=True, exist_ok=True)
    files = save_figures(dataset, path, None, destination, {})
    atomic_json(destination / "media.json", {key: str(Path(value).resolve()) for key, value in files.items()})
    normalized = float(np.mean([v["test_EMD"] for v in results.values()]))
    raw = float(np.mean([v["test_EMD_raw"] for v in results.values()]))
    observed = [row["w2"] for row in scores if not row["held_out"] and row["index"] != 0]
    return {"schema_version": 2, "space": "raw_feature_coordinates", "times": data.times.tolist(),
            "heldout_indices": data.heldout_indices, "by_time": by_time, "holdouts": results,
            "test_EMD": normalized, "test_EMD_raw": raw, "teacher_ode_w2_heldout": raw,
            "teacher_ode_w2_observed": float(np.mean(observed)), "teacher_ode_nfe": nfe,
            "scores": scores,
            "protocol": {"dataset": "beijing", "reference": "MFM snapshot evaluation",
                         "metric": "uniform_mass_euclidean_w2", "solver": "dopri5",
                         "tolerance": 1e-5, "batch_size": 128, "max_nfe": 50000,
                         "source_index": 0, "source_count": 744,
                         "source_split": "all", "reference_split": "all",
                         "w2_population_policy": "first min(reference_count, prediction_count) rows",
                         "snapshot_identity": data.source_info.get("snapshots_sha256"),
                         "note": "MMFM uses validation-selected weights; MFM checkpoint selection may differ."},
            "images": [Path(value).name for value in files.values()]}


def evaluate_teacher_checkpoint(checkpoint, *, output_dir=None, device="cpu", settings=None):
    from flow2pc.pretrain.models.mmfm.adapter import load_teacher, load_teacher_data
    teacher = load_teacher({"checkpoint_path": str(checkpoint)}, device)
    data = load_teacher_data(teacher)
    destination = Path(output_dir) if output_dir else Path(checkpoint).resolve().parents[1] / "reevaluation"
    if teacher.metadata.get("dataset_profile", {}).get("profile") == "beijing":
        report = _evaluate_mmfm_beijing(teacher, data, settings or {}, device, destination)
        report["checkpoint"] = str(Path(checkpoint).resolve())
        report["checkpoint_sha256"] = teacher.metadata["flow_sha256"]
        atomic_json(destination / "evaluation.json", report)
        return report
    if dataset_tag(data) == "sphere":
        report = _evaluate_mmfm_sphere(teacher, data, settings or {}, device, destination)
        report["checkpoint"] = str(Path(checkpoint).resolve())
        report["checkpoint_sha256"] = teacher.metadata["flow_sha256"]
        atomic_json(destination / "evaluation.json", report)
        return report
    if dataset_tag(data) == "lidar":
        report = _evaluate_mmfm_lidar(teacher, data, settings or {}, device, destination)
        report["checkpoint"] = str(Path(checkpoint).resolve())
        report["checkpoint_sha256"] = teacher.metadata["flow_sha256"]
        atomic_json(destination / "evaluation.json", report)
        return report
    if dataset_tag(data) == "cell_tracking":
        report = _evaluate_mmfm_cell_tracking(teacher, data, settings or {}, device, destination)
        report["checkpoint"] = str(Path(checkpoint).resolve())
        report["checkpoint_sha256"] = teacher.metadata["flow_sha256"]
        atomic_json(destination / "evaluation.json", report)
        return report
    report = evaluate(None, teacher, data, settings or {}, device, destination,
                      save_comparison=dataset_tag(data) != "arch")
    if dataset_tag(data) == "arch" and (settings or {}).get("solver") == "euler_fixed":
        figure = save_mmfm_arch_trajectories(teacher, data, destination, device,
                                             seed=int((settings or {}).get("seed", 1234)), checkpoint=checkpoint)
        media_path = destination / "media.json"
        media = json.loads(media_path.read_text()) if media_path.is_file() else {}
        media["arch_trajectories"] = str(figure.resolve())
        atomic_json(media_path, media)
    report["checkpoint"] = str(Path(checkpoint).resolve())
    report["checkpoint_sha256"] = teacher.metadata["flow_sha256"]
    atomic_json(destination / "evaluation.json", report)
    return report


def save_figures(directory):
    """Observed populations and both prediction modes in raw feature coordinates."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory = Path(directory)
    figures = {}
    with np.load(directory / "trajectories.npz") as arrays:
        times = arrays["times"]
        available = [i for i in range(len(times)) if f"reference_{i}" in arrays]
        metadata_path = directory / "evaluation.json"
        metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
        if metadata.get("protocol", {}).get("dataset") == "cell_tracking" and len(times) == 115:
            shown = [i for i in (0, 24, 49, 74, 99, 114) if i in available]
        else:
            shown = available if len(available) <= 8 else [available[i] for i in np.linspace(0, len(available) - 1, 6).astype(int)]
        modes = [name for name in ("teacher_ode", "student_ode", "direct_pc")
                 if name in arrays or any(f"{name}_{i}" in arrays or
                    f"benchmark_{name}_{i}" in arrays for i in shown)]
        if not modes or not shown:
            atomic_json(directory / "media.json", figures)
            return figures
        fig, axes = plt.subplots(len(modes), len(shown), figsize=(3.3 * len(shown), 3 * len(modes)), squeeze=False)
        for row, name in enumerate(modes):
            for col, index in enumerate(shown):
                ax = axes[row, col]
                observed = arrays[f"reference_{index}"]
                key = f"direct_pc_{index}" if name == "direct_pc" else name
                local_key = f"benchmark_{name}_{index}"
                if key not in arrays and local_key not in arrays:
                    ax.set_title(f"{name}: unavailable")
                    continue
                predicted = (arrays[local_key] if local_key in arrays else
                             arrays[key] if name == "direct_pc" else arrays[name][index])
                if observed.shape[-1] == 1:
                    ax.hist(observed[:, 0], bins=30, density=True, alpha=.45, label="Observed")
                    ax.hist(predicted[:, 0], bins=30, density=True, alpha=.45, label=name)
                else:
                    ax.scatter(observed[:, 0], observed[:, 1], s=3, alpha=.35, label="Observed")
                    ax.scatter(predicted[:, 0], predicted[:, 1], s=3, alpha=.35, label=name)
                ax.set_title(f"{name} | t={times[index]:.3g}")
                ax.legend(fontsize=7)
        fig.suptitle("Observed / " + " / ".join(modes) + " | raw coordinates")
        fig.tight_layout()
        path = directory / "comparison.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        figures["comparison"] = str(path.resolve())
    atomic_json(directory / "media.json", figures)
    return figures


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate an MFM/MMFM-distilled PC"
    )
    parser.add_argument("--student-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--ode-substeps", type=int)
    parser.add_argument("--decode-images", action="store_true")
    parser.add_argument("--vae-path", type=Path)
    args = parser.parse_args()
    settings = {}
    for key in ("samples", "ode_substeps", "vae_path"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = str(value) if key == "vae_path" else value
    if args.decode_images:
        settings["decode_images"] = True
    if any(
        int(settings[key]) < 1 for key in ("samples", "ode_substeps") if key in settings
    ):
        parser.error("samples and ode-substeps must be positive")
    evaluate_checkpoint(
        args.student_checkpoint,
        output_dir=args.output_dir,
        settings=settings,
        device=args.device,
    )


if __name__ == "__main__":
    main()
