"""Direct W1/W2 selection and full-population student/teacher comparisons.

These opt-in protocols never integrate the student velocity. The teacher retains
its saved solver. Full OT is serialized across launcher processes.
"""

import fcntl
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from statistics import fmean, pstdev

import torch

from flow2pc.evaluation.metric_flow import (
    _direct_samples, _metric_transform, _rollout, evaluation_seed,
)
from flow2pc.evaluation.ode import emd, fixed_subset
from flow2pc.utils.checkpoint import atomic_json, atomic_path, identity, sha256
from flow2pc.utils.experiment_protocols import dataset_tag
from flow2pc.utils.paths import REPO_ROOT

VALIDATION_SEEDS = [1234, 1235, 1236]
REPORT_SEEDS = [2026, 2027, 2028]


def tensor_identity(values):
    values = values.detach().cpu().contiguous()
    digest = hashlib.sha256(str((tuple(values.shape), str(values.dtype))).encode())
    digest.update(values.numpy().tobytes())
    return digest.hexdigest()


def _repo_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def make_knot_bank(seed, samples_per_time=240):
    """Create an independent bank from the checkpoint-bound analytic Knot source."""
    import numpy as np

    from flow2pc.data.synthetic.knot import knot_means

    if type(seed) is not int or seed < 0 or type(samples_per_time) is not int or samples_per_time < 2:
        raise ValueError("Knot bank seed and sample count are invalid")
    means, times = knot_means(120)
    rng = np.random.default_rng(seed)
    marginals = np.stack([
        mean + rng.standard_normal((samples_per_time, 2)) * 0.01 for mean in means
    ]).astype(np.float64)
    from flow2pc.data.synthetic import knot as knot_source

    return {
        "marginals": marginals,
        "physical_times": times.astype(np.float64),
        "model_times": times.astype(np.float64),
        "seed": seed,
        "samples_per_time": samples_per_time,
        "noise_std": 0.01,
        "generator_source_sha256": sha256(Path(knot_source.__file__)),
    }


def knot_bank_content_sha256(marginals, physical_times, model_times):
    import numpy as np

    digest = hashlib.sha256()
    for array in (physical_times, model_times, marginals):
        value = np.ascontiguousarray(array, dtype="<f8")
        digest.update(json.dumps(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def save_knot_bank(path, seed, samples_per_time=240):
    """Write a deterministic Knot bank without overwriting a different bank."""
    import numpy as np

    path = Path(path)
    expected = make_knot_bank(seed, samples_per_time)
    if path.exists():
        loaded = load_knot_bank(path, seed, samples_per_time,
                                expected["generator_source_sha256"])
        if (not np.array_equal(loaded["marginals"], expected["marginals"])
                or not np.array_equal(loaded["physical_times"], expected["physical_times"])
                or not np.array_equal(loaded["model_times"], expected["model_times"])):
            raise ValueError(f"Existing Knot bank differs from requested protocol: {path}")
        return sha256(path), knot_bank_content_sha256(
            loaded["marginals"], loaded["physical_times"], loaded["model_times"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as temporary:
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                marginals=expected["marginals"],
                physical_times=expected["physical_times"],
                model_times=expected["model_times"],
                seed=np.asarray(seed, dtype=np.int64),
                samples_per_time=np.asarray(samples_per_time, dtype=np.int64),
                noise_std=np.asarray(0.01, dtype=np.float64),
                generator_source_sha256=np.asarray(expected["generator_source_sha256"], dtype="U64"),
            )
    return sha256(path), knot_bank_content_sha256(
        expected["marginals"], expected["physical_times"], expected["model_times"])


@lru_cache(maxsize=8)
def _load_knot_bank_cached(path, file_sha256, seed, samples_per_time, generator_sha256):
    import numpy as np

    path = Path(path)
    if not path.is_file() or sha256(path) != file_sha256:
        raise ValueError(f"Knot bank file is missing or changed: {path}")
    expected = make_knot_bank(seed, samples_per_time)
    if expected["generator_source_sha256"] != generator_sha256:
        raise ValueError("Knot generator source changed since bank preparation")
    with np.load(path, allow_pickle=False) as bank:
        required = {"marginals", "physical_times", "model_times", "seed", "samples_per_time",
                    "noise_std", "generator_source_sha256"}
        if set(bank.files) != required:
            raise ValueError("Knot bank fields differ from the direct-sampling protocol")
        marginals = bank["marginals"]
        physical_times = bank["physical_times"]
        model_times = bank["model_times"]
        saved_seed = int(bank["seed"])
        saved_count = int(bank["samples_per_time"])
        saved_noise = float(bank["noise_std"])
        saved_generator = str(bank["generator_source_sha256"])
    if (saved_seed != seed or saved_count != samples_per_time or saved_noise != 0.01
            or saved_generator != generator_sha256
            or marginals.shape != (120, samples_per_time, 2)
            or physical_times.shape != (120,) or model_times.shape != (120,)
            or not np.isfinite(marginals).all()
            or not np.array_equal(marginals, expected["marginals"])
            or not np.array_equal(physical_times, expected["physical_times"])
            or not np.array_equal(model_times, expected["model_times"])):
        raise ValueError("Knot bank contents do not match its seed, generator or time grid")
    return {"marginals": marginals, "physical_times": physical_times, "model_times": model_times,
            "seed": saved_seed, "samples_per_time": saved_count, "noise_std": saved_noise,
            "generator_source_sha256": saved_generator}


def load_knot_bank(path, seed, samples_per_time, generator_sha256):
    # Cache verified arrays by content identity; each use still hashes the file first.
    path = Path(path).resolve()
    return _load_knot_bank_cached(str(path), sha256(path), seed, samples_per_time, generator_sha256)


def _knot_validation_protocol(data, teacher, training, evaluation):
    import numpy as np

    info = data.source_info
    provenance = info.get("provenance", {})
    times = data.times.detach().cpu().numpy().astype(np.float64)
    expected_times = np.linspace(0.0, 1.0, 120, dtype=np.float64)
    physical_times = np.asarray(info.get("physical_times", []), dtype=np.float64)
    model_times = np.asarray(info.get("model_times", []), dtype=np.float64)
    if (data.dim != 2 or len(times) != 120 or not np.allclose(times, expected_times, rtol=0, atol=1e-12)
            or list(data.heldout_indices) or list(data.observed_indices) != list(range(120))
            or info.get("profile") != "knot" or info.get("split_seed") != 42
            or info.get("marginal_sizes") != [10] * 120
            or info.get("split_protocol") != "independent_rows_90_10_observed_only"
            or info.get("has_trajectory_ids") is not False
            or info.get("time_transform") != "ordinal_snapshot_index_to_unit_interval"
            or info.get("physical_time_units") != "normalized analytic curve parameter"
            or physical_times.shape != times.shape or model_times.shape != times.shape
            or not np.allclose(physical_times, times, rtol=0, atol=1e-12)
            or not np.allclose(model_times, times, rtol=0, atol=1e-12)
            or info.get("normalization", {}).get("fit_scope") != "identity"
            or provenance.get("noise_std") != 0.01 or provenance.get("seed") != 42):
        raise ValueError("Knot direct-W1 requires the verified seed-42 120 x 10 snapshot protocol")
    if (any(len(values) != 9 for values in data.train_marginals)
            or any(len(values) != 1 for values in data.validation_marginals)):
        raise ValueError("Knot training snapshot must retain its 9/1 observed-row split")

    teacher_info = teacher.metadata
    is_mmfm = teacher_info.get("method") == "mmfm"
    if is_mmfm:
        saved_info = teacher_info.get("dataset_identity", {}).get("source_info", {})
        if (teacher_info.get("dataset_profile", {}).get("profile") != "knot"
                or teacher_info.get("dataset_config", {}).get("seed") != 42
                or saved_info.get("snapshots_sha256") != info.get("identity")
                or teacher_info.get("dataset_identity", {}).get("times") != data.times.tolist()):
            raise ValueError("MMFM Knot teacher is not bound to the verified seed-42 snapshot")
    elif (teacher_info.get("format") != "mfm_snapshots_v1"
            or teacher_info.get("profile") != "knot"
            or teacher_info.get("args", {}).get("seed_current") != 42
            or teacher_info.get("snapshot_identity") != info.get("identity")
            or teacher_info.get("snapshot_identity") != info.get("snapshots_sha256")
            or _repo_path(teacher_info.get("prepared_path", ""))
               != _repo_path(info.get("prepared_path", ""))
            or teacher_info.get("observed_indices") != list(range(120))
            or not np.allclose(teacher_info.get("model_times", []), times, rtol=0, atol=1e-12)):
        raise ValueError("MFM Knot teacher is not bound to the verified seed-42 snapshot")
    from flow2pc.data.synthetic import knot as knot_source

    generator_sha = sha256(Path(knot_source.__file__))
    if provenance.get("generator_source_sha256") != generator_sha:
        raise ValueError("Knot snapshot generator source differs from the current analytic generator")

    bank_path = training.get("direct_validation_bank")
    if not isinstance(bank_path, str) or not bank_path:
        raise ValueError("Knot direct-W1 selection requires a separate direct_validation_bank")
    samples = training.get("direct_validation_samples", 240)
    if type(samples) is not int or samples != 240:
        raise ValueError("Knot direct-W1 protocol requires 240 validation samples per time")
    bank_seed = training.get("direct_validation_bank_seed", 2025)
    sample_seeds = set(training.get("direct_validation_seeds", VALIDATION_SEEDS))
    report_seeds = set(training.get("direct_report_seeds", REPORT_SEEDS))
    if (type(bank_seed) is not int or not 0 <= bank_seed < 2**32
            or bank_seed == 42 or bank_seed in sample_seeds or bank_seed in report_seeds):
        raise ValueError("Knot validation-bank seed must be independent of training and test seeds")
    bank_file_sha = sha256(Path(bank_path))
    bank = load_knot_bank(bank_path, bank_seed, samples, generator_sha)
    if (not np.allclose(bank["physical_times"], times, rtol=0, atol=1e-12)
            or not np.allclose(bank["model_times"], times, rtol=0, atol=1e-12)):
        raise ValueError("Knot direct validation bank uses a different physical/model time grid")
    content_sha = knot_bank_content_sha256(
        bank["marginals"], bank["physical_times"], bank["model_times"])
    _, space = _metric_transform(data, evaluation)
    if evaluation.get("metric_space") != "dataset" or space != "raw_feature_coordinates":
        raise ValueError("Knot direct-W1 requires raw xy coordinates from the identity-normalized snapshot")
    return {
        "version": 1, "selection": "direct_w1", "method": "mmfm" if is_mmfm else "mfm", "profile": "knot",
        "time_indices": list(range(1, 120)), "source_index": 0,
        "model_times": [float(value) for value in times],
        "physical_times": [float(value) for value in info["physical_times"]],
        "physical_time_units": info["physical_time_units"],
        "time_transform": info["time_transform"],
        "metric_space": "dataset", "space": space,
        "metric_statistics_scope": "identity_normalized_raw_xy",
        "samples": samples, "seeds": training.get("direct_validation_seeds", VALIDATION_SEEDS),
        "report_seeds": training.get("direct_report_seeds", REPORT_SEEDS),
        "batch_size": int(evaluation.get("batch_size", 128)),
        "reference_bank_path": str(Path(bank_path).resolve()),
        "reference_bank_sha256": bank_file_sha,
        "reference_bank_content_sha256": content_sha,
        "reference_seed": bank_seed, "reference_count_per_time": samples,
        "generator_source_sha256": generator_sha, "noise_std": 0.01,
        "direct_seed_rule": "base_seed * 1000 + time_index",
        "time_count": 120, "aggregation": "mean_w1_over_119_noninitial_times_and_three_sample_seeds",
        "teacher_solver": {"solver": "euler_fixed", "ode_substeps": 100,
                           "batch_size": int(evaluation.get("batch_size", 128))},
        "validation_implementation_sha256": sha256(Path(__file__)),
        "note": "Direct PC W1 against an independent validation bank selects checkpoints and lambda; no trajectory pairing; validation is tuning data, not an independent test",
    }


def validation_protocol(data, teacher, training, evaluation):
    if dataset_tag(data) == "cell_tracking":
        from flow2pc.evaluation.mfm_datasets import FRAMES

        indices = list(FRAMES[1:])
        if (len(data.times) != 115 or data.heldout_indices
                or list(data.observed_indices) != list(range(115))
                or teacher.metadata.get("method") not in ("mmfm", "mfm")
                and teacher.metadata.get("format") != "mfm_snapshots_v1"
                or training.get("selection_metric") != "direct_w1"
                or evaluation.get("metric_space") != "dataset"
                or any(not len(data.validation_marginals[i]) for i in indices)):
            raise ValueError("Cell Tracking direct W1 requires 115 observed frames and five validation masks")
        _, space = _metric_transform(data, evaluation)
        samples = int(training.get("direct_validation_samples", 512))
        train_source = fixed_subset(data.train_marginals[0].flatten(1), samples, 1234)
        return {"version": 1, "selection": "direct_w1", "method": "mmfm" if teacher.metadata.get("method") == "mmfm" else "mfm",
                "profile": "cell_tracking", "selection_scope": "teacher_ode_train",
                "time_indices": indices, "metric_space": "dataset",
                "space": space, "population_split": "validation", "samples": samples,
                "train_source_split": "train_marginals[0]",
                "train_source_count": len(train_source),
                "train_source_sha256": tensor_identity(train_source),
                "seeds": training.get("direct_validation_seeds", VALIDATION_SEEDS),
                "report_seeds": training.get("direct_report_seeds", REPORT_SEEDS),
                "batch_size": int(evaluation.get("batch_size", 128)),
                "reference_sha256": {str(i): tensor_identity(data.validation_marginals[i].flatten(1)) for i in indices},
                "source_sha256": tensor_identity(data.validation_marginals[0].flatten(1)),
                "teacher_solver": {"solver": "euler_fixed", "ode_substeps": 100},
                "note": (
                    "Teacher-ODE rolled out from train_marginals[0] selects checkpoints (Method A); "
                    "validation_marginals remain untouched until final test evaluation"
                )}
    if dataset_tag(data) == "gom":
        return _gom_validation_protocol(data, teacher, training, evaluation)
    if dataset_tag(data) == "beijing" and training.get("selection_metric") == "direct_w2":
        return _beijing_validation_protocol(data, teacher, training, evaluation)
    if dataset_tag(data) == "lidar":
        return _lidar_validation_protocol(data, teacher, training, evaluation)
    is_mfm_snapshot_teacher = (
        teacher.metadata.get("method") == "mfm"
        or teacher.metadata.get("format") == "mfm_snapshots_v1"
    )
    if dataset_tag(data) == "knot" and (is_mfm_snapshot_teacher or teacher.metadata.get("method") == "mmfm"):
        return _knot_validation_protocol(data, teacher, training, evaluation)
    heldout = list(data.heldout_indices)
    target = heldout[0] if len(heldout) == 1 else None
    profile_dimensions = {"arch": 2, "sphere": 3, "cite5": 5, "cite50": 50, "cite100": 100,
                          "multi5": 5, "multi50": 50, "multi100": 100,
                          "eb_pca5": 5, "eb": 5, "st": 2}
    profile = dataset_tag(data)
    arch = profile == "arch"
    synthetic_midpoint = profile in ("arch", "sphere")
    eb = profile in ("eb_pca5", "eb")
    st = profile == "st"
    time_count = 3 if synthetic_midpoint else 5 if eb else 4
    valid_holdouts = (1,) if st or synthetic_midpoint else (1, 2, 3) if eb else (1, 2)
    expected_seed = 42
    expected_observed = [0, 2] if synthetic_midpoint else [i for i in range(time_count) if i not in heldout]
    expected_times = (0.0, 0.5, 1.0) if synthetic_midpoint else tuple(i / (time_count - 1) for i in range(time_count))
    if (profile not in profile_dimensions or profile_dimensions[profile] != data.dim
            or target not in valid_holdouts
            or list(data.observed_indices) != expected_observed
            or len(data.times) != time_count or training.get("seed", 42) != expected_seed
            or any(not math.isclose(float(t), expected_times[i], abs_tol=1e-7)
                   for i, t in enumerate(data.times))):
        raise ValueError("Direct-W1 tuning requires supported Arch/CITE/Multi/EB/ST seed-42 data and temporal holdout")
    if synthetic_midpoint:
        info = data.source_info
        if (info.get("format") != "mfm_snapshots_v1" or info.get("profile") != profile
                or info.get("split_seed") != 42 or info.get("heldout_indices") != [1]
                or info.get("time_transform") != "ordinal_snapshot_index_to_unit_interval"
                or info.get("physical_times") is not None
                or info.get("has_trajectory_ids") is not False
                or info.get("identity") != info.get("snapshots_sha256")
                or info.get("normalization", {}).get("fit_scope") != "identity"):
            raise ValueError("Arch direct-W1 requires the verified seed-42 snapshot protocol in raw coordinates")
        if any(len(data.marginals[i]) != 5000 for i in (0, 1, 2)):
            raise ValueError("Arch direct-W1 requires all 5,000 points in each saved marginal")
        if (evaluation.get("metric_space", "dataset") != "dataset"
                or evaluation.get("solver") != "euler_fixed"
                or evaluation.get("ode_substeps") != 100):
            raise ValueError("Arch direct-W1 requires raw dataset coordinates and the recorded 100-step Euler teacher solver")
    source_index = 0 if st else target - 1
    if teacher.metadata.get("method") == "mmfm":
        if synthetic_midpoint:
            metadata = teacher.metadata
            saved_info = metadata.get("dataset_identity", {}).get("source_info", {})
            if (metadata.get("dataset_profile", {}).get("profile") != profile
                    or metadata.get("dataset_config", {}).get("seed") != 42
                    or metadata.get("dataset_identity", {}).get("heldout_indices") != [1]
                    or saved_info.get("snapshots_sha256") != data.source_info.get("identity")):
                raise ValueError("MMFM Arch teacher is not bound to the seed-42 Arch snapshot")
        method = "mmfm"
    elif synthetic_midpoint and teacher.metadata.get("format") == "mfm_snapshots_v1":
        binding = teacher.metadata
        if (binding.get("profile") != profile
                or binding.get("args", {}).get("seed_current") != 42
                or binding.get("snapshot_identity") != data.source_info.get("identity")
                or _repo_path(binding.get("prepared_path", ""))
                != _repo_path(data.source_info.get("prepared_path", ""))
                or binding.get("model_times") != [0.0, 0.5, 1.0]
                or binding.get("observed_indices") != [0, 2]
                or not binding.get("source")):
            raise ValueError("MFM Arch teacher pair is not bound to the verified seed-42 Arch snapshot")
        method = "mfm"
    elif arch and teacher.metadata.get("source_compatibility", {}).get("mode") == "arch_seed42_legacy_v1":
        compatibility = teacher.metadata["source_compatibility"]
        if (compatibility.get("format") != "mfm_legacy_arch_checkpoint_v1"
                or compatibility.get("snapshot", {}).get("snapshot_identity") != data.source_info.get("identity")
                or _repo_path(compatibility.get("snapshot", {}).get("prepared_path", ""))
                   != _repo_path(data.source_info.get("prepared_path", ""))
                or teacher.metadata.get("snapshot_identity") != data.source_info.get("identity")
                or teacher.metadata.get("model_times") != [0.0, 0.5, 1.0]
                or teacher.metadata.get("observed_indices") != [0, 2]
                or teacher.metadata.get("heldout_indices") != [1]
                or teacher.metadata.get("args", {}).get("seed_current") != 42):
            raise ValueError("Legacy MFM Arch teacher is not bound to the seed-42 Arch snapshot")
        method = "mfm"
        legacy_teacher_compatibility = compatibility.get("mode")
    elif profile == "sphere" and teacher.metadata.get("source_compatibility", {}).get("mode") == "sphere_seed42_legacy_v1":
        compatibility = teacher.metadata["source_compatibility"]
        if (compatibility.get("format") != "mfm_legacy_sphere_checkpoint_v1"
                or compatibility.get("snapshot", {}).get("snapshot_identity") != data.source_info.get("identity")
                or teacher.metadata.get("snapshot_identity") != data.source_info.get("identity")
                or teacher.metadata.get("model_times") != [0.0, 0.5, 1.0]
                or teacher.metadata.get("observed_indices") != [0, 2]
                or teacher.metadata.get("heldout_indices") != [1]
                or teacher.metadata.get("args", {}).get("seed_current") != 42):
            raise ValueError("Legacy MFM Sphere teacher differs from the reviewed seed-42 snapshot")
        method = "mfm"
        legacy_teacher_compatibility = compatibility["mode"]
    elif st and (teacher.metadata.get("format") == "mfm_snapshots_v1"
                 and teacher.metadata.get("source_compatibility", {}).get("mode")
                 == "st_fold1_seed42_reviewed_v1"
                 and teacher.metadata.get("snapshot_identity") == data.source_info.get("identity")):
        method = "mfm"
    elif teacher.metadata.get("native_single_cell_provenance", {}).get("family") == (
            "eb" if eb else "cite" if profile.startswith("cite") else "multi"):
        method = "mfm"
    else:
        raise ValueError("Direct-W1 tuning needs a bound MMFM teacher or reviewed MFM Arch/CITE/Multi/EB/ST teacher")
    if any(not len(data.train_marginals[i]) for i in data.observed_indices):
        raise ValueError("Direct-W1 pilot has an empty observed training marginal")
    if len(data.train_marginals[target]):
        raise ValueError("Temporal holdout must have no training rows")
    count = training.get("direct_validation_samples", 512)
    selection_scope = training.get("direct_selection_scope", "observed_validation")
    if selection_scope != "observed_validation":
        raise ValueError("direct_selection_scope must be observed_validation; heldout_legacy selection was removed")
    reference = data.marginals[target].flatten(1)
    source = data.marginals[source_index].flatten(1)
    if len(reference) < count or not len(source):
        raise ValueError("Direct-W1 pilot needs a full source and enough holdout reference points")
    _, space = _metric_transform(data, evaluation)
    protocol = {
        "version": 2 if synthetic_midpoint else 1, "selection": "direct_w1", "method": method,
        "selection_scope": selection_scope,
        "time_indices": [target], "source_index": source_index,
        "model_times": [float(t) for t in data.times],
        "physical_times": data.source_info.get("physical_times"),
        "time_transform": data.source_info.get("time_transform"),
        "metric_space": evaluation["metric_space"], "space": space,
        "metric_statistics_scope": ("all_marginals_including_holdout" if space == "benchmark_standardized_5D"
                                    else "checkpoint_bound_teacher_input_preprocessing"),
        "samples": count, "seeds": training.get("direct_validation_seeds", VALIDATION_SEEDS),
        "report_seeds": training.get("direct_report_seeds", REPORT_SEEDS),
        "batch_size": evaluation.get("batch_size", 128),
        "reference_sha256": tensor_identity(reference),
        "source_sha256": tensor_identity(source),
        "source_count": len(source), "reference_count": len(reference),
        "teacher_solver": {"solver": evaluation.get("solver", "euler_fixed"),
                           "ode_substeps": evaluation.get("ode_substeps", 100),
                           "tolerance": evaluation.get("tolerance", 1e-5),
                           "max_nfe": evaluation.get("max_nfe", 50000)},
        "note": (
            "Observed-time validation rows select checkpoints (test-blind Method B); "
            "temporal holdout is untouched during training and reported only in final evaluation"
        ),
    }
    protocol.update(_observed_validation_protocol_fields(data))
    if eb:
        protocol["physical_time_labels"] = list(data.source_info.get("labels", []))
    if st:
        allowed_solvers = {("euler_fixed", 100), ("euler_fixed", 16) if method == "mmfm" else ("rk4_global", 100)}
        if (evaluation.get("metric_space") != "dataset" or space != "raw_feature_coordinates"
                or (evaluation.get("solver"), evaluation.get("ode_substeps")) not in allowed_solvers
                or evaluation.get("raw_coordinates_float64") is not True):
            raise ValueError("ST U3 direct-W1 requires raw coordinates and euler_fixed(100) or recorded teacher solver")
        protocol["physical_time_labels"] = list(data.source_info.get("labels", []))
        protocol["raw_coordinates_float64"] = True
        protocol["teacher_source"] = "full_initial_marginal"
    if synthetic_midpoint:
        protocol["validation_implementation_sha256"] = sha256(Path(__file__))
        protocol["metric_statistics_scope"] = f"raw {profile} coordinates bound to the saved seed-42 snapshot"
        protocol["source_policy"] = "full earliest observed marginal; no trajectory pairing"
        protocol["note"] = (
            f"Observed-time {profile.title()} validation rows select checkpoints (test-blind Method B); "
            "midpoint holdout is untouched during training and reported only in final evaluation"
        )
        if "legacy_teacher_compatibility" in locals():
            protocol["teacher_compatibility"] = legacy_teacher_compatibility
            protocol["note"] += "; historical MFM source fingerprint is unavailable and the pinned legacy compatibility record is used"
    return protocol


def _lidar_validation_protocol(data, teacher, training, evaluation):
    """Select direct PC samples with the teacher's LiDAR endpoint W1 units."""
    info = data.source_info
    if (data.dim != 3 or len(data.times) != 2
            or [float(t) for t in data.times] != [0.0, 1.0]
            or list(data.observed_indices) != [0, 1] or data.heldout_indices
            or info.get("format") != "mfm_snapshots_v1" or info.get("profile") != "lidar"
            or info.get("split_seed") != 42 or info.get("has_trajectory_ids") is not False
            or info.get("time_transform") != "ordinal_snapshot_index_to_unit_interval"
            or info.get("physical_time_units") != "generated_transport_parameter"
            or info.get("normalization", {}).get("fit_scope") != "full_ground_scene_as_in_upstream"
            or any(len(rows) != 500 for rows in data.validation_marginals)
            or any(len(rows) != 4500 for rows in data.train_marginals)):
        raise ValueError("LiDAR direct-W1 requires the seed-42 two-endpoint 4500/500 snapshot")
    metadata = teacher.metadata
    method = metadata.get("method")
    if method == "mmfm":
        saved = metadata.get("dataset_identity", {}).get("source_info", {})
        if (metadata.get("dataset_profile", {}).get("profile") != "lidar"
                or saved.get("snapshots_sha256") != info.get("identity")):
            raise ValueError("MMFM LiDAR teacher is not bound to this snapshot")
    elif method == "mfm" or metadata.get("format") in ("mfm_snapshots_v1", "mfm_legacy_lidar_checkpoint_v1"):
        method = "mfm"
        if (metadata.get("format") not in ("mfm_snapshots_v1", "mfm_legacy_lidar_checkpoint_v1")
                or metadata.get("profile") != "lidar"
                or metadata.get("snapshot_identity") != info.get("identity")
                or metadata.get("args", {}).get("seed_current") != 42):
            raise ValueError("MFM LiDAR teacher requires a verified seed-42 snapshot pair")
    else:
        raise ValueError("LiDAR direct-W1 requires an MFM or MMFM teacher")
    if (training.get("seed", 42) != 42 or evaluation.get("solver") != "euler_fixed"
            or evaluation.get("ode_substeps") != 100
            or evaluation.get("metric_space") != "dataset"
            or evaluation.get("raw_coordinates_float64") is not True):
        raise ValueError("LiDAR direct-W1 requires seed 42, raw-scene W1 and 100-step Euler teacher rollout")
    if training.get("direct_validation_samples", 500) != 500:
        raise ValueError("LiDAR direct-W1 uses all 500 endpoint validation rows")
    _, space = _metric_transform(data, evaluation)
    if space != "raw_feature_coordinates":
        raise ValueError("LiDAR direct-W1 must use original scene coordinates")
    source, reference = (rows.flatten(1) for rows in data.validation_marginals)
    train_source = fixed_subset(data.train_marginals[0].flatten(1), 500, 1234)
    return {
        "version": 1, "selection": "direct_w1", "method": method, "profile": "lidar",
        "selection_scope": "teacher_ode_train",
        "population_split": "validation", "time_indices": [1], "source_index": 0,
        "train_source_split": "train_marginals[0]",
        "train_source_count": len(train_source),
        "train_source_sha256": tensor_identity(train_source),
        "model_times": [0.0, 1.0], "physical_times": None,
        "physical_time_units": info["physical_time_units"],
        "time_transform": info["time_transform"], "snapshot_identity": info["identity"],
        "metric_space": evaluation["metric_space"], "space": space,
        "raw_coordinates_float64": True,
        "metric_statistics_scope": "checkpoint_bound_full_ground_scene_scaler",
        "samples": 500, "seeds": training.get("direct_validation_seeds", VALIDATION_SEEDS),
        "report_seeds": training.get("direct_report_seeds", REPORT_SEEDS),
        "batch_size": int(evaluation.get("batch_size", 128)),
        "reference_sha256": tensor_identity(reference), "source_sha256": tensor_identity(source),
        "source_count": len(source), "reference_count": len(reference),
        "teacher_solver": {"solver": "euler_fixed", "ode_substeps": 100},
        "validation_implementation_sha256": sha256(Path(__file__)),
        "note": (
            "Teacher-ODE rolled out from train_marginals[0] selects checkpoints (Method A); "
            "the 500 validation_marginals[1] rows remain untouched until final test evaluation"
        ),
    }


def _inputs(data, protocol):
    populations = data.validation_marginals if protocol.get("population_split") == "validation" else data.marginals
    source, reference = (populations[i].flatten(1) for i in
                         (protocol["source_index"], protocol["time_indices"][0]))
    if (tensor_identity(reference) != protocol["reference_sha256"]
            or tensor_identity(source) != protocol["source_sha256"]):
        raise ValueError("Direct-sampling source or holdout identity changed")
    return source, reference


def _sample(student, count, time, batch_size, seed, device):
    parameter = next(student.parameters())
    model_time = parameter.new_tensor(float(time))
    with evaluation_seed(seed, device):
        values = _direct_samples(student, count, model_time, {"batch_size": batch_size})
    if values.ndim != 2 or values.shape[0] != count or not torch.isfinite(values).all():
        raise FloatingPointError("Direct PC sampling returned invalid points")
    return values


@torch.no_grad()
def _cell_tracking_validate(student, data, protocol, device, seeds):
    transform, space = _metric_transform(data, protocol)
    indices = protocol["time_indices"]
    if (indices != [24, 49, 74, 99, 114]
            or tensor_identity(data.validation_marginals[0].flatten(1)) != protocol["source_sha256"]
            or any(tensor_identity(data.validation_marginals[i].flatten(1)) != protocol["reference_sha256"][str(i)]
                   for i in indices)):
        raise ValueError("Cell Tracking validation populations changed")
    previous = student.training
    student.eval()
    try:
        records = []
        for seed in seeds:
            for index in indices:
                reference = data.validation_marginals[index].flatten(1)
                target = fixed_subset(reference, protocol["samples"], seed + 10001 + index)
                predicted = _sample(student, len(target), data.times[index],
                                    protocol["batch_size"], seed * 1000 + index, device)
                score = emd(transform(target), transform(predicted))
                if not math.isfinite(score) or score < 0:
                    raise FloatingPointError("Invalid Cell Tracking direct W1")
                records.append({"seed": seed, "index": index, "w1": score,
                                "sample_count": len(target)})
        values = [row["w1"] for row in records]
        return fmean(values), {"mean": fmean(values), "std": pstdev(values),
                               "replicates": records, "space": space}
    finally:
        student.train(previous)


@torch.no_grad()
def _cell_tracking_compare_full(student, teacher, data, protocol, teacher_data_identity, device, evaluation=None):
    if evaluation and (evaluation.get("phase1_teacher_report") or
                       evaluation.get("phase1_teacher_pending_reason")):
        baseline = (_phase1_baseline(evaluation, protocol)
                    if evaluation.get("phase1_teacher_report") else None)
        transform, _ = _metric_transform(data, protocol)
        source_count = len(data.marginals[0])
        records = []
        for seed in protocol["report_seeds"]:
            for index in protocol["time_indices"]:
                reference = data.marginals[index].flatten(1)
                predicted = _sample(student, source_count, data.times[index],
                                    protocol["batch_size"], seed * 1000 + index, device)
                score = emd(transform(reference), transform(predicted))
                records.append({"seed": seed, "index": index, "w1": score,
                                "sample_count": len(predicted), "reference_count": len(reference)})
        values = [row["w1"] for row in records]
        return {"schema_version": 1, "student_selection": "direct_w1",
                "selection_protocol": protocol, "teacher_data_identity": teacher_data_identity,
                "method": protocol["method"], "space": protocol["space"],
                "comparison_population_split": "all", "source_count": source_count,
                "reference_count": {str(i): len(data.marginals[i]) for i in protocol["time_indices"]},
                "teacher": ({"w1": baseline["w1"], "per_time_w1": baseline["per_time_w1"],
                             "phase1_report": baseline["phase1_report"],
                             "phase1_report_sha256": baseline["phase1_report_sha256"]} if baseline else
                            {"status": "pending_phase1_reevaluation",
                             "reason": evaluation["phase1_teacher_pending_reason"]}),
                "student_direct": {"mean_w1": fmean(values), "std_w1": pstdev(values),
                                   "replicates": records},
                "student_minus_teacher": fmean(values) - baseline["w1"] if baseline else None,
                "note": "Full populations; validation-only direct sampling selected the checkpoint"}
    score, direct = _cell_tracking_validate(student, data, protocol, device, protocol["report_seeds"])
    transform, _ = _metric_transform(data, protocol)
    source = data.validation_marginals[0].flatten(1).to(device)
    times = data.times.to(device=device, dtype=source.dtype)
    paths = _rollout(teacher.velocity, source, times,
                     {**protocol["teacher_solver"], "batch_size": protocol["batch_size"]})
    teacher_scores = [emd(transform(data.validation_marginals[i]), transform(paths[i]))
                      for i in protocol["time_indices"]]
    teacher_mean = fmean(teacher_scores)
    return {"schema_version": 1, "student_selection": "direct_w1",
            "selection_protocol": protocol, "teacher_data_identity": teacher_data_identity,
            "method": protocol["method"], "space": protocol["space"],
            "teacher": {"w1": teacher_mean, "per_time_w1": dict(zip(protocol["time_indices"], teacher_scores))},
            "student_direct": {"mean_w1": score, "std_w1": direct["std"],
                               "replicates": direct["replicates"]},
            "student_minus_teacher": score - teacher_mean, "note": protocol["note"]}


def _observed_validation_protocol_fields(data):
    """Build test-blind Method B metadata bound strictly to t>0 observed-time validation rows."""
    observed = [i for i in data.observed_indices if i != 0]
    if not observed or any(not len(data.validation_marginals[i]) for i in observed):
        raise ValueError(
            "Method B (observed_validation) direct selection requires non-empty "
            "validation_marginals at every t>0 observed timepoint"
        )
    return {
        "validation_time_indices": observed,
        "validation_population_split": "validation",
        "validation_reference_sha256": {
            str(i): tensor_identity(data.validation_marginals[i].flatten(1))
            for i in observed
        },
        "validation_reference_count": {
            str(i): len(data.validation_marginals[i])
            for i in observed
        },
    }


@torch.no_grad()
def build_teacher_ode_train_targets(teacher, data, protocol, evaluation, device):
    """Roll out frozen teacher ODE once strictly from train_marginals[0] for test-blind selection."""
    if protocol.get("selection_scope") != "teacher_ode_train":
        raise ValueError("Teacher-ODE train targets require selection_scope == teacher_ode_train")
    src = fixed_subset(
        data.train_marginals[0].flatten(1),
        int(protocol["train_source_count"]),
        1234,
    )
    if tensor_identity(src) != protocol["train_source_sha256"]:
        raise ValueError("Training source population for Teacher-ODE selection changed")
    solver_cfg = {
        **evaluation,
        **protocol["teacher_solver"],
        "batch_size": int(protocol["batch_size"]),
    }
    times = data.times.to(device=device, dtype=src.dtype)
    with evaluation_seed(1234, device):
        paths = _rollout(teacher.velocity, src.to(device), times, solver_cfg)
    targets = {int(i): paths[int(i)].detach().cpu() for i in protocol["time_indices"]}
    for i, pts in targets.items():
        if pts.shape != src.shape or not torch.isfinite(pts).all():
            raise FloatingPointError(f"Teacher-ODE train rollout returned invalid points at index {i}")
    return targets


@torch.no_grad()
def _validate_teacher_ode_direct(student, teacher_targets, data, protocol, device):
    """Score DirectPC against precomputed TeacherODE_train(t) without reading validation_marginals."""
    indices = [int(i) for i in protocol["time_indices"]]
    if not isinstance(teacher_targets, dict) or any(i not in teacher_targets for i in indices):
        raise ValueError("Missing precomputed Teacher-ODE train targets for direct selection")
    transform, space = _metric_transform(data, protocol)
    transformed_targets = {i: transform(teacher_targets[i]) for i in indices}
    previous = student.training
    student.eval()
    try:
        rows = []
        for seed in protocol["seeds"]:
            per_time = {}
            for index in indices:
                ref = transformed_targets[index]
                sample_seed = seed * 1000 + index if len(indices) > 1 else seed
                predicted = _sample(
                    student, len(ref), data.times[index],
                    protocol["batch_size"], sample_seed, device,
                )
                if predicted.shape != teacher_targets[index].shape:
                    raise FloatingPointError("Direct PC sampling shape differs from Teacher-ODE target")
                value = emd(ref, transform(predicted), order=1)
                if not math.isfinite(value) or value < 0:
                    raise FloatingPointError(f"Invalid Teacher-ODE direct W1 at index {index}")
                per_time[str(index)] = value
            rows.append({
                "seed": seed,
                "w1": fmean(per_time.values()),
                "per_time_w1": per_time,
            })
        scores = [row["w1"] for row in rows]
        if not scores or any(not math.isfinite(x) or x < 0 for x in scores):
            raise FloatingPointError("Invalid Teacher-ODE direct validation W1")
        return fmean(scores), {
            "mean": fmean(scores),
            "std": pstdev(scores),
            "replicates": rows,
            "space": space,
            "selection_scope": "teacher_ode_train",
            "time_indices": indices,
        }
    finally:
        student.train(previous)


@torch.no_grad()
def _validate_observed_direct(student, data, protocol, device, *, order=1):
    """Test-blind Method B: macro-mean direct PC W_p on t>0 observed timesteps' validation splits."""
    indices = list(protocol["validation_time_indices"])
    expected_observed = [i for i in data.observed_indices if i != 0]
    if (indices != expected_observed
            or any(
                tensor_identity(data.validation_marginals[i].flatten(1))
                != protocol["validation_reference_sha256"][str(i)]
                for i in indices
            )):
        raise ValueError("Observed-time validation populations changed")
    transform, space = _metric_transform(data, protocol)
    metric = "w2" if order == 2 else "w1"
    previous = student.training
    student.eval()
    try:
        rows = []
        for seed in protocol["seeds"]:
            per_time = {}
            sample_counts = {}
            for index in indices:
                reference = data.validation_marginals[index].flatten(1)
                target = fixed_subset(reference, protocol["samples"], seed + 10001 + index)
                student_count = max(len(target), int(protocol["samples"]))
                predicted = _sample(
                    student, student_count, data.times[index],
                    protocol["batch_size"], seed * 1000 + index, device,
                )
                if predicted.shape[1:] != target.shape[1:]:
                    raise FloatingPointError("Direct PC sampling dimension differs from validation data")
                value = emd(transform(target), transform(predicted), order=order)
                if not math.isfinite(value) or value < 0:
                    raise FloatingPointError(f"Invalid observed-validation direct {metric.upper()} at index {index}")
                per_time[str(index)] = value
                sample_counts[str(index)] = {"target": len(target), "student": student_count}
            rows.append({
                "seed": seed,
                metric: fmean(per_time.values()),
                f"per_time_{metric}": per_time,
                "sample_counts": sample_counts,
            })
        scores = [row[metric] for row in rows]
        if not scores or any(not math.isfinite(x) or x < 0 for x in scores):
            raise FloatingPointError(f"Invalid observed-validation direct {metric.upper()}")
        return fmean(scores), {
            "mean": fmean(scores),
            "std": pstdev(scores),
            "replicates": rows,
            "space": space,
            "selection_scope": "observed_validation",
            "validation_time_indices": indices,
        }
    finally:
        student.train(previous)


@torch.no_grad()
def validate_direct(student, data, protocol, device, *, teacher_targets=None):
    """Test-blind direct selection: observed_validation (t>0), teacher_ode_train, or Knot bank."""
    if protocol.get("selection_scope") == "teacher_ode_train":
        return _validate_teacher_ode_direct(student, teacher_targets, data, protocol, device)
    if dataset_tag(data) == "gom":
        return _gom_validate_direct(student, data, protocol, device)
    if dataset_tag(data) == "beijing" and protocol.get("selection") == "direct_w2":
        return _beijing_validate_direct(student, data, protocol, device)
    if protocol.get("profile") == "knot":
        lock_path = REPO_ROOT / "outputs/.evaluation_locks/direct-full.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return _validate_knot_direct(student, data, protocol, device)
    if protocol.get("selection_scope") != "observed_validation":
        raise ValueError("Held-out direct selection was removed; protocol must use observed_validation or teacher_ode_train")
    return _validate_observed_direct(student, data, protocol, device, order=1)


@torch.no_grad()
def _validate_knot_direct(student, data, protocol, device):
    bank = load_knot_bank(
        protocol["reference_bank_path"], protocol["reference_seed"],
        protocol["reference_count_per_time"], protocol["generator_source_sha256"])
    if (knot_bank_content_sha256(bank["marginals"], bank["physical_times"], bank["model_times"])
            != protocol["reference_bank_content_sha256"]):
        raise ValueError("Knot validation-bank content identity changed")
    transform, space = _metric_transform(data, protocol)
    previous = student.training
    student.eval()
    try:
        per_seed = []
        per_time = {index: [] for index in protocol["time_indices"]}
        for base_seed in protocol["seeds"]:
            records = []
            for index in protocol["time_indices"]:
                reference = torch.as_tensor(bank["marginals"][index], dtype=torch.float64)
                sample_seed = base_seed * 1000 + index
                predicted = _sample(student, len(reference), data.times[index],
                                    protocol["batch_size"], sample_seed, device)
                if predicted.shape != reference.shape:
                    raise FloatingPointError("Direct Knot PC sample shape differs from its reference bank")
                score = emd(transform(reference), transform(predicted))
                if not math.isfinite(score) or score < 0:
                    raise FloatingPointError(f"Invalid direct Knot W1 at time index {index}")
                records.append({"index": index, "seed": sample_seed, "w1": score,
                                "reference_count": len(reference), "sample_count": len(predicted)})
                per_time[index].append(score)
            per_seed.append({"base_seed": base_seed,
                             "mean_w1": fmean(row["w1"] for row in records),
                             "per_time": records})
        seed_means = [record["mean_w1"] for record in per_seed]
        if not seed_means or not all(math.isfinite(value) and value >= 0 for value in seed_means):
            raise FloatingPointError("Invalid direct Knot validation aggregate")
        return fmean(seed_means), {
            "mean": fmean(seed_means), "std": pstdev(seed_means),
            "replicates": per_seed,
            "per_time": [{"index": index, "mean_w1": fmean(values), "seed_w1": values}
                         for index, values in per_time.items()],
            "space": space,
        }
    finally:
        student.train(previous)


def _phase1_baseline(evaluation, protocol):
    path = evaluation.get("phase1_teacher_report")
    if not path:
        return None
    if sha256(path) != evaluation["phase1_teacher_report_sha256"]:
        raise ValueError("Phase-1 teacher report changed since Phase-2 preparation")
    report = json.loads(Path(path).read_text())
    metric = "w2" if protocol["selection"] == "direct_w2" else "w1"
    key = "teacher_ode_w2" if metric == "w2" else "teacher_ode_emd"
    scores = {str(i): report["by_time"][str(i)][key] for i in protocol["time_indices"]}
    if any(not math.isfinite(value) or value < 0 for value in scores.values()):
        raise ValueError("Phase-1 teacher report has invalid scores")
    return {metric: fmean(scores.values()), f"per_time_{metric}": scores,
            "phase1_report": str(Path(path).resolve()),
            "phase1_report_sha256": evaluation["phase1_teacher_report_sha256"]}


def _baseline(teacher, data, protocol, teacher_data_identity, evaluation, directory, device):
    if evaluation.get("phase1_teacher_pending_reason"):
        return None
    phase1 = _phase1_baseline(evaluation, protocol)
    if phase1 is not None:
        return phase1
    source, reference = _inputs(data, protocol)
    transform, _ = _metric_transform(data, protocol)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "teacher.pt"
    binding = {"teacher_data_identity": teacher_data_identity, "protocol": protocol,
               "definition": ("full initial marginal -> U3; exact unequal-population W1"
                              if protocol.get("teacher_source") == "full_initial_marginal" else
                              "full preceding observed marginal -> holdout; exact unequal-population W1")}
    if path.exists():
        cached = torch.load(path, map_location="cpu", weights_only=True)
        if (cached["binding"] != binding
                or tensor_identity(cached["points"]) != cached["points_sha256"]
                or identity({k: v for k, v in cached.items() if k not in ("points", "payload_identity")})
                   != cached["payload_identity"]):
            raise ValueError("Teacher baseline cache provenance differs; use a fresh batch")
        if (cached["points"].shape != source.shape or not torch.isfinite(cached["points"]).all()
                or not math.isfinite(cached["w1"]) or cached["w1"] < 0):
            raise ValueError("Invalid cached full teacher population")
    else:
        settings = {**evaluation, **protocol["teacher_solver"], "batch_size": protocol["batch_size"]}
        times = (data.times if protocol.get("teacher_source") == "full_initial_marginal"
                 else data.times[[protocol["source_index"], protocol["time_indices"][0]]]).to(
                     device=device, dtype=source.dtype)
        with evaluation_seed(REPORT_SEEDS[0], device):
            points = _rollout(teacher.velocity, source.to(device), times, settings)[
                protocol["time_indices"][0] if protocol.get("teacher_source") == "full_initial_marginal" else -1]
        if points.shape != source.shape or not torch.isfinite(points).all():
            raise FloatingPointError("Full teacher rollout returned invalid points")
        value = emd(transform(reference), transform(points))
        if not math.isfinite(value) or value < 0:
            raise FloatingPointError("Invalid full teacher W1")
        cached = {"binding": binding, "points": points, "points_sha256": tensor_identity(points), "w1": value}
        cached["payload_identity"] = identity({k: v for k, v in cached.items() if k != "points"})
        with atomic_path(path) as temporary:
            torch.save(cached, temporary)
    atomic_json(directory / "teacher.json", {
        "binding": binding, "w1": cached["w1"], "points_sha256": cached["points_sha256"],
        "checkpoint": str(path.resolve()), "cache_sha256": sha256(path),
    })
    return cached


@torch.no_grad()
def compare_full(student, teacher, data, protocol, teacher_data_identity, evaluation, device, output):
    """Serialize full OT globally; cache teacher, score all references and PC points."""
    if protocol.get("profile") == "knot":
        transform, space = _metric_transform(data, protocol)
        rows = []
        for seed in protocol["report_seeds"]:
            per_time = {}
            for index in protocol["time_indices"]:
                reference = data.marginals[index].flatten(1)
                predicted = _sample(student, len(reference), data.times[index],
                                    protocol["batch_size"], seed * 1000 + index, device)
                per_time[str(index)] = emd(transform(reference), transform(predicted))
            rows.append({"seed": seed, "w1": fmean(per_time.values()), "per_time_w1": per_time})
        scores = [row["w1"] for row in rows]
        test_bank = make_knot_bank(seed=2026, samples_per_time=240)
        test_rows = []
        for seed in protocol["report_seeds"]:
            per_time = {}
            for index in protocol["time_indices"]:
                reference = torch.as_tensor(test_bank["marginals"][index], dtype=torch.float64)
                predicted = _sample(student, len(reference), data.times[index],
                                    protocol["batch_size"], seed * 1000 + index + 500000, device)
                per_time[str(index)] = emd(transform(reference), transform(predicted))
            test_rows.append({"seed": seed, "w1": fmean(per_time.values()), "per_time_w1": per_time})
        test_scores = [row["w1"] for row in test_rows]
        return {"schema_version": 1, "student_selection": "direct_w1",
                "selection_protocol": protocol, "teacher_data_identity": teacher_data_identity,
                "method": protocol["method"], "space": space, "comparison_population_split": "all",
                "teacher": {"status": "pending_phase1_reevaluation",
                            "reason": evaluation.get(
                                "phase1_teacher_pending_reason",
                                "Independent analytic Knot benchmark evaluates teacher separately",
                            )},
                "student_direct": {"mean_w1": fmean(scores), "std_w1": pstdev(scores),
                                   "replicates": rows},
                "independent_test_bank": {
                    "seed": 2026,
                    "samples_per_time": 240,
                    "content_sha256": knot_bank_content_sha256(
                        test_bank["marginals"], test_bank["physical_times"], test_bank["model_times"]
                    ),
                    "mean_w1": fmean(test_scores),
                    "std_w1": pstdev(test_scores),
                    "replicates": test_rows,
                },
                "student_minus_teacher": None,
                "note": "Observed Knot seed-42 report plus independent seed-2026 test bank (240 pts/time); seed-2025 bank selects the checkpoint"}
    if protocol.get("profile") == "cell_tracking":
        return _cell_tracking_compare_full(student, teacher, data, protocol, teacher_data_identity,
                                           device, evaluation)
    if dataset_tag(data) == "gom":
        return _gom_compare_full(student, teacher, data, protocol, teacher_data_identity, evaluation, device, output)
    if dataset_tag(data) == "beijing" and protocol.get("selection") == "direct_w2":
        return _beijing_compare_full(student, teacher, data, protocol, teacher_data_identity, evaluation, device, output)
    lock_path = REPO_ROOT / "outputs/.evaluation_locks/direct-full.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    previous = student.training
    student.eval()
    try:
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            baseline = _baseline(teacher, data, protocol, teacher_data_identity, evaluation,
                                 evaluation["teacher_baseline_dir"], device)
            source, reference = _inputs(data, protocol)
            transform, space = _metric_transform(data, protocol)
            records = []
            for seed in protocol["report_seeds"]:
                predicted = _sample(student, len(source), data.times[protocol["time_indices"][0]],
                                    protocol["batch_size"], seed, device)
                if predicted.shape != source.shape:
                    raise FloatingPointError("Direct PC sampling dimension differs from source data")
                value = emd(transform(reference), transform(predicted))
                if not math.isfinite(value) or value < 0:
                    raise FloatingPointError("Invalid full direct PC W1")
                records.append({"seed": seed, "w1": value, "sample_count": len(predicted),
                                "reference_count": len(reference), "points_sha256": tensor_identity(predicted),
                                "student_minus_teacher": value - baseline["w1"] if baseline else None})
                with atomic_path(Path(output) / f"direct_samples_seed-{seed}.pt") as temporary:
                    torch.save(predicted, temporary)
            values = [r["w1"] for r in records]
            return {
                "schema_version": 1, "student_selection": "direct_w1", "selection_protocol": protocol,
                "method": protocol["method"], "space": space, "time_index": protocol["time_indices"][0],
                "teacher_data_identity": teacher_data_identity,
                "source_count": len(source), "reference_count": len(reference),
                "reference_sha256": protocol["reference_sha256"],
                "teacher": ({"w1": baseline["w1"], "sample_count": len(source),
                             "points_sha256": baseline.get("points_sha256"), "solver": protocol["teacher_solver"],
                             **({k: baseline[k] for k in ("phase1_report", "phase1_report_sha256")}
                                if "phase1_report" in baseline else {})} if baseline else
                            {"status": "pending_phase1_reevaluation",
                             "reason": evaluation["phase1_teacher_pending_reason"]}),
                "student_direct": {"mean_w1": fmean(values), "std_w1": pstdev(values), "replicates": records},
                "student_minus_teacher": fmean(values) - baseline["w1"] if baseline else None,
                "note": protocol["note"],
                "comparison": "full populations; student direct vs its own teacher ODE; no truncation",
                "preprocessing": data.normalization,
            }
    finally:
        student.train(previous)


# Gom direct selection retains its checkpoint-bound metric and source protocol.
GOM_HOLDOUTS = [1, 3, 5, 7]


def _gom_validation_protocol(data, teacher, training, evaluation):
    if (dataset_tag(data) != "gom" or data.dim != 2 or len(data.times) != 9
            or list(data.heldout_indices) != GOM_HOLDOUTS
            or list(data.observed_indices) != [0, 2, 4, 6, 8]
            or training.get("seed", 42) != 42
            or any(not math.isclose(float(t), i / 8, abs_tol=1e-7) for i, t in enumerate(data.times))
            or evaluation.get("metric_space") != "dataset"
            or evaluation.get("raw_coordinates_float64") is not True
            or evaluation.get("solver") != "euler_fixed"
            or evaluation.get("ode_substeps") != 100):
        raise ValueError("GoM direct tuning requires the saved seed-42 four-holdout raw-coordinate protocol")
    if teacher.metadata.get("method") == "mmfm":
        method, metric, source_indices, policy = "mmfm", "w2", {i: 0 for i in GOM_HOLDOUTS}, "full"
    elif (teacher.metadata.get("format") == "mfm_snapshots_v1"
          and teacher.metadata.get("snapshot_identity") == data.source_info.get("identity")):
        source_indices = ({i: 0 for i in GOM_HOLDOUTS} if evaluation.get("phase2_source_from_initial")
                          else {i: i - 1 for i in GOM_HOLDOUTS})
        method, metric, policy = "mfm", "w2", "full"
    else:
        raise ValueError("GoM direct tuning needs a checkpoint-bound MFM or MMFM teacher")
    if ((metric == "w2") != (training.get("selection_metric") == "direct_w2")
            or evaluation.get("transport_w2_population_policy") != policy
            or any(len(data.marginals[i]) != 111 for i in range(9))
            or training.get("direct_validation_samples") != 111
            or any(not len(data.train_marginals[i]) for i in data.observed_indices)
            or any(len(data.train_marginals[i]) for i in GOM_HOLDOUTS)):
        raise ValueError("GoM direct protocol differs from the teacher's metric, source or full populations")
    _, space = _metric_transform(data, evaluation)
    if space != "raw_feature_coordinates":
        raise ValueError("GoM metric must use raw feature coordinates")
    selection_scope = training.get("direct_selection_scope", "observed_validation")
    if selection_scope != "observed_validation":
        raise ValueError("direct_selection_scope must be observed_validation; heldout_legacy selection was removed")
    protocol = {"version": 1, "selection": f"direct_{metric}", "method": method,
            "selection_scope": selection_scope,
            "time_indices": GOM_HOLDOUTS, "source_indices": {str(k): v for k, v in source_indices.items()},
            "model_times": [float(t) for t in data.times],
            "physical_times": data.source_info.get("physical_times"),
            "time_transform": data.source_info.get("time_transform"),
            "metric_space": "dataset", "raw_coordinates_float64": True,
            "space": space, "population_policy": policy,
            "aggregation": "mean_over_four_holdouts", "samples": 111,
            "seeds": training.get("direct_validation_seeds", [1234, 1235, 1236]),
            "report_seeds": training.get("direct_report_seeds", [2026, 2027, 2028]),
            "batch_size": evaluation.get("batch_size", 128),
            "marginal_sha256": {str(i): tensor_identity(data.marginals[i].flatten(1)) for i in range(9)},
            "teacher_solver": {"solver": "euler_fixed", "ode_substeps": 100,
                               "max_nfe": evaluation.get("max_nfe", 50000)},
            "note": (
                "Observed-time validation rows select checkpoints (test-blind Method B); "
                "four GoM temporal holdouts are untouched during training and reported only in final evaluation"
            )}
    protocol.update(_observed_validation_protocol_fields(data))
    return protocol


def _gom_inputs(data, protocol):
    values = [x.flatten(1) for x in data.marginals]
    if any(tensor_identity(x) != protocol["marginal_sha256"][str(i)] for i, x in enumerate(values)):
        raise ValueError("GoM marginal identity changed")
    return values


@torch.no_grad()
def _gom_validate_direct(student, data, protocol, device):
    if protocol.get("selection_scope") != "observed_validation":
        raise ValueError("GoM held-out direct selection was removed; protocol must use observed_validation")
    return _validate_observed_direct(student, data, protocol, device, order=2)


def _gom_teacher_baseline(teacher, data, protocol, teacher_data_identity, evaluation, directory, device):
    phase1 = _phase1_baseline(evaluation, protocol)
    if phase1 is not None:
        return phase1
    values = _gom_inputs(data, protocol)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "teacher.pt"
    binding = {"teacher_data_identity": teacher_data_identity, "protocol": protocol}
    if path.exists():
        cached = torch.load(path, map_location="cpu", weights_only=True)
        if (cached.get("binding") != binding
                or cached.get("payload_identity") != identity({k: v for k, v in cached.items() if k != "payload_identity"})):
            raise ValueError("GoM teacher baseline cache differs; use a fresh batch")
    else:
        settings = {**evaluation, **protocol["teacher_solver"], "batch_size": protocol["batch_size"]}
        transform, _ = _metric_transform(data, protocol)
        metric, order = "w2", 2
        scores, point_hashes = {}, {}
        with evaluation_seed(2026, device):
            if all(protocol["source_indices"][str(i)] == 0 for i in GOM_HOLDOUTS):
                source = values[0]
                times = data.times.to(device=device, dtype=source.dtype)
                paths = _rollout(teacher.velocity, source.to(device), times, settings)
                predicted = {i: paths[i] for i in GOM_HOLDOUTS}
            else:
                predicted = {}
                for i in GOM_HOLDOUTS:
                    source = values[i - 1]
                    times = data.times[[i - 1, i]].to(device=device, dtype=source.dtype)
                    predicted[i] = _rollout(teacher.velocity, source.to(device), times, settings)[-1]
        for i in GOM_HOLDOUTS:
            scores[str(i)] = emd(transform(values[i]), transform(predicted[i]), order=order)
            point_hashes[str(i)] = tensor_identity(predicted[i])
        cached = {"binding": binding, f"per_time_{metric}": scores,
                  metric: fmean(scores.values()), "points_sha256": point_hashes}
        cached["payload_identity"] = identity(cached)
        with atomic_path(path) as temporary:
            torch.save(cached, temporary)
    atomic_json(directory / "teacher.json", {**cached, "cache_sha256": sha256(path)})
    return cached


@torch.no_grad()
def _gom_compare_full(student, teacher, data, protocol, teacher_data_identity, evaluation, device, output):
    lock_path = REPO_ROOT / "outputs/.evaluation_locks/direct-full.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    previous = student.training
    student.eval()
    try:
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            baseline = _gom_teacher_baseline(teacher, data, protocol, teacher_data_identity,
                                         evaluation, evaluation["teacher_baseline_dir"], device)
            values = _gom_inputs(data, protocol)
            transform, space = _metric_transform(data, protocol)
            metric, order = "w2", 2
            rows = []
            for seed in protocol["report_seeds"]:
                per_time = {}
                for i in GOM_HOLDOUTS:
                    predicted = _sample(student, 111, data.times[i], protocol["batch_size"], seed + i, device)
                    per_time[str(i)] = emd(transform(values[i]), transform(predicted), order=order)
                    with atomic_path(Path(output) / f"direct_samples_time-{i}_seed-{seed}.pt") as temporary:
                        torch.save(predicted, temporary)
                rows.append({"seed": seed, metric: fmean(per_time.values()), f"per_time_{metric}": per_time})
            scores = [r[metric] for r in rows]
            return {"schema_version": 1, "student_selection": f"direct_{metric}",
                    "selection_protocol": protocol, "method": protocol["method"],
                    "space": space, "time_indices": GOM_HOLDOUTS,
                    "teacher_data_identity": teacher_data_identity,
                    "teacher": {metric: baseline[metric], f"per_time_{metric}": baseline[f"per_time_{metric}"],
                                "solver": protocol["teacher_solver"],
                                **({k: baseline[k] for k in ("phase1_report", "phase1_report_sha256")}
                                   if "phase1_report" in baseline else {})},
                    "student_direct": {f"mean_{metric}": fmean(scores), f"std_{metric}": pstdev(scores),
                                       "replicates": rows},
                    "student_minus_teacher": fmean(scores) - baseline[metric],
                    "comparison": "four full GoM populations under each teacher's saved metric and source",
                    "note": protocol["note"], "preprocessing": data.normalization}
    finally:
        student.train(previous)


# Beijing direct selection retains its checkpoint-bound metric and source protocol.
BEIJING_HOLDOUTS = [2, 5, 8, 11]


def _beijing_validation_protocol(data, teacher, training, evaluation):
    if (dataset_tag(data) != "beijing" or data.dim != 1 or len(data.times) != 13
            or list(data.heldout_indices) != BEIJING_HOLDOUTS or list(data.observed_indices)
            != [i for i in range(13) if i not in BEIJING_HOLDOUTS]
            or training.get("seed", 42) != 42
            or not torch.allclose(data.times.double(), torch.linspace(0, 1, 13).double(), atol=1e-7)
            or evaluation.get("metric_space") != "dataset"
            or evaluation.get("raw_coordinates_float64") is not True
            or evaluation.get("transport_w2_population_policy") != "truncate"
            or evaluation.get("solver") not in ("euler_fixed", "dopri5")
            or (evaluation.get("solver") == "dopri5" and evaluation.get("tolerance") != 1e-5)
            or (evaluation.get("solver") == "euler_fixed" and evaluation.get("ode_substeps") != 100)):
        raise ValueError("Beijing direct W2 requires the saved 1D seed-42/four-holdout raw-coordinate protocol")
    if teacher.metadata.get("method") == "mmfm":
        method = "mmfm"
    elif (teacher.metadata.get("format") == "mfm_snapshots_v1"
          and teacher.metadata.get("snapshot_identity") == data.source_info.get("identity")):
        method = "mfm"
    else:
        raise ValueError("Beijing direct W2 needs a checkpoint-bound MFM or MMFM teacher")
    if any(not len(data.train_marginals[i]) for i in data.observed_indices):
        raise ValueError("Beijing observed training marginal is empty")
    if any(len(data.train_marginals[i]) for i in BEIJING_HOLDOUTS):
        raise ValueError("Beijing holdout entered student training")
    source = data.marginals[0].flatten(1)
    count = training.get("direct_validation_samples", 512)
    if not len(source) or any(len(data.marginals[i]) < count for i in BEIJING_HOLDOUTS):
        raise ValueError("Beijing direct W2 needs enough source and holdout points")
    _, space = _metric_transform(data, evaluation)
    if space != "raw_feature_coordinates":
        raise ValueError("Beijing direct W2 needs raw feature coordinates")
    selection_scope = training.get("direct_selection_scope", "observed_validation")
    if selection_scope != "observed_validation":
        raise ValueError("direct_selection_scope must be observed_validation; heldout_legacy selection was removed")
    protocol = {"version": 1, "selection": "direct_w2", "method": method,
            "selection_scope": selection_scope,
            "time_indices": BEIJING_HOLDOUTS, "source_index": 0,
            "model_times": [float(x) for x in data.times],
            "physical_times": data.source_info.get("physical_times"),
            "time_transform": data.source_info.get("time_transform"),
            "metric_space": "dataset", "raw_coordinates_float64": True,
            "space": space, "population_policy": "first min(reference_count, prediction_count) rows",
            "aggregation": "mean_over_four_holdouts", "samples": count,
            "seeds": training.get("direct_validation_seeds", [1234, 1235, 1236]),
            "report_seeds": training.get("direct_report_seeds", [2026, 2027, 2028]),
            "batch_size": evaluation.get("batch_size", 128),
            "source_sha256": tensor_identity(source),
            "reference_sha256": {str(i): tensor_identity(data.marginals[i].flatten(1)) for i in BEIJING_HOLDOUTS},
            "source_count": len(source),
            "reference_count": {str(i): len(data.marginals[i]) for i in BEIJING_HOLDOUTS},
            "teacher_solver": ({"solver": "euler_fixed", "ode_substeps": 100,
                                "max_nfe": evaluation.get("max_nfe", 50000)} if evaluation.get("solver") == "euler_fixed" else
                               {"solver": "dopri5", "tolerance": 1e-5,
                                "max_nfe": evaluation.get("max_nfe", 50000)}),
            "note": (
                "Observed-time validation rows select checkpoints (test-blind Method B); "
                "four Beijing temporal holdouts are untouched during training and reported only in final evaluation"
            )}
    protocol.update(_observed_validation_protocol_fields(data))
    return protocol


def _beijing_inputs(data, protocol):
    source = data.marginals[0].flatten(1)
    references = {i: data.marginals[i].flatten(1) for i in BEIJING_HOLDOUTS}
    if (tensor_identity(source) != protocol["source_sha256"]
            or any(tensor_identity(references[i]) != protocol["reference_sha256"][str(i)] for i in BEIJING_HOLDOUTS)):
        raise ValueError("Beijing source or holdout identity changed")
    return source, references


@torch.no_grad()
def _beijing_validate_direct(student, data, protocol, device):
    if protocol.get("selection_scope") != "observed_validation":
        raise ValueError("Beijing held-out direct selection was removed; protocol must use observed_validation")
    return _validate_observed_direct(student, data, protocol, device, order=2)


def _beijing_teacher_baseline(teacher, data, protocol, teacher_data_identity, evaluation, directory, device):
    phase1 = _phase1_baseline(evaluation, protocol)
    if phase1 is not None:
        return phase1
    source, references = _beijing_inputs(data, protocol)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "teacher.pt"
    binding = {"teacher_data_identity": teacher_data_identity, "protocol": protocol}
    if path.exists():
        cached = torch.load(path, map_location="cpu", weights_only=True)
        if (cached.get("binding") != binding
                or cached.get("payload_identity") != identity({k: v for k, v in cached.items() if k != "payload_identity"})):
            raise ValueError("Beijing teacher baseline cache differs; use a fresh batch")
    else:
        with evaluation_seed(2026, device):
            points = _rollout(teacher.velocity, source.to(device), data.times.to(device=device, dtype=source.dtype),
                              {**evaluation, **protocol["teacher_solver"], "batch_size": protocol["batch_size"]})
        transform, _ = _metric_transform(data, protocol)
        scores = {}
        for i in BEIJING_HOLDOUTS:
            n = min(len(references[i]), len(points[i]))
            scores[str(i)] = emd(transform(references[i][:n]), transform(points[i][:n]), order=2)
        cached = {"binding": binding, "per_time_w2": scores, "w2": fmean(scores.values()),
                  "points_sha256": {str(i): tensor_identity(points[i]) for i in BEIJING_HOLDOUTS}}
        cached["payload_identity"] = identity(cached)
        with atomic_path(path) as temporary:
            torch.save(cached, temporary)
    atomic_json(directory / "teacher.json", {**cached, "cache_sha256": sha256(path)})
    return cached


@torch.no_grad()
def _beijing_compare_full(student, teacher, data, protocol, teacher_data_identity, evaluation, device, output):
    lock_path = REPO_ROOT / "outputs/.evaluation_locks/direct-full.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    previous = student.training
    student.eval()
    try:
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            baseline = _beijing_teacher_baseline(teacher, data, protocol, teacher_data_identity,
                                         evaluation, evaluation["teacher_baseline_dir"], device)
            source, references = _beijing_inputs(data, protocol)
            transform, space = _metric_transform(data, protocol)
            rows = []
            for seed in protocol["report_seeds"]:
                by_time = {}
                for i in BEIJING_HOLDOUTS:
                    predicted = _sample(student, len(source), data.times[i], protocol["batch_size"], seed + i, device)
                    n = min(len(references[i]), len(predicted))
                    by_time[str(i)] = emd(transform(references[i][:n]), transform(predicted[:n]), order=2)
                    with atomic_path(Path(output) / f"direct_samples_time-{i}_seed-{seed}.pt") as temporary:
                        torch.save(predicted, temporary)
                rows.append({"seed": seed, "w2": fmean(by_time.values()), "per_time_w2": by_time})
            scores = [r["w2"] for r in rows]
            return {"schema_version": 1, "student_selection": "direct_w2", "selection_protocol": protocol,
                    "method": protocol["method"], "space": space, "time_indices": BEIJING_HOLDOUTS,
                    "teacher_data_identity": teacher_data_identity,
                    "teacher": {"w2": baseline["w2"], "per_time_w2": baseline["per_time_w2"],
                                "solver": protocol["teacher_solver"],
                                **({k: baseline[k] for k in ("phase1_report", "phase1_report_sha256")}
                                   if "phase1_report" in baseline else {})},
                    "student_direct": {"mean_w2": fmean(scores), "std_w2": pstdev(scores), "replicates": rows},
                    "student_minus_teacher": fmean(scores) - baseline["w2"],
                    "comparison": "four full Beijing holdouts, benchmark first-min-row W2 policy",
                    "note": protocol["note"], "preprocessing": data.normalization}
    finally:
        student.train(previous)
