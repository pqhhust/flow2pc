"""Metric distillation schema validation; does not load models or data."""
import math
from copy import deepcopy

def validate_combination(dataset_name, teacher_name, *, task="distill", context=None):
    from flow2pc.data.metric_registry import dataset_spec, resolve_factory

    if teacher_name not in ("mfm", "metric_flow", "mmfm"):
        raise ValueError(f"Unsupported MFM teacher: {teacher_name}")
    if teacher_name == "mmfm" and dataset_name not in ("arch", "sphere", "lidar", "mfm_snapshots"):
        raise ValueError("MMFM supports arch, sphere, lidar, and mfm_snapshots")
    spec = dataset_spec(dataset_name)
    if spec.pipeline != "metric":
        raise ValueError(
            f"Teacher {teacher_name} (metric) cannot use dataset "
            f"{dataset_name} ({spec.pipeline})"
        )
    if task != "distill":
        raise ValueError(
            "metric_flow distillation config validation only supports task='distill'"
        )
    if spec.validate:
        resolve_factory(spec.validate)(context or {})


def checkpoint_training_config(checkpoint, *, resume=False):
    """Normalize legacy metadata in memory; never rewrite checkpoint artifacts."""
    config = deepcopy(checkpoint["training_config"])
    training = config["training"]
    if "source_density_protocol" not in checkpoint:
        legacy_weights = [
            container["source_nll_weight"]
            for container in (checkpoint, training)
            if "source_nll_weight" in container
        ]
        if resume and any(float(weight) != 0.0 for weight in legacy_weights):
            raise ValueError("Cannot resume a legacy checkpoint with nonzero source NLL weight")
        training.pop("source_nll_weight", None)
    if resume and (training.get("objective", "velocity_mse") != "velocity_mse"
                   or training.get("observed_nll_weight", 0) != 0):
        raise ValueError("Cannot resume a retired all-time NLL training objective")
    return config


def validate_resume_training(checkpoint, training):
    previous = checkpoint_training_config(checkpoint, resume=True)["training"]
    defaults = {"batch_size": 128, "lr": 0.001, "seed": 42, "gradient_clip": 1.0,
                "validation_scope": "dataset", "validation_batches": 4,
                "validation_batch_size": 128, "source_initialization": "legacy",
                "objective": "velocity_mse",
                "query_sampler": "method_path", "query_ode_substeps": 16,
                "direct_validation_samples": 512,
                "direct_validation_seeds": [1234, 1235, 1236],
                "direct_report_seeds": [2026, 2027, 2028],
                "direct_validation_bank": None,
                "direct_validation_bank_seed": 2025,
                "direct_selection_scope": "observed_validation",
                "min_selection_step": 1,
                "early_validate_every": 250, "early_validate_until": 0,
                "validate_initial": False, "validate_every": 1000,
                "lr_schedule": "constant",
                "min_lr_ratio": 0.0}
    if previous.get("selection_metric", "velocity_mse") != training.get("selection_metric", "velocity_mse"):
        raise ValueError("Resume selection metric differs; use a fresh output directory")
    if ("source_nll_weight" in previous) != ("source_nll_weight" in training):
        raise ValueError("Resume training.source_nll_weight changed; use a fresh output directory")
    if "source_nll_weight" in training:
        if float(previous["source_nll_weight"]) != float(training["source_nll_weight"]):
            raise ValueError("Resume training.source_nll_weight changed; use a fresh output directory")
        if previous.get("source_nll_validation", True) != training.get("source_nll_validation", True):
            raise ValueError("Resume training.source_nll_validation changed; use a fresh output directory")
    for key, default in defaults.items():
        if previous.get(key, default) != training.get(key, default):
            raise ValueError(f"Resume training.{key} changed; use a fresh output directory")


def validate_config(config):
    """Validate configuration only; never open data, source models, or weights."""
    validate_combination(config.dataset["name"], config.teacher["name"])
    if config.task != "distill":
        raise ValueError("metric_flow supports pretrained-teacher distillation only")
    required = config.teacher.get("checkpoint_path")
    if config.teacher["name"] == "mmfm":
        if not required:
            raise ValueError("MMFM requires teacher.checkpoint")
        options = config.teacher.get("options", {})
        if set(options) - {"source_root", "checkpoint_sha256"}:
            raise ValueError("MMFM teacher options only support source_root and checkpoint_sha256")
        if "checkpoint_sha256" in options or config.training.get("selection_metric") in ("teacher_rollout", "student_ode_rollout", "direct_w1", "direct_w2"):
            expected = options.get("checkpoint_sha256")
            if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
                raise ValueError("MMFM teacher rollout selection requires a pinned checkpoint_sha256")
        if config.dataset.get("options"):
            raise ValueError("MMFM distill restores data options from its teacher checkpoint")
    elif not required or not config.teacher.get("options", {}).get("geopath_checkpoint"):
        raise ValueError(
            "metric_flow config must specify checkpoint_path and options.geopath_checkpoint"
        )
    compatibility = config.teacher.get("options", {}).get("source_compatibility")
    if config.teacher.get("options", {}).get("allow_revision_only_source_drift"):
        raise ValueError("Revision-only source compatibility is reserved for frozen-checkpoint reevaluation, not training")
    compatibility_seeds = {"gom_seed42_reviewed_v1": (42,), "st_fold2_reviewed_v1": (456,),
                           "st_fold1_seed42_reviewed_v1": (42,), "arch_seed42_legacy_v1": (42,),
                           "sphere_seed42_legacy_v1": (42,), "lidar_seed42_legacy_v1": (42,)}
    legacy_arch = config.teacher.get("options", {}).get("legacy_arch_compatibility")
    legacy_sphere = config.teacher.get("options", {}).get("legacy_sphere_compatibility")
    legacy_lidar = config.teacher.get("options", {}).get("legacy_lidar_compatibility")
    if compatibility is not None and (
        compatibility not in compatibility_seeds or config.teacher["name"] == "mmfm"
        or config.dataset["name"] != "mfm_snapshots"
        or config.training.get("seed", 42) not in compatibility_seeds.get(compatibility, ())
        or not config.dataset.get("data_dir") or not config.teacher.get("options", {}).get("repo_path")
    ):
        raise ValueError("Reviewed compatibility requires supported MFM snapshots, seed, data and source roots")
    if compatibility == "arch_seed42_legacy_v1":
        source_record = legacy_arch.get("source", {}) if isinstance(legacy_arch, dict) else {}
        expected_hashes = legacy_arch.get("checkpoint_sha256", {}) if isinstance(legacy_arch, dict) else {}
        expected_snapshot = legacy_arch.get("snapshot", {}) if isinstance(legacy_arch, dict) else {}
        flow_path = str(config.teacher["checkpoint_path"])
        geopath_path = str(config.teacher.get("options", {}).get("geopath_checkpoint", ""))
        source_path = str(config.teacher.get("options", {}).get("repo_path", ""))
        if (not isinstance(legacy_arch, dict)
                or legacy_arch.get("format") != "mfm_legacy_arch_checkpoint_v1"
                or legacy_arch.get("mode") != compatibility
                or not isinstance(source_record, dict)
                or not isinstance(expected_snapshot, dict)
                or not isinstance(expected_hashes, dict)
                or set(expected_hashes) != {"flow", "geopath"}
                or any(not isinstance(value, str) or len(value) != 64
                       or any(c not in "0123456789abcdef" for c in value)
                       for value in expected_hashes.values())
                or legacy_arch.get("flow_checkpoint") != flow_path
                or legacy_arch.get("geopath_checkpoint") != geopath_path
                or expected_snapshot.get("prepared_path") != str(config.dataset["data_dir"])
                or not expected_snapshot.get("snapshot_identity")
                or source_record.get("root") != source_path
                or source_record.get("historical_training_fingerprint") is not None
                or not legacy_arch.get("runtime_identity")):
            raise ValueError("Legacy Arch compatibility needs its pinned checkpoint, data and runtime record")
    elif legacy_arch is not None:
        raise ValueError("legacy_arch_compatibility requires source_compatibility=arch_seed42_legacy_v1")
    if compatibility == "sphere_seed42_legacy_v1":
        if (not isinstance(legacy_sphere, dict)
                or legacy_sphere.get("format") != "mfm_legacy_sphere_checkpoint_v1"
                or legacy_sphere.get("mode") != compatibility
                or legacy_sphere.get("flow_checkpoint") != str(config.teacher["checkpoint_path"])
                or legacy_sphere.get("geopath_checkpoint") != str(config.teacher["options"]["geopath_checkpoint"])
                or legacy_sphere.get("snapshot", {}).get("prepared_path") != str(config.dataset["data_dir"])
                or legacy_sphere.get("source", {}).get("root") != str(config.teacher["options"]["repo_path"])
                or not legacy_sphere.get("runtime_identity")):
            raise ValueError("Legacy Sphere compatibility needs its pinned checkpoint, data and runtime record")
    elif legacy_sphere is not None:
        raise ValueError("legacy_sphere_compatibility requires sphere_seed42_legacy_v1")
    if compatibility == "lidar_seed42_legacy_v1":
        if (not isinstance(legacy_lidar, dict)
                or legacy_lidar.get("format") != "mfm_legacy_lidar_checkpoint_v1"
                or legacy_lidar.get("mode") != compatibility
                or legacy_lidar.get("flow_checkpoint") != str(config.teacher["checkpoint_path"])
                or legacy_lidar.get("geopath_checkpoint") != str(config.teacher["options"]["geopath_checkpoint"])
                or legacy_lidar.get("snapshot", {}).get("prepared_path") != str(config.dataset["data_dir"])
                or legacy_lidar.get("source", {}).get("root") != str(config.teacher["options"]["repo_path"])
                or not legacy_lidar.get("runtime_files")):
            raise ValueError("Legacy LiDAR compatibility needs its pinned checkpoint, data and runtime record")
    elif legacy_lidar is not None:
        raise ValueError("legacy_lidar_compatibility requires lidar_seed42_legacy_v1")
    native = config.teacher.get("options", {}).get("native_single_cell_provenance")
    if native is not None and (
        not isinstance(native, dict) or native.get("format") != "mfm_native_single_cell_v1"
        or native.get("family") not in ("cite", "multi", "eb")
        or config.teacher["name"] == "mmfm" or config.dataset["name"] != native.get("family")
        or not config.dataset.get("data_dir") or not config.teacher.get("options", {}).get("repo_path")
        or compatibility is not None
    ):
        raise ValueError("Native single-cell provenance requires matching MFM, data family and explicit input paths")
    structure = config.student.get("pc_structure", "hclt")
    if structure not in ("hclt", "gaussian"):
        raise ValueError("MFM supports hclt and gaussian students")
    if config.student.get("topology", "learned") not in ("learned", "balanced"):
        raise ValueError("topology must be learned or balanced")
    allowed = {
        "teacher": {"name", "checkpoint_path", "options"},
        "dataset": {"name", "data_dir", "options"},
        "student": {
            "pc_structure",
            "num_latents",
            "num_components",
            "time_order",
            "time_embedding_dim",
            "time_frequency_scale",
            "topology",
            "topology_samples",
        },
        "training": {
            "steps",
            "batch_size",
            "lr",
            "seed",
            "device",
            "output_dir",
            "resume_checkpoint",
            "gradient_clip",
            "log_every",
            "validate_every",
            "early_validate_every", "early_validate_until", "validate_initial",
            "checkpoint_every",
            "validation_scope",
            "validation_batches",
            "validation_batch_size",
            "validation_population_metrics",
            "selection_metric",
            "rollout_protocol",
            "source_initialization",
            "objective",
            "source_nll_weight",
            "source_nll_validation",
            "query_sampler",
            "query_ode_substeps",
            "direct_validation_samples",
            "direct_validation_seeds",
            "direct_report_seeds",
            "direct_validation_bank",
            "direct_validation_bank_seed",
            "direct_selection_scope",
            "min_selection_step",
            "lr_schedule",
            "min_lr_ratio",
        },
        "evaluation": {
            "enabled",
            "samples",
            "batch_size",
            "projections",
            "ode_substeps",
            "seed",
            "decode_images",
            "vae_path",
            "metric_space",
            "source_split",
            "reference_split",
            "time_indices",
            "solver",
            "tolerance",
            "max_nfe",
            "rollout_origin",
            "transport_w2_population_policy",
            "raw_coordinates_float64",
            "paired_trajectory_from_initial",
            "teacher_baseline_dir",
            "phase1_teacher_report",
            "phase1_teacher_report_sha256",
            "phase1_teacher_pending_reason",
            "phase2_source_from_initial",
            "phase2_match_phase1_solver",
        },
        "wandb": {"mode", "project", "group", "run_name"},
    }
    for group, names in allowed.items():
        unknown = set(getattr(config, group)) - names
        if unknown:
            raise ValueError(f"Unknown metric {group} options: {sorted(unknown)}")
    counts = {
        "steps": 20000,
        "batch_size": 128,
        "log_every": 100,
        "validate_every": 1000,
        "checkpoint_every": 5000,
    }
    for key, default in counts.items():
        if int(config.training.get(key, default)) < 1:
            raise ValueError(f"{key} must be positive")
    for key, default, minimum in (("early_validate_every", 250, 1),
                                  ("early_validate_until", 0, 0)):
        value = config.training.get(key, default)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if type(config.training.get("validate_initial", False)) is not bool:
        raise ValueError("validate_initial must be boolean")
    if config.training.get("validation_scope", "dataset") not in ("dataset", "observed_rows", "heldout_times"):
        raise ValueError("Invalid validation_scope")
    if config.training.get("selection_metric", "velocity_mse") not in ("velocity_mse", "teacher_rollout", "student_ode_rollout", "direct_w1", "direct_w2"):
        raise ValueError("Invalid selection_metric")
    objective = config.training.get("objective", "velocity_mse")
    query_sampler = config.training.get("query_sampler", "method_path")
    if query_sampler not in ("method_path", "teacher_ode"):
        raise ValueError("query_sampler must be method_path or teacher_ode")
    substeps = config.training.get("query_ode_substeps", 16)
    if type(substeps) is not int or substeps < 1:
        raise ValueError("query_ode_substeps must be a positive integer")
    if query_sampler == "teacher_ode" and (
        objective != "velocity_mse" or config.training.get("selection_metric", "velocity_mse") != "velocity_mse"
        or config.training.get("validation_scope") != "observed_rows"
    ):
        raise ValueError("Teacher ODE queries require pure velocity MSE and observed-row velocity selection")
    if objective != "velocity_mse":
        raise ValueError("MFM/MMFM distillation supports velocity_mse only")
    if "source_nll_weight" in config.training:
        source_weight = config.training["source_nll_weight"]
        if (type(source_weight) not in (int, float)
                or not math.isfinite(source_weight) or source_weight < 0):
            raise ValueError("training.source_nll_weight must be finite and nonnegative")
        if query_sampler == "teacher_ode" and source_weight > 0:
            raise ValueError("Teacher ODE queries require pure velocity MSE and observed-row velocity selection")
    if "source_nll_validation" in config.training:
        if (type(config.training["source_nll_validation"]) is not bool
                or "source_nll_weight" not in config.training):
            raise ValueError("source_nll_validation must be boolean and requires source_nll_weight")
    direct = config.training.get("selection_metric") in ("direct_w1", "direct_w2")
    if direct:
        if (structure != "hclt"
                or config.training.get("seed", 42) != 42
                or config.training.get("validation_scope") != "observed_rows"
                or config.training.get("validation_population_metrics") is not False):
            raise ValueError("Direct selection requires HCLT, seed 42 and observed-row diagnostics without population rollouts")
        if config.training.get("direct_selection_scope", "observed_validation") != "observed_validation":
            raise ValueError("direct_selection_scope must be observed_validation; heldout_legacy selection was removed")
        if config.evaluation.get("metric_space") not in ("teacher", "dataset"):
            raise ValueError("Direct-W1 pilot requires its teacher's metric coordinate space")
        if (config.training.get("selection_metric") == "direct_w2"
                and (config.dataset["name"] != "mfm_snapshots"
                     or config.evaluation.get("metric_space") != "dataset"
                     or config.evaluation.get("transport_w2_population_policy") not in ("truncate", "full"))):
            raise ValueError("Direct-W2 selection requires snapshot data and an explicit W2 population policy")
        if (config.evaluation.get("enabled", True)
                and (not isinstance(config.evaluation.get("teacher_baseline_dir"), str)
                     or not config.evaluation["teacher_baseline_dir"])):
            raise ValueError("Full direct comparison requires evaluation.teacher_baseline_dir")
        count = config.training.get("direct_validation_samples", 512)
        if type(count) is not int or count < 1:
            raise ValueError("direct_validation_samples must be positive")
        for key, default in (("direct_validation_seeds", [1234, 1235, 1236]),
                             ("direct_report_seeds", [2026, 2027, 2028])):
            seeds = config.training.get(key, default)
            if (not isinstance(seeds, list) or len(seeds) != 3
                    or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
                    or len(set(seeds)) != 3):
                raise ValueError(f"{key} requires three distinct integer seeds")
        validation_seeds = config.training.get("direct_validation_seeds", [1234, 1235, 1236])
        report_seeds = config.training.get("direct_report_seeds", [2026, 2027, 2028])
        if set(validation_seeds) & set(report_seeds):
            raise ValueError("Direct validation and report seeds must be separate")
        if "direct_validation_bank" in config.training:
            if (not isinstance(config.training["direct_validation_bank"], str)
                    or not config.training["direct_validation_bank"]
                    or config.dataset["name"] != "mfm_snapshots"
                    or config.training.get("selection_metric") != "direct_w1"):
                raise ValueError("direct_validation_bank requires MFM snapshot direct_w1 selection")
            bank_seed = config.training.get("direct_validation_bank_seed", 2025)
            if type(bank_seed) is not int or not 0 <= bank_seed < 2**32:
                raise ValueError("direct_validation_bank_seed must be an integer in [0, 2**32)")
        elif "direct_validation_bank_seed" in config.training:
            raise ValueError("direct_validation_bank_seed requires direct_validation_bank")
    elif ("teacher_baseline_dir" in config.evaluation
          or any(key.startswith("direct_") for key in config.training)):
        raise ValueError("Direct-sampling settings require direct_w1 or direct_w2 selection")
    if "rollout_protocol" in config.training and (
        config.training["rollout_protocol"] != "cell_tracking_full_mask"
        or config.teacher["name"] == "mmfm"
        or config.dataset["name"] != "mfm_snapshots"
        or config.training.get("selection_metric") not in ("teacher_rollout", "student_ode_rollout")
    ):
        raise ValueError("rollout_protocol requires MFM snapshot teacher_rollout with cell_tracking_full_mask")
    if config.training.get("source_initialization", "legacy") not in ("legacy", "empirical"):
        raise ValueError("source_initialization must be legacy or empirical")
    for key in ("validation_batches", "validation_batch_size"):
        if key in config.training and (type(config.training[key]) is not int or config.training[key] < 1):
            raise ValueError(f"{key} must be a positive integer")
    if type(config.training.get("validation_population_metrics", True)) is not bool:
        raise ValueError("validation_population_metrics must be boolean")
    if config.evaluation.get("metric_space", "dataset") not in ("dataset", "raw", "teacher"):
        raise ValueError("Invalid metric_space")
    if config.evaluation.get("solver", "rk4") not in ("rk4", "rk4_global", "dopri5", "euler", "euler_fixed"):
        raise ValueError("Invalid evaluation solver")
    if config.evaluation.get("rollout_origin", "earliest") not in ("earliest", "preceding_observed"):
        raise ValueError("Invalid evaluation.rollout_origin")
    if config.evaluation.get("transport_w2_population_policy", "truncate") not in ("truncate", "full"):
        raise ValueError("Invalid evaluation.transport_w2_population_policy")
    if type(config.evaluation.get("raw_coordinates_float64", False)) is not bool:
        raise ValueError("evaluation.raw_coordinates_float64 must be boolean")
    if type(config.evaluation.get("paired_trajectory_from_initial", False)) is not bool:
        raise ValueError("evaluation.paired_trajectory_from_initial must be boolean")
    for key in ("source_split", "reference_split"):
        if config.evaluation.get(key, "all") not in ("all", "train", "validation", "test"):
            raise ValueError(f"Invalid evaluation.{key}")
    tolerance = float(config.evaluation.get("tolerance", 1e-5))
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("evaluation.tolerance must be finite and positive")
    indices = config.evaluation.get("time_indices")
    if indices is not None and (not isinstance(indices, list) or not indices
            or any(type(i) is not int or i < 0 for i in indices)
            or indices != sorted(set(indices))):
        raise ValueError("evaluation.time_indices must be sorted unique nonnegative integers")
    for key in ("enabled", "decode_images"):
        if key in config.evaluation and type(config.evaluation[key]) is not bool:
            raise ValueError(f"evaluation.{key} must be boolean")
    for key, default in (("lr", 0.001), ("gradient_clip", 1.0)):
        value = float(config.training.get(key, default))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
    total_steps = int(config.training.get("steps", 20000))
    min_sel_step = config.training.get("min_selection_step", 1)
    if type(min_sel_step) is not int or not 1 <= min_sel_step <= total_steps:
        raise ValueError("min_selection_step must be an integer in [1, steps]")
    lr_schedule = config.training.get("lr_schedule", "constant")
    if lr_schedule not in ("constant", "cosine"):
        raise ValueError("lr_schedule must be 'constant' or 'cosine'")
    min_lr_ratio = config.training.get("min_lr_ratio", 0.0)
    if (
        type(min_lr_ratio) not in (int, float)
        or not math.isfinite(min_lr_ratio)
        or not 0.0 <= float(min_lr_ratio) <= 1.0
    ):
        raise ValueError("min_lr_ratio must be a finite float in [0, 1]")
    if lr_schedule == "constant" and float(min_lr_ratio) != 0.0:
        raise ValueError("Nonzero min_lr_ratio requires lr_schedule='cosine'")
    for key, default in (("samples", 128), ("batch_size", 128), ("projections", 32), ("ode_substeps", 8), ("max_nfe", 20000)):
        value = config.evaluation.get(key, default)
        if type(value) is not int or value < (0 if key == "samples" else 1):
            raise ValueError(f"Invalid evaluation.{key}")
    for key, default in (
        ("num_latents", 64),
        ("num_components", 64),
        ("time_order", 4),
        ("topology_samples", 2048),
    ):
        if int(config.student.get(key, default)) < (
            2 if key in ("num_latents", "topology_samples") else 1
        ):
            raise ValueError(f"Invalid student.{key}")
    embedding = int(config.student.get("time_embedding_dim", 64))
    if embedding < 2 or embedding % 2:
        raise ValueError("time_embedding_dim must be positive and even")
    freq_scale = float(config.student.get("time_frequency_scale", 1.0))
    if freq_scale <= 0:
        raise ValueError("time_frequency_scale must be positive")
    if config.wandb.get("mode", "disabled") not in ("disabled", "offline", "online"):
        raise ValueError("wandb.mode must be disabled, offline, or online")
    if config.evaluation.get("decode_images") and config.dataset["name"] != "afhq":
        raise ValueError("decode_images requires the afhq dataset")
