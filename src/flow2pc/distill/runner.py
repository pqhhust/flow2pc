"""Frozen-teacher queries with shared student velocity-MSE training."""

import csv
from copy import deepcopy
import hashlib
import json
import math
import random
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from flow2pc.data.metric_registry import load_dataset
from flow2pc.data.restore import restore_dataset
from flow2pc.pretrain.models.alicfm.query_policy import resolve_sampler
from flow2pc.distill.sampling import sample_batch, sample_mfm_batch, sample_mmfm_batch, velocity_mse
from flow2pc.distill.objectives import (
    anchored_velocity_loss, combined_validation_loss, source_validation_cells,
    validate_source_density,
)
from flow2pc.distill.performance import StepTimer, population_diagnostic_indices
from flow2pc.distill.student import (
    build_optimizer,
    build_student,
    build_student_from_config,
    initialize_source,
    learn_topology,
    student_config,
)
from flow2pc.distill.validation import (
    prepare_validation,
    temporal_validation_contract,
    validate,
    validate_metric,
)
from flow2pc.utils.tracking import LocalLogger, log_population_metrics, metric_logger_config
from flow2pc.pretrain.models.mfm.checkpoint_adapter import load_teacher as load_mfm_teacher
from flow2pc.pretrain.runner import load_teacher
from flow2pc.utils.checkpoint import (
    atomic_json,
    atomic_path,
    identity,
    restore_best_checkpoint,
    sha256,
    verify_source_provenance,
)
from flow2pc.utils.experiment import ExperimentConfig
from flow2pc.utils.experiment_protocols import dataset_tag, validation_scope
from flow2pc.utils.seed import seed_everything
from flow2pc.utils.mfm_mmfm_config import validate_config, validate_resume_training
from flow2pc.utils.mfm_source import fingerprint
from flow2pc.utils.paths import MFM_LOCAL_ROOT, REPO_ROOT

NATIVE_SINGLE_CELL_FORMAT = "mfm_native_single_cell_v1"
NATIVE_SINGLE_CELL_RUNTIME_FILES = (
    "src/flow2pc/pretrain/models/mfm/checkpoint_adapter.py",
    "src/flow2pc/pretrain/models/mfm/base.py",
    "src/flow2pc/utils/mfm_source.py",
    "src/flow2pc/data/metric_common.py",
    "src/flow2pc/data/metric_base.py",
    "src/flow2pc/data/metric_registry.py",
    "src/flow2pc/distill/runner.py",
    "src/flow2pc/distill/objectives.py",
    "src/flow2pc/distill/mfm_mmfm_direct_sampling.py",
    "src/flow2pc/distill/rollout_validation.py",
    "src/flow2pc/distill/sampling.py",
    "src/flow2pc/distill/student.py",
    "src/flow2pc/evaluation/metric_flow.py",
    "src/flow2pc/evaluation/ode.py",
    "src/flow2pc/utils/mfm_mmfm_config.py",
    "src/flow2pc/utils/experiment_protocols.py",
    "src/flow2pc/pc/hclt_pc.py",
    "src/flow2pc/pc/gaussian_pc.py",
    "src/flow2pc/pc/metric_topology.py",
)
NATIVE_SINGLE_CELL_TRAINING_REVISION = "0bcb02154926819bb4f87dff10a6f7deba806cfa"
NATIVE_SINGLE_CELL_REFERENCE_FILES = (
    "src/flow2pc/pretrain/models/mfm/checkpoint_adapter.py",
    "src/flow2pc/pretrain/models/mfm/model.py",
    "src/flow2pc/utils/mfm_source.py",
    "src/flow2pc/pretrain/models/mfm/_source/mfm/networks/flow_networks/mlp.py",
    "src/flow2pc/pretrain/models/mfm/_source/mfm/networks/geopath_networks/mlp.py",
    "src/flow2pc/pretrain/models/mfm/_source/mfm/networks/mlp_base.py",
    "src/flow2pc/pretrain/models/mfm/_source/mfm/flow_matchers/ema.py",
)
NATIVE_SINGLE_CELL_REVIEWED_DRIFT = {
    "src/flow2pc/pretrain/models/mfm/adapter.py": (
        "252712005f82fc58c05341031066b0bc7b36eba5cdf407788f291f5d2f39a9c6",
        "a3a5c7fea63cc4158c123eb6902ff074901172e39df199eac405e2b5d0c81170"),
    "src/flow2pc/pretrain/models/mfm/base.py": (
        "5ab61b4ec0d2583577cdbc516a26b0ea303ae0d98c62c3c23e1d7ab180dc7908",
        "fa68f2820778b995061ea0e79c6fbf986c5ca94ee5e7593a26e68cf673325ea2"),
}


def audit_reference_source(revision, source):
    """Compare inference code with the recorded Git revision, not a dirty tree."""
    if revision != NATIVE_SINGLE_CELL_TRAINING_REVISION:
        raise ValueError("Native single-cell teacher has an unreviewed source revision")
    if Path(source).resolve() != MFM_LOCAL_ROOT.resolve():
        raise ValueError("Native single-cell checkpoints require the bundled MFM source")
    compared = {}
    for name in (*NATIVE_SINGLE_CELL_REFERENCE_FILES, *NATIVE_SINGLE_CELL_REVIEWED_DRIFT):
        result = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{revision}:{name}"],
                                capture_output=True, check=False)
        if result.returncode:
            raise ValueError(f"Cannot inspect historical MFM source: {name}")
        historical = hashlib.sha256(result.stdout).hexdigest()
        current = fingerprint(REPO_ROOT / name)
        if name in NATIVE_SINGLE_CELL_REVIEWED_DRIFT:
            verify_source_provenance(
                NATIVE_SINGLE_CELL_REVIEWED_DRIFT[name],
                (historical, current),
                f"Native single-cell adapter ({name})",
            )
        elif historical != current:
            verify_source_provenance(
                historical,
                current,
                f"Native single-cell inference source ({name})",
            )
        compared[name] = {"historical_git_sha256": historical, "current_sha256": current}
    return {"recorded_git_revision": revision, "files": compared,
            "limitation": "native checkpoints do not record source-file hashes; historical worktree state is unknown",
            "review": "adapter adds device/dtype validation; unconditional teacher wrapper uses current context API"}


def verify_native_single_cell_inputs(config, data_path, seed, provenance):
    """Check the recorded teacher pair and current source before model loading."""
    from flow2pc.pretrain.models.mfm.snapshots import source_identity

    required = {"format", "family", "dim", "seed", "heldout_index", "teacher_settings",
                "flow_sha256", "geopath_sha256", "data_path", "data_sha256",
                "historical_data_identity", "historical_source_identity",
                "teacher_source_revision", "reference_source_audit", "current_source"}
    if (not isinstance(provenance, dict) or required - provenance.keys()
            or provenance.get("format") != NATIVE_SINGLE_CELL_FORMAT
            or provenance.get("family") not in ("cite", "multi", "eb")):
        raise ValueError("Invalid native single-cell provenance")
    if (provenance["historical_data_identity"] != "unverified; original data hash not present in inspected run metadata"
            or provenance["historical_source_identity"] != "unverified; native checkpoint has no saved source-file hashes"):
        raise ValueError("Native single-cell provenance must disclose historical identity limits")
    if type(seed) is not int or seed != provenance.get("seed"):
        raise ValueError("Native single-cell teacher/student seed mismatch")
    if not config.get("repo_path") or not data_path:
        raise ValueError("Native single-cell configuration requires explicit source and data paths")
    source, data_path = Path(config["repo_path"]).resolve(), Path(data_path).resolve()
    verify_source_provenance(
        provenance.get("reference_source_audit"),
        audit_reference_source(provenance.get("teacher_source_revision"), source),
        "Native single-cell reference-source audit",
    )
    if str(data_path) != provenance.get("data_path") or fingerprint(data_path) != provenance.get("data_sha256"):
        raise ValueError("Native single-cell data file differs from the prepared configuration")
    flow, geo = Path(config["checkpoint_path"]).resolve(), Path(config["geopath_checkpoint"]).resolve()
    if flow.parent.name != "flow_model" or geo.parent.name != "geopath_model" or flow.parent.parent != geo.parent.parent:
        raise ValueError("Native flow and geopath must belong to the same teacher run")
    for name, path in (("flow", flow), ("geopath", geo)):
        if fingerprint(path) != provenance.get(f"{name}_sha256"):
            raise ValueError(f"Native single-cell {name} checkpoint checksum mismatch")
    expected_source = provenance["current_source"]
    if not isinstance(expected_source, dict) or {"files", "adapter_files", "revision", "runtime_files"} - expected_source.keys():
        raise ValueError("Incomplete native single-cell source provenance")
    runtime = expected_source.get("runtime_files", {})
    current_source = source_identity(source)
    recorded_source = {key: expected_source[key] for key in ("files", "adapter_files", "revision")}
    if current_source != recorded_source:
        same_files = (current_source["files"] == recorded_source["files"]
                      and current_source["adapter_files"] == recorded_source["adapter_files"])
        if not config.get("allow_revision_only_source_drift") or not same_files:
            verify_source_provenance(recorded_source, current_source, "Native single-cell source")
    if set(runtime) != set(NATIVE_SINGLE_CELL_RUNTIME_FILES):
        raise ValueError("Incomplete native single-cell runtime provenance")
    actual_runtime = {relative: fingerprint(REPO_ROOT / relative) for relative in runtime}
    verify_source_provenance(runtime, actual_runtime, "Native single-cell runtime")
    if current_source != recorded_source:
        return {"recorded_revision": recorded_source["revision"],
                "current_revision": current_source["revision"],
                "source_and_adapter_hashes_identical": (
                    current_source["files"] == recorded_source["files"]
                    and current_source["adapter_files"] == recorded_source["adapter_files"]
                )}
    return None


def verify_loaded_native_single_cell(teacher, data, provenance):
    """Check checkpoint hyperparameters and loaded populations against the run."""
    args = teacher.metadata["args"]
    for key, expected in (("data_type", "scrna"), ("data_name", provenance["family"]),
                          ("dim", provenance["dim"]), ("seed_current", provenance["seed"]),
                          ("t_exclude_current", provenance["heldout_index"])):
        if args.get(key) != expected:
            raise ValueError(f"Native single-cell checkpoint metadata mismatch: {key}")
    for key, expected in provenance["teacher_settings"].items():
        if args.get(key) != expected:
            raise ValueError(f"Native single-cell checkpoint setting mismatch: {key}")
    if data.heldout_indices != [provenance["heldout_index"]]:
        raise ValueError("Native single-cell loaded fold differs from teacher")
    labels = data.source_info.get("labels")
    expected_labels = ([2, 3, 4, 7] if provenance["family"] in ("cite", "multi") else
                       ["Day 00-03", "Day 06-09", "Day 12-15", "Day 18-21", "Day 24-27"])
    if labels != expected_labels:
        raise ValueError("Native single-cell time labels differ from the expected dataset")
    times = data.times.tolist()
    if len(times) != len(expected_labels) or any(
        not math.isclose(value, i / (len(times) - 1), rel_tol=0, abs_tol=1e-7)
        for i, value in enumerate(times)
    ):
        raise ValueError("Native single-cell model-time grid differs from teacher's ordinal grid")
    files = data.source_info.get("files", [])
    if len(files) != 1 or files[0]["sha256"] != provenance["data_sha256"]:
        raise ValueError("Native single-cell data changed while loading")
    teacher.metadata["native_single_cell_provenance"] = provenance
    data.source_info["native_single_cell_provenance"] = provenance


def prepare(config):
    source = config["teacher"]
    settings = config["distillation"]
    if config["student"]["name"] != "hclt":
        raise ValueError("This runner retains the real-data HCLT student")
    teacher = load_teacher(
        source["checkpoint"],
        settings.get("device", "cpu"),
        legacy_metadata=source.get("legacy_metadata"),
        generator_checkpoint=source.get("generator_checkpoint"),
    )
    dataset = restore_dataset(
        teacher.manifest["dataset"], teacher.preprocessing,
        data_root=source.get("data_root"),
    )
    method = teacher.manifest["method"]
    if source.get("name", method) != method:
        raise ValueError("Configured teacher name differs from the checkpoint method")
    if method == "otpfm":
        from flow2pc.distill.otpfm_sampling import OTPFMConditionalSampler

        saved_sampler = OTPFMConditionalSampler(
            teacher, dataset, settings["sampler"], source["checkpoint"]
        )
    elif method == "alicfm":
        saved_sampler = resolve_sampler(teacher.manifest, settings["sampler"])
    else:
        raise ValueError(f"Use the method-specific config for {method} distillation")
    return teacher, dataset, saved_sampler


def save(path, payload):
    with atomic_path(path) as temporary:
        torch.save(payload, temporary)


def _run_ali(config):
    from flow2pc.utils.gpu_budget import apply_worker_memory_limit

    memory_budget = apply_worker_memory_limit(config["distillation"].get("device", "cpu"))
    teacher, dataset, sampler = prepare(config)
    from flow2pc.evaluation.figures import validate_resources

    validate_resources(dataset, config.get("evaluation", {"enabled": False}))
    cfg = config["distillation"]
    device = next(teacher.parameters()).device
    source_weight = cfg.get("source_nll_weight", 0.0)
    monitor_source = "source_nll_weight" in cfg
    select_combined = cfg.get("checkpoint_selection", "velocity_mse") == "validation_objective"
    output = Path(config["output"]["dir"])
    if output.exists() and not cfg.get("resume", False):
        raise FileExistsError(
            "Output directory exists; use a fresh output.dir or distillation.resume: true"
        )
    if output.exists() and not (output / "checkpoints/last.pt").is_file():
        raise ValueError(
            "Partial output has no resume checkpoint; choose a fresh output directory"
        )
    seed_everything(config["seed"])
    from flow2pc.data.student_pools import training_dataset

    student_data, student_data_contract = training_dataset(dataset, cfg)
    pools = [
        student_data.get_marginal(i, "train").materialize()
        for i in range(len(dataset.metadata.model_times))
    ]
    validation_pools = [
        student_data.get_marginal(i, "val").materialize() for i in range(len(pools))
    ]
    clamp_derivative = dataset.metadata.name == "cell_tracking"
    binding = {
        "teacher_checkpoint": str(Path(config["teacher"]["checkpoint"]).resolve()),
        "teacher_sha256": sha256(config["teacher"]["checkpoint"]),
        "legacy_metadata_sha256": sha256(config["teacher"]["legacy_metadata"])
        if config["teacher"].get("legacy_metadata")
        else None,
        "generator_sha256": sha256(config["teacher"]["generator_checkpoint"])
        if config["teacher"].get("generator_checkpoint")
        else None,
        "legacy_provenance": teacher.manifest.get("legacy_provenance"),
        "dataset": dataset.contract(),
        "student": config["student"],
        "seed": config["seed"],
        "settings": {k: v for k, v in cfg.items() if k not in ("resume", "device")},
        "sampler": sampler if isinstance(sampler, str) else sampler.contract,
        "objective": ("teacher_velocity_MSE_plus_initial_NLL" if source_weight > 0
                      else "teacher_velocity_MSE_only"),
        "clamp_scale_derivative": clamp_derivative,
    }
    if student_data_contract is not None:
        binding["student_training_data"] = student_data_contract
    if monitor_source:
        binding["source_density_protocol"] = {
            "weight": source_weight, "normalization": "mean negative log probability per state coordinate",
            "coordinate_space": "saved teacher-input coordinates",
            "model_time": dataset.metadata.model_times[0], "training_split": "train",
            "validation_split": "val" if cfg.get("source_nll_validation", True) else None, "time_index": 0,
            "checkpoint_selection": ("validation velocity MSE + training weight * initial-time validation NLL"
                                     if select_combined else "unchanged dataset-specific validation velocity MSE"),
            "teacher_velocity_queries": "unchanged; independent source RNG stream",
        }
        if not cfg.get("source_nll_validation", True):
            binding["source_density_protocol"]["validation_note"] = (
                "Source-NLL validation explicitly disabled; no train/test fallback or new row split")
        if student_data_contract is not None:
            binding["source_density_protocol"]["population_contract"] = "student_training_data"
            binding["source_density_protocol"]["teacher_velocity_queries"] = (
                "unchanged sampler algorithm; explicit student_training_data marginal populations")
    temporal_validation = temporal_validation_contract(dataset, cfg)
    if temporal_validation is not None:
        # Do not compare a resumed row-validation best score with the new
        # temporal criterion. Runs without holdouts retain their old binding.
        binding["validation_protocol"] = temporal_validation
    last_path = output / "checkpoints/last.pt"
    previous = (
        torch.load(last_path, map_location="cpu", weights_only=True)
        if last_path.exists()
        else None
    )
    execution_metadata = (
        {"sampler_execution_sha256": sampler.contract["implementation_sha256"]}
        if teacher.manifest["method"] == "otpfm" else {}
    )
    if previous is not None:
        if previous["binding"].get("validation_protocol") != temporal_validation:
            raise ValueError(
                "Resume validation protocol changed; use a fresh output.dir "
                "rather than comparing scores from different validation protocols"
            )
        if previous["binding"] != binding:
            from flow2pc.distill.otpfm_compat import compatible_binding

            if (teacher.manifest["method"] != "otpfm"
                    or not compatible_binding(previous["binding"], binding)):
                raise ValueError("Resume teacher/data/model/training binding changed")
            # Preserve the original identity and its best.pt selection history.
            # Record the current execution source separately, without rewriting
            # old checkpoints or accepting changed data, alpha, coupling or loss.
            binding = previous["binding"]
        if previous.get("best_step") is not None:
            selected_path = output / "checkpoints/best.pt"
            if not selected_path.is_file():
                raise ValueError("Resume selected weights are missing: restore checkpoints/best.pt")
            selected = torch.load(selected_path, map_location="cpu", weights_only=True)
            if (selected.get("binding") != binding
                    or selected.get("step") != previous["best_step"]
                    or selected.get("best_selection_score") != previous["best_selection_score"]):
                raise ValueError("Resume best.pt does not match the saved selection history")
    parents = (
        previous["model_config"]["parents"]
        if previous
        else [-1]
        if dataset.dim == 1
        else [-1, 0]
        if dataset.dim == 2
        else learn_topology([pools[i] for i in dataset.observed])
    )
    student = build_student(
        parents, config["student"]["params"], clamp_derivative=clamp_derivative
    ).to(device)
    optimizer, scheduler = build_optimizer(student, cfg["lr"], cfg["steps"])
    rng = torch.Generator().manual_seed(config["seed"] + 1000)
    source_rng = torch.Generator().manual_seed(config["seed"] + 30000)
    source_validation = None
    best_source_nll = None
    best_velocity_selection = None
    if monitor_source:
        source_validation = source_validation_cells(pools[0], validation_pools[0], cfg, config["seed"])
    best, best_step, start = float("inf"), None, 1
    if previous:
        student.load_state_dict(previous["state_dict"], strict=True)
        optimizer.load_state_dict(previous["optimizer"])
        scheduler.load_state_dict(previous["scheduler"])
        rng.set_state(previous["rng"])
        if monitor_source:
            if "source_rng" not in previous:
                raise ValueError("Anchored resume checkpoint is missing its source RNG state")
            source_rng.set_state(previous["source_rng"])
            best_source_nll = previous.get("best_source_nll_per_dimension")
        if select_combined:
            best_velocity_selection = previous.get("best_velocity_selection_score")
            if previous.get("best_step") is not None and best_velocity_selection is None:
                raise ValueError("Density-selected checkpoint lacks its selected velocity component")
        torch.set_rng_state(previous["torch_rng"])
        if device.type == "cuda" and previous.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(previous["cuda_rng"], device)
        best, best_step, start = (
            previous["best_selection_score"],
            previous["best_step"],
            previous["step"] + 1,
        )
    else:
        initialize_source(
            student, pools[0], torch.Generator().manual_seed(config["seed"] + 20000)
        )
    groups, energy = prepare_validation(
        teacher, dataset, validation_pools, cfg, config["seed"] + 100000, sampler
    )
    output.mkdir(parents=True, exist_ok=True)
    if memory_budget is not None:
        atomic_json(output / "worker_memory_budget.json", memory_budget)
    if student_data_contract is not None:
        atomic_json(output / "student_training_data.json", student_data_contract)
    with atomic_path(output / "resolved_config.yaml") as temporary:
        temporary.write_text(yaml.safe_dump(config, sort_keys=False))
    model_config = {
        "name": "hclt",
        "parents": parents,
        **config["student"]["params"],
        "fourier_zero_center": False,
        "time_conditioning": "fourier",
        "clamp_scale_derivative": clamp_derivative,
    }
    atomic_json(
        output / "manifest.json",
        {
            "schema_version": 1,
            "artifact_type": "student",
            **binding,
            **execution_metadata,
            "model_config": model_config,
            "binding_sha256": identity(binding),
        },
    )
    atomic_json(output / "status.json", {"status": "running"})
    is_otpfm = teacher.manifest["method"] == "otpfm"
    diagnostic_view = teacher_diagnostic_cache = None
    if is_otpfm and cfg.get("validation_population_metrics", True):
        from flow2pc.evaluation.teacher_cache import FrozenTeacherDiagnosticCache

        teacher_diagnostic_cache = FrozenTeacherDiagnosticCache()
    logger = None
    try:
        logger = LocalLogger(output, config, append=previous is not None)
        if source_validation is not None and previous is None:
            initial_nll = validate_source_density(
                student, source_validation, dataset.metadata.model_times[0],
                cfg.get("validation_batch_size", 128))
            atomic_json(output / "source_density_initial.json", {
                "source_nll_per_dimension": initial_nll,
                "time_index": 0, "model_time": dataset.metadata.model_times[0],
                "source_split": "val", "cell_count": len(source_validation),
                "coordinate_space": "saved teacher-input coordinates", "step": 0,
            })
            logger.log({"train/step": 0, "validation/source_nll_per_dimension": initial_nll,
                        "validation/source_cell_count": len(source_validation)})
        elif monitor_source and previous is None:
            atomic_json(output / "source_density_initial.json", {
                "source_nll_per_dimension": None, "source_split": None,
                "time_index": 0, "model_time": dataset.metadata.model_times[0],
                "cell_count": 0, "step": 0,
                "reason": "Source-NLL validation explicitly disabled; no reserved source rows used",
            })

        def checkpoint(step):
            payload = {
                "state_dict": {
                    k: v.detach().cpu() for k, v in student.state_dict().items()
                },
                "binding": binding,
                **execution_metadata,
                "model_config": model_config,
                "step": step,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng": rng.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device)
                if device.type == "cuda"
                else None,
                "best_selection_score": best,
                "best_step": best_step,
            }
            if monitor_source:
                payload.update(source_rng=source_rng.get_state(),
                               best_source_nll_per_dimension=best_source_nll)
            if select_combined:
                payload.update(checkpoint_selection="validation_objective",
                               best_velocity_selection_score=best_velocity_selection)
            return payload

        # Allow an OOM on the first update to resume without abandoning this run.
        if previous is None:
            save(last_path, checkpoint(0))
        for step in range(start, cfg["steps"] + 1):
            validating = (step == 1 or step % cfg.get("validate_every", 1000) == 0
                          or step == cfg["steps"])
            timer = StepTimer(device, enabled=is_otpfm and (
                validating or step % cfg.get("log_every", 100) == 0
            ))
            student.train()
            batch = sample_batch(
                teacher, dataset, pools, cfg["batch_size"], rng, sampler,
                timer=timer if is_otpfm else None,
            )
            with timer.measure("student_update"):
                optimizer.zero_grad(set_to_none=True)
                source = (pools[0][torch.randint(len(pools[0]), (cfg["batch_size"],), generator=source_rng)]
                          if source_weight > 0 else None)
                density_time = dataset.metadata.model_times[0]
                loss, velocity_loss, source_nll = anchored_velocity_loss(
                    student, teacher, batch, weight=source_weight,
                    source=source, model_time=density_time)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite student distillation objective")
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(
                    student.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                scheduler.step()
            row = {
                "train/step": step,
                "train/gradient_norm_before_clip": float(grad),
                "train/learning_rate": optimizer.param_groups[0]["lr"],
            }
            if velocity_loss is not None:
                row["train/velocity_mse"] = float(velocity_loss.detach())
            if monitor_source:
                row["train/loss"] = float(loss.detach())
                row["train/source_nll_weight"] = source_weight
                if source_nll is not None:
                    row["train/source_nll_per_dimension"] = float(source_nll.detach())
                    row["train/weighted_source_nll"] = source_weight * float(source_nll.detach())
            if validating:
                with timer.measure("velocity_validation"):
                    scores = validate(
                        student, groups, energy, cfg.get("validation_batch_size", 128)
                    )
                if not all(torch.isfinite(torch.tensor(v)) for v in scores.values()):
                    raise FloatingPointError("Non-finite validation velocity error")
                row.update({"validation/" + k: v for k, v in scores.items()})
                source_score = None
                if source_validation is not None:
                    source_score = validate_source_density(
                        student, source_validation, dataset.metadata.model_times[0],
                        cfg.get("validation_batch_size", 128))
                    row["validation/source_nll_per_dimension"] = source_score
                    row["validation/source_cell_count"] = len(source_validation)
                selection_score = scores["selection_score"]
                if select_combined:
                    selection_score = combined_validation_loss(
                        selection_score, source_score, source_weight)
                    row["validation/velocity_selection_score"] = scores["selection_score"]
                    row["validation/combined_loss"] = selection_score
                    row["validation/selection_score"] = selection_score
                if selection_score < best:
                    best, best_step = selection_score, step
                    best_source_nll = source_score
                    best_velocity_selection = scores["selection_score"]
                    with timer.measure("checkpoint_io"):
                        save(output / "checkpoints/best.pt", checkpoint(step))
                if cfg.get("validation_population_metrics", True):
                    from flow2pc.evaluation.metric_flow import evaluate as population_evaluate, from_ali_dataset
                    with timer.measure("population_diagnostics"):
                        if is_otpfm:
                            if diagnostic_view is None:
                                diagnostic_view = from_ali_dataset(dataset)
                            view = diagnostic_view
                            indices = population_diagnostic_indices(view, cfg, config.get("evaluation", {}))
                        else:
                            view = from_ali_dataset(dataset)
                            scope = validation_scope(dataset, cfg)
                            indices = view.heldout_indices if scope == "heldout_times" else view.observed_indices
                        scope = validation_scope(dataset, cfg)
                        extra = {"teacher_cache": teacher_diagnostic_cache} if is_otpfm else {}
                        diagnostics = population_evaluate(student, teacher, view, {
                            "samples": cfg.get("validation_batch_size", 128),
                            "source_split": "all" if scope == "heldout_times" else "validation",
                            "reference_split": "validation", "time_indices": indices,
                            "metric_space": "dataset", "solver": "dopri5", "seed": 2026,
                        }, device, **extra)
                    if teacher_diagnostic_cache is not None:
                        row["timing/teacher_diagnostic_cache_hits"] = teacher_diagnostic_cache.hits
                        row["timing/teacher_diagnostic_cache_misses"] = teacher_diagnostic_cache.misses
                    diagnostics["checkpoint_step"] = step
                    log_population_metrics(logger, diagnostics, namespace="validation")
                print(
                    f"step={step} loss={float(loss.detach()):.6g} validation_score={selection_score:.6g}"
                    + (f" source_val_nll_per_dim={source_score:.6g}" if source_score is not None else ""),
                    flush=True,
                )
            if (
                step == 1
                or step % cfg.get("checkpoint_every", 1000) == 0
                or step == cfg["steps"]
                or "validation/selection_score" in row
            ):
                with timer.measure("checkpoint_io"):
                    save(last_path, checkpoint(step))
            row.update(timer.metrics())
            if timer.enabled:
                print(f"step={step} elapsed_seconds " + " ".join(
                    f"{name}={seconds:.4f}" for name, seconds in timer.seconds.items()
                ), flush=True)
            if (
                step == 1
                or step % cfg.get("log_every", 100) == 0
                or "validation/selection_score" in row
            ):
                logger.log(row)
        if config.get("evaluation", {}).get("enabled", False):
            from flow2pc.evaluation.runner import evaluate
            from flow2pc.evaluation.metric_flow import _numerical_failure

            selected = torch.load(
                output / "checkpoints/best.pt", map_location="cpu", weights_only=True
            )
            student.load_state_dict(selected["state_dict"], strict=True)
            if not config["evaluation"].get("direct_pc_only", False):
                reference = (
                    Path(config["teacher"]["checkpoint"]).resolve().parent.parent / "eval"
                )
                try:
                    evaluate(
                        teacher,
                        dataset,
                        config["evaluation"],
                        output / "eval",
                        student=student,
                        logger=logger,
                        checkpoint_step=selected["step"],
                        reference_dir=reference,
                    )
                except (FloatingPointError, RuntimeError, AssertionError) as error:
                    if not _numerical_failure(error):
                        raise
                    atomic_json(output / "eval/ode_error.json", {"error": str(error)})
                    logger.log({"eval/historical_ode_error": str(error)})
        if config.get("evaluation", {}).get("enabled", False):
            from flow2pc.evaluation.metric_flow import evaluate as population_evaluate, from_ali_dataset
            population_report = population_evaluate(student, teacher, from_ali_dataset(dataset), {
                "samples": config["evaluation"].get("metric_samples", 512) or max(len(pool) for pool in pools),
                "batch_size": config["evaluation"].get("batch_size", 64),
                "direct_pc_only": config["evaluation"].get("direct_pc_only", False),
                "metric_space": "dataset", "solver": config["evaluation"].get("solver", "dopri5"),
                "tolerance": config["evaluation"].get("tolerance", 1e-5),
                "max_nfe": config["evaluation"].get("max_nfe", 50000),
                "ode_substeps": max(1, math.ceil(config["evaluation"].get("ode_steps", 100) / (len(dataset.metadata.model_times) - 1))),
                "source_split": {"val": "validation"}.get(config["evaluation"].get("source_split"), config["evaluation"].get("source_split", "all")),
                "reference_split": {"val": "validation"}.get(config["evaluation"].get("reference_split"), config["evaluation"].get("reference_split", "all")),
                "time_indices": config["evaluation"].get("time_indices", list(range(len(dataset.metadata.model_times)))),
                "seed": config["evaluation"].get("seed", 2026),
                "student_selection": ("validation_velocity_MSE_plus_weighted_initial_NLL" if select_combined else
                                      "validation_velocity_MSE_only"),
            }, device, output / "eval/population")
            population_report["checkpoint_step"] = selected["step"]
            atomic_json(output / "eval/population/evaluation.json", population_report)
            # Historical rollout scores/overlays remain available; name the
            # shared benchmark explicitly instead of silently replacing them.
            metrics_path = output / "eval/metrics.json"
            direct_pc_only = config["evaluation"].get("direct_pc_only", False)
            if direct_pc_only:
                if metrics_path.is_file():
                    previous_metrics = json.loads(metrics_path.read_text())
                    if previous_metrics.get("evaluation_mode") != "direct_pc_only":
                        atomic_json(output / "eval/historical_ode_metrics.json", previous_metrics)
                atomic_json(metrics_path, {
                    "checkpoint_step": selected["step"], "evaluation_mode": "direct_pc_only",
                    "population_diagnostics": "population/evaluation.json",
                    **{key: value for key, value in population_report.items()
                       if key.startswith("direct_pc_")},
                })
            elif metrics_path.is_file():
                metrics = json.loads(metrics_path.read_text())
                metrics["population_diagnostics"] = "population/evaluation.json"
                atomic_json(metrics_path, metrics)
            log_population_metrics(logger, population_report, output=output / "eval/population")
            existing_media = output / "eval/media.json"
            media = json.loads(existing_media.read_text()) if existing_media.is_file() and not direct_pc_only else {}
            prefix = "direct_pc_" if direct_pc_only else "pc_ode_"
            media.update({prefix + key: value for key, value in
                          json.loads((output / "eval/population/media.json").read_text()).items()})
            atomic_json(existing_media, media)
        if teacher.training or any(p.requires_grad for p in teacher.parameters()):
            raise RuntimeError("Frozen teacher contract was changed")
        if logger.run is not None:
            import wandb

            artifact = wandb.Artifact(
                f"{dataset.metadata.name}-hclt-student", type="model"
            )
            for name in (
                "checkpoints/best.pt",
                "checkpoints/last.pt",
                "manifest.json",
                "resolved_config.yaml",
            ):
                artifact.add_file(str(output / name))
            logger.run.log_artifact(artifact)
        logger.close()
        logger = None
        atomic_json(
            output / "status.json",
            {
                "status": "complete",
                "steps": cfg["steps"],
                "best_selection_score": best,
                "best_step": best_step,
                **({"best_source_nll_per_dimension": best_source_nll,
                    "source_nll_weight": source_weight} if monitor_source else {}),
                **({"checkpoint_selection": "validation_objective",
                    "best_velocity_selection_score": best_velocity_selection} if select_combined else {}),
            },
        )
    except BaseException as error:
        atomic_json(output / "status.json", {"status": "failed", "error": str(error)})
        if logger is not None:
            logger.close(failed=True)
        raise
    return output / "checkpoints/best.pt"


METRIC_FIELDS = ["step", "loss", "velocity_mse", "gradient_norm", "validation_loss"]
DIRECT_FIELDS = [
    "step", "loss", "velocity_mse",
    "gradient_norm", "validation_loss", "validation_velocity_mse", "selection_score",
]
SOURCE_NLL_METRIC_FIELDS = [
    "step", "loss", "velocity_mse", "source_nll_per_dimension", "weighted_source_nll",
    "gradient_norm", "validation_loss", "validation_source_nll_per_dimension",
]
SOURCE_NLL_DIRECT_FIELDS = [
    "step", "loss", "velocity_mse", "source_nll_per_dimension", "weighted_source_nll",
    "gradient_norm", "validation_loss", "validation_velocity_mse",
    "validation_source_nll_per_dimension", "selection_score",
]


def metrics_path(output, fields=None):
    """Preserve legacy CSVs and append only to the requested matching schema."""
    fields = METRIC_FIELDS if fields is None else fields
    path = output / "metrics.csv"
    if path.exists() and path.stat().st_size:
        with path.open(newline="") as stream:
            header = next(csv.reader(stream))
        if "source_nll_per_dimension" in header and header != fields:
            path = output / "metrics_velocity.csv"
    if path.exists() and path.stat().st_size:
        with path.open(newline="") as stream:
            if next(csv.reader(stream)) != fields:
                raise ValueError(f"Incompatible metrics header: {path}")
    return path


def _json(value):
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, (Path, torch.device)):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "__dict__"):
        return _json(vars(value))
    return value


def _checkout_runtime_identity():
    """Bind new jobs to shared execution code; never rewrite old identities."""
    from flow2pc.utils.paths import REPO_ROOT

    names = (
        "main.py", "src/flow2pc/distill/runner.py",
        "src/flow2pc/distill/sampling.py", "src/flow2pc/distill/student.py",
        "src/flow2pc/distill/rollout_validation.py",
        "src/flow2pc/distill/objectives.py", "src/flow2pc/distill/mfm_mmfm_direct_sampling.py",
        "src/flow2pc/evaluation/metric_flow.py", "src/flow2pc/evaluation/mfm_datasets.py",
        "src/flow2pc/utils/mfm_mmfm_config.py", "src/flow2pc/pc/hclt_pc.py",
        "src/flow2pc/pc/gaussian_pc.py", "scripts/mmfm/distill_main_results.py",
        "scripts/mfm/distill_main_results.py",
    )
    return {name: sha256(REPO_ROOT / name) for name in names}


def _identity(teacher, data):
    if teacher.metadata.get("method") == "mmfm":
        return {
            "method": "mmfm", "flow": teacher.metadata["flow_sha256"],
            "data": data.source_info["snapshots_sha256"], "split": data.split_indices,
            "normalization": data.normalization, "heldout": data.heldout_indices,
            "times": data.times.tolist(), "matcher": teacher.metadata["matcher"],
            "query_protocol": teacher.metadata["query_protocol"],
            "checkout_runtime_sha256": _checkout_runtime_identity(),
        }
    result = {
        "flow": teacher.metadata["flow_sha256"],
        "geopath": teacher.metadata["geopath_sha256"],
        "data": data.source_info["snapshots_sha256"],
        "split": data.split_indices,
        "normalization": data.normalization,
        "heldout": data.heldout_indices,
    }
    if "source_compatibility" in teacher.metadata:
        result["source_compatibility"] = teacher.metadata["source_compatibility"]
    if (data.source_info.get("profile") == "cell_tracking"
            or teacher.metadata.get("source_compatibility", {}).get("mode") in (
                "st_fold1_seed42_reviewed_v1", "st_fold2_reviewed_v1", "arch_seed42_legacy_v1",
                "sphere_seed42_legacy_v1", "lidar_seed42_legacy_v1")):
        result["checkout_runtime_sha256"] = _checkout_runtime_identity()
    if "native_single_cell_provenance" in teacher.metadata:
        result["native_single_cell_provenance"] = teacher.metadata["native_single_cell_provenance"]
        result["model_times"] = data.times.tolist()
    return result


def scientific_identity(value):
    """Retain teacher/data/split/normalization/protocol fields; strip volatile Python-code hashes."""
    value = deepcopy(value)
    value.pop("checkout_runtime_sha256", None)
    native = value.get("native_single_cell_provenance")
    if isinstance(native, dict):
        current = native.get("current_source")
        if isinstance(current, dict):
            current.pop("runtime_files", None)
            current.pop("revision", None)
            current.pop("files", None)
            current.pop("adapter_files", None)
        native.pop("reference_source_audit", None)

    def without_runtime(record):
        if isinstance(record, dict):
            return {
                key: without_runtime(item)
                for key, item in record.items()
                if key not in (
                    "runtime_files", "runtime_identity", "revision",
                    "compatibility_loader_sha256", "source_provenance_audit",
                )
            }
        if isinstance(record, list):
            return [without_runtime(item) for item in record]
        return record

    if "source_compatibility" in value:
        value["source_compatibility"] = without_runtime(value["source_compatibility"])
    return value


def verify_student_identity(saved_identity, current_identity, label="Student checkpoint", *, strict=None):
    """Strictly verify teacher/data/split identity; warn by default on Python-file hash drift."""
    if not isinstance(saved_identity, dict) or scientific_identity(saved_identity) != scientific_identity(current_identity):
        raise ValueError(f"{label} teacher, data, normalization, or split differs")
    return verify_source_provenance(
        saved_identity, current_identity, f"{label} runtime source", strict=strict,
    )


def _load_snapshot_with_revision_audit(options, device):
    """Load a bound snapshot if only its Git revision changed, retaining all file hashes."""
    from flow2pc.pretrain.models.mfm import snapshots
    from flow2pc.pretrain.models.mfm.adapter import MetricPathSampler, MetricVelocity
    from flow2pc.pretrain.models.mfm.base import LoadedTeacher
    from flow2pc.pretrain.models.mfm.model import network_from_checkpoint

    flow_path = snapshots.path(options["checkpoint_path"])
    geo_path = snapshots.path(options["geopath_checkpoint"])
    pair = json.loads((flow_path.parent.parent / "teacher_pair.json").read_text())
    binding = pair["binding"]
    if binding.get("format") != snapshots.FORMAT or snapshots.digest(binding) != pair["binding_identity"]:
        raise ValueError("Invalid MFM checkpoint pair manifest")
    payloads = {}
    for role, path in (("flow", flow_path), ("geopath", geo_path)):
        if snapshots.fingerprint(path) != pair["files"][role]["sha256"]:
            raise ValueError(f"MFM {role} checkpoint pair checksum mismatch")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("binding") != binding or payload.get("role") != role:
            raise ValueError(f"MFM {role} checkpoint pair binding mismatch")
        payloads[role] = payload
    source = snapshots.path(options["repo_path"])
    current, recorded = snapshots.source_identity(source), binding["source"]
    source_audit = verify_source_provenance(
        {"files": recorded.get("files"), "adapter_files": recorded.get("adapter_files")},
        {"files": current.get("files"), "adapter_files": current.get("adapter_files")},
        "MFM source or adapter files",
    )
    args = binding["args"]
    flow = network_from_checkpoint(payloads["flow"], args, repo_path=source).to(device)
    geo = network_from_checkpoint(payloads["geopath"], args, geopath=True, repo_path=source).to(device)
    model = MetricVelocity(flow, (args["dim"],)).eval().requires_grad_(False)
    metadata = {**binding, "repo_path": str(source), "sample_shape": [args["dim"]],
                "flow_sha256": snapshots.fingerprint(flow_path),
                "geopath_sha256": snapshots.fingerprint(geo_path),
                "source_provenance_audit": source_audit}
    if current != recorded:
        metadata["revision_only_source_drift"] = {
            "recorded_revision": recorded["revision"], "current_revision": current["revision"],
            "source_and_adapter_hashes_identical": source_audit["status"] == "matched"}
    return LoadedTeacher(model, metadata, path_sampler=MetricPathSampler(
        geo, sigma=args["sigma"], ot_method=args["optimal_transport_method"]))


def metric_validation_due(step, total, training):
    """Opt-in dense early validation without changing the historical default."""
    interval = (training.get("early_validate_every", 250)
                if step <= training.get("early_validate_until", 0)
                else training.get("validate_every", 1000))
    return step == 1 or step == total or step % int(interval) == 0


def _rng():
    return {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng(state):
    torch.set_rng_state(state["torch"].cpu())
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def load_resources(config, device):
    """Load explicitly supplied teacher files, then its matching data coordinates."""
    if config.teacher["name"] == "mmfm":
        from flow2pc.pretrain.models.mmfm.adapter import load_teacher, load_teacher_data

        expected = config.teacher.get("options", {}).get("checkpoint_sha256")
        if expected and sha256(config.teacher["checkpoint_path"]) != expected:
            raise ValueError("MMFM teacher checkpoint changed since configuration preparation")
        teacher = load_teacher({**config.teacher.get("options", {}),
                                "checkpoint_path": config.teacher["checkpoint_path"],
                                "dataset": config.dataset["name"]}, device)
        return teacher, load_teacher_data(teacher, config.dataset)
    training = config.training
    seed = int(training.get("seed", 42))
    teacher_options = {
        **config.teacher.get("options", {}),
        "name": config.teacher["name"],
        "checkpoint_path": config.teacher["checkpoint_path"],
        "dataset": config.dataset["name"],
    }
    compatibility = teacher_options.pop("source_compatibility", None)
    legacy_arch_compatibility = teacher_options.pop("legacy_arch_compatibility", None)
    legacy_sphere_compatibility = teacher_options.pop("legacy_sphere_compatibility", None)
    legacy_lidar_compatibility = teacher_options.pop("legacy_lidar_compatibility", None)
    native_provenance = teacher_options.pop("native_single_cell_provenance", None)
    phase2_legacy_runtime_review = teacher_options.pop("phase2_legacy_runtime_review", None)
    if compatibility and native_provenance:
        raise ValueError("Cannot combine snapshot and native teacher provenance modes")
    if legacy_arch_compatibility is not None and compatibility != "arch_seed42_legacy_v1":
        raise ValueError("Legacy Arch checkpoint metadata requires arch_seed42_legacy_v1 compatibility")
    if legacy_sphere_compatibility is not None and compatibility != "sphere_seed42_legacy_v1":
        raise ValueError("Legacy Sphere checkpoint metadata requires sphere_seed42_legacy_v1 compatibility")
    if legacy_lidar_compatibility is not None and compatibility != "lidar_seed42_legacy_v1":
        raise ValueError("Legacy LiDAR checkpoint metadata requires lidar_seed42_legacy_v1 compatibility")
    native_source_drift = None
    if native_provenance is not None:
        if config.dataset["name"] != native_provenance.get("family"):
            raise ValueError("Native single-cell data family differs from teacher provenance")
        native_source_drift = verify_native_single_cell_inputs(
            teacher_options, config.dataset.get("data_dir"), seed, native_provenance)
    if compatibility:
        if config.dataset["name"] != "mfm_snapshots":
            raise ValueError("Unsupported MFM source compatibility mode or dataset")
        if compatibility == "arch_seed42_legacy_v1":
            if legacy_arch_compatibility is None:
                raise ValueError("Legacy Arch compatibility record is missing")
            from flow2pc.pretrain.models.mfm.legacy_compat import arch as compat_loader

            teacher = compat_loader.load_teacher(teacher_options, config.dataset.get("data_dir"),
                                                 legacy_arch_compatibility, device)
        elif compatibility == "sphere_seed42_legacy_v1":
            if legacy_sphere_compatibility is None:
                raise ValueError("Legacy Sphere compatibility record is missing")
            from flow2pc.pretrain.models.mfm.legacy_compat import sphere as compat_loader

            teacher = compat_loader.load_teacher(teacher_options, config.dataset.get("data_dir"),
                                                 legacy_sphere_compatibility, device)
        elif compatibility == "lidar_seed42_legacy_v1":
            if legacy_lidar_compatibility is None:
                raise ValueError("Legacy LiDAR compatibility record is missing")
            from flow2pc.pretrain.models.mfm.legacy_compat import lidar as compat_loader

            teacher = compat_loader.load_teacher(teacher_options, config.dataset.get("data_dir"),
                                                 legacy_lidar_compatibility, device)
        elif compatibility in ("gom_seed42_reviewed_v1", "st_fold2_reviewed_v1", "st_fold1_seed42_reviewed_v1"):
            from flow2pc.pretrain.models.mfm.legacy_compat import REVIEWED_MODES

            teacher = REVIEWED_MODES[compatibility].load_teacher(teacher_options, config.dataset.get("data_dir"), device)
        else:
            raise ValueError("Unsupported MFM source compatibility mode")
    else:
        if (teacher_options.get("allow_revision_only_source_drift")
                and config.dataset["name"] == "mfm_snapshots"):
            teacher = _load_snapshot_with_revision_audit(teacher_options, device)
        else:
            teacher = load_mfm_teacher(teacher_options, device)
    data_options = {
        **config.dataset.get("options", {}),
        "name": config.dataset["name"],
        "batch_size": int(training.get("batch_size", 128)),
        "seed": seed,
    }
    if config.dataset.get("data_dir") is not None:
        data_options["data_dir"] = config.dataset["data_dir"]
    data = load_dataset(data_options, {"teacher_metadata": teacher.metadata})
    if native_provenance is not None:
        verify_loaded_native_single_cell(teacher, data, native_provenance)
        if native_source_drift:
            teacher.metadata["revision_only_source_drift"] = native_source_drift
    if phase2_legacy_runtime_review:
        teacher.metadata["phase2_legacy_runtime_review"] = phase2_legacy_runtime_review
    return teacher, data


def load_reevaluation_resources(config, device, saved_identity):
    """Restore a frozen Phase-1 teacher despite audited execution-code drift.

    This path is only for checkpoint evaluation. Training and resume continue to
    use load_resources and their original strict runtime identity checks.
    """
    from dataclasses import replace
    from flow2pc.pretrain.models.mfm.snapshots import source_identity

    if config.teacher["name"] == "mmfm":
        teacher, data = load_resources(config, device)
        audit = {"mode": "phase1_checkpoint_reevaluation", "teacher_source": "strict_mmfm_loader"}
        recorded_runtime = {}
    else:
        options = deepcopy(config.teacher.get("options", {}))
        source = options.get("repo_path")
        if not source:
            raise ValueError("Phase-1 MFM reevaluation requires a recorded source path")
        current_source = source_identity(source)
        audit = {"mode": "phase1_checkpoint_reevaluation",
                 "teacher_source": "source_and_adapter_hashes_checked",
                 "recorded_revision": None, "current_revision": current_source["revision"]}
        recorded_runtime = {}
        native = options.get("native_single_cell_provenance")
        legacy_keys = ("legacy_arch_compatibility", "legacy_sphere_compatibility",
                       "legacy_lidar_compatibility")
        legacy = next((key for key in legacy_keys if key in options), None)
        if native is not None:
            recorded = native["current_source"]
            verify_source_provenance(
                {"files": recorded.get("files"), "adapter_files": recorded.get("adapter_files")},
                {"files": current_source["files"], "adapter_files": current_source["adapter_files"]},
                "MFM source/adapter files",
            )
            audit["recorded_revision"] = recorded["revision"]
            recorded_runtime = recorded.get("runtime_files", {})
            updated = deepcopy(native)
            updated["current_source"] = {**current_source, "runtime_files": {
                name: fingerprint(REPO_ROOT / name)
                for name in NATIVE_SINGLE_CELL_RUNTIME_FILES}}
            options["native_single_cell_provenance"] = updated
        elif legacy is not None:
            recorded = options[legacy]
            historical_source = recorded["source"]["runtime_identity"]
            verify_source_provenance(
                {"files": historical_source.get("files"), "adapter_files": historical_source.get("adapter_files")},
                {"files": current_source["files"], "adapter_files": current_source["adapter_files"]},
                "MFM source/adapter files",
            )
            audit["recorded_revision"] = historical_source["revision"]
            recorded_runtime = recorded.get("runtime_files",
                                            recorded.get("runtime_identity", {}).get("runtime_files", {}))
            from flow2pc.pretrain.models.mfm.legacy_compat import LEGACY_PROFILES

            legacy_name = legacy.removeprefix("legacy_").removesuffix("_compatibility")
            inspect = LEGACY_PROFILES[legacy_name].inspect
            current = inspect(config.teacher["checkpoint_path"], options["geopath_checkpoint"],
                              config.dataset.get("data_dir"), source)
            def stable(value):
                if isinstance(value, dict):
                    return {key: stable(item) for key, item in value.items()
                            if key not in ("revision", "runtime_identity", "runtime_files",
                                           "compatibility_loader_sha256")}
                if isinstance(value, list):
                    return [stable(item) for item in value]
                return value
            if stable(recorded) != stable(current):
                raise ValueError("MFM checkpoint/data provenance differs beyond execution-code hashes")
            options[legacy] = current
        elif options.get("source_compatibility") is None:
            flow = Path(config.teacher["checkpoint_path"]).resolve()
            pair = json.loads((flow.parent.parent / "teacher_pair.json").read_text())
            recorded = pair["binding"]["source"]
            verify_source_provenance(
                {"files": recorded.get("files"), "adapter_files": recorded.get("adapter_files")},
                {"files": current_source["files"], "adapter_files": current_source["adapter_files"]},
                "MFM source/adapter files",
            )
            audit["recorded_revision"] = recorded["revision"]
            options["allow_revision_only_source_drift"] = True
        else:
            audit["teacher_source"] = "reviewed_legacy_adapter_loader"
        teacher, data = load_resources(replace(config, teacher={**config.teacher, "options": options}), device)

    current_identity = _identity(teacher, data)
    volatile = {"checkout_runtime_sha256", "source_compatibility",
                "native_single_cell_provenance"}
    recorded_science = {key: value for key, value in saved_identity.items() if key not in volatile}
    current_science = {key: value for key, value in current_identity.items() if key not in volatile}
    if recorded_science != current_science:
        differing = sorted(key for key in set(recorded_science) | set(current_science)
                           if recorded_science.get(key) != current_science.get(key))
        raise ValueError(f"Phase-1 teacher/data identity differs: {differing}")
    old_runtime = saved_identity.get("checkout_runtime_sha256", {})
    new_runtime = current_identity.get("checkout_runtime_sha256", {})
    audit["runtime_files_changed"] = sorted(
        key for key in set(old_runtime) | set(new_runtime)
        if old_runtime.get(key) != new_runtime.get(key))
    audit["teacher_runtime_files_changed"] = sorted(
        key for key, expected in recorded_runtime.items()
        if not (REPO_ROOT / key).is_file() or fingerprint(REPO_ROOT / key) != expected)
    audit["checkpoint_teacher_data_identity_verified"] = True
    return teacher, data, audit


def _run_metric(config):
    from flow2pc.evaluation.metric_flow import evaluate
    from flow2pc.utils.gpu_budget import apply_worker_memory_limit

    validate_config(config)
    is_mmfm = config.teacher["name"] == "mmfm"
    sample_batch = sample_mmfm_batch if is_mmfm else sample_mfm_batch
    training = config.training
    monitor_source = "source_nll_weight" in training
    source_weight = float(training.get("source_nll_weight", 0.0))
    if training.get("query_sampler", "method_path") == "teacher_ode":
        from functools import partial
        from flow2pc.distill.sampling import sample_teacher_ode_batch

        sample_batch = partial(sample_teacher_ode_batch,
                               ode_substeps=training.get("query_ode_substeps", 16))
    seed = int(training.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    name = training.get("device", "auto")
    device = torch.device(
        "cuda"
        if name == "auto" and torch.cuda.is_available()
        else "cpu"
        if name == "auto"
        else name
    )
    memory_budget = apply_worker_memory_limit(str(device))
    output = Path(
        training.get(
            "output_dir",
            f"outputs/runs/metric/{config.dataset['name']}_{config.student.get('pc_structure', 'hclt')}",
        )
    )
    resume_path = training.get("resume_checkpoint")
    if output.exists() and any(output.iterdir()) and not resume_path:
        raise FileExistsError(f"Refusing to overwrite nonempty run: {output}")
    teacher, data = load_resources(config, device)
    if not is_mmfm and training.get("selection_metric", "velocity_mse") in ("teacher_rollout", "student_ode_rollout"):
        # The geopath is part of the frozen teacher used to draw query points.
        teacher.path_sampler.network.eval().requires_grad_(False)
    identity = _identity(teacher, data)
    validation_protocol = {"version": 2, "scope": validation_scope(data, training),
                           "heldout_indices": list(data.heldout_indices),
                           "selection": "velocity_MSE_only"}
    if training.get("query_sampler") == "teacher_ode":
        validation_protocol.update(query_sampler="teacher_ode", query_solver="rk4",
                                   query_ode_substeps=training.get("query_ode_substeps", 16),
                                   query_origin="earliest_observed_empirical_rows",
                                   query_time="uniform_model_time_shared_per_batch_clipped_1e-5")
    if training.get("selection_metric", "velocity_mse") in ("teacher_rollout", "student_ode_rollout"):
        from flow2pc.distill.rollout_validation import validation_protocol as rollout_protocol
        if is_mmfm:
            validation_protocol = rollout_protocol(data, teacher, config.evaluation)
        else:
            validation_protocol = rollout_protocol(
                data, teacher,
                cell_tracking_full_mask=training.get("rollout_protocol") == "cell_tracking_full_mask")
        if training["selection_metric"] == "student_ode_rollout":
            validation_protocol["selection"] = "student_ode_rollout_metric"
    direct_teacher_targets = None
    if training.get("selection_metric") in ("direct_w1", "direct_w2"):
        from flow2pc.distill.mfm_mmfm_direct_sampling import (
            build_teacher_ode_train_targets,
            validation_protocol as direct_protocol,
        )
        validation_protocol = direct_protocol(data, teacher, training, config.evaluation)
        if validation_protocol.get("selection_scope") == "teacher_ode_train":
            direct_teacher_targets = build_teacher_ode_train_targets(
                teacher, data, validation_protocol, config.evaluation, device
            )
    source_rng = None
    source_validation = None
    source_density_protocol = None
    train_source_pool = None
    source_time = float(data.times[0])
    if monitor_source:
        train_source_pool = data.train_marginals[0].flatten(1)
        val_source_pool = data.validation_marginals[0].flatten(1)
        source_validation = source_validation_cells(train_source_pool, val_source_pool, training, seed)
        source_rng = torch.Generator().manual_seed(seed + 30000)
        source_density_protocol = {
            "weight": source_weight,
            "normalization": "mean negative log probability per state coordinate",
            "coordinate_space": "saved teacher-input coordinates",
            "model_time": source_time,
            "time_index": 0,
            "training_split": "train",
            "validation_split": "validation" if training.get("source_nll_validation", True) else None,
            "teacher_velocity_queries": "unchanged; independent source RNG stream",
        }
    checkpoint = (
        torch.load(resume_path, map_location="cpu", weights_only=False)
        if resume_path
        else None
    )
    if checkpoint:
        verify_student_identity(checkpoint.get("identity"), identity, label="Resume")
    if checkpoint and checkpoint.get("validation_protocol", {**validation_protocol, "scope": "observed_rows"}) != validation_protocol:
        raise ValueError("Resume validation protocol changed; use a fresh output directory")
    if checkpoint and checkpoint.get("student_settings") != config.student:
        raise ValueError("Resume student configuration differs from checkpoint")
    if checkpoint:
        validate_resume_training(checkpoint, training)
        if monitor_source and checkpoint.get("source_density_protocol") != source_density_protocol:
            raise ValueError("Resume source-density protocol changed; use a fresh output directory")
    model_config = (
        checkpoint["model_config"]
        if checkpoint
        else student_config(config.student, data, seed)
    )
    student = build_student_from_config(model_config).to(device)
    if not checkpoint and (data.source_info.get('format') == 'mfm_snapshots_v1' or training.get('source_initialization', 'legacy') == 'empirical'):
        from flow2pc.distill.student import initialize_snapshot_source

        initialize_snapshot_source(
            student, data.train_marginals[0], torch.Generator().manual_seed(seed + 20000)
        )
    base_lr = float(training.get("lr", 0.001))
    optimizer = torch.optim.AdamW(
        student.parameters(), lr=base_lr
    )
    total = int(training.get("steps", 20000))
    lr_schedule = training.get("lr_schedule", "constant")
    min_lr_ratio = float(training.get("min_lr_ratio", 0.0))
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total, eta_min=base_lr * min_lr_ratio
        )
        if lr_schedule == "cosine"
        else None
    )
    min_selection_step = int(training.get("min_selection_step", 1))
    start, best = 0, math.inf
    best_step = None
    best_source_nll = None
    if checkpoint:
        student.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None:
            if "scheduler_state_dict" not in checkpoint:
                raise ValueError("Cosine-scheduled resume checkpoint is missing scheduler_state_dict")
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start, best = checkpoint["step"], checkpoint["best_validation_loss"]
        best_step = checkpoint.get("best_step")
        if training.get("selection_metric") in ("direct_w1", "direct_w2") and math.isfinite(best):
            if type(best_step) is not int or not 1 <= best_step <= start:
                raise ValueError("Direct-W1 resume has invalid selected-checkpoint step")
        _restore_rng(checkpoint["rng"])
        if monitor_source:
            if "source_rng" not in checkpoint:
                raise ValueError("Anchored resume checkpoint is missing its source RNG state")
            source_rng.set_state(checkpoint["source_rng"].cpu())
            best_source_nll = checkpoint.get("best_source_nll_per_dimension")
    if start >= total:
        raise ValueError("steps must exceed the resumed checkpoint step")
    output.mkdir(parents=True, exist_ok=True)
    (output / "checkpoints").mkdir(exist_ok=True)
    if memory_budget is not None:
        atomic_json(output / "worker_memory_budget.json", memory_budget)
    if checkpoint:
        restore_best_checkpoint(checkpoint, resume_path, output)
    manifest = {
        "source_info": data.source_info,
        "normalization": data.normalization,
        "split_indices": data.split_indices,
        "times": data.times.tolist(),
    }
    (output / "data_manifest.json").write_text(
        json.dumps(_json(manifest), indent=2) + "\n"
    )
    (output / "config.json").write_text(
        json.dumps(
            _json(
                {
                    "experiment": asdict(config),
                    "teacher_metadata": teacher.metadata,
                    "model_config": model_config,
                    **({"source_density_protocol": source_density_protocol} if monitor_source else {}),
                }
            ),
            indent=2,
        )
        + "\n"
    )
    if model_config["name"] == "hclt":
        torch.save(
            {
                "parents": model_config["parents"],
                "identity": identity,
                "estimator": model_config["topology_estimator"],
            },
            output / "topology.pt",
        )
    logger = LocalLogger(output, metric_logger_config(asdict(config),
                         method="mmfm" if is_mmfm else "mfm", stage="distill",
                         dataset=dataset_tag(data)),
                         append=checkpoint is not None)

    def save(filename, step):
        with atomic_path(output / "checkpoints" / filename) as temporary:
            torch.save({
                "model_type": "mmfm_pc_distill" if is_mmfm else "metric_pc_distill",
                "model_config": model_config,
                "student_settings": config.student,
                "state_dict": student.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "step": step,
                "best_validation_loss": best,
                "validation_protocol": validation_protocol,
                "identity": identity,
                "rng": _rng(),
                "training_config": asdict(config),
                "teacher_metadata": teacher.metadata,
                "data_manifest": manifest,
                **({"scheduler_state_dict": scheduler.state_dict()} if scheduler is not None else {}),
                **({"best_step": best_step} if validation_protocol["selection"] in ("direct_w1", "direct_w2") else {}),
                **({"source_rng": source_rng.get_state(),
                    "source_density_protocol": source_density_protocol,
                    "best_source_nll_per_dimension": best_source_nll} if monitor_source else {}),
            }, temporary)

    is_direct_selection = validation_protocol["selection"] in ("direct_w1", "direct_w2")
    if monitor_source:
        metric_fields = SOURCE_NLL_DIRECT_FIELDS if is_direct_selection else SOURCE_NLL_METRIC_FIELDS
    else:
        metric_fields = DIRECT_FIELDS if is_direct_selection else METRIC_FIELDS
    log_path = metrics_path(output, metric_fields)
    needs_header = not log_path.exists() or log_path.stat().st_size == 0
    batch = int(training.get("batch_size", 128))
    val_batch_size = int(training.get("validation_batch_size", batch))
    try:
        atomic_json(output / "status.json", {"status": "running"})
        if checkpoint is None:
            if source_validation is not None:
                initial_nll = validate_source_density(
                    student, source_validation, source_time, val_batch_size
                )
                atomic_json(output / "source_density_initial.json", {
                    "source_nll_per_dimension": initial_nll,
                    "time_index": 0, "model_time": source_time,
                    "source_split": "validation", "cell_count": len(source_validation),
                    "coordinate_space": "saved teacher-input coordinates", "step": 0,
                })
                logger.log({"step": 0, "validation_source_nll_per_dimension": initial_nll})
            elif monitor_source:
                atomic_json(output / "source_density_initial.json", {
                    "source_nll_per_dimension": None, "source_split": None,
                    "time_index": 0, "model_time": source_time,
                    "cell_count": 0, "step": 0,
                    "reason": "Source-NLL validation explicitly disabled; no reserved source rows used",
                })
            if training.get("validate_initial", False):
                initial_rng = _rng()
                was_training = student.training
                try:
                    student.eval()
                    initial_velocity = validate_metric(
                        student, teacher, data, training, device, sample_batch)
                    initial_score = initial_velocity
                    if is_direct_selection:
                        from flow2pc.distill.mfm_mmfm_direct_sampling import validate_direct
                        initial_score, initial_direct = validate_direct(
                            student, data, validation_protocol, device,
                            teacher_targets=direct_teacher_targets)
                    else:
                        initial_direct = None
                    atomic_json(output / "validation_initial.json", {
                        "step": 0, "eligible_for_selection": False,
                        "selection_score": initial_score,
                        "velocity_mse": initial_velocity,
                        "protocol": validation_protocol,
                        "direct_report": initial_direct,
                    })
                    logger.log({"step": 0, "selection_score": initial_score,
                                "validation_velocity_mse": initial_velocity})
                finally:
                    _restore_rng(initial_rng)
                    student.train(was_training)
            save("last.pt", 0)
        with log_path.open("a", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=metric_fields,
            )
            if needs_header:
                writer.writeheader()
            for step in range(start + 1, total + 1):
                student.train()
                optimizer.zero_grad(set_to_none=True)
                query = sample_batch(teacher, data, batch, device)
                if source_weight > 0:
                    source_indices = torch.randint(
                        len(train_source_pool), (batch,), generator=source_rng
                    )
                    source_batch = train_source_pool[source_indices]
                    loss, velocity_loss, source_nll = anchored_velocity_loss(
                        student, teacher, query,
                        weight=source_weight, source=source_batch, model_time=source_time,
                    )
                    components = {
                        "velocity_mse": float(velocity_loss.detach()),
                        "source_nll_per_dimension": float(source_nll.detach()),
                        "weighted_source_nll": source_weight * float(source_nll.detach()),
                    }
                else:
                    velocity_loss = velocity_mse(student, teacher, query)
                    components = {"velocity_mse": velocity_loss.detach().item()}
                    if monitor_source:
                        components.update(source_nll_per_dimension=None, weighted_source_nll=None)
                    loss = velocity_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite velocity distillation loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    student.parameters(),
                    float(training.get("gradient_clip", 1.0)),
                    error_if_nonfinite=True,
                )
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                validation = None
                validation_velocity = None
                validation_source_nll = None
                selection_score = None
                if metric_validation_due(step, total, training):
                    student.eval()
                    validation = validate_metric(student, teacher, data, training,
                                                 device, sample_batch)
                    validation_velocity = validation
                    selection_score = validation
                    if source_validation is not None:
                        validation_source_nll = validate_source_density(
                            student, source_validation, source_time, val_batch_size
                        )
                    if validation_protocol["selection"] in ("direct_w1", "direct_w2"):
                        from flow2pc.distill.mfm_mmfm_direct_sampling import validate_direct
                        selection_score, direct_report = validate_direct(
                            student, data, validation_protocol, device,
                            teacher_targets=direct_teacher_targets)
                        atomic_json(output / "validation_direct.json", {
                            "checkpoint_step": step, "selection_score": selection_score,
                            "protocol": validation_protocol, **direct_report,
                        })
                        logger.log({"selection_score": selection_score, "step": step})
                    if validation_protocol["selection"] in ("teacher_rollout_metric", "student_ode_rollout_metric"):
                        from flow2pc.distill.rollout_validation import validate_rollout
                        selection_score, per_time = validate_rollout(
                            student, data, validation_protocol, device, batch)
                        atomic_json(output / "validation_rollout.json", {
                            "checkpoint_step": step, "selection_score": selection_score,
                            "velocity_mse": validation, "per_time": per_time,
                            "protocol": validation_protocol,
                        })
                        logger.log({"selection_score": selection_score, "step": step})
                    if step >= min_selection_step and selection_score < best:
                        best = selection_score
                        best_step = step
                        if monitor_source:
                            best_source_nll = validation_source_nll
                        save("best.pt", step)
                    if training.get("validation_population_metrics", True):
                        scope = validation_scope(data, training)
                        settings = {**config.evaluation,
                                    "samples": int(training.get("validation_batch_size", batch)),
                                    "source_split": "all" if scope == "heldout_times" else "validation",
                                    "reference_split": "validation",
                                    "time_indices": data.heldout_indices if scope == "heldout_times" else data.observed_indices}
                        diagnostics = evaluate(student, teacher, data, settings, device)
                        diagnostics["checkpoint_step"] = step
                        log_population_metrics(logger, diagnostics, namespace="validation")
                if (
                    step % int(training.get("log_every", 100)) == 0
                    or validation is not None
                    or step == total
                ):
                    row = {
                        "step": step,
                        "loss": loss.item(),
                        **components,
                        "gradient_norm": float(norm),
                        "validation_loss": validation,
                        "validation_velocity_mse": validation_velocity,
                        "validation_source_nll_per_dimension": validation_source_nll,
                        "selection_score": selection_score,
                    }
                    writer.writerow({key: row.get(key) for key in metric_fields})
                    stream.flush()
                    logger.log({k: v for k, v in row.items() if v is not None})
                    print(
                        f"step {step}/{total}: loss={loss.item():.6g}, validation={validation}"
                        + (f", selection={selection_score:.6g}" if selection_score is not None and is_direct_selection else "")
                        + (f", val_source_nll={validation_source_nll:.6g}" if validation_source_nll is not None else ""),
                        flush=True,
                    )
                if (
                    step % int(training.get("checkpoint_every", 5000)) == 0
                    or step == total
                    or validation is not None
                ):
                    save(f"step_{step}.pt", step)
                    save("last.pt", step)
        if config.evaluation.get("enabled", True):
            selected_path = output / "checkpoints/best.pt"
            selected = torch.load(selected_path, map_location="cpu", weights_only=False)
            verify_student_identity(selected.get("identity"), identity, label="Selected student")
            student.load_state_dict(selected["state_dict"], strict=True)
            if validation_protocol["selection"] in ("direct_w1", "direct_w2"):
                from flow2pc.distill.mfm_mmfm_direct_sampling import compare_full
                report = compare_full(student, teacher, data, validation_protocol, identity,
                                      config.evaluation, device, output)
                report["checkpoint_sha256"] = sha256(selected_path)
                report["best_selection_score"] = selected["best_validation_loss"]
                metric = "w2" if validation_protocol["selection"] == "direct_w2" else "w1"
                logger.log({f"eval/direct_pc_{metric}": report["student_direct"][f"mean_{metric}"],
                            f"eval/direct_pc_{metric}_std": report["student_direct"][f"std_{metric}"],
                            **({f"eval/teacher_ode_{metric}": report["teacher"][metric],
                                "eval/student_minus_teacher": report["student_minus_teacher"]}
                               if metric in report["teacher"] else {})})
            else:
                report = evaluate(student, teacher, data, config.evaluation, device, output)
                report["protocol"]["student_selection"] = validation_protocol["selection"]
            report["selection_protocol"] = validation_protocol
            if monitor_source:
                report["source_density_protocol"] = source_density_protocol
            if validation_protocol["selection"] in ("teacher_rollout_metric", "student_ode_rollout_metric"):
                from flow2pc.distill.rollout_validation import validate_rollout
                student_score, student_points = validate_rollout(student, data, validation_protocol, device, batch)
                teacher_score, teacher_points = validate_rollout(teacher, data, validation_protocol, device, batch)
                report["teacher_protocol_validation"] = {
                    "student": {"mean": student_score, "per_time": student_points},
                    "teacher": {"mean": teacher_score, "per_time": teacher_points},
                    "protocol": validation_protocol,
                }
            report.update(checkpoint_step=selected["step"], checkpoint=str(selected_path.resolve()))
            log_population_metrics(logger, report, output=output)
            (output / "evaluation.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
        atomic_json(output / "status.json", {
            "status": "complete",
            "best_validation_loss": best,
            "best_selection_score": best,
            "selection_protocol": validation_protocol,
            **({"source_nll_weight": source_weight,
                "best_source_nll_per_dimension": best_source_nll,
                "source_density_protocol": source_density_protocol} if monitor_source else {}),
        })
    except BaseException as error:
        atomic_json(output / "status.json", {"status": "failed", "error": str(error)})
        logger.close(failed=True)
        raise
    else:
        logger.close()
    return output


def run(config):
    """Dispatch distillation using the existing method-specific config contract."""
    if isinstance(config, ExperimentConfig):
        return _run_metric(config)
    if isinstance(config, dict):
        return _run_ali(config)
    raise TypeError(f"Unsupported distillation config type: {type(config).__name__}")
