#!/usr/bin/env python3
"""Two-phase MFM CITE-50 distillation (Phase 1 Soft-EM at t=0 -> Phase 2A & 2B).

This script runs completely outside ``src/flow2pc/`` so that no core source file
or runtime provenance hash is modified. It reuses the verified teacher loading,
provenance checks, student construction, velocity MSE objective, validation,
and full-population evaluation from ``src/flow2pc/``.

Phases:
  - ``phase1_source_em``: full-batch chunked Soft-EM at ``t=0`` on
    ``train_marginals[0]`` with empirical-moment pseudocount prior; selects
    ``best.pt`` by ``val_source_nll`` on ``validation_marginals[0]``.
  - ``phase2a_unconstrained``: loads Phase-1 ``best.pt`` and runs pure velocity
    MSE (control measuring boundary drift).
  - ``phase2b_boundary_lock``: loads Phase-1 ``best.pt``, freezes
    ``root_logits``/``transition_logits``, and projects leaf Fourier
    coefficients after every optimizer step so ``p_pc(x, t=0)`` stays exact.
"""

import argparse
import copy
import csv
import fcntl
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts/mfm") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts/mfm"))

ALLOWED_PHYSICAL_GPU_INDEX = "1"
CAP_MIB = 16_384
FLOOR_MIB = 2_048
DEFAULT_ESTIMATED_VRAM_MIB = 4_096
DEFAULT_OUTPUT_ROOT = ROOT / "outputs/distill/mfm-two-phase/cite50"
PHASE1_SELECTION_TAG = "source_em_val_nll"


# ---------------------------------------------------------------------------
# Phase 1: Exact Soft-EM at t=0 (reuses TimeDependentHCLTPC without edits)
# ---------------------------------------------------------------------------


def _require_fourier_gaussian_hclt(student) -> None:
    if (
        getattr(student, "sum_layer", None) != "dense"
        or getattr(student, "leaf_distribution", None) != "gaussian"
        or getattr(student, "time_conditioning", None) != "fourier"
        or getattr(student, "fourier_zero_center", True) is not False
    ):
        raise ValueError(
            "Two-phase Soft-EM and exact t=0 boundary lock require a dense "
            "Gaussian TimeDependentHCLTPC with fourier_zero_center=False"
        )


def source_em_statistics(
    student,
    values: torch.Tensor,
    model_time: float = 0.0,
    batch_size: int = 256,
) -> dict[str, torch.Tensor]:
    """Compute exact full-batch soft-EM sufficient statistics at ``model_time``.

    Mirrors ``TimeDependentHCLTPC.endpoint_em_statistics`` without modifying
    ``src/flow2pc/pc/hclt_pc.py`` and accumulates in float64 across chunks.
    """
    _require_fourier_gaussian_hclt(student)
    if (
        values.ndim != 2
        or len(values) < 1
        or values.shape[1] != student.dim
        or not torch.isfinite(values).all()
    ):
        raise ValueError("Source EM requires finite [N, dim] observations")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("em_batch_size must be a positive integer")

    param = next(student.parameters())
    device = param.device
    dtype = param.dtype
    t0 = torch.tensor(float(model_time), device=device, dtype=dtype)
    if t0.ndim != 0 or not torch.isfinite(t0):
        raise ValueError("Source EM requires a single finite scalar model_time")

    node_by_edge = torch.nonzero(student.parents >= 0).flatten()
    parent_by_edge = student.parents.index_select(0, node_by_edge)

    log_likelihood = torch.zeros((), device=device, dtype=torch.float64)
    root_counts = torch.zeros(student.num_latents, device=device, dtype=torch.float64)
    transition_counts_total = torch.zeros_like(
        student.transition_logits, dtype=torch.float64
    )
    leaf_counts = torch.zeros(
        (student.dim, student.num_latents), device=device, dtype=torch.float64
    )
    leaf_sums = torch.zeros_like(leaf_counts)
    leaf_square_sums = torch.zeros_like(leaf_counts)

    was_training = student.training
    student.eval()
    try:
        for chunk_cpu in values.split(batch_size):
            chunk = chunk_cpu.to(device=device, dtype=dtype)
            with torch.enable_grad():
                leaf_log_prob = student._leaf_log_prob(chunk, t0)
                log_prob = student._circuit_log_prob(leaf_log_prob)
                if not torch.isfinite(log_prob).all():
                    raise FloatingPointError("Nonfinite log_prob during source EM E-step")
                leaf_flows, transition_gradient = torch.autograd.grad(
                    log_prob.sum(),
                    (leaf_log_prob, student.transition_logits),
                )
            with torch.no_grad():
                parent_counts = leaf_flows.index_select(1, parent_by_edge).sum(dim=0)
                transition_probs = torch.softmax(student.transition_logits, dim=-1)
                transition_counts = (
                    transition_gradient + parent_counts[:, :, None] * transition_probs
                ).clamp_(min=0.0)

                flows_f64 = leaf_flows.detach().double()
                chunk_f64 = chunk.detach().double()
                log_likelihood += log_prob.detach().double().sum()
                root_counts += flows_f64[:, student.root].sum(dim=0)
                transition_counts_total += transition_counts.detach().double()
                leaf_counts += flows_f64.sum(dim=0)
                leaf_sums += torch.einsum("bdh,bd->dh", flows_f64, chunk_f64)
                leaf_square_sums += torch.einsum(
                    "bdh,bd->dh", flows_f64, chunk_f64.square()
                )
    finally:
        student.train(was_training)

    return {
        "log_likelihood": log_likelihood,
        "num_examples": torch.tensor(len(values), device=device, dtype=torch.float64),
        "root_counts": root_counts,
        "transition_counts": transition_counts_total,
        "leaf_counts": leaf_counts,
        "leaf_sums": leaf_sums,
        "leaf_square_sums": leaf_square_sums,
    }


@torch.no_grad()
def source_em_update(
    student,
    statistics: dict[str, torch.Tensor],
    prior_mean: torch.Tensor,
    prior_second_moment: torch.Tensor,
    *,
    pseudocount: float = 0.1,
    min_std: float = 0.05,
    model_time: float = 0.0,
) -> None:
    """Apply an exact full-batch M-step at ``model_time`` using empirical priors."""
    _require_fourier_gaussian_hclt(student)
    if not math.isfinite(pseudocount) or pseudocount < 0.0:
        raise ValueError("em_pseudocount must be finite and nonnegative")
    if not math.isfinite(min_std) or min_std <= 0.0:
        raise ValueError("em_min_std must be finite and positive")

    root_counts = statistics["root_counts"] + pseudocount
    root_probs = root_counts / root_counts.sum()
    student.root_logits.copy_(root_probs.clamp_min(1e-30).log().to(student.root_logits))

    trans_counts = statistics["transition_counts"] + pseudocount
    trans_probs = trans_counts / trans_counts.sum(dim=-1, keepdim=True)
    student.transition_logits.copy_(
        trans_probs.clamp_min(1e-30).log().to(student.transition_logits)
    )

    device = statistics["leaf_counts"].device
    p_mean = prior_mean.to(device=device, dtype=torch.float64).reshape(student.dim, 1)
    p_second = prior_second_moment.to(device=device, dtype=torch.float64).reshape(
        student.dim, 1
    )
    denom = statistics["leaf_counts"] + pseudocount
    leaf_mean = (statistics["leaf_sums"] + pseudocount * p_mean) / denom
    leaf_second = (statistics["leaf_square_sums"] + pseudocount * p_second) / denom
    leaf_var = (leaf_second - leaf_mean.square()).clamp_min(min_std**2)
    leaf_log_scale = 0.5 * leaf_var.log()

    t0 = torch.tensor(
        float(model_time),
        device=student.mean_coefficients.device,
        dtype=student.mean_coefficients.dtype,
    )
    basis, _ = student._time_basis(t0)
    norm_sq = basis.square().sum()
    if not torch.isfinite(norm_sq) or float(norm_sq) <= 1e-12:
        raise ValueError("Degenerate time basis at model_time")
    basis_scale = basis / norm_sq

    student.mean_coefficients.copy_(
        leaf_mean.to(basis_scale)[:, :, None] * basis_scale
    )
    student.log_scale_coefficients.copy_(
        leaf_log_scale.to(basis_scale)[:, :, None] * basis_scale
    )


def run_source_em_step(
    student,
    values: torch.Tensor,
    prior_mean: torch.Tensor,
    prior_second_moment: torch.Tensor,
    *,
    model_time: float = 0.0,
    batch_size: int = 256,
    pseudocount: float = 0.1,
    min_std: float = 0.05,
) -> tuple[float, dict[str, torch.Tensor]]:
    """Run one full-batch E-step + M-step and return pre-update train NLL/dim."""
    stats = source_em_statistics(
        student, values, model_time=model_time, batch_size=batch_size
    )
    train_nll = float(
        -stats["log_likelihood"] / (stats["num_examples"] * student.dim)
    )
    source_em_update(
        student,
        stats,
        prior_mean,
        prior_second_moment,
        pseudocount=pseudocount,
        min_std=min_std,
        model_time=model_time,
    )
    return train_nll, stats


# ---------------------------------------------------------------------------
# Phase 2B: Exact t=0 Boundary Lock (zero changes to HCLT architecture)
# ---------------------------------------------------------------------------


@torch.no_grad()
def capture_t0_boundary(student, model_time: float = 0.0) -> dict[str, torch.Tensor]:
    """Snapshot the exact leaf parameters at ``model_time`` for projection."""
    _require_fourier_gaussian_hclt(student)
    t0 = torch.tensor(
        float(model_time),
        device=student.mean_coefficients.device,
        dtype=student.mean_coefficients.dtype,
    )
    basis, _ = student._time_basis(t0)
    norm_sq = basis.square().sum()
    if not torch.isfinite(norm_sq) or float(norm_sq) <= 1e-12:
        raise ValueError("Degenerate time basis at model_time")
    unit_basis = basis / norm_sq
    mean_target = torch.einsum("dhp,p->dh", student.mean_coefficients, basis).clone()
    log_scale_target = torch.einsum(
        "dhp,p->dh", student.log_scale_coefficients, basis
    ).clone()
    return {
        "model_time": float(model_time),
        "basis": basis.detach().clone(),
        "unit_basis": unit_basis.detach().clone(),
        "mean_target": mean_target,
        "log_scale_target": log_scale_target,
    }


def freeze_t0_tree_weights(student) -> list[torch.nn.Parameter]:
    """Freeze time-independent HCLT mixture logits and return trainable leaves."""
    _require_fourier_gaussian_hclt(student)
    student.root_logits.requires_grad_(False)
    student.transition_logits.requires_grad_(False)
    student.mean_coefficients.requires_grad_(True)
    student.log_scale_coefficients.requires_grad_(True)
    trainable = [p for p in student.parameters() if p.requires_grad]
    if len(trainable) != 2:
        raise RuntimeError(
            f"Expected exactly 2 trainable leaf tensors, got {len(trainable)}"
        )
    return trainable


@torch.no_grad()
def project_t0_boundary(student, boundary: dict[str, torch.Tensor]) -> None:
    """Orthogonally project Fourier coefficients so <c, phi(t0)> == c0 exactly."""
    basis = boundary["basis"]
    unit_basis = boundary["unit_basis"]
    mean_delta = boundary["mean_target"] - torch.einsum(
        "dhp,p->dh", student.mean_coefficients, basis
    )
    log_scale_delta = boundary["log_scale_target"] - torch.einsum(
        "dhp,p->dh", student.log_scale_coefficients, basis
    )
    student.mean_coefficients.add_(mean_delta[:, :, None] * unit_basis)
    student.log_scale_coefficients.add_(log_scale_delta[:, :, None] * unit_basis)


@torch.no_grad()
def boundary_max_drift(student, boundary: dict[str, torch.Tensor]) -> float:
    """Maximum absolute drift of leaf mean or log_scale at t=0."""
    basis = boundary["basis"]
    mean_err = (
        torch.einsum("dhp,p->dh", student.mean_coefficients, basis)
        - boundary["mean_target"]
    ).abs().max()
    scale_err = (
        torch.einsum("dhp,p->dh", student.log_scale_coefficients, basis)
        - boundary["log_scale_target"]
    ).abs().max()
    return float(torch.maximum(mean_err, scale_err))


# ---------------------------------------------------------------------------
# Checkpoint Loading & Provenance Verification
# ---------------------------------------------------------------------------


def load_phase1_checkpoint(
    checkpoint_path: Path,
    expected_sha256: str | None,
    *,
    expected_identity: dict,
    expected_student_settings: dict,
) -> tuple[dict, str]:
    """Load and verify a Phase-1 Soft-EM ``best.pt`` checkpoint."""
    from flow2pc.distill.runner import scientific_identity
    from flow2pc.utils.checkpoint import sha256

    path = Path(checkpoint_path).expanduser().resolve()
    if path.name != "best.pt" or not path.is_file():
        raise FileNotFoundError(f"Phase-1 best.pt not found: {path}")
    actual_sha = sha256(path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(
            f"Phase-1 checkpoint SHA256 mismatch: expected {expected_sha256}, got {actual_sha}"
        )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("model_type") != "metric_pc_distill":
        raise ValueError("Phase-1 checkpoint is not a metric_pc_distill student")
    if payload.get("validation_protocol", {}).get("selection") != PHASE1_SELECTION_TAG:
        raise ValueError(
            f"Phase-1 checkpoint selection must be {PHASE1_SELECTION_TAG!r}"
        )
    if scientific_identity(payload.get("identity", {})) != scientific_identity(
        expected_identity
    ):
        raise ValueError("Phase-1 teacher, data, normalization, or split differs")
    if payload.get("student_settings") != expected_student_settings:
        raise ValueError("Phase-1 student_settings differs from Phase-2 config")
    return payload, actual_sha


# ---------------------------------------------------------------------------
# Training & Evaluation Runners
# ---------------------------------------------------------------------------


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _write_run_metadata(output: Path, exp_config, teacher, data, model_config, identity, extra: dict) -> dict:
    from flow2pc.distill.runner import _json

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
                    "experiment": asdict(exp_config),
                    "two_phase": extra,
                    "teacher_metadata": teacher.metadata,
                    "model_config": model_config,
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
    return manifest


def _trim_metrics_after_step(output: Path, resume_step: int) -> list[Path]:
    """Back up and trim trailing metric rows after ``resume_step`` before append."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backups: list[Path] = []

    csv_path = output / "metrics.csv"
    if csv_path.is_file() and csv_path.stat().st_size > 0:
        with csv_path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            fields = list(reader.fieldnames or [])
            rows = list(reader)
        if "step" not in fields:
            raise ValueError(f"Resume metrics.csv has no step column: {csv_path}")
        kept_csv = [row for row in rows if int(row["step"]) <= resume_step]
        if len(kept_csv) != len(rows):
            backup = csv_path.with_name(
                f"{csv_path.name}.pre_resume_step{resume_step}_{stamp}.bak"
            )
            shutil.copy2(csv_path, backup)
            backups.append(backup)
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", newline="", dir=output, delete=False
            ) as tmp:
                tmp_path = Path(tmp.name)
                writer = csv.DictWriter(tmp, fieldnames=fields)
                writer.writeheader()
                writer.writerows(kept_csv)
            os.replace(tmp_path, csv_path)

    jsonl_path = output / "metrics.jsonl"
    if jsonl_path.is_file() and jsonl_path.stat().st_size > 0:
        raw_lines = [line for line in jsonl_path.read_text().splitlines() if line.strip()]
        kept_jsonl = []
        trimmed = False
        for raw in raw_lines:
            record = json.loads(raw)
            step = record.get("step")
            if isinstance(step, int) and not isinstance(step, bool) and step > resume_step:
                trimmed = True
                continue
            kept_jsonl.append(raw)
        if trimmed:
            backup = jsonl_path.with_name(
                f"{jsonl_path.name}.pre_resume_step{resume_step}_{stamp}.bak"
            )
            shutil.copy2(jsonl_path, backup)
            backups.append(backup)
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=output, delete=False
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(("\n".join(kept_jsonl) + "\n") if kept_jsonl else "")
            os.replace(tmp_path, jsonl_path)

    return backups


def _select_phase1_resume_checkpoint(output: Path) -> tuple[Path, dict, dict]:
    """Select the latest verified Phase-1 checkpoint (``last.pt`` or ``best.pt``)."""
    ckpt_dir = output / "checkpoints"
    best_path = ckpt_dir / "best.pt"
    last_path = ckpt_dir / "last.pt"
    if not best_path.is_file() or best_path.stat().st_size == 0:
        raise FileNotFoundError(f"Phase-1 resume requires checkpoints/best.pt in {output}")
    best_payload = torch.load(best_path, map_location="cpu", weights_only=False)
    best_step = int(best_payload.get("step", -1))
    if best_step < 0:
        raise ValueError(f"Invalid step in Phase-1 best.pt: {best_step}")

    resume_path = best_path
    resume_payload = best_payload
    if last_path.is_file() and last_path.stat().st_size > 0:
        last_payload = torch.load(last_path, map_location="cpu", weights_only=False)
        last_step = int(last_payload.get("step", -1))
        if last_step >= best_step:
            resume_path = last_path
            resume_payload = last_payload

    resume_step = int(resume_payload.get("step", -1))
    if resume_step < best_step:
        raise ValueError(
            f"Phase-1 resume step ({resume_step}) precedes best.pt step ({best_step})"
        )
    return resume_path, resume_payload, best_payload


def _verify_phase1_resume_checkpoint(
    resume_payload: dict,
    best_payload: dict,
    *,
    identity: dict,
    student_settings: dict,
    validation_protocol: dict,
    two_phase: dict,
    em_steps: int,
) -> tuple[int, float, int]:
    """Verify scientific provenance and settings before resuming Phase 1."""
    from flow2pc.distill.runner import verify_student_identity

    for label, payload in (("Resume Phase-1", resume_payload), ("Phase-1 best.pt", best_payload)):
        if payload.get("model_type") != "metric_pc_distill":
            raise ValueError(f"{label} checkpoint is not a metric_pc_distill student")
        verify_student_identity(payload.get("identity"), identity, label=label)
        if payload.get("student_settings") != student_settings:
            raise ValueError(f"{label} student_settings differs from config")
        if payload.get("validation_protocol") != validation_protocol:
            raise ValueError(f"{label} validation_protocol differs from config")
        if payload.get("two_phase") != two_phase:
            raise ValueError(f"{label} two_phase settings differ from config")
    if resume_payload.get("model_config") != best_payload.get("model_config"):
        raise ValueError("Phase-1 resume checkpoint and best.pt model_config differ")

    start_step = int(resume_payload["step"])
    best_step = int(best_payload["step"])
    best_val = float(best_payload["best_validation_loss"])
    if not 0 <= best_step <= start_step <= em_steps:
        raise ValueError(
            f"Invalid Phase-1 resume steps: best_step={best_step}, "
            f"start_step={start_step}, em_steps={em_steps}"
        )
    if not math.isfinite(best_val):
        raise ValueError("Phase-1 best.pt has nonfinite best_validation_loss")
    return start_step, best_val, best_step


def _verify_phase2_resume_checkpoint(
    resume_payload: dict,
    *,
    output: Path,
    identity: dict,
    student_settings: dict,
    validation_protocol: dict,
    phase1_sha: str,
    training: dict,
    total_steps: int,
) -> tuple[int, float, int | None]:
    """Verify scientific provenance and optimizer/training state before resuming Phase 2."""
    from flow2pc.distill.runner import verify_student_identity

    if resume_payload.get("model_type") != "metric_pc_distill":
        raise ValueError("Resume Phase-2 checkpoint is not a metric_pc_distill student")
    verify_student_identity(resume_payload.get("identity"), identity, label="Resume Phase-2")
    if resume_payload.get("student_settings") != student_settings:
        raise ValueError("Resume Phase-2 student_settings differs from config")
    if resume_payload.get("validation_protocol") != validation_protocol:
        raise ValueError("Resume Phase-2 validation_protocol differs from config")
    if resume_payload.get("phase1_checkpoint_sha256") != phase1_sha:
        raise ValueError("Resume Phase-2 phase1_checkpoint_sha256 differs from Phase 1")
    if "optimizer_state_dict" not in resume_payload or "rng" not in resume_payload:
        raise ValueError("Resume Phase-2 checkpoint is missing optimizer or RNG state")

    saved_training = resume_payload.get("training_config", {}).get("training", {})
    for key in (
        "steps",
        "batch_size",
        "lr",
        "gradient_clip",
        "objective",
        "query_sampler",
        "selection_metric",
        "validation_scope",
        "seed",
    ):
        if saved_training.get(key) != training.get(key):
            raise ValueError(f"Resume Phase-2 training setting differs: {key}")

    start_step = int(resume_payload.get("step", -1))
    if not 0 <= start_step <= total_steps:
        raise ValueError(
            f"Invalid Phase-2 resume step: start_step={start_step}, total_steps={total_steps}"
        )
    best_val = float(resume_payload.get("best_validation_loss", math.inf))
    best_step = resume_payload.get("best_step")
    if best_step is not None:
        if not (output / "checkpoints/best.pt").is_file():
            raise FileNotFoundError(
                f"Resume Phase-2 recorded best_step={best_step} but checkpoints/best.pt is missing"
            )
        if not 1 <= int(best_step) <= start_step:
            raise ValueError(
                f"Invalid Phase-2 best_step={best_step} for start_step={start_step}"
            )
    return start_step, best_val, (int(best_step) if best_step is not None else None)


def _restore_rng_if_present(state: dict | None) -> None:
    if not state:
        return
    from flow2pc.distill.runner import _restore_rng

    cuda_state = state.get("cuda")
    if cuda_state is not None and (
        not torch.cuda.is_available() or len(cuda_state) != torch.cuda.device_count()
    ):
        state = {**state, "cuda": None}
    _restore_rng(state)


def run_phase1_source_em(
    recipe: dict, device_override: str | None = None, *, resume: bool = False
) -> Path:
    """Execute Phase 1: Full-batch Soft-EM at t=0 + standard final evaluation."""
    from flow2pc.distill.objectives import validate_source_density
    from flow2pc.distill.runner import (
        _identity,
        _rng,
        load_resources,
        verify_student_identity,
    )
    from flow2pc.distill.student import (
        build_student_from_config,
        initialize_snapshot_source,
        student_config,
    )
    from flow2pc.evaluation.metric_flow import evaluate
    from flow2pc.utils.checkpoint import atomic_json, atomic_path, sha256
    from flow2pc.utils.experiment_protocols import dataset_tag
    from flow2pc.utils.metric_config import prepare
    from flow2pc.utils.tracking import (
        LocalLogger,
        log_population_metrics,
        metric_logger_config,
    )

    two_phase = recipe["two_phase"]
    if two_phase.get("phase") != "phase1_source_em":
        raise ValueError("Expected two_phase.phase == 'phase1_source_em'")

    _, exp_config = prepare(recipe["base_config"])
    training = exp_config.training
    seed = int(training.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = _resolve_device(device_override or training.get("device", "auto"))
    output = Path(training["output_dir"]).expanduser().resolve()
    has_existing = output.exists() and any(output.iterdir())
    if has_existing and not resume:
        raise FileExistsError(f"Refusing to overwrite nonempty run directory: {output}")
    if has_existing:
        status_path = output / "status.json"
        if status_path.is_file() and json.loads(status_path.read_text()).get("status") == "complete":
            raise FileExistsError(f"Refusing to overwrite completed run: {output}")

    teacher, data = load_resources(exp_config, device)
    identity = _identity(teacher, data)

    train_x0 = data.train_marginals[0].flatten(1)
    val_x0 = data.validation_marginals[0].flatten(1)
    if not len(train_x0) or not len(val_x0):
        raise ValueError("Phase-1 Soft-EM requires nonempty train and validation marginals at t=0")
    t0 = float(data.times[0])

    prior_mean = train_x0.double().mean(dim=0)
    prior_second = train_x0.double().square().mean(dim=0)

    em_steps = int(two_phase.get("em_steps", 100))
    em_batch_size = int(two_phase.get("em_batch_size", 256))
    em_pseudocount = float(two_phase.get("em_pseudocount", 0.1))
    em_min_std = float(two_phase.get("em_min_std", 0.05))
    validate_every = int(two_phase.get("validate_every", 1))
    if em_steps < 1 or em_batch_size < 1 or validate_every < 1:
        raise ValueError("em_steps, em_batch_size, and validate_every must be positive")

    validation_protocol = {
        "version": 1,
        "selection": PHASE1_SELECTION_TAG,
        "time_index": 0,
        "model_time": t0,
        "population_split": "validation",
        "em_steps": em_steps,
        "em_pseudocount": em_pseudocount,
        "em_min_std": em_min_std,
        "prior": "empirical_train_marginal_0_moments",
    }

    resuming = has_existing and resume
    start_step = 0
    best = math.inf
    best_step = 0
    if resuming:
        resume_path, resume_payload, best_payload = _select_phase1_resume_checkpoint(output)
        start_step, best, best_step = _verify_phase1_resume_checkpoint(
            resume_payload,
            best_payload,
            identity=identity,
            student_settings=exp_config.student,
            validation_protocol=validation_protocol,
            two_phase=two_phase,
            em_steps=em_steps,
        )
        model_config = resume_payload["model_config"]
        student = build_student_from_config(model_config).to(device)
        _require_fourier_gaussian_hclt(student)
        student.load_state_dict(resume_payload["state_dict"], strict=True)
        _restore_rng_if_present(resume_payload.get("rng"))
        backups = _trim_metrics_after_step(output, start_step)
        print(
            f"[Phase 1 EM] resuming from {resume_path.name} at step {start_step}/{em_steps} "
            f"(best={best:.6f} at step {best_step})",
            flush=True,
        )
        if backups:
            print(
                f"[Phase 1 EM] backed up trailing logs: {', '.join(str(b) for b in backups)}",
                flush=True,
            )
    else:
        model_config = student_config(exp_config.student, data, seed)
        student = build_student_from_config(model_config).to(device)
        _require_fourier_gaussian_hclt(student)
        initialize_snapshot_source(
            student, train_x0, torch.Generator().manual_seed(seed + 20000)
        )

    output.mkdir(parents=True, exist_ok=True)
    (output / "checkpoints").mkdir(exist_ok=True)
    manifest = _write_run_metadata(
        output, exp_config, teacher, data, model_config, identity, two_phase
    )
    logger = LocalLogger(
        output,
        metric_logger_config(
            asdict(exp_config),
            method="mfm",
            stage="distill",
            dataset=dataset_tag(data),
        ),
        append=resuming,
    )

    def save_ckpt(filename: str, step: int) -> None:
        with atomic_path(output / "checkpoints" / filename) as tmp:
            torch.save(
                {
                    "model_type": "metric_pc_distill",
                    "model_config": model_config,
                    "student_settings": exp_config.student,
                    "state_dict": student.state_dict(),
                    "step": step,
                    "best_validation_loss": best,
                    "best_step": best_step,
                    "validation_protocol": validation_protocol,
                    "identity": identity,
                    "rng": _rng(),
                    "training_config": asdict(exp_config),
                    "two_phase": two_phase,
                    "teacher_metadata": teacher.metadata,
                    "data_manifest": manifest,
                },
                tmp,
            )

    fields = (
        "step",
        "train_source_nll_pre_update",
        "train_source_nll_post_update",
        "val_source_nll",
        "best_val_source_nll",
    )
    metrics_file = output / "metrics.csv"

    try:
        atomic_json(output / "status.json", {"status": "running", "phase": "phase1_source_em"})
        if not resuming:
            init_train_nll = validate_source_density(student, train_x0, t0, em_batch_size)
            init_val_nll = validate_source_density(student, val_x0, t0, em_batch_size)
            best = init_val_nll
            best_step = 0
            save_ckpt("init.pt", 0)
            save_ckpt("best.pt", 0)
            save_ckpt("last.pt", 0)
            print(
                f"[Phase 1 EM] step 0/{em_steps}: train_nll={init_train_nll:.6f}, "
                f"val_nll={init_val_nll:.6f}",
                flush=True,
            )

        needs_header = (not resuming) or (not metrics_file.exists()) or metrics_file.stat().st_size == 0
        with metrics_file.open("a" if resuming else "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if needs_header:
                writer.writeheader()
            if not resuming:
                writer.writerow(
                    {
                        "step": 0,
                        "train_source_nll_pre_update": init_train_nll,
                        "train_source_nll_post_update": init_train_nll,
                        "val_source_nll": init_val_nll,
                        "best_val_source_nll": best,
                    }
                )
                stream.flush()
                logger.log(
                    {
                        "step": 0,
                        "phase1/train_source_nll": init_train_nll,
                        "phase1/val_source_nll": init_val_nll,
                    }
                )

            for step in range(start_step + 1, em_steps + 1):
                pre_nll, _ = run_source_em_step(
                    student,
                    train_x0,
                    prior_mean,
                    prior_second,
                    model_time=t0,
                    batch_size=em_batch_size,
                    pseudocount=em_pseudocount,
                    min_std=em_min_std,
                )
                val_nll = None
                post_nll = None
                if step == 1 or step % validate_every == 0 or step == em_steps:
                    post_nll = validate_source_density(student, train_x0, t0, em_batch_size)
                    val_nll = validate_source_density(student, val_x0, t0, em_batch_size)
                    if not math.isfinite(val_nll):
                        raise FloatingPointError("Nonfinite validation source NLL")
                    if val_nll < best:
                        best = val_nll
                        best_step = step
                        save_ckpt("best.pt", step)
                save_ckpt("last.pt", step)
                row = {
                    "step": step,
                    "train_source_nll_pre_update": pre_nll,
                    "train_source_nll_post_update": post_nll,
                    "val_source_nll": val_nll,
                    "best_val_source_nll": best,
                }
                writer.writerow(row)
                stream.flush()
                logger.log(
                    {
                        "step": step,
                        "phase1/train_source_nll_pre": pre_nll,
                        **({"phase1/train_source_nll": post_nll} if post_nll is not None else {}),
                        **({"phase1/val_source_nll": val_nll} if val_nll is not None else {}),
                        "phase1/best_val_source_nll": best,
                    }
                )
                if step == 1 or step % max(1, em_steps // 10) == 0 or step == em_steps:
                    print(
                        f"[Phase 1 EM] step {step}/{em_steps}: pre_nll={pre_nll:.6f}, "
                        f"post_nll={post_nll}, val_nll={val_nll}, best={best:.6f} (step {best_step})",
                        flush=True,
                    )
            if start_step == em_steps:
                save_ckpt("last.pt", em_steps)

        if exp_config.evaluation.get("enabled", True):
            selected_path = output / "checkpoints/best.pt"
            selected = torch.load(selected_path, map_location="cpu", weights_only=False)
            verify_student_identity(
                selected.get("identity"), identity, label="Selected Phase-1 student"
            )
            student.load_state_dict(selected["state_dict"], strict=True)
            report = evaluate(student, teacher, data, exp_config.evaluation, device, output)
            report["protocol"]["student_selection"] = PHASE1_SELECTION_TAG
            report["selection_protocol"] = validation_protocol
            report.update(
                checkpoint_step=selected["step"],
                checkpoint=str(selected_path.resolve()),
                checkpoint_sha256=sha256(selected_path),
                best_val_source_nll=best,
            )
            log_population_metrics(logger, report, output=output)
            (output / "evaluation.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )

        best_sha = sha256(output / "checkpoints/best.pt")
        atomic_json(
            output / "status.json",
            {
                "status": "complete",
                "phase": "phase1_source_em",
                "best_validation_loss": best,
                "best_selection_score": best,
                "best_step": best_step,
                "best_checkpoint_sha256": best_sha,
                "selection_protocol": validation_protocol,
            },
        )
    except BaseException as error:
        atomic_json(
            output / "status.json",
            {"status": "failed", "phase": "phase1_source_em", "error": str(error)},
        )
        logger.close(failed=True)
        raise
    else:
        logger.close()
    return output


def run_phase2_velocity(
    recipe: dict, device_override: str | None = None, *, resume: bool = False
) -> Path:
    """Execute Phase 2A (unconstrained) or Phase 2B (exact t=0 boundary lock)."""
    from flow2pc.distill.objectives import validate_source_density
    from flow2pc.distill.runner import (
        _identity,
        _rng,
        load_resources,
        verify_student_identity,
    )
    from flow2pc.distill.sampling import sample_mfm_batch, velocity_mse
    from flow2pc.distill.student import build_student_from_config
    from flow2pc.distill.validation import validate_metric
    from flow2pc.evaluation.metric_flow import evaluate
    from flow2pc.utils.checkpoint import atomic_json, atomic_path, sha256
    from flow2pc.utils.experiment_protocols import dataset_tag, validation_scope
    from flow2pc.utils.metric_config import prepare
    from flow2pc.utils.tracking import (
        LocalLogger,
        log_population_metrics,
        metric_logger_config,
    )

    two_phase = recipe["two_phase"]
    phase_name = two_phase.get("phase")
    if phase_name not in ("phase2a_unconstrained", "phase2b_boundary_lock"):
        raise ValueError(f"Unsupported Phase-2 mode: {phase_name!r}")
    freeze_boundary = bool(two_phase.get("freeze_t0_boundary", False))
    if (phase_name == "phase2b_boundary_lock") != freeze_boundary:
        raise ValueError("phase2b_boundary_lock must set freeze_t0_boundary=true (and 2a false)")

    _, exp_config = prepare(recipe["base_config"])
    training = exp_config.training
    seed = int(training.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = _resolve_device(device_override or training.get("device", "auto"))
    output = Path(training["output_dir"]).expanduser().resolve()
    has_existing = output.exists() and any(output.iterdir())
    if has_existing and not resume:
        raise FileExistsError(f"Refusing to overwrite nonempty run directory: {output}")
    if has_existing:
        status_path = output / "status.json"
        if status_path.is_file() and json.loads(status_path.read_text()).get("status") == "complete":
            raise FileExistsError(f"Refusing to overwrite completed run: {output}")

    teacher, data = load_resources(exp_config, device)
    identity = _identity(teacher, data)

    phase1_ckpt = two_phase.get("phase1_checkpoint")
    if not phase1_ckpt:
        phase1_run = two_phase.get("phase1_run_dir")
        if not phase1_run:
            raise ValueError("Phase 2 requires two_phase.phase1_checkpoint or phase1_run_dir")
        phase1_ckpt = str(Path(phase1_run) / "checkpoints/best.pt")
    phase1_payload, phase1_sha = load_phase1_checkpoint(
        Path(phase1_ckpt),
        two_phase.get("phase1_checkpoint_sha256"),
        expected_identity=identity,
        expected_student_settings=exp_config.student,
    )

    model_config = phase1_payload["model_config"]
    student = build_student_from_config(model_config).to(device)
    _require_fourier_gaussian_hclt(student)
    student.load_state_dict(phase1_payload["state_dict"], strict=True)

    t0 = float(data.times[0])
    val_x0 = data.validation_marginals[0].flatten(1)
    val_batch_size = int(training.get("validation_batch_size", training.get("batch_size", 128)))

    # Always capture the exact Phase-1 t=0 boundary BEFORE loading any Phase-2 resume weights.
    boundary = None
    if freeze_boundary:
        boundary = capture_t0_boundary(student, model_time=t0)
        trainable = freeze_t0_tree_weights(student)
    else:
        trainable = list(student.parameters())

    optimizer = torch.optim.AdamW(trainable, lr=float(training.get("lr", 0.001)))
    total_steps = int(training.get("steps", 20000))
    batch_size = int(training.get("batch_size", 128))
    grad_clip = float(training.get("gradient_clip", 1.0))
    log_every = int(training.get("log_every", 100))
    validate_every = int(training.get("validate_every", 1000))
    checkpoint_every = int(training.get("checkpoint_every", 5000))

    validation_protocol = {
        "version": 2,
        "scope": validation_scope(data, training),
        "heldout_indices": list(data.heldout_indices),
        "selection": "velocity_MSE_only",
        "two_phase_variant": phase_name,
        "freeze_t0_boundary": freeze_boundary,
    }

    resuming = has_existing and resume
    start_step = 0
    best = math.inf
    best_step = None
    if resuming:
        last_path = output / "checkpoints/last.pt"
        if not last_path.is_file() or last_path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Phase-2 resume requires checkpoints/last.pt in {output}"
            )
        resume_payload = torch.load(last_path, map_location="cpu", weights_only=False)
        start_step, best, best_step = _verify_phase2_resume_checkpoint(
            resume_payload,
            output=output,
            identity=identity,
            student_settings=exp_config.student,
            validation_protocol=validation_protocol,
            phase1_sha=phase1_sha,
            training=training,
            total_steps=total_steps,
        )
        student.load_state_dict(resume_payload["state_dict"], strict=True)
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        _restore_rng_if_present(resume_payload.get("rng"))
        if boundary is not None:
            drift = boundary_max_drift(student, boundary)
            if drift > 1e-4:
                raise RuntimeError(
                    f"Resumed {phase_name} checkpoint drifted from Phase-1 t=0 boundary: {drift}"
                )
        backups = _trim_metrics_after_step(output, start_step)
        print(
            f"[{phase_name}] resuming from last.pt at step {start_step}/{total_steps} "
            f"(best={best}, best_step={best_step})",
            flush=True,
        )
        if backups:
            print(
                f"[{phase_name}] backed up trailing logs: {', '.join(str(b) for b in backups)}",
                flush=True,
            )

    output.mkdir(parents=True, exist_ok=True)
    (output / "checkpoints").mkdir(exist_ok=True)
    resolved_two_phase = {
        **two_phase,
        "phase1_checkpoint": str(Path(phase1_ckpt).expanduser().resolve()),
        "phase1_checkpoint_sha256": phase1_sha,
        "phase1_step": phase1_payload.get("step"),
    }
    manifest = _write_run_metadata(
        output, exp_config, teacher, data, model_config, identity, resolved_two_phase
    )
    logger = LocalLogger(
        output,
        metric_logger_config(
            asdict(exp_config),
            method="mfm",
            stage="distill",
            dataset=dataset_tag(data),
        ),
        append=resuming,
    )

    def save_ckpt(filename: str, step: int) -> None:
        with atomic_path(output / "checkpoints" / filename) as tmp:
            torch.save(
                {
                    "model_type": "metric_pc_distill",
                    "model_config": model_config,
                    "student_settings": exp_config.student,
                    "state_dict": student.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "step": step,
                    "best_validation_loss": best,
                    "best_step": best_step,
                    "validation_protocol": validation_protocol,
                    "identity": identity,
                    "rng": _rng(),
                    "training_config": asdict(exp_config),
                    "two_phase": resolved_two_phase,
                    "teacher_metadata": teacher.metadata,
                    "data_manifest": manifest,
                    "phase1_checkpoint": resolved_two_phase["phase1_checkpoint"],
                    "phase1_checkpoint_sha256": phase1_sha,
                },
                tmp,
            )

    fields = (
        "step",
        "loss",
        "velocity_mse",
        "gradient_norm",
        "validation_loss",
        "validation_velocity_mse",
        "validation_source_nll_t0",
        "boundary_max_drift",
        "selection_score",
    )
    metrics_file = output / "metrics.csv"

    try:
        atomic_json(output / "status.json", {"status": "running", "phase": phase_name})
        if not resuming:
            save_ckpt("last.pt", 0)
            init_source_nll = validate_source_density(student, val_x0, t0, val_batch_size)
            print(
                f"[{phase_name}] init from Phase-1 step={phase1_payload.get('step')}, "
                f"val_source_nll(t=0)={init_source_nll:.6f}, freeze_t0={freeze_boundary}",
                flush=True,
            )

        needs_header = (not resuming) or (not metrics_file.exists()) or metrics_file.stat().st_size == 0
        with metrics_file.open("a" if resuming else "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if needs_header:
                writer.writeheader()
            for step in range(start_step + 1, total_steps + 1):
                student.train()
                optimizer.zero_grad(set_to_none=True)
                query = sample_mfm_batch(teacher, data, batch_size, device)
                velocity_loss = velocity_mse(student, teacher, query)
                if not torch.isfinite(velocity_loss):
                    raise FloatingPointError("Nonfinite velocity MSE loss")
                velocity_loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    trainable, grad_clip, error_if_nonfinite=True
                )
                optimizer.step()
                if boundary is not None:
                    project_t0_boundary(student, boundary)

                val_vel = None
                val_src_nll = None
                drift = None
                selection_score = None
                if step == 1 or step % validate_every == 0 or step == total_steps:
                    student.eval()
                    val_vel = validate_metric(
                        student, teacher, data, training, device, sample_mfm_batch
                    )
                    selection_score = val_vel
                    val_src_nll = validate_source_density(
                        student, val_x0, t0, val_batch_size
                    )
                    if boundary is not None:
                        drift = boundary_max_drift(student, boundary)
                        if drift > 1e-4:
                            raise RuntimeError(
                                f"Exact t=0 boundary drift exceeded tolerance: {drift}"
                            )
                    if selection_score < best:
                        best = selection_score
                        best_step = step
                        save_ckpt("best.pt", step)

                if step % log_every == 0 or val_vel is not None or step == total_steps:
                    row = {
                        "step": step,
                        "loss": float(velocity_loss.detach()),
                        "velocity_mse": float(velocity_loss.detach()),
                        "gradient_norm": float(norm),
                        "validation_loss": val_vel,
                        "validation_velocity_mse": val_vel,
                        "validation_source_nll_t0": val_src_nll,
                        "boundary_max_drift": drift,
                        "selection_score": selection_score,
                    }
                    writer.writerow(row)
                    stream.flush()
                    logger.log({k: v for k, v in row.items() if v is not None})
                    if val_vel is not None or step % (log_every * 5) == 0:
                        print(
                            f"[{phase_name}] step {step}/{total_steps}: "
                            f"vel_mse={velocity_loss.item():.6g}, val_vel={val_vel}, "
                            f"val_src_nll={val_src_nll}, drift={drift}",
                            flush=True,
                        )

                if step % checkpoint_every == 0 or step == total_steps or val_vel is not None:
                    save_ckpt(f"step_{step}.pt", step)
                    save_ckpt("last.pt", step)

        if exp_config.evaluation.get("enabled", True):
            selected_path = output / "checkpoints/best.pt"
            selected = torch.load(selected_path, map_location="cpu", weights_only=False)
            verify_student_identity(
                selected.get("identity"), identity, label=f"Selected {phase_name} student"
            )
            student.load_state_dict(selected["state_dict"], strict=True)
            report = evaluate(student, teacher, data, exp_config.evaluation, device, output)
            report["protocol"]["student_selection"] = validation_protocol["selection"]
            report["selection_protocol"] = validation_protocol
            report.update(
                checkpoint_step=selected["step"],
                checkpoint=str(selected_path.resolve()),
                checkpoint_sha256=sha256(selected_path),
                phase1_checkpoint=resolved_two_phase["phase1_checkpoint"],
                phase1_checkpoint_sha256=phase1_sha,
                val_source_nll_t0_at_selected=validate_source_density(
                    student, val_x0, t0, val_batch_size
                ),
            )
            log_population_metrics(logger, report, output=output)
            (output / "evaluation.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )

        atomic_json(
            output / "status.json",
            {
                "status": "complete",
                "phase": phase_name,
                "best_validation_loss": best,
                "best_selection_score": best,
                "best_step": best_step,
                "selection_protocol": validation_protocol,
            },
        )
    except BaseException as error:
        atomic_json(
            output / "status.json",
            {"status": "failed", "phase": phase_name, "error": str(error)},
        )
        logger.close(failed=True)
        raise
    else:
        logger.close()
    return output


def run_config_file(
    config_path: Path, device_override: str | None = None, *, resume: bool = False
) -> Path:
    recipe = yaml.safe_load(Path(config_path).read_text())
    phase = recipe.get("two_phase", {}).get("phase")
    if phase == "phase1_source_em":
        return run_phase1_source_em(recipe, device_override=device_override, resume=resume)
    if phase in ("phase2a_unconstrained", "phase2b_boundary_lock"):
        return run_phase2_velocity(recipe, device_override=device_override, resume=resume)
    raise ValueError(f"Unknown two_phase.phase in {config_path}: {phase!r}")


# ---------------------------------------------------------------------------
# GPU 1 Enforcement & Lock-Coordinated Launcher
# ---------------------------------------------------------------------------


def gpu_inventory() -> dict[str, dict]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    rows = {}
    for line in output.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 3 or not fields[0].isdigit() or not fields[2].isdigit():
            raise RuntimeError(f"Invalid nvidia-smi GPU row: {line!r}")
        rows[fields[0]] = {"uuid": fields[1], "free": int(fields[2])}
    if not rows:
        raise RuntimeError("nvidia-smi reported no physical GPUs")
    return rows


def resolve_physical_gpu_1(rows: dict[str, dict] | None = None) -> tuple[str, str, int]:
    """Always resolve physical GPU 1 only; never schedule any other GPU."""
    inventory_rows = gpu_inventory() if rows is None else rows
    gpu = inventory_rows.get(ALLOWED_PHYSICAL_GPU_INDEX)
    if gpu is None:
        raise RuntimeError(
            f"Physical GPU {ALLOWED_PHYSICAL_GPU_INDEX} is unavailable in nvidia-smi"
        )
    return ALLOWED_PHYSICAL_GPU_INDEX, gpu["uuid"], gpu["free"]


def repo_gpu_processes(uuid: str) -> dict[int, int]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    processes = {}
    for line in output.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 3 or fields[1] != uuid or not fields[2].isdigit():
            continue
        pid = int(fields[0])
        try:
            command = (
                Path(f"/proc/{pid}/cmdline")
                .read_bytes()
                .replace(b"\0", b" ")
                .decode(errors="replace")
            )
            cwd = Path(f"/proc/{pid}/cwd").resolve()
            if f"{ROOT}/" in command or cwd.is_relative_to(ROOT):
                processes[pid] = int(fields[2])
        except OSError:
            # Conservative: count unreadable PIDs against repo budget on this poll.
            processes[pid] = int(fields[2])
    return processes


def can_launch_on_gpu1(
    *,
    expected_uuid: str,
    estimated_vram_mib: int,
    min_free_mib: int,
    starting_reserved_mib: int = 0,
    inventory_rows: dict[str, dict] | None = None,
    repo_usage_mib: int | None = None,
) -> tuple[bool, str]:
    """Check physical GPU 1 identity, >=2 GiB free floor, and <=16 GiB repo cap."""
    if type(estimated_vram_mib) is not int or not 1 <= estimated_vram_mib <= CAP_MIB:
        raise ValueError(f"estimated_vram_mib must be an integer in [1, {CAP_MIB}]")
    if type(min_free_mib) is not int or min_free_mib < FLOOR_MIB:
        raise ValueError(f"min_free_mib must be an integer >= {FLOOR_MIB}")
    if starting_reserved_mib < 0:
        raise ValueError("starting_reserved_mib must be nonnegative")

    index, uuid, free_mib = resolve_physical_gpu_1(inventory_rows)
    if index != ALLOWED_PHYSICAL_GPU_INDEX or uuid != expected_uuid:
        return False, f"Physical GPU 1 UUID changed ({expected_uuid} -> {uuid})"
    used_mib = sum(repo_gpu_processes(uuid).values()) if repo_usage_mib is None else repo_usage_mib
    effective_free = free_mib - starting_reserved_mib
    required_free = max(FLOOR_MIB, min_free_mib, estimated_vram_mib)
    if effective_free < required_free:
        return (
            False,
            f"GPU 1 free VRAM too low: {effective_free} MiB < {required_free} MiB",
        )
    if used_mib + starting_reserved_mib + estimated_vram_mib > CAP_MIB:
        return (
            False,
            f"GPU 1 repo VRAM cap exceeded: {used_mib} + {starting_reserved_mib} + "
            f"{estimated_vram_mib} > {CAP_MIB} MiB",
        )
    return True, "ok"


def _gpu1_lock_path(uuid: str) -> Path:
    lock_dir = ROOT / "outputs/.gpu_locks/mfm"
    lock_dir.mkdir(parents=True, exist_ok=True)
    return lock_dir / (re.sub(r"[^A-Za-z0-9_-]", "_", uuid) + ".launch.lock")


def launch_jobs_on_gpu1(
    config_paths: list[Path],
    *,
    estimated_vram_mib: int,
    min_free_mib: int,
    workers: int,
    poll_seconds: int,
    resume: bool = False,
) -> None:
    """Schedule one or more config jobs strictly on physical GPU 1."""
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if poll_seconds < 1:
        raise ValueError("poll_seconds must be >= 1")
    _, pinned_uuid, _ = resolve_physical_gpu_1()
    pending = list(config_paths)
    running: dict[int, dict] = {}
    failed: list[tuple[Path, int]] = []

    while pending or running:
        for pid, task in list(running.items()):
            code = task["process"].poll()
            if code is not None:
                del running[pid]
                if code != 0:
                    failed.append((task["config"], code))

        if pending and len(running) < workers:
            _, current_uuid, _ = resolve_physical_gpu_1()
            if current_uuid != pinned_uuid:
                raise RuntimeError(
                    f"Physical GPU 1 UUID changed during launch ({pinned_uuid} -> {current_uuid})"
                )
            lock_path = _gpu1_lock_path(current_uuid)
            with lock_path.open("a") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(poll_seconds)
                    continue
                active_procs = repo_gpu_processes(current_uuid)
                starting_reserved = sum(
                    task["estimated_vram_mib"]
                    for pid, task in running.items()
                    if pid not in active_procs
                )
                ok, reason = can_launch_on_gpu1(
                    expected_uuid=current_uuid,
                    estimated_vram_mib=estimated_vram_mib,
                    min_free_mib=min_free_mib,
                    starting_reserved_mib=starting_reserved,
                    repo_usage_mib=sum(active_procs.values()),
                )
                if ok:
                    cfg = pending.pop(0)
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--run-config",
                        str(cfg),
                        "--device",
                        "cuda:0",
                    ]
                    if resume:
                        cmd.append("--resume")
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=current_uuid)
                    print(
                        f"Launching {cfg.name} on physical GPU 1 ({current_uuid})",
                        flush=True,
                    )
                    proc = subprocess.Popen(cmd, cwd=ROOT, env=env)
                    running[proc.pid] = {
                        "process": proc,
                        "config": cfg,
                        "estimated_vram_mib": estimated_vram_mib,
                    }
                    # Hold lock briefly so concurrent launches see the starting job.
                    time.sleep(2)
                    continue
                print(f"Waiting on GPU 1: {reason}", flush=True)

        if pending or running:
            time.sleep(poll_seconds)

    if failed:
        details = ", ".join(f"{cfg} (exit {code})" for cfg, code in failed)
        raise RuntimeError(f"One or more GPU 1 jobs failed: {details}")


# ---------------------------------------------------------------------------
# Preparation & Summarization
# ---------------------------------------------------------------------------


def _build_native_provenance(record: dict, source: Path, data_hashes: dict, cache: dict) -> dict:
    import distill_main_results as base
    from flow2pc.distill.runner import (
        NATIVE_SINGLE_CELL_RUNTIME_FILES,
        audit_reference_source,
    )

    data_path = Path(record["data_source"]["local_candidate"]).resolve()
    if str(data_path) not in data_hashes:
        print(f"Hashing authorized single-cell input: {data_path}", flush=True)
        data_hashes[str(data_path)] = base.sha(data_path)
    if "native_source" not in cache:
        cache["reference_audit"] = audit_reference_source(
            record.get("training_source_revision"), source
        )
        native_source = base.source_identity(source)
        native_source["runtime_files"] = {
            name: base.sha(ROOT / name) for name in NATIVE_SINGLE_CELL_RUNTIME_FILES
        }
        cache["native_source"] = native_source
    return {
        "format": "mfm_native_single_cell_v1",
        "family": record["metadata"]["data_name"],
        "dim": record["metadata"]["dim"],
        "seed": record["seed"],
        "heldout_index": record["heldout_index"],
        "teacher_settings": {
            key: record["metadata"].get(key)
            for key in ("whiten", "sigma", "gamma_current")
        },
        "flow_sha256": base.sha(Path(record["flow"])),
        "geopath_sha256": base.sha(Path(record["geopath"])),
        "data_path": str(data_path),
        "data_sha256": data_hashes[str(data_path)],
        "historical_data_identity": (
            "unverified; original data hash not present in inspected run metadata"
        ),
        "teacher_source_revision": record.get("training_source_revision"),
        "reference_source_audit": cache["reference_audit"],
        "historical_source_identity": (
            "unverified; native checkpoint has no saved source-file hashes"
        ),
        "current_source": cache["native_source"],
    }


def prepare_batch(args) -> Path:
    import distill_main_results as base

    input_root = args.input.expanduser().resolve()
    source_root = args.source_root.expanduser().resolve()
    if not input_root.is_dir() or not (source_root / "mfm").is_dir():
        raise FileNotFoundError("Input directory and bundled MFM source root must exist")

    records = base.inventory(input_root, source_root)
    records = [
        r
        for r in records
        if r.get("profile") == "cite50"
        and r.get("kind") == "native"
        and r.get("seed") == args.seed
        and r.get("heldout_index") in args.folds
    ]
    ready = [r for r in records if r.get("status") == "ready"]
    if not ready:
        raise ValueError(
            f"No verified MFM cite50 teacher found for seed={args.seed}, folds={args.folds} "
            f"under {input_root}"
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    batch = args.output_root.expanduser().resolve() / stamp
    batch.mkdir(parents=True, exist_ok=False)

    data_hashes: dict[str, str] = {}
    prov_cache: dict = {}
    manifest_entries = []

    for record in ready:
        provenance = _build_native_provenance(record, source_root, data_hashes, prov_cache)
        rel = base.run_relative_path(record, input_root)
        fold = record["heldout_index"]
        for num_latents in args.num_latents:
            tag = f"hclt-h{num_latents}"
            p1_run = batch / "runs" / rel / tag / "phase1_source_em"
            p2a_run = batch / "runs" / rel / tag / "phase2a_unconstrained"
            p2b_run = batch / "runs" / rel / tag / "phase2b_boundary_lock"

            p1_cfg_path = batch / "configs" / rel / tag / "phase1_source_em.yaml"
            p2a_cfg_path = batch / "configs" / rel / tag / "phase2a_unconstrained.yaml"
            p2b_cfg_path = batch / "configs" / rel / tag / "phase2b_boundary_lock.yaml"
            p1_cfg_path.parent.mkdir(parents=True, exist_ok=True)

            base_cfg = base.make_config(
                record,
                source_root,
                p1_run,
                wandb_mode=args.wandb_mode,
                native_provenance=provenance,
            )
            base_cfg["student"]["params"]["num_latents"] = num_latents
            base_cfg["distillation"].update(
                objective="velocity_mse",
                query_sampler="method_path",
                selection_metric="velocity_mse",
                validation_scope="observed_rows",
                steps=args.phase2_steps,
                batch_size=args.batch_size,
                lr=args.lr,
            )
            base_cfg["wandb"]["group"] = "cite50-mfm-hclt"

            # Phase 1 recipe
            p1_base = copy.deepcopy(base_cfg)
            p1_base["output"]["dir"] = str(p1_run)
            p1_base["wandb"]["run_name"] = f"cite50-mfm-f{fold}-h{num_latents}-p1-em"
            p1_recipe = {
                "two_phase": {
                    "phase": "phase1_source_em",
                    "em_steps": args.em_steps,
                    "em_batch_size": args.em_batch_size,
                    "em_pseudocount": args.em_pseudocount,
                    "em_min_std": args.em_min_std,
                    "validate_every": 1,
                },
                "base_config": p1_base,
            }
            p1_cfg_path.write_text(yaml.safe_dump(p1_recipe, sort_keys=False))

            # Phase 2A recipe (unconstrained control)
            p2a_base = copy.deepcopy(base_cfg)
            p2a_base["output"]["dir"] = str(p2a_run)
            p2a_base["wandb"]["run_name"] = f"cite50-mfm-f{fold}-h{num_latents}-p2a-mse"
            p2a_recipe = {
                "two_phase": {
                    "phase": "phase2a_unconstrained",
                    "freeze_t0_boundary": False,
                    "phase1_run_dir": str(p1_run),
                    "phase1_checkpoint": str(p1_run / "checkpoints/best.pt"),
                    "phase1_checkpoint_sha256": None,
                },
                "base_config": p2a_base,
            }
            p2a_cfg_path.write_text(yaml.safe_dump(p2a_recipe, sort_keys=False))

            # Phase 2B recipe (exact t=0 boundary lock)
            p2b_base = copy.deepcopy(base_cfg)
            p2b_base["output"]["dir"] = str(p2b_run)
            p2b_base["wandb"]["run_name"] = f"cite50-mfm-f{fold}-h{num_latents}-p2b-lock"
            p2b_recipe = {
                "two_phase": {
                    "phase": "phase2b_boundary_lock",
                    "freeze_t0_boundary": True,
                    "phase1_run_dir": str(p1_run),
                    "phase1_checkpoint": str(p1_run / "checkpoints/best.pt"),
                    "phase1_checkpoint_sha256": None,
                },
                "base_config": p2b_base,
            }
            p2b_cfg_path.write_text(yaml.safe_dump(p2b_recipe, sort_keys=False))

            manifest_entries.append(
                {
                    "fold": fold,
                    "seed": args.seed,
                    "num_latents": num_latents,
                    "teacher_flow": record["flow"],
                    "phase1_config": str(p1_cfg_path),
                    "phase1_run": str(p1_run),
                    "phase2a_config": str(p2a_cfg_path),
                    "phase2a_run": str(p2a_run),
                    "phase2b_config": str(p2b_cfg_path),
                    "phase2b_run": str(p2b_run),
                }
            )

    manifest = {
        "schema_version": 1,
        "dataset": "cite50",
        "teacher": "mfm",
        "wandb_group": "cite50-mfm-hclt",
        "batch_dir": str(batch),
        "entries": manifest_entries,
    }
    (batch / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared two-phase batch: {batch}", flush=True)
    print(f"Manifest: {batch / 'manifest.json'} ({len(manifest_entries)} fold/latent groups)", flush=True)
    return batch


def launch_batch(batch_dir: Path, args) -> None:
    """Run Phase 1, pin Phase-1 best.pt SHA256, then run Phase 2A and 2B on GPU 1."""
    from flow2pc.utils.checkpoint import sha256

    batch = Path(batch_dir).expanduser().resolve()
    manifest = json.loads((batch / "manifest.json").read_text())

    # Stage 1: run incomplete Phase-1 jobs
    p1_configs = []
    for entry in manifest["entries"]:
        status_path = Path(entry["phase1_run"]) / "status.json"
        if status_path.is_file() and json.loads(status_path.read_text()).get("status") == "complete":
            print(f"Skipping completed Phase 1: {entry['phase1_run']}", flush=True)
            continue
        p1_configs.append(Path(entry["phase1_config"]))
    if p1_configs:
        launch_jobs_on_gpu1(
            p1_configs,
            estimated_vram_mib=args.estimated_vram_mib,
            min_free_mib=args.min_free_mib,
            workers=1,
            poll_seconds=args.poll_seconds,
            resume=args.resume,
        )

    # Pin verified Phase-1 best.pt SHA256 into Phase 2A & 2B configs
    p2_configs = []
    for entry in manifest["entries"]:
        p1_run = Path(entry["phase1_run"])
        p1_status = json.loads((p1_run / "status.json").read_text())
        if p1_status.get("status") != "complete":
            raise RuntimeError(f"Phase 1 did not complete: {p1_run}")
        best_ckpt = p1_run / "checkpoints/best.pt"
        best_sha = sha256(best_ckpt)
        for key_cfg, key_run in (
            ("phase2a_config", "phase2a_run"),
            ("phase2b_config", "phase2b_run"),
        ):
            cfg_path = Path(entry[key_cfg])
            recipe = yaml.safe_load(cfg_path.read_text())
            recipe["two_phase"]["phase1_checkpoint"] = str(best_ckpt.resolve())
            recipe["two_phase"]["phase1_checkpoint_sha256"] = best_sha
            cfg_path.write_text(yaml.safe_dump(recipe, sort_keys=False))

            status_path = Path(entry[key_run]) / "status.json"
            if status_path.is_file() and json.loads(status_path.read_text()).get("status") == "complete":
                print(f"Skipping completed Phase 2: {entry[key_run]}", flush=True)
                continue
            p2_configs.append(cfg_path)

    if p2_configs:
        launch_jobs_on_gpu1(
            p2_configs,
            estimated_vram_mib=args.estimated_vram_mib,
            min_free_mib=args.min_free_mib,
            workers=args.workers,
            poll_seconds=args.poll_seconds,
            resume=args.resume,
        )


def summarize_batch(batch_dir: Path) -> dict:
    batch = Path(batch_dir).expanduser().resolve()
    manifest = json.loads((batch / "manifest.json").read_text())
    rows = []
    for entry in manifest["entries"]:
        fold = entry["fold"]
        heldout_key = str(fold)
        for variant, run_key in (
            ("phase1_source_em", "phase1_run"),
            ("phase2a_unconstrained", "phase2a_run"),
            ("phase2b_boundary_lock", "phase2b_run"),
        ):
            run_dir = Path(entry[run_key])
            status_path = run_dir / "status.json"
            eval_path = run_dir / "evaluation.json"
            status = json.loads(status_path.read_text()) if status_path.is_file() else {}
            report = json.loads(eval_path.read_text()) if eval_path.is_file() else {}
            by_time = report.get("by_time", {})
            t0_metrics = by_time.get("0", {})
            ho_metrics = by_time.get(heldout_key, {})
            rows.append(
                {
                    "fold": fold,
                    "seed": entry["seed"],
                    "num_latents": entry["num_latents"],
                    "variant": variant,
                    "status": status.get("status", "not_started"),
                    "best_step": status.get("best_step"),
                    "best_selection_score": status.get("best_selection_score"),
                    "val_source_nll_t0": report.get(
                        "val_source_nll_t0_at_selected",
                        report.get("best_val_source_nll"),
                    ),
                    "direct_pc_emd_t0": t0_metrics.get("direct_pc_emd"),
                    "teacher_ode_emd_heldout": ho_metrics.get("teacher_ode_emd"),
                    "student_ode_emd_heldout": ho_metrics.get("student_ode_emd"),
                    "paired_ode_rmse_heldout": ho_metrics.get("paired_ode_rmse"),
                    "direct_pc_emd_heldout": ho_metrics.get("direct_pc_emd"),
                    "run": str(run_dir),
                }
            )

    summary = {"batch_dir": str(batch), "rows": rows}
    (batch / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if rows:
        with (batch / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    import distill_main_results as base

    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--prepare", action="store_true", help="Prepare Phase-1 and Phase-2A/2B configs"
    )
    action.add_argument(
        "--launch", type=Path, metavar="BATCH_DIR", help="Launch a prepared batch on GPU 1"
    )
    action.add_argument(
        "--run-config", type=Path, metavar="YAML", help="Run a single Phase-1 or Phase-2 YAML"
    )
    action.add_argument(
        "--summarize", type=Path, metavar="BATCH_DIR", help="Summarize completed batch results"
    )

    parser.add_argument("--folds", nargs="+", type=int, choices=(1, 2), default=[1])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-latents", nargs="+", type=int, default=[64])
    parser.add_argument("--em-steps", type=int, default=100)
    parser.add_argument("--em-batch-size", type=int, default=256)
    parser.add_argument("--em-pseudocount", type=float, default=0.1)
    parser.add_argument("--em-min-std", type=float, default=0.05)
    parser.add_argument("--phase2-steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="offline")
    parser.add_argument("--input", type=Path, default=base.DEFAULT_INPUT)
    parser.add_argument("--source-root", type=Path, default=base.SOURCE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", default=None, help="Override device for --run-config")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume incomplete Phase-1 or Phase-2 runs from their latest verified checkpoint",
    )

    # Physical GPU 1 scheduling options (cannot override GPU 1 restriction or VRAM caps)
    parser.add_argument(
        "--estimated-vram-mib",
        type=int,
        default=DEFAULT_ESTIMATED_VRAM_MIB,
        help=f"Estimated VRAM per process on GPU 1 in MiB (1..{CAP_MIB})",
    )
    parser.add_argument(
        "--min-free-mib",
        type=int,
        default=FLOOR_MIB,
        help=f"Minimum free VRAM on GPU 1 before launch in MiB (>= {FLOOR_MIB})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent Phase-2 jobs allowed on physical GPU 1 within 16 GiB cap",
    )
    parser.add_argument("--poll-seconds", type=int, default=20)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.resume and not (args.launch or args.run_config):
        parser.error("--resume is only valid with --launch or --run-config")
    if args.prepare:
        if (
            args.em_steps < 1
            or args.em_batch_size < 1
            or args.em_pseudocount < 0
            or args.em_min_std <= 0
            or args.phase2_steps < 1
            or args.batch_size < 1
            or args.lr <= 0
            or any(h < 2 for h in args.num_latents)
        ):
            parser.error("Invalid Phase-1 EM or Phase-2 training hyperparameters")
        prepare_batch(args)
    elif args.launch:
        launch_jobs_args_ok = (
            1 <= args.estimated_vram_mib <= CAP_MIB
            and args.min_free_mib >= FLOOR_MIB
            and args.workers >= 1
            and args.poll_seconds >= 1
        )
        if not launch_jobs_args_ok:
            parser.error(
                f"Require 1 <= estimated-vram-mib <= {CAP_MIB}, "
                f"min-free-mib >= {FLOOR_MIB}, workers >= 1, poll-seconds >= 1"
            )
        launch_batch(args.launch, args)
    elif args.run_config:
        run_config_file(args.run_config, device_override=args.device, resume=args.resume)
    elif args.summarize:
        summarize_batch(args.summarize)


if __name__ == "__main__":
    main()
