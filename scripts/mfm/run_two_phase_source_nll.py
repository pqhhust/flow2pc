#!/usr/bin/env python3
"""Two-phase MFM Source-NLL distillation & tuning (Phase 1 AdamW NLL -> Phase 2 anchored).

This script runs completely outside ``src/flow2pc/`` so that no core source file
or runtime provenance hash is modified. It reuses the verified teacher inventory,
provenance checks, student construction, velocity MSE & source NLL objectives,
observed-row direct-PC W1 metric transform, and full-population evaluation from
``src/flow2pc/``, plus physical GPU 1 enforcement from ``run_cite50_two_phase_em.py``.

Phases:
  - ``phase1_source_nll``: trains dense Gaussian Fourier HCLT purely on
    ``source_nll_per_dimension(student, x0, model_time=t0)`` using AdamW with
    warmup + cosine LR decay; selects ``best.pt`` by ``val_source_nll`` on
    ``validation_marginals[0]``.
  - ``phase2_velocity_source_nll``: initializes from verified Phase-1 ``best.pt``
    and minimizes ``velocity_mse + source_nll_weight * source_nll(t=0)`` using
    AdamW with differential LR for time-independent tree logits
    (``tree_lr_scale``), linear warmup + cosine decay, and optional orthogonal
    t=0 leaf gradient damping (``t0_grad_scale``). Selects ``best.pt`` by mean
    direct-PC W1 on reserved observed validation rows (strictly excluding
    temporal holdouts).
"""

import argparse
import copy
import csv
import fcntl
import itertools
import json
import math
import os
import random
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean, pstdev
from uuid import uuid4

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts/mfm") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts/mfm"))

import run_cite50_two_phase_em as two_phase_base

ALLOWED_PHYSICAL_GPU_INDEX = two_phase_base.ALLOWED_PHYSICAL_GPU_INDEX
CAP_MIB = two_phase_base.CAP_MIB
FLOOR_MIB = two_phase_base.FLOOR_MIB
DEFAULT_ESTIMATED_VRAM_MIB = 4_096
DEFAULT_OUTPUT_ROOT = ROOT / "outputs/tuning/mfm-two-phase-source-nll"
PHASE1_SELECTION_TAG = "source_nll_adamw_val_nll"
PHASE2_SELECTION_TAG = "observed_val_direct_w1"
DEFAULT_DIRECT_VAL_SEEDS = (1234, 1235, 1236)

PROFILE_DEFAULTS = {
    "st": {
        "phase1_steps": 5000,
        "phase1_validate_every": 250,
        "nll_weights": [0.5, 1.0, 2.0],
        "estimated_vram_mib": 2048,
    },
    "cite100": {
        "phase1_steps": 10000,
        "phase1_validate_every": 500,
        "nll_weights": [5.0, 10.0, 15.0],
        "estimated_vram_mib": 4096,
    },
}


# ---------------------------------------------------------------------------
# Optimization & t=0 Damping Primitives
# ---------------------------------------------------------------------------


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup from max(0.01, 1/warmup) to 1.0, then cosine to min_lr_ratio."""
    if total_steps < 1:
        raise ValueError("total_steps must be >= 1")
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError("warmup_steps must satisfy 0 <= warmup_steps < total_steps")
    if not math.isfinite(min_lr_ratio) or not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be in [0, 1]")

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(0.01, float(step + 1) / float(warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_phase2_optimizer_and_scheduler(
    student,
    *,
    lr: float,
    tree_lr_scale: float,
    weight_decay: float,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> tuple[torch.optim.AdamW, torch.optim.lr_scheduler.LambdaLR, list[torch.nn.Parameter]]:
    """Build differential-LR AdamW (separate leaf vs time-independent tree logits)."""
    two_phase_base._require_fourier_gaussian_hclt(student)
    if not math.isfinite(lr) or lr <= 0.0:
        raise ValueError("lr must be finite and positive")
    if not math.isfinite(tree_lr_scale) or tree_lr_scale < 0.0:
        raise ValueError("tree_lr_scale must be finite and nonnegative")
    if not math.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError("weight_decay must be finite and nonnegative")

    tree_params = [student.root_logits, student.transition_logits]
    leaf_params = [student.mean_coefficients, student.log_scale_coefficients]

    param_groups = [{"params": leaf_params, "lr": lr, "name": "leaf"}]
    trainable = list(leaf_params)
    if tree_lr_scale == 0.0:
        for p in tree_params:
            p.requires_grad_(False)
    else:
        for p in tree_params:
            p.requires_grad_(True)
        param_groups.append(
            {"params": tree_params, "lr": lr * tree_lr_scale, "name": "tree"}
        )
        trainable.extend(tree_params)

    for p in leaf_params:
        p.requires_grad_(True)

    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=min_lr_ratio,
    )
    return optimizer, scheduler, trainable


@torch.no_grad()
def compute_normalized_t0_basis(student, model_time: float = 0.0) -> torch.Tensor:
    """Return unit L2-norm Fourier time basis phi(t0) / ||phi(t0)||_2."""
    two_phase_base._require_fourier_gaussian_hclt(student)
    t0 = torch.tensor(
        float(model_time),
        device=student.mean_coefficients.device,
        dtype=student.mean_coefficients.dtype,
    )
    basis, _ = student._time_basis(t0)
    norm = basis.norm()
    if not torch.isfinite(norm) or float(norm) <= 1e-12:
        raise ValueError("Degenerate time basis at model_time")
    return (basis / norm).detach().clone()


@torch.no_grad()
def damp_t0_leaf_gradients(
    student, normalized_t0_basis: torch.Tensor, scale: float
) -> None:
    """Scale only the leaf gradient component parallel to phi(t0) by ``scale`` in [0, 1]."""
    if not math.isfinite(scale) or not 0.0 <= scale <= 1.0:
        raise ValueError("t0_grad_scale must be in [0, 1]")
    if scale >= 1.0:
        return
    factor = 1.0 - scale
    for param in (student.mean_coefficients, student.log_scale_coefficients):
        if param.grad is None:
            continue
        proj = torch.einsum("dhp,p->dh", param.grad, normalized_t0_basis)
        param.grad.add_(-factor * proj[:, :, None] * normalized_t0_basis)


# ---------------------------------------------------------------------------
# Observed-Validation-Row Direct-PC W1 Selection (Zero Heldout Leakage)
# ---------------------------------------------------------------------------


@torch.no_grad()
def validate_observed_direct_w1(
    student,
    data,
    evaluation_settings: dict,
    device: torch.device,
    *,
    samples: int = 512,
    seeds: list[int] | tuple[int, ...] = DEFAULT_DIRECT_VAL_SEEDS,
    batch_size: int = 128,
) -> tuple[float, dict]:
    """Mean direct-PC W1 over reserved observed validation rows only.

    Strictly uses ``data.validation_marginals[i]`` for ``i in data.observed_indices``
    and never accesses ``data.heldout_indices`` or ``data.train_marginals``.
    """
    from flow2pc.evaluation.metric_flow import (
        _direct_samples,
        _metric_transform,
        evaluation_seed,
    )
    from flow2pc.evaluation.ode import emd, fixed_subset

    observed = list(data.observed_indices)
    heldout = set(data.heldout_indices)
    if not observed or set(observed) & heldout or len(set(observed)) != len(observed):
        raise ValueError("Observed direct-W1 validation requires distinct non-heldout indices")
    if samples < 1 or batch_size < 1 or not seeds:
        raise ValueError("Invalid samples, batch_size, or seeds for direct-W1 validation")

    transform, space = _metric_transform(data, evaluation_settings)
    param = next(student.parameters())
    was_training = student.training
    student.eval()
    try:
        replicates = []
        per_time_scores: dict[str, list[float]] = {str(i): [] for i in observed}
        for seed in seeds:
            for index in observed:
                reference = data.validation_marginals[index].flatten(1)
                if len(reference) < 1:
                    raise ValueError(
                        f"Empty validation marginal at observed time index {index}"
                    )
                count = min(int(samples), len(reference))
                target = fixed_subset(reference, count, int(seed) + 10001 + int(index))
                model_time = param.new_tensor(float(data.times[index]))
                with evaluation_seed(int(seed) * 1000 + int(index), device):
                    predicted = _direct_samples(
                        student, len(target), model_time, {"batch_size": int(batch_size)}
                    )
                if (
                    predicted.ndim != 2
                    or predicted.shape != target.shape
                    or not torch.isfinite(predicted).all()
                ):
                    raise FloatingPointError(
                        f"Direct PC sampling returned invalid points at time index {index}"
                    )
                score = float(emd(transform(target), transform(predicted)))
                if not math.isfinite(score) or score < 0.0:
                    raise FloatingPointError(
                        f"Invalid observed direct-W1 at time index {index}: {score}"
                    )
                replicates.append(
                    {
                        "seed": int(seed),
                        "time_index": int(index),
                        "w1": score,
                        "sample_count": int(len(target)),
                    }
                )
                per_time_scores[str(index)].append(score)

        all_values = [row["w1"] for row in replicates]
        mean_w1 = float(fmean(all_values))
        std_w1 = float(pstdev(all_values))
        per_time_mean = {k: float(fmean(v)) for k, v in per_time_scores.items()}
        return mean_w1, {
            "mean": mean_w1,
            "std": std_w1,
            "per_time": per_time_mean,
            "space": space,
            "observed_indices": observed,
            "replicates": replicates,
        }
    finally:
        student.train(was_training)


# ---------------------------------------------------------------------------
# Checkpoint Loading & Resume Verification
# ---------------------------------------------------------------------------


def load_phase1_checkpoint(
    checkpoint_path: Path,
    expected_sha256: str | None,
    *,
    expected_identity: dict,
    expected_student_settings: dict,
) -> tuple[dict, str]:
    """Load and verify a Phase-1 AdamW source-NLL ``best.pt`` checkpoint."""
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
            f"Phase-1 checkpoint selection must be {PHASE1_SELECTION_TAG!r}, "
            f"got {payload.get('validation_protocol', {}).get('selection')!r}"
        )
    if scientific_identity(payload.get("identity", {})) != scientific_identity(
        expected_identity
    ):
        raise ValueError("Phase-1 teacher, data, normalization, or split differs")
    if payload.get("student_settings") != expected_student_settings:
        raise ValueError("Phase-1 student_settings differs from Phase-2 config")
    return payload, actual_sha


def _verify_phase1_resume(
    resume_payload: dict,
    *,
    output: Path,
    identity: dict,
    student_settings: dict,
    validation_protocol: dict,
    two_phase: dict,
    total_steps: int,
) -> tuple[int, float, int]:
    from flow2pc.distill.runner import verify_student_identity

    if resume_payload.get("model_type") != "metric_pc_distill":
        raise ValueError("Resume Phase-1 checkpoint is not a metric_pc_distill student")
    verify_student_identity(resume_payload.get("identity"), identity, label="Resume Phase-1")
    if resume_payload.get("student_settings") != student_settings:
        raise ValueError("Resume Phase-1 student_settings differs from config")
    if resume_payload.get("validation_protocol") != validation_protocol:
        raise ValueError("Resume Phase-1 validation_protocol differs from config")
    if resume_payload.get("two_phase") != two_phase:
        raise ValueError("Resume Phase-1 two_phase settings differ from config")
    for req in ("optimizer_state_dict", "scheduler_state_dict", "rng", "source_rng"):
        if req not in resume_payload:
            raise ValueError(f"Resume Phase-1 checkpoint is missing {req}")

    start_step = int(resume_payload.get("step", -1))
    best_step = int(resume_payload.get("best_step", -1))
    best_val = float(resume_payload.get("best_validation_loss", math.inf))
    if not 0 <= best_step <= start_step <= total_steps:
        raise ValueError(
            f"Invalid Phase-1 resume steps: best={best_step}, start={start_step}, total={total_steps}"
        )
    if not math.isfinite(best_val) or not (output / "checkpoints/best.pt").is_file():
        raise ValueError("Phase-1 resume requires finite best_validation_loss and checkpoints/best.pt")
    return start_step, best_val, best_step


def _verify_phase2_resume(
    resume_payload: dict,
    *,
    output: Path,
    identity: dict,
    student_settings: dict,
    validation_protocol: dict,
    phase1_sha: str,
    resolved_two_phase: dict,
    training: dict,
    total_steps: int,
) -> tuple[int, float, int | None]:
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
    for req in ("optimizer_state_dict", "scheduler_state_dict", "rng", "source_rng"):
        if req not in resume_payload:
            raise ValueError(f"Resume Phase-2 checkpoint is missing {req}")

    saved_tp = resume_payload.get("two_phase", {})
    for key in (
        "phase",
        "source_nll_weight",
        "tree_lr_scale",
        "t0_grad_scale",
        "warmup_steps",
        "min_lr_ratio",
        "weight_decay",
    ):
        if saved_tp.get(key) != resolved_two_phase.get(key):
            raise ValueError(f"Resume Phase-2 two_phase setting differs: {key}")

    saved_training = resume_payload.get("training_config", {}).get("training", {})
    for key in ("steps", "batch_size", "lr", "gradient_clip", "seed"):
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


# ---------------------------------------------------------------------------
# Phase 1: Pure AdamW source_nll at t=0
# ---------------------------------------------------------------------------


def run_phase1_source_nll(
    recipe: dict, device_override: str | None = None, *, resume: bool = False
) -> Path:
    """Execute Phase 1: pure AdamW source_nll(t=0) + standard full evaluation."""
    from flow2pc.distill.objectives import source_nll_per_dimension, validate_source_density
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
    if two_phase.get("phase") != "phase1_source_nll":
        raise ValueError("Expected two_phase.phase == 'phase1_source_nll'")

    _, exp_config = prepare(recipe["base_config"])
    training = exp_config.training
    seed = int(training.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = two_phase_base._resolve_device(device_override or training.get("device", "auto"))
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
        raise ValueError("Phase-1 source_nll requires nonempty train and validation marginals at t=0")
    t0 = float(data.times[0])

    total_steps = int(two_phase.get("steps", 2000))
    batch_size = int(two_phase.get("batch_size", 128))
    lr = float(two_phase.get("lr", 0.003))
    warmup_steps = int(two_phase.get("warmup_steps", max(1, total_steps // 20)))
    min_lr_ratio = float(two_phase.get("min_lr_ratio", 0.05))
    weight_decay = float(two_phase.get("weight_decay", 0.01))
    grad_clip = float(two_phase.get("gradient_clip", 1.0))
    validate_every = int(two_phase.get("validate_every", 100))
    log_every = int(two_phase.get("log_every", 50))
    val_batch_size = int(training.get("validation_batch_size", batch_size))

    validation_protocol = {
        "version": 1,
        "selection": PHASE1_SELECTION_TAG,
        "time_index": 0,
        "model_time": t0,
        "population_split": "validation",
        "optimizer": "adamw",
        "steps": total_steps,
        "lr": lr,
        "warmup_steps": warmup_steps,
        "min_lr_ratio": min_lr_ratio,
        "weight_decay": weight_decay,
    }

    resuming = has_existing and resume
    source_rng = torch.Generator().manual_seed(seed + 30000)
    start_step = 0
    best = math.inf
    best_step = 0

    if resuming:
        last_path = output / "checkpoints/last.pt"
        if not last_path.is_file() or last_path.stat().st_size == 0:
            raise FileNotFoundError(f"Phase-1 resume requires checkpoints/last.pt in {output}")
        resume_payload = torch.load(last_path, map_location="cpu", weights_only=False)
        start_step, best, best_step = _verify_phase1_resume(
            resume_payload,
            output=output,
            identity=identity,
            student_settings=exp_config.student,
            validation_protocol=validation_protocol,
            two_phase=two_phase,
            total_steps=total_steps,
        )
        model_config = resume_payload["model_config"]
        student = build_student_from_config(model_config).to(device)
        two_phase_base._require_fourier_gaussian_hclt(student)
        student.load_state_dict(resume_payload["state_dict"], strict=True)
    else:
        model_config = student_config(exp_config.student, data, seed)
        student = build_student_from_config(model_config).to(device)
        two_phase_base._require_fourier_gaussian_hclt(student)
        initialize_snapshot_source(
            student, train_x0, torch.Generator().manual_seed(seed + 20000)
        )

    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=min_lr_ratio,
    )

    if resuming:
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        scheduler.load_state_dict(resume_payload["scheduler_state_dict"])
        two_phase_base._restore_rng_if_present(resume_payload.get("rng"))
        source_rng.set_state(resume_payload["source_rng"].cpu())
        two_phase_base._trim_metrics_after_step(output, start_step)
        print(
            f"[Phase 1 NLL] resuming at step {start_step}/{total_steps} "
            f"(best={best:.6f} at step {best_step})",
            flush=True,
        )

    output.mkdir(parents=True, exist_ok=True)
    (output / "checkpoints").mkdir(exist_ok=True)
    manifest = two_phase_base._write_run_metadata(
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
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "step": step,
                    "best_validation_loss": best,
                    "best_step": best_step,
                    "validation_protocol": validation_protocol,
                    "identity": identity,
                    "rng": _rng(),
                    "source_rng": source_rng.get_state(),
                    "training_config": asdict(exp_config),
                    "two_phase": two_phase,
                    "teacher_metadata": teacher.metadata,
                    "data_manifest": manifest,
                },
                tmp,
            )

    fields = (
        "step",
        "train_source_nll",
        "gradient_norm",
        "lr",
        "val_source_nll",
        "best_val_source_nll",
    )
    metrics_file = output / "metrics.csv"

    try:
        atomic_json(output / "status.json", {"status": "running", "phase": "phase1_source_nll"})
        if not resuming:
            init_train_nll = validate_source_density(student, train_x0, t0, val_batch_size)
            init_val_nll = validate_source_density(student, val_x0, t0, val_batch_size)
            best = init_val_nll
            best_step = 0
            save_ckpt("init.pt", 0)
            save_ckpt("best.pt", 0)
            save_ckpt("last.pt", 0)
            print(
                f"[Phase 1 NLL] step 0/{total_steps}: train_nll={init_train_nll:.6f}, "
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
                        "train_source_nll": init_train_nll,
                        "gradient_norm": None,
                        "lr": optimizer.param_groups[0]["lr"],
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
                        "phase1/best_val_source_nll": best,
                    }
                )

            for step in range(start_step + 1, total_steps + 1):
                student.train()
                optimizer.zero_grad(set_to_none=True)
                rows = torch.randint(len(train_x0), (batch_size,), generator=source_rng)
                batch_x0 = train_x0[rows].to(device)
                loss = source_nll_per_dimension(student, batch_x0, model_time=t0)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite Phase-1 source_nll loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    student.parameters(), grad_clip, error_if_nonfinite=True
                )
                optimizer.step()
                scheduler.step()

                val_nll = None
                if step == 1 or step % validate_every == 0 or step == total_steps:
                    student.eval()
                    val_nll = validate_source_density(student, val_x0, t0, val_batch_size)
                    if not math.isfinite(val_nll):
                        raise FloatingPointError("Nonfinite Phase-1 validation source NLL")
                    if val_nll < best:
                        best = val_nll
                        best_step = step
                        save_ckpt("best.pt", step)
                    save_ckpt("last.pt", step)

                if step % log_every == 0 or val_nll is not None or step == total_steps:
                    current_lr = optimizer.param_groups[0]["lr"]
                    row = {
                        "step": step,
                        "train_source_nll": float(loss.detach()),
                        "gradient_norm": float(norm),
                        "lr": current_lr,
                        "val_source_nll": val_nll,
                        "best_val_source_nll": best,
                    }
                    writer.writerow(row)
                    stream.flush()
                    logger.log(
                        {
                            "step": step,
                            "phase1/train_source_nll": float(loss.detach()),
                            "phase1/gradient_norm": float(norm),
                            "phase1/lr": current_lr,
                            **({"phase1/val_source_nll": val_nll} if val_nll is not None else {}),
                            "phase1/best_val_source_nll": best,
                        }
                    )
                    if val_nll is not None or step % max(1, total_steps // 10) == 0:
                        print(
                            f"[Phase 1 NLL] step {step}/{total_steps}: "
                            f"train_nll={loss.item():.6f}, val_nll={val_nll}, "
                            f"best={best:.6f} (step {best_step}), lr={current_lr:.3e}",
                            flush=True,
                        )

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
                "phase": "phase1_source_nll",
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
            {"status": "failed", "phase": "phase1_source_nll", "error": str(error)},
        )
        logger.close(failed=True)
        raise
    else:
        logger.close()
    return output


# ---------------------------------------------------------------------------
# Phase 2: velocity_mse + lambda * source_nll(t=0) with Observed Direct-W1 Selection
# ---------------------------------------------------------------------------


def run_phase2_velocity_source_nll(
    recipe: dict, device_override: str | None = None, *, resume: bool = False
) -> Path:
    """Execute Phase 2: soft source-NLL anchored velocity MSE from Phase-1 best.pt."""
    from flow2pc.distill.objectives import source_nll_per_dimension, validate_source_density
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
    from flow2pc.utils.experiment_protocols import dataset_tag
    from flow2pc.utils.metric_config import prepare
    from flow2pc.utils.tracking import (
        LocalLogger,
        log_population_metrics,
        metric_logger_config,
    )

    two_phase = recipe["two_phase"]
    if two_phase.get("phase") != "phase2_velocity_source_nll":
        raise ValueError("Expected two_phase.phase == 'phase2_velocity_source_nll'")

    _, exp_config = prepare(recipe["base_config"])
    training = exp_config.training
    seed = int(training.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = two_phase_base._resolve_device(device_override or training.get("device", "auto"))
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
    two_phase_base._require_fourier_gaussian_hclt(student)
    student.load_state_dict(phase1_payload["state_dict"], strict=True)

    train_x0 = data.train_marginals[0].flatten(1)
    val_x0 = data.validation_marginals[0].flatten(1)
    if not len(train_x0) or not len(val_x0):
        raise ValueError("Phase 2 requires nonempty train and validation marginals at t=0")
    t0 = float(data.times[0])

    total_steps = int(training.get("steps", 20000))
    batch_size = int(training.get("batch_size", 128))
    lr = float(training.get("lr", 0.0003))
    grad_clip = float(training.get("gradient_clip", 1.0))
    log_every = int(training.get("log_every", 100))
    validate_every = int(training.get("validate_every", 1000))
    checkpoint_every = int(training.get("checkpoint_every", 5000))
    val_batch_size = int(training.get("validation_batch_size", batch_size))

    source_nll_weight = float(two_phase["source_nll_weight"])
    tree_lr_scale = float(two_phase.get("tree_lr_scale", 0.1))
    t0_grad_scale = float(two_phase.get("t0_grad_scale", 1.0))
    warmup_steps = int(two_phase.get("warmup_steps", 1000))
    min_lr_ratio = float(two_phase.get("min_lr_ratio", 0.05))
    weight_decay = float(two_phase.get("weight_decay", 0.01))
    direct_val_samples = int(two_phase.get("direct_val_samples", 512))
    direct_val_seeds = [int(s) for s in two_phase.get("direct_val_seeds", DEFAULT_DIRECT_VAL_SEEDS)]

    if not math.isfinite(source_nll_weight) or source_nll_weight < 0.0:
        raise ValueError("source_nll_weight must be finite and nonnegative")

    normalized_t0_basis = compute_normalized_t0_basis(student, model_time=t0)
    optimizer, scheduler, trainable = build_phase2_optimizer_and_scheduler(
        student,
        lr=lr,
        tree_lr_scale=tree_lr_scale,
        weight_decay=weight_decay,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=min_lr_ratio,
    )

    validation_protocol = {
        "version": 1,
        "selection": PHASE2_SELECTION_TAG,
        "scope": "observed_rows",
        "observed_indices": list(data.observed_indices),
        "heldout_indices_excluded": list(data.heldout_indices),
        "population_split": "validation",
        "direct_val_samples": direct_val_samples,
        "direct_val_seeds": direct_val_seeds,
        "metric_space": exp_config.evaluation.get("metric_space", "dataset"),
        "raw_coordinates_float64": bool(
            exp_config.evaluation.get("raw_coordinates_float64", False)
        ),
        "note": "Observed validation direct-PC W1 selects best.pt; held-out times are excluded from selection",
    }

    resolved_two_phase = {
        **two_phase,
        "source_nll_weight": source_nll_weight,
        "tree_lr_scale": tree_lr_scale,
        "t0_grad_scale": t0_grad_scale,
        "warmup_steps": warmup_steps,
        "min_lr_ratio": min_lr_ratio,
        "weight_decay": weight_decay,
        "direct_val_samples": direct_val_samples,
        "direct_val_seeds": direct_val_seeds,
        "phase1_checkpoint": str(Path(phase1_ckpt).expanduser().resolve()),
        "phase1_checkpoint_sha256": phase1_sha,
        "phase1_step": phase1_payload.get("step"),
    }

    resuming = has_existing and resume
    source_rng = torch.Generator().manual_seed(seed + 30000)
    start_step = 0
    best = math.inf
    best_step = None

    if resuming:
        last_path = output / "checkpoints/last.pt"
        if not last_path.is_file() or last_path.stat().st_size == 0:
            raise FileNotFoundError(f"Phase-2 resume requires checkpoints/last.pt in {output}")
        resume_payload = torch.load(last_path, map_location="cpu", weights_only=False)
        start_step, best, best_step = _verify_phase2_resume(
            resume_payload,
            output=output,
            identity=identity,
            student_settings=exp_config.student,
            validation_protocol=validation_protocol,
            phase1_sha=phase1_sha,
            resolved_two_phase=resolved_two_phase,
            training=training,
            total_steps=total_steps,
        )
        student.load_state_dict(resume_payload["state_dict"], strict=True)
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        scheduler.load_state_dict(resume_payload["scheduler_state_dict"])
        two_phase_base._restore_rng_if_present(resume_payload.get("rng"))
        source_rng.set_state(resume_payload["source_rng"].cpu())
        two_phase_base._trim_metrics_after_step(output, start_step)
        print(
            f"[Phase 2] resuming at step {start_step}/{total_steps} "
            f"(best_obs_w1={best}, best_step={best_step})",
            flush=True,
        )

    output.mkdir(parents=True, exist_ok=True)
    (output / "checkpoints").mkdir(exist_ok=True)
    manifest = two_phase_base._write_run_metadata(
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
                    "scheduler_state_dict": scheduler.state_dict(),
                    "step": step,
                    "best_validation_loss": best,
                    "best_step": best_step,
                    "validation_protocol": validation_protocol,
                    "identity": identity,
                    "rng": _rng(),
                    "source_rng": source_rng.get_state(),
                    "training_config": asdict(exp_config),
                    "two_phase": resolved_two_phase,
                    "teacher_metadata": teacher.metadata,
                    "data_manifest": manifest,
                    "phase1_checkpoint": resolved_two_phase["phase1_checkpoint"],
                    "phase1_checkpoint_sha256": phase1_sha,
                },
                tmp,
            )

    obs_time_fields = tuple(f"val_direct_w1_t{i}" for i in data.observed_indices)
    fields = (
        "step",
        "loss",
        "velocity_mse",
        "train_source_nll_t0",
        "gradient_norm",
        "lr_leaf",
        "lr_tree",
        "validation_velocity_mse",
        "validation_source_nll_t0",
        "validation_observed_direct_w1",
        "selection_score",
        *obs_time_fields,
    )
    metrics_file = output / "metrics.csv"

    try:
        atomic_json(
            output / "status.json",
            {"status": "running", "phase": "phase2_velocity_source_nll"},
        )
        if not resuming:
            save_ckpt("last.pt", 0)
            init_src_nll = validate_source_density(student, val_x0, t0, val_batch_size)
            init_obs_w1, init_direct = validate_observed_direct_w1(
                student,
                data,
                exp_config.evaluation,
                device,
                samples=direct_val_samples,
                seeds=direct_val_seeds,
                batch_size=val_batch_size,
            )
            print(
                f"[Phase 2] init from Phase-1 step={phase1_payload.get('step')}: "
                f"val_source_nll(t=0)={init_src_nll:.6f}, "
                f"val_obs_direct_w1={init_obs_w1:.6f} (per_time={init_direct['per_time']}), "
                f"lambda={source_nll_weight}, lr={lr}, tree_lr_scale={tree_lr_scale}, "
                f"t0_grad_scale={t0_grad_scale}",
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
                vel_loss = velocity_mse(student, teacher, query)
                if source_nll_weight > 0.0:
                    src_rows = torch.randint(len(train_x0), (batch_size,), generator=source_rng)
                    src_batch = train_x0[src_rows].to(device)
                    src_nll = source_nll_per_dimension(student, src_batch, model_time=t0)
                    total_loss = vel_loss + source_nll_weight * src_nll
                    src_nll_val = float(src_nll.detach())
                else:
                    total_loss = vel_loss
                    src_nll_val = None
                if not torch.isfinite(total_loss):
                    raise FloatingPointError("Nonfinite Phase-2 combined distillation loss")
                total_loss.backward()
                damp_t0_leaf_gradients(student, normalized_t0_basis, t0_grad_scale)
                norm = torch.nn.utils.clip_grad_norm_(
                    trainable, grad_clip, error_if_nonfinite=True
                )
                optimizer.step()
                scheduler.step()

                val_vel = None
                val_src_nll = None
                val_obs_w1 = None
                selection_score = None
                per_time_w1 = {}
                if step == 1 or step % validate_every == 0 or step == total_steps:
                    student.eval()
                    val_vel = validate_metric(
                        student, teacher, data, training, device, sample_mfm_batch
                    )
                    val_src_nll = validate_source_density(
                        student, val_x0, t0, val_batch_size
                    )
                    val_obs_w1, direct_details = validate_observed_direct_w1(
                        student,
                        data,
                        exp_config.evaluation,
                        device,
                        samples=direct_val_samples,
                        seeds=direct_val_seeds,
                        batch_size=val_batch_size,
                    )
                    selection_score = val_obs_w1
                    per_time_w1 = {
                        f"val_direct_w1_t{k}": v
                        for k, v in direct_details["per_time"].items()
                    }
                    if selection_score < best:
                        best = selection_score
                        best_step = step
                        save_ckpt("best.pt", step)

                if step % log_every == 0 or val_obs_w1 is not None or step == total_steps:
                    lr_leaf = optimizer.param_groups[0]["lr"]
                    lr_tree = (
                        optimizer.param_groups[1]["lr"]
                        if len(optimizer.param_groups) > 1
                        else 0.0
                    )
                    row = {
                        "step": step,
                        "loss": float(total_loss.detach()),
                        "velocity_mse": float(vel_loss.detach()),
                        "train_source_nll_t0": src_nll_val,
                        "gradient_norm": float(norm),
                        "lr_leaf": lr_leaf,
                        "lr_tree": lr_tree,
                        "validation_velocity_mse": val_vel,
                        "validation_source_nll_t0": val_src_nll,
                        "validation_observed_direct_w1": val_obs_w1,
                        "selection_score": selection_score,
                        **{col: per_time_w1.get(col) for col in obs_time_fields},
                    }
                    writer.writerow(row)
                    stream.flush()
                    logger.log({k: v for k, v in row.items() if v is not None})
                    if val_obs_w1 is not None or step % (log_every * 5) == 0:
                        print(
                            f"[Phase 2] step {step}/{total_steps}: "
                            f"loss={total_loss.item():.6g}, vel_mse={vel_loss.item():.6g}, "
                            f"src_nll={src_nll_val}, val_obs_w1={val_obs_w1}, "
                            f"val_src_nll={val_src_nll}, val_vel={val_vel}, "
                            f"best={best:.6g} (step {best_step})",
                            flush=True,
                        )

                if step % checkpoint_every == 0 or step == total_steps or val_obs_w1 is not None:
                    save_ckpt(f"step_{step}.pt", step)
                    save_ckpt("last.pt", step)

        if exp_config.evaluation.get("enabled", True):
            selected_path = output / "checkpoints/best.pt"
            selected = torch.load(selected_path, map_location="cpu", weights_only=False)
            verify_student_identity(
                selected.get("identity"), identity, label="Selected Phase-2 student"
            )
            student.load_state_dict(selected["state_dict"], strict=True)
            report = evaluate(student, teacher, data, exp_config.evaluation, device, output)
            selected_src_nll = validate_source_density(student, val_x0, t0, val_batch_size)
            selected_obs_w1, selected_obs_details = validate_observed_direct_w1(
                student,
                data,
                exp_config.evaluation,
                device,
                samples=direct_val_samples,
                seeds=direct_val_seeds,
                batch_size=val_batch_size,
            )
            report["protocol"]["student_selection"] = PHASE2_SELECTION_TAG
            report["selection_protocol"] = validation_protocol
            report.update(
                checkpoint_step=selected["step"],
                checkpoint=str(selected_path.resolve()),
                checkpoint_sha256=sha256(selected_path),
                phase1_checkpoint=resolved_two_phase["phase1_checkpoint"],
                phase1_checkpoint_sha256=phase1_sha,
                val_source_nll_t0_at_selected=selected_src_nll,
                val_observed_direct_w1_at_selected=selected_obs_w1,
                val_observed_direct_w1_per_time=selected_obs_details["per_time"],
            )
            log_population_metrics(logger, report, output=output)
            (output / "evaluation.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )

        atomic_json(
            output / "status.json",
            {
                "status": "complete",
                "phase": "phase2_velocity_source_nll",
                "best_validation_loss": best,
                "best_selection_score": best,
                "best_step": best_step,
                "selection_protocol": validation_protocol,
            },
        )
    except BaseException as error:
        atomic_json(
            output / "status.json",
            {"status": "failed", "phase": "phase2_velocity_source_nll", "error": str(error)},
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
    if phase == "phase1_source_nll":
        return run_phase1_source_nll(recipe, device_override=device_override, resume=resume)
    if phase == "phase2_velocity_source_nll":
        return run_phase2_velocity_source_nll(
            recipe, device_override=device_override, resume=resume
        )
    raise ValueError(f"Unknown two_phase.phase in {config_path}: {phase!r}")


# ---------------------------------------------------------------------------
# Physical GPU 1 Launcher (Reuses Verified Policy Guards from Base Module)
# ---------------------------------------------------------------------------


def launch_jobs_on_gpu1(
    config_paths: list[Path],
    *,
    estimated_vram_mib: int,
    min_free_mib: int,
    workers: int,
    poll_seconds: int,
    resume: bool = False,
) -> None:
    """Schedule jobs strictly on physical GPU 1 within <=16 GiB cap and >=2 GiB floor."""
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if poll_seconds < 1:
        raise ValueError("poll_seconds must be >= 1")
    _, pinned_uuid, _ = two_phase_base.resolve_physical_gpu_1()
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
            _, current_uuid, _ = two_phase_base.resolve_physical_gpu_1()
            if current_uuid != pinned_uuid:
                raise RuntimeError(
                    f"Physical GPU 1 UUID changed during launch ({pinned_uuid} -> {current_uuid})"
                )
            lock_path = two_phase_base._gpu1_lock_path(current_uuid)
            with lock_path.open("a") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(poll_seconds)
                    continue
                active_procs = two_phase_base.repo_gpu_processes(current_uuid)
                # Conservatively reserve full estimate for every launched child until it exceeds it.
                external_repo_usage = sum(
                    vram for pid, vram in active_procs.items() if pid not in running
                )
                children_effective = sum(
                    max(task["estimated_vram_mib"], active_procs.get(pid, 0))
                    for pid, task in running.items()
                )
                starting_reserved = sum(
                    max(0, task["estimated_vram_mib"] - active_procs.get(pid, 0))
                    for pid, task in running.items()
                )
                ok, reason = two_phase_base.can_launch_on_gpu1(
                    expected_uuid=current_uuid,
                    estimated_vram_mib=estimated_vram_mib,
                    min_free_mib=min_free_mib,
                    starting_reserved_mib=starting_reserved,
                    repo_usage_mib=external_repo_usage + children_effective - starting_reserved,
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
                    time.sleep(2)
                    continue
                print(f"Waiting on GPU 1: {reason}", flush=True)

        if pending or running:
            time.sleep(poll_seconds)

    if failed:
        details = ", ".join(f"{cfg} (exit {code})" for cfg, code in failed)
        raise RuntimeError(f"One or more GPU 1 jobs failed: {details}")


# ---------------------------------------------------------------------------
# Preparation, Launch & Summarization
# ---------------------------------------------------------------------------


def _record_fold(record: dict) -> int | None:
    heldout = record.get("heldout_index")
    if isinstance(heldout, int) and not isinstance(heldout, bool):
        return heldout
    heldouts = record.get("heldout_indices")
    if isinstance(heldouts, list) and len(heldouts) == 1 and isinstance(heldouts[0], int):
        return heldouts[0]
    return None


def _resolve_nll_weights(profile: str, args) -> list[float]:
    if args.nll_weights is not None:
        return list(args.nll_weights)
    if profile == "st":
        return list(args.st_nll_weights)
    if profile == "cite100":
        return list(args.cite100_nll_weights)
    if profile in PROFILE_DEFAULTS:
        return list(PROFILE_DEFAULTS[profile]["nll_weights"])
    raise ValueError(
        f"No default source_nll_weight grid for profile {profile!r}; pass --nll-weights"
    )


def _resolve_phase1_schedule(profile: str, args) -> tuple[int, int, int]:
    defaults = PROFILE_DEFAULTS.get(profile, {"phase1_steps": 5000, "phase1_validate_every": 250})
    steps = args.phase1_steps if args.phase1_steps is not None else int(defaults["phase1_steps"])
    val_every = (
        args.phase1_validate_every
        if args.phase1_validate_every is not None
        else int(defaults["phase1_validate_every"])
    )
    warmup = (
        args.phase1_warmup_steps
        if args.phase1_warmup_steps is not None
        else max(1, steps // 20)
    )
    if warmup >= steps:
        raise ValueError(f"phase1 warmup_steps ({warmup}) must be < phase1 steps ({steps})")
    return steps, warmup, val_every


def _format_num(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def prepare_batches(args) -> list[Path]:
    import distill_main_results as base

    input_root = args.input.expanduser().resolve()
    source_root = args.source_root.expanduser().resolve()
    if not input_root.is_dir() or not (source_root / "mfm").is_dir():
        raise FileNotFoundError("Input directory and bundled MFM source root must exist")

    all_records = base.inventory(input_root, source_root)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    created_batches: list[Path] = []
    data_hashes: dict[str, str] = {}
    prov_cache: dict = {}

    for profile in args.profiles:
        matched = [
            r
            for r in all_records
            if r.get("profile") == profile
            and r.get("seed") == args.seed
            and _record_fold(r) in args.folds
        ]
        ready = [r for r in matched if r.get("status") == "ready"]
        if not ready:
            raise ValueError(
                f"No verified MFM teacher found for profile={profile!r}, "
                f"seed={args.seed}, folds={args.folds} under {input_root}"
            )

        nll_weights = _resolve_nll_weights(profile, args)
        p1_steps, p1_warmup, p1_val_every = _resolve_phase1_schedule(profile, args)
        combinations = list(
            itertools.product(
                nll_weights, args.lrs, args.tree_lr_scales, args.t0_grad_scales
            )
        )

        batch = args.output_root.expanduser().resolve() / profile / stamp
        batch.mkdir(parents=True, exist_ok=False)
        manifest_entries = []

        for record in ready:
            fold = _record_fold(record)
            provenance = (
                two_phase_base._build_native_provenance(
                    record, source_root, data_hashes, prov_cache
                )
                if record.get("kind") == "native"
                else None
            )
            rel = base.run_relative_path(record, input_root)
            for num_latents in args.num_latents:
                tag = f"hclt-h{num_latents}"
                p1_run = batch / "runs" / rel / tag / "phase1_source_nll"
                p1_cfg_path = batch / "configs" / rel / tag / "phase1_source_nll.yaml"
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
                    gradient_clip=args.gradient_clip,
                    log_every=args.log_every,
                    validate_every=args.validate_every,
                    checkpoint_every=args.checkpoint_every,
                )
                if profile == "st":
                    base_cfg["evaluation"]["raw_coordinates_float64"] = True
                base_cfg["wandb"]["group"] = f"{profile}-mfm-hclt"

                p1_base = copy.deepcopy(base_cfg)
                p1_base["output"]["dir"] = str(p1_run)
                p1_base["wandb"]["run_name"] = f"{profile}-mfm-f{fold}-h{num_latents}-p1-nll"
                p1_recipe = {
                    "two_phase": {
                        "phase": "phase1_source_nll",
                        "steps": p1_steps,
                        "batch_size": args.batch_size,
                        "lr": args.phase1_lr,
                        "warmup_steps": p1_warmup,
                        "min_lr_ratio": args.min_lr_ratio,
                        "weight_decay": args.weight_decay,
                        "gradient_clip": args.gradient_clip,
                        "validate_every": p1_val_every,
                        "log_every": min(50, p1_val_every),
                    },
                    "base_config": p1_base,
                }
                p1_cfg_path.write_text(yaml.safe_dump(p1_recipe, sort_keys=False))

                trials = []
                for idx, (lam, lr, tree_scale, t0_scale) in enumerate(combinations, start=1):
                    trial_name = (
                        f"trial-{idx:02d}_lam-{_format_num(lam)}_lr-{_format_num(lr)}"
                        f"_tree-{_format_num(tree_scale)}_t0g-{_format_num(t0_scale)}"
                    )
                    p2_run = batch / "runs" / rel / tag / "phase2_trials" / trial_name
                    p2_cfg_path = (
                        batch / "configs" / rel / tag / "phase2_trials" / f"{trial_name}.yaml"
                    )
                    p2_cfg_path.parent.mkdir(parents=True, exist_ok=True)

                    p2_base = copy.deepcopy(base_cfg)
                    p2_base["output"]["dir"] = str(p2_run)
                    p2_base["distillation"]["lr"] = float(lr)
                    p2_base["wandb"]["run_name"] = (
                        f"{profile}-mfm-f{fold}-h{num_latents}-p2-t{idx:02d}"
                    )
                    p2_recipe = {
                        "two_phase": {
                            "phase": "phase2_velocity_source_nll",
                            "trial": trial_name,
                            "source_nll_weight": float(lam),
                            "tree_lr_scale": float(tree_scale),
                            "t0_grad_scale": float(t0_scale),
                            "warmup_steps": args.warmup_steps,
                            "min_lr_ratio": args.min_lr_ratio,
                            "weight_decay": args.weight_decay,
                            "direct_val_samples": args.direct_val_samples,
                            "direct_val_seeds": list(args.direct_val_seeds),
                            "phase1_run_dir": str(p1_run),
                            "phase1_checkpoint": str(p1_run / "checkpoints/best.pt"),
                            "phase1_checkpoint_sha256": None,
                        },
                        "base_config": p2_base,
                    }
                    p2_cfg_path.write_text(yaml.safe_dump(p2_recipe, sort_keys=False))
                    trials.append(
                        {
                            "trial": trial_name,
                            "source_nll_weight": float(lam),
                            "lr": float(lr),
                            "tree_lr_scale": float(tree_scale),
                            "t0_grad_scale": float(t0_scale),
                            "warmup_steps": args.warmup_steps,
                            "config": str(p2_cfg_path),
                            "run": str(p2_run),
                        }
                    )

                manifest_entries.append(
                    {
                        "profile": profile,
                        "fold": fold,
                        "seed": args.seed,
                        "num_latents": num_latents,
                        "teacher_flow": record["flow"],
                        "phase1_config": str(p1_cfg_path),
                        "phase1_run": str(p1_run),
                        "phase2_trials": trials,
                    }
                )

        manifest = {
            "schema_version": 1,
            "profile": profile,
            "teacher": "mfm",
            "student": "hclt",
            "wandb_group": f"{profile}-mfm-hclt",
            "phase1_selection": PHASE1_SELECTION_TAG,
            "phase2_selection": PHASE2_SELECTION_TAG,
            "batch_dir": str(batch),
            "note": (
                "Held-out evaluation metrics in a tuning sweep rank hyperparameters "
                "and are tuning data, not independent test results."
            ),
            "entries": manifest_entries,
        }
        (batch / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        total_trials = sum(len(e["phase2_trials"]) for e in manifest_entries)
        print(
            f"Prepared {profile} two-phase batch: {batch} "
            f"({len(manifest_entries)} Phase-1 runs, {total_trials} Phase-2 trials)",
            flush=True,
        )
        created_batches.append(batch)

    return created_batches


def launch_batch(batch_dir: Path, args) -> None:
    """Run Phase 1, pin Phase-1 best.pt SHA256, then run Phase-2 trials on GPU 1."""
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

    # Pin verified Phase-1 best.pt SHA256 into all Phase-2 trial configs
    p2_configs = []
    for entry in manifest["entries"]:
        p1_run = Path(entry["phase1_run"])
        p1_status = json.loads((p1_run / "status.json").read_text())
        if p1_status.get("status") != "complete":
            raise RuntimeError(f"Phase 1 did not complete: {p1_run}")
        best_ckpt = p1_run / "checkpoints/best.pt"
        best_sha = sha256(best_ckpt)
        for trial in entry["phase2_trials"]:
            cfg_path = Path(trial["config"])
            recipe = yaml.safe_load(cfg_path.read_text())
            recipe["two_phase"]["phase1_checkpoint"] = str(best_ckpt.resolve())
            recipe["two_phase"]["phase1_checkpoint_sha256"] = best_sha
            cfg_path.write_text(yaml.safe_dump(recipe, sort_keys=False))

            status_path = Path(trial["run"]) / "status.json"
            if status_path.is_file() and json.loads(status_path.read_text()).get("status") == "complete":
                print(f"Skipping completed Phase 2: {trial['run']}", flush=True)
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
        profile = entry["profile"]
        fold = entry["fold"]
        heldout_key = str(fold)

        def _extract_row(trial_label: str, run_dir: Path, meta: dict) -> dict:
            status_path = run_dir / "status.json"
            eval_path = run_dir / "evaluation.json"
            status = json.loads(status_path.read_text()) if status_path.is_file() else {}
            report = json.loads(eval_path.read_text()) if eval_path.is_file() else {}
            by_time = report.get("by_time", {})
            t0_metrics = by_time.get("0", {})
            ho_metrics = by_time.get(heldout_key, {})
            return {
                "profile": profile,
                "fold": fold,
                "seed": entry["seed"],
                "num_latents": entry["num_latents"],
                "trial": trial_label,
                "source_nll_weight": meta.get("source_nll_weight"),
                "lr": meta.get("lr"),
                "tree_lr_scale": meta.get("tree_lr_scale"),
                "t0_grad_scale": meta.get("t0_grad_scale"),
                "warmup_steps": meta.get("warmup_steps"),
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
                "direct_pc_emd_heldout": ho_metrics.get("direct_pc_emd"),
                "direct_pc_emd_mean": report.get("direct_pc_emd_mean"),
                "paired_ode_rmse_heldout": ho_metrics.get("paired_ode_rmse"),
                "run": str(run_dir),
            }

        rows.append(_extract_row("phase1_source_nll", Path(entry["phase1_run"]), {}))
        for trial in entry["phase2_trials"]:
            rows.append(_extract_row(trial["trial"], Path(trial["run"]), trial))

    completed_p2 = [
        r
        for r in rows
        if r["trial"] != "phase1_source_nll"
        and r["status"] == "complete"
        and isinstance(r["direct_pc_emd_heldout"], (int, float))
    ]
    best_by_val_obs = (
        min(
            (r for r in completed_p2 if isinstance(r["best_selection_score"], (int, float))),
            key=lambda r: r["best_selection_score"],
            default=None,
        )
    )
    best_by_heldout_direct = (
        min(completed_p2, key=lambda r: r["direct_pc_emd_heldout"], default=None)
    )

    summary = {
        "batch_dir": str(batch),
        "profile": manifest.get("profile"),
        "note": manifest.get("note"),
        "best_by_observed_val_direct_w1": best_by_val_obs,
        "best_by_heldout_direct_pc_emd": best_by_heldout_direct,
        "rows": rows,
    }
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
        "--prepare", action="store_true", help="Prepare Phase-1 and Phase-2 tuning configs"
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

    parser.add_argument(
        "--profiles", nargs="+", default=["st", "cite100"], help="MFM dataset profiles to prepare"
    )
    parser.add_argument("--folds", nargs="+", type=int, default=[1])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-latents", nargs="+", type=int, default=[64])

    # Phase 1 (pure AdamW source_nll at t=0)
    parser.add_argument("--phase1-steps", type=int, default=None)
    parser.add_argument("--phase1-lr", type=float, default=0.003)
    parser.add_argument("--phase1-warmup-steps", type=int, default=None)
    parser.add_argument("--phase1-validate-every", type=int, default=None)

    # Phase 2 (velocity_mse + lambda * source_nll at t=0)
    parser.add_argument("--phase2-steps", type=int, default=40000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--validate-every", type=int, default=1000)
    parser.add_argument("--checkpoint-every", type=int, default=5000)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)

    # Tuning grid (defaults: 6 trials per dataset = 3 lambdas x 2 lrs, tree_lr_scale=0.1)
    parser.add_argument("--st-nll-weights", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    parser.add_argument("--cite100-nll-weights", nargs="+", type=float, default=[5.0, 10.0, 15.0])
    parser.add_argument(
        "--nll-weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional uniform source_nll_weight override for all profiles",
    )
    parser.add_argument("--lrs", nargs="+", type=float, default=[0.0001, 0.0003])
    parser.add_argument("--tree-lr-scales", nargs="+", type=float, default=[0.1])
    parser.add_argument("--t0-grad-scales", nargs="+", type=float, default=[1.0])

    # Observed-validation direct-W1 checkpoint selection
    parser.add_argument("--direct-val-samples", type=int, default=512)
    parser.add_argument(
        "--direct-val-seeds", nargs="+", type=int, default=list(DEFAULT_DIRECT_VAL_SEEDS)
    )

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
        default=2,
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
        invalid = (
            (args.phase1_steps is not None and args.phase1_steps < 1)
            or args.phase1_lr <= 0
            or args.phase2_steps < 1
            or args.batch_size < 1
            or args.warmup_steps < 0
            or args.warmup_steps >= args.phase2_steps
            or not 0.0 <= args.min_lr_ratio <= 1.0
            or args.weight_decay < 0.0
            or args.direct_val_samples < 1
            or not args.direct_val_seeds
            or any(h < 2 for h in args.num_latents)
            or any(lr <= 0 for lr in args.lrs)
            or any(s < 0 for s in args.tree_lr_scales)
            or any(not 0.0 <= g <= 1.0 for g in args.t0_grad_scales)
            or any(w < 0 for w in (args.nll_weights or []))
            or any(w < 0 for w in args.st_nll_weights)
            or any(w < 0 for w in args.cite100_nll_weights)
        )
        if invalid:
            parser.error("Invalid Phase-1 or Phase-2 tuning hyperparameters")
        prepare_batches(args)
    elif args.launch:
        ok = (
            1 <= args.estimated_vram_mib <= CAP_MIB
            and args.min_free_mib >= FLOOR_MIB
            and args.workers >= 1
            and args.poll_seconds >= 1
        )
        if not ok:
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
