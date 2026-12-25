#!/usr/bin/env python3
"""Prepare, summarize, or launch MFM/MMFM joint source_nll(t=0) + velocity_mse runs.

Base recipes mirror the verified completed runs in ``outputs/distill/combine-loss/``
and ``outputs/distill/phase 1/`` with:
  - Joint 1-phase objective: ``velocity_mse + source_nll_weight * source_nll(t=0)``
  - Checkpoint selection: ``direct_w1`` (retrospective tuning diagnostic, not an
    independent test)
  - Physical GPU 1 only, <= 16 GB combined worker VRAM budget

Default mode (no ``--prepare``/``--launch``) inspects verified teachers and prints
the planned job matrix without writing files or touching GPUs.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from flow2pc.utils.config import load_config
from flow2pc.utils.gpu_budget import (
    PHYSICAL_GPU,
    process_memory_bytes,
    worker_allocation_bytes,
)
from flow2pc.utils.gpu_queue import gpu_inventory, stop_workers

DEFAULT_MFM_INPUT = ROOT / "outputs/pretrain/mfm/main results"
DEFAULT_MMFM_INPUT = ROOT / "outputs/pretrain/mmfm/main results"
DEFAULT_MMFM_ST_CHECKPOINT = (
    ROOT
    / "outputs/pretrain/mmfm/tuning/st_tuning"
    / "20261123T160931Z-70b508e1/holdout1-m0.4-lr0.01-seed42/checkpoints/best.pt"
)
DEFAULT_MFM_SOURCE = ROOT / "src/flow2pc/pretrain/models/mfm/_source"
DEFAULT_OUTPUT_ROOT = ROOT / "outputs/distill/source-nll-direct"
DEFAULT_TUNING_V2_OUTPUT_ROOT = DEFAULT_OUTPUT_ROOT / "tuning-remaining-v2"
DEFAULT_TUNING_V3_OUTPUT_ROOT = DEFAULT_OUTPUT_ROOT / "tuning-remaining-v3"
DEFAULT_TUNING_V4_OUTPUT_ROOT = DEFAULT_OUTPUT_ROOT / "tuning-remaining-v4"
DEFAULT_TUNING_V5_OUTPUT_ROOT = DEFAULT_OUTPUT_ROOT / "tuning-remaining-v5"
DEFAULT_REMAINING_7_OUTPUT_ROOT = DEFAULT_OUTPUT_ROOT / "remaining-7"
DEFAULT_KNOT_VALIDATION_BANK = (
    ROOT
    / "outputs/distill/combine-loss/mfm-nll/tuning/knot"
    / "20261127T103437Z-0adf3e43/validation_bank_seed-2025.npz"
)
DEFAULT_CELL_TRACKING_PHASE1_REPORTS: dict[str, Path] = {
    "mfm": (
        ROOT
        / "outputs/distill/phase 1/phase1-reevaluation/20261203T172057Z-364c821b"
        / "runs/mfm/cell_tracking/20261129T084701Z-3898d97b/runs/hclt/evaluation.json"
    ),
    "mmfm": (
        ROOT
        / "outputs/distill/phase 1/phase1-reevaluation/20261204T033950Z-1dfb0bba"
        / "runs/mmfm/cell_tracking/20261130T025225Z-a3dea4ac/runs/all-times/seed-42/hclt/evaluation.json"
    ),
}
BASELINE_SWEEP_BATCH = "20261206T181551Z-798daf42"
TUNING_V2_SWEEP_BATCH = "tuning-remaining-v2/20261208T022108Z-8f8c8e10"
TUNING_V3_SWEEP_BATCH = "tuning-remaining-v3/20261209T160916Z-51c44389"
TUNING_V4_SWEEP_BATCH = "tuning-remaining-v4/20261210T183645Z-df3ab4e4"
TUNING_V5_SWEEP_BATCH = "tuning-remaining-v5/20261212T023245Z-5640a78b"

REMAINING_7_PROFILES = (
    "arch",
    "beijing",
    "cell_tracking",
    "gom",
    "knot",
    "lidar",
    "sphere",
)
LOW_DIM_PROFILES = (
    "cite5",
    "multi5",
    "eb5",
    "eb_pca5",
    "st",
    *REMAINING_7_PROFILES,
)
HIGH_DIM_PROFILES = ("cite50", "cite100", "multi50", "multi100")
DEFAULT_LOW_DIM_WEIGHTS = (0.5, 1.0, 1.5, 2.0)
DEFAULT_HIGH_DIM_WEIGHTS = (1.0, 2.0, 3.0, 5.0)
REMAINING_V2_TARGETS: tuple[tuple[str, str], ...] = (
    ("mfm", "st"),
    ("mfm", "cite50"),
    ("mfm", "cite100"),
    ("mfm", "multi50"),
    ("mfm", "multi100"),
    ("mmfm", "eb_pca5"),
    ("mmfm", "st"),
    ("mmfm", "cite50"),
    ("mmfm", "cite100"),
    ("mmfm", "multi50"),
    ("mmfm", "multi100"),
)
REMAINING_V3_TARGETS: tuple[tuple[str, str], ...] = (
    ("mfm", "cite50"),
    ("mfm", "cite100"),
    ("mfm", "multi50"),
    ("mfm", "multi100"),
    ("mmfm", "st"),
    ("mmfm", "cite50"),
    ("mmfm", "cite100"),
    ("mmfm", "multi50"),
    ("mmfm", "multi100"),
)
REMAINING_V4_TARGETS: tuple[tuple[str, str], ...] = REMAINING_V3_TARGETS
REMAINING_V5_TARGETS: tuple[tuple[str, str], ...] = REMAINING_V4_TARGETS
REMAINING_7_TARGETS: tuple[tuple[str, str], ...] = tuple(
    (method, profile)
    for method in ("mfm", "mmfm")
    for profile in REMAINING_7_PROFILES
)
# remaining-7-v3: only the "mild query-shift" pairs from the remaining-7 diagnostics.
REMAINING_7_V3_TARGETS: tuple[tuple[str, str], ...] = (
    ("mmfm", "lidar"),
    ("mmfm", "sphere"),
    ("mfm", "lidar"),
    ("mfm", "sphere"),
)
# remaining-7-v4: single-phase total-loss follow-up for pairs that were not
# promoted. MFM LiDAR/Sphere are excluded because their remaining-7-v3 batch is
# resumed in place; MMFM Beijing and Knot (both methods) are excluded because
# the untrained step-1 student beat every trained checkpoint.
REMAINING_7_V4_TARGETS: tuple[tuple[str, str], ...] = (
    ("mmfm", "lidar"),
    ("mmfm", "sphere"),
    ("mfm", "cell_tracking"),
    ("mfm", "gom"),
    ("mmfm", "cell_tracking"),
)
ALL_PROFILE_CHOICES = (
    "cite5",
    "cite50",
    "cite100",
    "multi5",
    "multi50",
    "multi100",
    "eb",
    "eb5",
    "eb_pca5",
    "st",
    *REMAINING_7_PROFILES,
)
DEFAULT_PROFILES = (
    "cite5",
    "cite50",
    "cite100",
    "multi5",
    "multi50",
    "multi100",
    "eb",
    "st",
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def expand_profiles(method: str, requested: list[str] | tuple[str, ...]) -> list[str]:
    """Resolve friendly profile names (including ``eb``) per teacher method."""
    resolved = []
    for name in requested:
        if name == "eb":
            mapped = "eb5" if method == "mfm" else "eb_pca5"
        elif method == "mfm" and name == "eb_pca5":
            continue
        elif method == "mmfm" and name == "eb5":
            continue
        else:
            mapped = name
        if mapped not in resolved:
            resolved.append(mapped)
    return resolved


def default_weights_for_profile(profile: str) -> tuple[float, ...]:
    if profile in LOW_DIM_PROFILES:
        return DEFAULT_LOW_DIM_WEIGHTS
    if profile in HIGH_DIM_PROFILES:
        return DEFAULT_HIGH_DIM_WEIGHTS
    raise ValueError(f"Unsupported profile for source-NLL defaults: {profile}")


def _weight_tag(weight: float) -> str:
    return f"{float(weight):g}"


def _lr_tag(lr: float) -> str:
    return f"{float(lr):.6g}"


def remaining_v2_trials(
    method: str,
    profile: str,
    *,
    steps_override: int | None = None,
    gradient_clip: float = 1.0,
) -> list[dict]:
    """Return evidence-based per-regime tuning trials for the 11 remaining pairs.

    Pairs already promoted into ``outputs/distill/source-nll-direct/main_results``
    (MFM: eb5, multi5, cite5; MMFM: multi5, cite5) return an empty list.
    """
    if (method, profile) not in REMAINING_V2_TARGETS:
        return []

    def _entry(
        weight: float,
        lr: float,
        *,
        num_latents: int = 64,
        time_embedding_dim: int = 32,
        default_steps: int = 40000,
    ) -> dict:
        return {
            "weight": float(weight),
            "lr": float(lr),
            "num_latents": int(num_latents),
            "time_embedding_dim": int(time_embedding_dim),
            "steps": int(steps_override) if steps_override is not None else int(default_steps),
            "gradient_clip": float(gradient_clip),
        }

    if profile == "st":
        # Both MFM/ST and MMFM/ST were over-anchored (vel ~ 0.01-0.04 << weighted_nll)
        # and still evolving/improving near 40k steps; use smaller lambdas and 60k steps.
        trials = [
            _entry(w, 3e-4, num_latents=64, time_embedding_dim=32, default_steps=60000)
            for w in (0.02, 0.05, 0.1, 0.25)
        ]
        trials.extend(
            _entry(w, 1e-3, num_latents=64, time_embedding_dim=32, default_steps=60000)
            for w in (0.05, 0.1)
        )
        return trials

    if method == "mmfm" and profile == "eb_pca5":
        # Best step > 1 monotonically improved with lambda (0.5 -> 2.0) and was still
        # decreasing at step 40k; test stronger t=0 anchoring, lower lr, capacity & tdim.
        trials = [
            _entry(w, lr, num_latents=64, time_embedding_dim=32, default_steps=60000)
            for lr in (3e-4, 1e-3)
            for w in (4.0, 8.0, 12.0)
        ]
        trials.append(
            _entry(8.0, 3e-4, num_latents=128, time_embedding_dim=32, default_steps=60000)
        )
        trials.append(
            _entry(8.0, 3e-4, num_latents=64, time_embedding_dim=16, default_steps=60000)
        )
        return trials

    if method == "mfm" and profile in HIGH_DIM_PROFILES:
        # MFM 50D/100D ODE rollout already matches teacher (~38.4 vs 38.6 on cite50),
        # while direct_w1 drifts due to weak t=0 anchoring. Cap lambda <= 30 and bump
        # training steps to 60k so velocity_mse converges under stronger anchoring & lower lr.
        trials = [
            _entry(w, 1e-4, num_latents=64, time_embedding_dim=32, default_steps=60000)
            for w in (10.0, 15.0, 20.0, 30.0)
        ]
        trials.extend(
            _entry(w, 3e-4, num_latents=64, time_embedding_dim=32, default_steps=60000)
            for w in (15.0, 30.0)
        )
        return trials

    if method == "mmfm" and profile in HIGH_DIM_PROFILES:
        # MMFM 50D/100D had clean grad_norm (0.66-0.95) and benefited from lambda=5,
        # but plateaued +13.5% to +20.2% above teacher. Keep lambda <= 30 and bump
        # steps to 60k whenever lambda is increased above the baseline max (5.0).
        trials = [
            _entry(5.0, 3e-4, num_latents=64, time_embedding_dim=32, default_steps=40000),
            _entry(10.0, 3e-4, num_latents=64, time_embedding_dim=32, default_steps=60000),
            _entry(20.0, 3e-4, num_latents=64, time_embedding_dim=32, default_steps=60000),
            _entry(10.0, 3e-4, num_latents=128, time_embedding_dim=32, default_steps=60000),
            _entry(10.0, 3e-4, num_latents=64, time_embedding_dim=16, default_steps=60000),
            _entry(10.0, 1e-3, num_latents=128, time_embedding_dim=32, default_steps=60000),
        ]
        return trials

    return []


def remaining_v3_trials(
    method: str,
    profile: str,
    *,
    steps_override: int | None = None,
) -> list[dict]:
    """Return compact 3-run-per-dataset tuning trials for the 9 remaining pairs (27 runs).

    Excludes all 7 pairs already promoted to ``main_results`` (MFM: eb5, multi5, cite5,
    st; MMFM: multi5, cite5, eb_pca5). Uses ``min_selection_step=1000`` to prevent
    step-1 variance-shrinkage hijacking on low-frequency Fourier bases and cosine LR
    annealing (``min_lr_ratio=0.05``) for fast early travel + smooth late convergence.
    """
    if (method, profile) not in REMAINING_V3_TARGETS:
        return []

    def _entry(
        weight: float,
        lr: float,
        *,
        num_latents: int = 64,
        time_embedding_dim: int = 16,
        default_steps: int = 60000,
        batch_size: int = 128,
        gradient_clip: float = 1.0,
    ) -> dict:
        actual_steps = int(steps_override) if steps_override is not None else int(default_steps)
        min_sel = 1 if actual_steps < 2 else min(1000, actual_steps)
        return {
            "weight": float(weight),
            "lr": float(lr),
            "num_latents": int(num_latents),
            "time_embedding_dim": int(time_embedding_dim),
            "steps": actual_steps,
            "batch_size": int(batch_size),
            "gradient_clip": float(gradient_clip),
            "min_selection_step": int(min_sel),
            "lr_schedule": "cosine",
            "min_lr_ratio": 0.05,
        }

    if method == "mmfm" and profile == "st":
        # B2 lr=1e-3, lambda=0.05 reached 115.49 vs teacher 110.64 (v_nll still dropping
        # at 60k; lambda=0.1 was already over-anchored). Probe [0.025, 0.05] with cosine
        # LR and 128-latent boundary refinement.
        return [
            _entry(0.025, 1e-3, num_latents=64, time_embedding_dim=32, default_steps=60000),
            _entry(0.05, 1.5e-3, num_latents=64, time_embedding_dim=32, default_steps=60000),
            _entry(0.035, 1e-3, num_latents=128, time_embedding_dim=32, default_steps=60000),
        ]

    if method == "mfm" and profile in HIGH_DIM_PROFILES:
        # Raw unnormalized PCA coordinates (velocity_mse ~ 80-280, grad_norm ~ 150-900):
        # B2 hit boundary at lambda=30, step=60k under throttled gradient_clip=1.0.
        # Unthrottle clip to 5.0, raise lambda to 50-80, use cosine lr=6e-4 and tdim=12/16.
        return [
            _entry(
                50.0,
                6e-4,
                num_latents=64,
                time_embedding_dim=16,
                default_steps=60000,
                gradient_clip=5.0,
            ),
            _entry(
                80.0,
                6e-4,
                num_latents=64,
                time_embedding_dim=12,
                default_steps=60000,
                gradient_clip=5.0,
            ),
            _entry(
                60.0,
                6e-4,
                num_latents=128,
                time_embedding_dim=16,
                default_steps=60000,
                gradient_clip=5.0,
            ),
        ]

    if method == "mmfm" and profile in HIGH_DIM_PROFILES:
        # Z-scored coordinates (velocity_mse ~ 0.4-1.1, source_nll/D ~ 1.25):
        # B2 tdim=16 had the best trained (step>1) val W1 across all trials (53.05 cite50,
        # 58.40 cite100, 68.73 multi100) but was hijacked by step=1 and overfit t=0 at
        # lambda>=10. Use lambda in {3.5, 5.0}, low-freq full-rank tdim in {12, 16},
        # batch_size=256, and cosine lr=5e-4 with min_selection_step=1000.
        return [
            _entry(
                5.0,
                5e-4,
                num_latents=64,
                time_embedding_dim=16,
                default_steps=45000,
                batch_size=256,
            ),
            _entry(
                3.5,
                5e-4,
                num_latents=64,
                time_embedding_dim=12,
                default_steps=45000,
                batch_size=256,
            ),
            _entry(
                3.5,
                5e-4,
                num_latents=128,
                time_embedding_dim=12,
                default_steps=45000,
                batch_size=256,
            ),
        ]

    return []


def remaining_v4_trials(
    method: str,
    profile: str,
    *,
    steps_override: int | None = None,
) -> list[dict]:
    """Return compact 3-run-per-dataset Round-4 tuning trials for the 9 remaining pairs (27 runs).

    Synthesized from Rounds 1-3 diagnostics:
      - MFM cite50/100: unthrottle raw-PCA gradient_clip=20.0 with batch_size=256,
        cosine lr=8e-4 (min_lr_ratio=0.1), probe lambda in {60, 70, 85} across tdim=16
        and ultra-low-frequency non-collapsing tdim=6.
      - MFM multi50/100: bracket the [40, 50] sweet spot (avoiding >=60 early degradation)
        under gradient_clip=20.0, batch_size=256, lr in {8e-4, 1e-3}, and tdim in {6, 16}.
      - MMFM cite50/100 & multi50/100: curb stochastic-bridge variance inflation on top PCs
        by raising lambda to {7.5, 8.0, 12.0} at 60k steps, batch_size=256, cosine lr=5e-4
        (min_lr_ratio=0.1) across tdim=16 and non-oscillatory tdim=6.
      - MMFM st: restore constant lr=1e-3 (which reached 115.49 in Round 2 before cosine
        prematurely annealed in Round 3), extend to 80k steps, and bracket lambda in
        {0.055, 0.06, 0.075} across batch_size in {128, 256} and num_latents in {64, 128}.
    """
    if (method, profile) not in REMAINING_V4_TARGETS:
        return []

    def _entry(
        weight: float,
        lr: float,
        *,
        num_latents: int = 64,
        time_embedding_dim: int = 16,
        default_steps: int = 60000,
        batch_size: int = 256,
        gradient_clip: float = 1.0,
        lr_schedule: str = "cosine",
        min_lr_ratio: float = 0.1,
    ) -> dict:
        actual_steps = int(steps_override) if steps_override is not None else int(default_steps)
        min_sel = 1 if actual_steps < 2 else min(1000, actual_steps)
        actual_min_ratio = 0.0 if lr_schedule == "constant" else float(min_lr_ratio)
        return {
            "weight": float(weight),
            "lr": float(lr),
            "num_latents": int(num_latents),
            "time_embedding_dim": int(time_embedding_dim),
            "steps": actual_steps,
            "batch_size": int(batch_size),
            "gradient_clip": float(gradient_clip),
            "min_selection_step": int(min_sel),
            "lr_schedule": str(lr_schedule),
            "min_lr_ratio": actual_min_ratio,
        }

    if method == "mfm" and profile in ("cite50", "cite100"):
        return [
            _entry(
                60.0,
                8e-4,
                num_latents=64,
                time_embedding_dim=16,
                default_steps=60000,
                batch_size=256,
                gradient_clip=20.0,
            ),
            _entry(
                85.0,
                8e-4,
                num_latents=64,
                time_embedding_dim=16,
                default_steps=60000,
                batch_size=256,
                gradient_clip=20.0,
            ),
            _entry(
                70.0,
                8e-4,
                num_latents=64,
                time_embedding_dim=6,
                default_steps=60000,
                batch_size=256,
                gradient_clip=20.0,
            ),
        ]

    if method == "mfm" and profile in ("multi50", "multi100"):
        return [
            _entry(
                40.0,
                8e-4,
                num_latents=64,
                time_embedding_dim=16,
                default_steps=60000,
                batch_size=256,
                gradient_clip=20.0,
            ),
            _entry(
                50.0,
                1e-3,
                num_latents=64,
                time_embedding_dim=16,
                default_steps=60000,
                batch_size=256,
                gradient_clip=20.0,
            ),
            _entry(
                45.0,
                8e-4,
                num_latents=64,
                time_embedding_dim=6,
                default_steps=60000,
                batch_size=256,
                gradient_clip=20.0,
            ),
        ]

    if method == "mmfm" and profile in HIGH_DIM_PROFILES:
        return [
            _entry(
                8.0,
                5e-4,
                num_latents=64,
                time_embedding_dim=16,
                default_steps=60000,
                batch_size=256,
                gradient_clip=1.0,
            ),
            _entry(
                12.0,
                5e-4,
                num_latents=64,
                time_embedding_dim=16,
                default_steps=60000,
                batch_size=256,
                gradient_clip=1.0,
            ),
            _entry(
                7.5,
                5e-4,
                num_latents=64,
                time_embedding_dim=6,
                default_steps=60000,
                batch_size=256,
                gradient_clip=1.0,
            ),
        ]

    if method == "mmfm" and profile == "st":
        return [
            _entry(
                0.055,
                1e-3,
                num_latents=64,
                time_embedding_dim=32,
                default_steps=80000,
                batch_size=256,
                gradient_clip=1.0,
                lr_schedule="constant",
            ),
            _entry(
                0.075,
                1e-3,
                num_latents=64,
                time_embedding_dim=32,
                default_steps=80000,
                batch_size=128,
                gradient_clip=1.0,
                lr_schedule="constant",
            ),
            _entry(
                0.06,
                1e-3,
                num_latents=128,
                time_embedding_dim=32,
                default_steps=80000,
                batch_size=128,
                gradient_clip=1.0,
                lr_schedule="constant",
            ),
        ]

    return []


def remaining_v5_trials(
    method: str,
    profile: str,
    *,
    steps_override: int | None = None,
) -> list[dict]:
    """Return compact 3-run-per-dataset Round-5 tuning trials for the 9 remaining pairs (27 runs).

    Synthesized from Rounds 1-4 trajectory, covariance, and transition-entropy diagnostics:
      - Across all 50D/100D runs, 1/D loss normalization + tight gradient_clip left HCLT
        transition entropy stuck at 78%-88% (vs 47%-62% on promoted 2D/5D models), under-fitting
        cross-coordinate correlations (||off_Cov_S|| ~ 0.45 * ||off_Cov_T||).
      - MFM cite50/100: Round 4 hit step 59k-60k and upper lambda=85 boundaries while raw-PCA
        gradients (p50/p90 ~ 135-280 / 550-1220) were still clipped 7x-60x by gc=20. Raise
        gradient_clip=50.0, extend to 75k steps, and probe lambda in {80, 95, 110} across
        tdim in {16, 20}, lr in {1.0e-3, 1.2e-3}, and num_latents in {64, 128}.
      - MFM multi50/100: Round 4 winner (tdim=16, lr=1e-3, gc=20, lambda=50) peaked at step
        59k/60k on multi50 under heavy clipping (gnorm p50/p90 ~ 240-477 / 1436-2384). Raise
        gradient_clip=50.0, extend to 75k steps, and probe lambda in {50, 55, 65} across
        tdim in {16, 20}, lr in {1.1e-3, 1.2e-3, 1.3e-3}, and num_latents in {64, 128}.
      - MMFM cite50/100: Round 4 ultra-smooth tdim=6 won on both cite50 (49.03) and cite100
        (54.95 @ step 58k/60k, +34% off-diagonal covariance), while gc=1.0 choked lambda>=8
        (gnorm 2.9-6.9). Unthrottle gradient_clip=10.0 with lr in {8e-4, 1e-3}, lambda in
        {8, 9, 10}, and pair 128-latent capacity with both tdim=6 and tdim=16.
      - MMFM multi50/100: Round 4 tdim=16 won on multi100 (65.90) and tied multi50 (62.33)
        while tdim=6 underfit velocity, but gc=1.0 + lr=5e-4 choked lambda in {8, 12} at step
        26k-27k. Unthrottle gradient_clip=10.0 with lr in {8e-4, 1e-3}, lambda in {8, 9, 10},
        and test 128-latent covariance capacity across tdim=16 and smooth mid-band tdim=20.
      - MMFM st: All prior rounds used high-frequency tdim=32 (PyTorch k=16 RNG jump max|f|=2.11);
        test low-frequency tdim in {16, 20} for the first time on ST at batch_size=128, 80k steps,
        comparing gentle cosine annealing (min_lr_ratio=0.25) at lambda in {0.065, 0.08} against
        a controlled constant lr=1e-3 ablation at Round 2's winning lambda=0.05.
    """
    if (method, profile) not in REMAINING_V5_TARGETS:
        return []

    def _entry(
        weight: float,
        lr: float,
        *,
        num_latents: int = 64,
        time_embedding_dim: int = 16,
        default_steps: int = 60000,
        batch_size: int = 256,
        gradient_clip: float = 10.0,
        lr_schedule: str = "cosine",
        min_lr_ratio: float = 0.1,
    ) -> dict:
        actual_steps = int(steps_override) if steps_override is not None else int(default_steps)
        min_sel = 1 if actual_steps < 2 else min(1000, actual_steps)
        actual_min_ratio = 0.0 if lr_schedule == "constant" else float(min_lr_ratio)
        return {
            "weight": float(weight),
            "lr": float(lr),
            "num_latents": int(num_latents),
            "time_embedding_dim": int(time_embedding_dim),
            "steps": actual_steps,
            "batch_size": int(batch_size),
            "gradient_clip": float(gradient_clip),
            "min_selection_step": int(min_sel),
            "lr_schedule": str(lr_schedule),
            "min_lr_ratio": actual_min_ratio,
        }

    if method == "mfm" and profile in ("cite50", "cite100"):
        return [
            _entry(
                95.0,
                1.2e-3,
                num_latents=64,
                time_embedding_dim=16,
                default_steps=75000,
                batch_size=256,
                gradient_clip=50.0,
            ),
            _entry(
                80.0,
                1e-3,
                num_latents=128,
                time_embedding_dim=16,
                default_steps=75000,
                batch_size=256,
                gradient_clip=50.0,
            ),
            _entry(
                110.0,
                1e-3,
                num_latents=64,
                time_embedding_dim=20,
                default_steps=75000,
                batch_size=256,
                gradient_clip=50.0,
            ),
        ]

    if method == "mfm" and profile in ("multi50", "multi100"):
        return [
            _entry(
                55.0,
                1.3e-3,
                num_latents=64,
                time_embedding_dim=16,
                default_steps=75000,
                batch_size=256,
                gradient_clip=50.0,
            ),
            _entry(
                50.0,
                1.1e-3,
                num_latents=128,
                time_embedding_dim=16,
                default_steps=75000,
                batch_size=256,
                gradient_clip=50.0,
            ),
            _entry(
                65.0,
                1.2e-3,
                num_latents=64,
                time_embedding_dim=20,
                default_steps=75000,
                batch_size=256,
                gradient_clip=50.0,
            ),
        ]

    if method == "mmfm" and profile in ("cite50", "cite100"):
        return [
            _entry(
                9.0,
                1e-3,
                num_latents=64,
                time_embedding_dim=6,
                default_steps=60000,
                batch_size=256,
                gradient_clip=10.0,
            ),
            _entry(
                8.0,
                8e-4,
                num_latents=128,
                time_embedding_dim=6,
                default_steps=60000,
                batch_size=256,
                gradient_clip=10.0,
            ),
            _entry(
                10.0,
                1e-3,
                num_latents=128,
                time_embedding_dim=16,
                default_steps=60000,
                batch_size=256,
                gradient_clip=10.0,
            ),
        ]

    if method == "mmfm" and profile in ("multi50", "multi100"):
        return [
            _entry(
                9.0,
                1e-3,
                num_latents=64,
                time_embedding_dim=16,
                default_steps=60000,
                batch_size=256,
                gradient_clip=10.0,
            ),
            _entry(
                10.0,
                8e-4,
                num_latents=128,
                time_embedding_dim=16,
                default_steps=60000,
                batch_size=256,
                gradient_clip=10.0,
            ),
            _entry(
                8.0,
                1e-3,
                num_latents=128,
                time_embedding_dim=20,
                default_steps=60000,
                batch_size=256,
                gradient_clip=10.0,
            ),
        ]

    if method == "mmfm" and profile == "st":
        return [
            _entry(
                0.065,
                1e-3,
                num_latents=64,
                time_embedding_dim=16,
                default_steps=80000,
                batch_size=128,
                gradient_clip=1.0,
                lr_schedule="cosine",
                min_lr_ratio=0.25,
            ),
            _entry(
                0.08,
                1e-3,
                num_latents=64,
                time_embedding_dim=20,
                default_steps=80000,
                batch_size=128,
                gradient_clip=1.0,
                lr_schedule="cosine",
                min_lr_ratio=0.25,
            ),
            _entry(
                0.05,
                1e-3,
                num_latents=64,
                time_embedding_dim=16,
                default_steps=80000,
                batch_size=128,
                gradient_clip=1.0,
                lr_schedule="constant",
            ),
        ]

    return []


def remaining_7_trials(
    method: str,
    profile: str,
    *,
    steps_override: int | None = None,
) -> list[dict]:
    """Return low-dim joint source-NLL + velocity-MSE sweep trials for the 7 remaining datasets.

    Covers the 7 low-dimensional (1D-3D) benchmark datasets not yet in
    ``outputs/distill/source-nll-direct/main_results``:
    ``arch``, ``beijing``, ``cell_tracking``, ``gom``, ``knot``, ``lidar``, ``sphere``
    across both ``mfm`` and ``mmfm`` (14 pairs x 4 weights = 56 runs).
    """
    if (method, profile) not in REMAINING_7_TARGETS:
        return []
    steps_val = int(steps_override) if steps_override is not None else 40000
    min_sel = min(1000, steps_val)
    return [
        {
            "weight": float(weight),
            "lr": 1e-3,
            "num_latents": 64,
            "time_embedding_dim": 32,
            "steps": steps_val,
            "batch_size": 128,
            "gradient_clip": 1.0,
            "min_selection_step": min_sel,
            "lr_schedule": "constant",
            "min_lr_ratio": 0.0,
        }
        for weight in DEFAULT_LOW_DIM_WEIGHTS
    ]


def remaining_7_v2_trials(method, profile, *, steps_override=None):
    """52-run direct-sampling screening grid; validation alone ranks trials."""
    if (method, profile) not in REMAINING_7_TARGETS:
        return []
    if profile in ("beijing", "gom", "lidar", "sphere"):
        weights, lrs = (0.05, 0.1, 0.25, 0.5), (3e-4,)
    elif profile == "cell_tracking":
        weights = (0.5, 1.0) if method == "mfm" else (1.0, 1.5)
        lrs = (1e-4, 3e-4)
    elif profile == "knot":
        weights = (1.0, 2.0) if method == "mfm" else (1.5, 2.0)
        lrs = (1e-4, 3e-4)
    else:
        weights, lrs = ((1.0,) if method == "mfm" else (2.0,)), (1e-4, 3e-4)
    steps = 10000 if steps_override is None else int(steps_override)
    if steps < 250:
        raise ValueError("remaining-7-v2 requires at least 250 steps")
    return [dict(weight=weight, lr=lr, num_latents=64, time_embedding_dim=32,
                 steps=steps, batch_size=128, gradient_clip=1.0,
                 min_selection_step=250, lr_schedule="constant", min_lr_ratio=0.0,
                 early_validate_every=250, early_validate_until=2000,
                 validate_initial=True)
            for weight in weights for lr in lrs]


def remaining_7_v3_trials(method, profile, *, steps_override=None):
    """Follow-up grid for LiDAR/Sphere; validation alone ranks trials.

    MMFM pairs were still improving at 40k with lr 1e-3, so they get a longer
    cosine schedule and a capacity axis. MFM pairs peaked near 10k and then
    drifted, so they get a shorter budget with a lower constant LR or cosine decay.
    Both use source-NLL weights below the previous minimum (0.5).
    """
    if (method, profile) not in REMAINING_7_V3_TARGETS:
        return []
    weights = (0.1, 0.25, 0.5)
    if method == "mmfm":
        steps = 60000 if steps_override is None else int(steps_override)
        settings = [(1e-3, "cosine", 0.05, latents) for latents in (64, 128)]
    else:
        steps = 20000 if steps_override is None else int(steps_override)
        settings = [(3e-4, "constant", 0.0, 64), (1e-3, "cosine", 0.05, 64)]
    if steps < 250:
        raise ValueError("remaining-7-v3 requires at least 250 steps")
    return [dict(weight=weight, lr=lr, num_latents=latents, time_embedding_dim=32,
                 steps=steps, batch_size=128, gradient_clip=1.0,
                 min_selection_step=250, lr_schedule=schedule, min_lr_ratio=ratio,
                 early_validate_every=250, early_validate_until=2000,
                 validate_initial=True)
            for weight in weights for lr, schedule, ratio, latents in settings]


def remaining_7_v4_trials(method, profile, *, steps_override=None):
    """Single-phase ``velocity_mse + lambda * source_nll(t=0)`` follow-up grid.

    Objective, query sampler (method paths) and selection protocol are
    unchanged from remaining-7/v3; only lambda, LR/schedule, capacity, step
    budget and the early validation cadence vary. Validation alone ranks trials.

    - MMFM LiDAR: v3 improved with smaller lambda + cosine; adds lambda 0.05,
      a lower cosine LR and a longer budget (no exact v3 duplicates).
    - MMFM Sphere: lambda 0.5 was best in both batches; refine around it
      (the v3 lambda-0.5 / lr-1e-3-cosine / 64-latent setting is skipped).
    - MFM Cell Tracking: best checkpoint at step 1000 then drift; lower cosine
      LRs, short budget and dense early validation.
    - MFM GoM: only lambda 2 avoided late blow-up; larger lambdas, lower LRs.
    - MMFM Cell Tracking: source NLL drifted for every lambda <= 2; try much
      larger lambdas at a low cosine LR.
    """
    if (method, profile) not in REMAINING_7_V4_TARGETS:
        return []
    # (weight, lr, num_latents)
    early_until = 2000
    if (method, profile) == ("mmfm", "lidar"):
        steps = 80000
        grid = [(0.05, 1e-3, latents) for latents in (64, 128)]
        grid += [(w, 3e-4, latents) for w in (0.05, 0.1, 0.25) for latents in (64, 128)]
    elif (method, profile) == ("mmfm", "sphere"):
        steps = 60000
        grid = [(w, lr, 64) for w in (0.35, 0.5, 0.7) for lr in (3e-4, 1e-3)
                if not (w == 0.5 and lr == 1e-3)]
    elif (method, profile) == ("mfm", "cell_tracking"):
        steps, early_until = 10000, 5000
        grid = [(w, lr, 64) for w in (0.5, 1.0) for lr in (1e-4, 3e-4)]
    elif (method, profile) == ("mfm", "gom"):
        steps, early_until = 10000, 5000
        grid = [(w, lr, 64) for w in (2.0, 3.0, 5.0) for lr in (1e-4, 3e-4)]
    else:  # ("mmfm", "cell_tracking")
        steps, early_until = 10000, 5000
        grid = [(w, 1e-4, 64) for w in (5.0, 10.0)]
    if steps_override is not None:
        steps = int(steps_override)
    if steps < 250:
        raise ValueError("remaining-7-v4 requires at least 250 steps")
    return [dict(weight=float(weight), lr=float(lr), num_latents=int(latents),
                 time_embedding_dim=32, steps=steps, batch_size=128,
                 gradient_clip=1.0, min_selection_step=250, lr_schedule="cosine",
                 min_lr_ratio=0.05, early_validate_every=250,
                 early_validate_until=min(early_until, steps), validate_initial=True)
            for weight, lr, latents in grid]


def _fold_dir_name(fold: int | str) -> str:
    return f"fold-{fold}" if isinstance(fold, int) else str(fold)


def _fold_run_tag(fold: int | str) -> str:
    return f"f{fold}" if isinstance(fold, int) else str(fold)


def _resolve_fold_label(
    profile: str,
    heldout_index: int | None,
    heldout_indices: list[int] | None,
    allowed_folds: list[int],
) -> int | str | None:
    heldouts = list(heldout_indices or [])
    if heldout_index is not None:
        return int(heldout_index) if int(heldout_index) in allowed_folds else None
    if len(heldouts) == 1:
        fold = int(heldouts[0])
        return fold if fold in allowed_folds else None
    if profile in ("gom", "beijing") and len(heldouts) > 1:
        return (
            "holdouts-" + "-".join(str(int(h)) for h in heldouts)
            if 1 in allowed_folds
            else None
        )
    if profile in ("cell_tracking", "knot", "lidar") and not heldouts:
        return "all-times" if 1 in allowed_folds else None
    return None


def _positive_unique(values: list[float] | tuple[float, ...], label: str) -> None:
    if (
        not values
        or len(set(values)) != len(values)
        or any(
            type(v) not in (int, float) or not math.isfinite(v) or v < 0
            for v in values
        )
    ):
        raise ValueError(f"{label} must contain distinct finite nonnegative values")


def _allocator_bytes_for_workers(budget_gb: float, workers: int) -> int:
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("workers-per-gpu must be an integer in [1, 16]")
    if workers == 8 and budget_gb == 12.0:
        # Lightweight HCLT sweep: retain 1 GB/worker of non-Torch headroom
        # within the 12 GB total, plus the existing live process-VRAM guard.
        return 500_000_000
    if workers <= 8:
        return worker_allocation_bytes(budget_gb, workers)
    if not math.isfinite(budget_gb) or not 12.0 <= budget_gb <= 16.0:
        raise ValueError(
            "workers-per-gpu > 8 requires gpu-memory-budget-gb in [12, 16] GB"
        )
    # Lightweight HCLT workers use ~0.85-0.95 GB total VRAM each; cap each
    # worker's Torch allocator at 1.0 GB and enforce the combined <=16 GB limit
    # via the live nvidia-smi process_memory_bytes guard.
    return 10**9


def _validate_gpu_options(args: argparse.Namespace) -> None:
    if str(args.gpu).strip() != str(PHYSICAL_GPU):
        raise ValueError(
            f"Physical GPU {PHYSICAL_GPU} only is permitted by repository policy; got --gpu {args.gpu!r}"
        )
    if (
        not math.isfinite(args.gpu_memory_budget_gb)
        or not 4.0 < args.gpu_memory_budget_gb <= 16.0
    ):
        raise ValueError(
            f"GPU {PHYSICAL_GPU} combined memory budget must be in (4, 16] GB; "
            f"got {args.gpu_memory_budget_gb}"
        )
    if type(args.workers_per_gpu) is not int or not 1 <= args.workers_per_gpu <= 16:
        raise ValueError("workers-per-gpu must be an integer in [1, 16]")
    if not math.isfinite(args.min_free_gb) or args.min_free_gb <= 0:
        raise ValueError("min-free-gb must be finite and positive")
    if type(args.poll_seconds) is not int or args.poll_seconds < 1:
        raise ValueError("poll-seconds must be a positive integer")
    if type(args.threads) is not int or args.threads < 1:
        raise ValueError("threads must be a positive integer")
    # Validate allocator split early so invalid combinations fail fast.
    _allocator_bytes_for_workers(args.gpu_memory_budget_gb, args.workers_per_gpu)


def collect_mfm_teachers(
    input_root: Path,
    source_root: Path,
    profiles: list[str],
    folds: list[int],
    seed: int,
) -> list[dict]:
    """Inspect verified MFM teachers across single-cell, ST, and the 7 remaining datasets."""
    if not profiles:
        return []
    mfm_dir = str(ROOT / "scripts/mfm")
    if mfm_dir not in sys.path:
        sys.path.insert(0, mfm_dir)
    base = _load_module("flow2pc_mfm_distill_base", ROOT / "scripts/mfm/distill_main_results.py")
    resolved_input = input_root.expanduser().resolve()
    resolved_source = source_root.expanduser().resolve()
    records = base.inventory(resolved_input, resolved_source)
    records = base.enable_legacy_mse_pairs(records, resolved_source)

    # Also enable pinned legacy Arch seed-42 teacher using the same legacy_compat inspector
    # as Sphere and LiDAR, and audit snapshot teachers (Beijing, Cell Tracking, Knot) via
    # verify_source_provenance so git-revision-only drift does not block unchanged MFM code.
    from flow2pc.pretrain.models.mfm.legacy_compat import LEGACY_PROFILES
    from flow2pc.utils.checkpoint import verify_source_provenance

    current_source_id = base.source_identity(resolved_source)
    for record in records:
        profile = record.get("profile")
        if profile not in profiles:
            continue
        if profile == "arch" and record.get("kind") == "native":
            arch_legacy = LEGACY_PROFILES["arch"]
            if Path(record["flow"]).resolve() == arch_legacy.FLOW_CHECKPOINT.resolve():
                try:
                    compat = arch_legacy.inspect(
                        record["flow"],
                        record["geopath"],
                        arch_legacy.DATA_ROOT,
                        resolved_source,
                    )
                    record.update(
                        kind="legacy_snapshot",
                        status="ready",
                        reasons=[],
                        seed=42,
                        heldout_index=1,
                        data_root=compat["snapshot"]["prepared_path"],
                        source_compatibility={"mode": arch_legacy.MODE},
                        legacy_compatibility=compat,
                    )
                except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                    record["reasons"].append(f"Pinned Arch compatibility audit failed: {error}")
        elif record.get("kind") == "legacy_snapshot":
            if profile == "lidar" and record.get("heldout_indices") is None:
                record["heldout_indices"] = []
        elif record.get("kind") == "snapshot" and record.get("status") != "ready":
            ignorable = {
                "no verified scalar teacher validation protocol",
                "source or adapter identity differs from checkpoint; restore original source before running",
            }
            other_reasons = [r for r in record.get("reasons", []) if r not in ignorable]
            if not other_reasons and profile in ("beijing", "cell_tracking", "knot", "gom"):
                pair_path = Path(record["run"]) / "teacher_pair.json"
                try:
                    pair = json.loads(pair_path.read_text())
                    verify_source_provenance(
                        pair["binding"]["source"], current_source_id, "MFM source"
                    )
                    record["reasons"] = []
                    record["status"] = "ready"
                except (OSError, ValueError, KeyError, TypeError) as error:
                    record["reasons"] = [f"MFM source provenance verification failed: {error}"]

    selected = []
    for record in records:
        profile = record.get("profile")
        if profile not in profiles:
            continue
        rec_seed = record.get("seed", record.get("metadata", {}).get("seed_current"))
        if rec_seed != seed:
            continue
        fold = _resolve_fold_label(
            profile,
            record.get("heldout_index"),
            record.get("heldout_indices"),
            folds,
        )
        if fold is None:
            continue
        if profile == "st" and fold != 1:
            continue
        item = dict(record)
        item["method"] = "mfm"
        item["fold"] = fold
        selected.append(item)
    return selected


def collect_mmfm_teachers(
    input_root: Path,
    st_checkpoint: Path,
    profiles: list[str],
    folds: list[int],
    seed: int,
    *,
    verify_arrays: bool = False,
) -> list[dict]:
    """Inspect verified MMFM teachers across single-cell, fold-1 ST, and the 7 remaining datasets."""
    if not profiles:
        return []
    inv = _load_module("flow2pc_mmfm_distill_inv", ROOT / "scripts/mmfm/distill_inventory.py")
    candidates: list[Path] = []
    root = input_root.expanduser().resolve()
    if root.is_dir():
        candidates.extend(sorted(root.rglob("checkpoints/best.pt")))
    if "st" in profiles:
        st_path = st_checkpoint.expanduser().resolve()
        if st_path.is_file() and st_path not in candidates:
            candidates.append(st_path)

    selected = []
    seen: set[tuple[str, int | str, int]] = set()
    for path in candidates:
        record = inv.inspect_checkpoint(path, verify_arrays=verify_arrays)
        profile = record.get("profile")
        if profile not in profiles:
            continue
        if record.get("seed") != seed:
            continue
        fold = _resolve_fold_label(
            profile,
            None,
            record.get("heldout_indices"),
            folds,
        )
        if fold is None:
            continue
        if profile == "st" and fold != 1:
            continue
        key = (profile, fold, seed)
        if key in seen:
            continue
        seen.add(key)
        status = (
            "ready"
            if record.get("teacher_status") in ("metadata_verified", "files_verified")
            else "blocked"
        )
        item = dict(record)
        item["method"] = "mmfm"
        item["fold"] = fold
        item["status"] = status
        selected.append(item)
    return selected


def build_mfm_native_provenance(
    record: dict,
    source_root: Path,
    cache: dict,
) -> dict:
    """Compute pinned native single-cell provenance against the current runtime."""
    from flow2pc.distill.runner import (
        NATIVE_SINGLE_CELL_RUNTIME_FILES,
        audit_reference_source,
    )

    mfm_dir = str(ROOT / "scripts/mfm")
    if mfm_dir not in sys.path:
        sys.path.insert(0, mfm_dir)
    base = _load_module("flow2pc_mfm_distill_base", ROOT / "scripts/mfm/distill_main_results.py")
    data_path = Path(record["data_source"]["local_candidate"]).resolve()
    data_hashes = cache.setdefault("data_hashes", {})
    if str(data_path) not in data_hashes:
        data_hashes[str(data_path)] = base.sha(data_path)
    if "native_source" not in cache:
        cache["native_reference_audit"] = audit_reference_source(
            record.get("training_source_revision"), source_root
        )
        native_source = base.source_identity(source_root)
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
            key: record["metadata"].get(key) for key in ("whiten", "sigma", "gamma_current")
        },
        "flow_sha256": base.sha(Path(record["flow"])),
        "geopath_sha256": base.sha(Path(record["geopath"])),
        "data_path": str(data_path),
        "data_sha256": data_hashes[str(data_path)],
        "historical_data_identity": (
            "unverified; original data hash not present in inspected run metadata"
        ),
        "teacher_source_revision": record.get("training_source_revision"),
        "reference_source_audit": cache["native_reference_audit"],
        "historical_source_identity": (
            "unverified; native checkpoint has no saved source-file hashes"
        ),
        "current_source": cache["native_source"],
    }


def _cell_tracking_phase1_report_fields(method: str) -> dict:
    report_path = DEFAULT_CELL_TRACKING_PHASE1_REPORTS.get(method)
    if report_path is not None and report_path.is_file():
        return {
            "phase1_teacher_report": str(report_path.resolve()),
            "phase1_teacher_report_sha256": hashlib.sha256(
                report_path.read_bytes()
            ).hexdigest(),
        }
    return {}


def make_trial_config(
    record: dict,
    *,
    source_root: Path,
    destination: Path,
    baseline_dir: Path,
    weight: float,
    num_latents: int,
    steps: int,
    batch_size: int,
    lr: float,
    wandb_mode: str,
    device: str = "cuda:0",
    native_provenance: dict | None = None,
    time_embedding_dim: int = 64,
    gradient_clip: float = 1.0,
    min_selection_step: int = 1,
    lr_schedule: str = "constant",
    min_lr_ratio: float = 0.0,
    knot_bank_path: Path | None = None,
) -> dict:
    """Build a main.py-compatible YAML config matching verified direct-W1/W2 recipes."""
    method = record["method"]
    profile = record["profile"]
    fold = record["fold"]
    seed = int(record["seed"])
    w_tag = _weight_tag(weight)

    selection_metric = "direct_w2" if profile in ("beijing", "gom") else "direct_w1"
    direct_samples = (
        111
        if profile == "gom"
        else 500
        if profile == "lidar"
        else 240
        if profile == "knot"
        else 512
    )

    distillation = {
        "objective": "velocity_mse",
        "source_nll_weight": float(weight),
        "source_nll_validation": True,
        "selection_metric": selection_metric,
        "steps": int(steps),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "device": device,
        "gradient_clip": float(gradient_clip),
        "log_every": 100,
        "validate_every": 1000,
        "checkpoint_every": 5000,
        "validation_scope": "observed_rows",
        "validation_population_metrics": False,
        "source_initialization": "empirical",
        "direct_validation_samples": direct_samples,
        "direct_validation_seeds": [1234, 1235, 1236],
        "direct_report_seeds": [2026, 2027, 2028],
    }
    if profile == "knot":
        resolved_bank = (
            knot_bank_path if knot_bank_path is not None else DEFAULT_KNOT_VALIDATION_BANK
        )
        distillation["direct_validation_bank"] = str(resolved_bank.resolve())
        distillation["direct_validation_bank_seed"] = 2025
    if int(min_selection_step) != 1:
        distillation["min_selection_step"] = int(min_selection_step)
    if lr_schedule != "constant":
        distillation["lr_schedule"] = str(lr_schedule)
        if float(min_lr_ratio) != 0.0:
            distillation["min_lr_ratio"] = float(min_lr_ratio)

    student = {
        "name": "hclt",
        "params": {
            "num_latents": int(num_latents),
            "time_embedding_dim": int(time_embedding_dim),
            "topology": "learned",
            "topology_samples": 2048,
            "time_order": 4,
        },
    }

    run_suffix = ""
    if int(time_embedding_dim) != 64:
        run_suffix += f"-tdim{int(time_embedding_dim)}"
    if not math.isclose(float(lr), 0.001, rel_tol=1e-9, abs_tol=1e-12):
        run_suffix += f"-lr{_lr_tag(lr)}"
    if lr_schedule != "constant":
        run_suffix += f"-{lr_schedule[:3]}"
    if not math.isclose(float(gradient_clip), 1.0, rel_tol=1e-9, abs_tol=1e-12):
        run_suffix += f"-gc{_weight_tag(gradient_clip)}"
    if int(batch_size) != 128:
        run_suffix += f"-bs{int(batch_size)}"
    fold_tag = _fold_run_tag(fold)
    wandb_cfg = {
        "project": "flow2pc",
        "mode": wandb_mode,
        "group": f"{profile}-{method}-hclt",
        "run_name": f"{profile}-{method}-hclt-{fold_tag}-s{seed}-l{num_latents}{run_suffix}-snll{w_tag}-direct",
    }

    if method == "mfm":
        teacher_params: dict = {
            "geopath_checkpoint": record["geopath"],
            "repo_path": str(source_root),
        }
        if record.get("source_compatibility"):
            compat = record["source_compatibility"]
            teacher_params["source_compatibility"] = (
                compat["mode"] if isinstance(compat, dict) else compat
            )
        if record.get("legacy_compatibility") and profile in ("arch", "sphere", "lidar"):
            teacher_params[f"legacy_{profile}_compatibility"] = record["legacy_compatibility"]
        if record.get("kind") == "native":
            if native_provenance is None:
                raise ValueError("Native MFM single-cell config requires pinned provenance")
            teacher_params["native_single_cell_provenance"] = native_provenance
            data_cfg = {
                "name": record["metadata"]["data_name"],
                "root": record["data_source"]["local_candidate"],
            }
            evaluation = {
                "enabled": True,
                "samples": 0,
                "batch_size": 128,
                "seed": 2026,
                "metric_space": "teacher",
                "source_split": "all",
                "reference_split": "all",
                "solver": "euler_fixed",
                "rollout_origin": "preceding_observed",
                "ode_substeps": 100,
                "max_nfe": 50000,
                "paired_trajectory_from_initial": True,
                "teacher_baseline_dir": str(baseline_dir),
            }
        elif profile == "st":
            data_cfg = {"name": "mfm_snapshots", "root": record["data_root"]}
            evaluation = {
                "enabled": True,
                "samples": 0,
                "batch_size": 128,
                "seed": 2026,
                "metric_space": "dataset",
                "source_split": "all",
                "reference_split": "all",
                "solver": "rk4_global",
                "rollout_origin": "earliest",
                "ode_substeps": 100,
                "max_nfe": 50000,
                "raw_coordinates_float64": True,
                "teacher_baseline_dir": str(baseline_dir),
            }
        elif profile in ("arch", "sphere"):
            data_cfg = {"name": "mfm_snapshots", "root": record["data_root"]}
            evaluation = {
                "enabled": True,
                "samples": 0,
                "batch_size": 128,
                "seed": 2026,
                "metric_space": "dataset",
                "source_split": "all",
                "reference_split": "all",
                "solver": "euler_fixed",
                "rollout_origin": "earliest",
                "ode_substeps": 100,
                "max_nfe": 50000,
                "teacher_baseline_dir": str(baseline_dir),
            }
        elif profile == "lidar":
            data_cfg = {"name": "mfm_snapshots", "root": record["data_root"]}
            evaluation = {
                "enabled": True,
                "samples": 0,
                "batch_size": 128,
                "seed": 2026,
                "metric_space": "dataset",
                "source_split": "validation",
                "reference_split": "validation",
                "solver": "euler_fixed",
                "rollout_origin": "earliest",
                "ode_substeps": 100,
                "max_nfe": 50000,
                "raw_coordinates_float64": True,
                "teacher_baseline_dir": str(baseline_dir),
            }
        elif profile == "gom":
            data_cfg = {"name": "mfm_snapshots", "root": record["data_root"]}
            evaluation = {
                "enabled": True,
                "samples": 0,
                "batch_size": 128,
                "seed": 2026,
                "metric_space": "dataset",
                "source_split": "all",
                "reference_split": "all",
                "solver": "euler_fixed",
                "rollout_origin": "earliest",
                "ode_substeps": 100,
                "max_nfe": 50000,
                "transport_w2_population_policy": "full",
                "raw_coordinates_float64": True,
                "teacher_baseline_dir": str(baseline_dir),
            }
        elif profile == "beijing":
            data_cfg = {"name": "mfm_snapshots", "root": record["data_root"]}
            evaluation = {
                "enabled": True,
                "samples": 0,
                "batch_size": 128,
                "seed": 2026,
                "metric_space": "dataset",
                "source_split": "all",
                "reference_split": "all",
                "solver": "euler_fixed",
                "rollout_origin": "earliest",
                "ode_substeps": 100,
                "max_nfe": 50000,
                "transport_w2_population_policy": "truncate",
                "raw_coordinates_float64": True,
                "phase2_match_phase1_solver": True,
                "teacher_baseline_dir": str(baseline_dir),
            }
        elif profile == "cell_tracking":
            data_cfg = {"name": "mfm_snapshots", "root": record["data_root"]}
            evaluation = {
                "enabled": True,
                "samples": 0,
                "batch_size": 128,
                "seed": 2026,
                "metric_space": "dataset",
                "source_split": "all",
                "reference_split": "all",
                "solver": "euler_fixed",
                "rollout_origin": "earliest",
                "ode_substeps": 100,
                "max_nfe": 50000,
                "teacher_baseline_dir": str(baseline_dir),
                **_cell_tracking_phase1_report_fields("mfm"),
            }
        elif profile == "knot":
            data_cfg = {"name": "mfm_snapshots", "root": record["data_root"]}
            evaluation = {
                "enabled": False,
                "samples": 0,
                "batch_size": 128,
                "seed": 2026,
                "metric_space": "dataset",
                "source_split": "all",
                "reference_split": "all",
                "solver": "euler_fixed",
                "rollout_origin": "earliest",
                "ode_substeps": 100,
                "teacher_baseline_dir": str(baseline_dir),
            }
        else:
            raise ValueError(f"Unsupported MFM profile for source-NLL direct selection: {profile}")
        teacher_cfg = {
            "name": "mfm",
            "checkpoint": record["flow"],
            "params": teacher_params,
        }
    elif method == "mmfm":
        teacher_cfg = {
            "name": "mmfm",
            "checkpoint": record["checkpoint"],
            "params": {"checkpoint_sha256": record["checkpoint_sha256"]},
        }
        data_cfg = {"name": record["dataset"], "root": record["data_root"]}
        if profile == "st":
            evaluation = {
                "enabled": True,
                "samples": 0,
                "projections": 32,
                "ode_substeps": 16,
                "seed": 1234,
                "metric_space": "dataset",
                "batch_size": 128,
                "paired_trajectory_from_initial": True,
                "source_split": "all",
                "reference_split": "all",
                "solver": "euler_fixed",
                "rollout_origin": "earliest",
                "raw_coordinates_float64": True,
                "teacher_baseline_dir": str(baseline_dir),
            }
        elif profile in ("arch", "sphere"):
            evaluation = {
                "enabled": True,
                "samples": 0,
                "projections": 32,
                "ode_substeps": 100,
                "seed": 1234,
                "metric_space": "dataset",
                "batch_size": 128,
                "paired_trajectory_from_initial": True,
                "source_split": "all",
                "reference_split": "all",
                "solver": "euler_fixed",
                "rollout_origin": "earliest",
                "teacher_baseline_dir": str(baseline_dir),
            }
        elif profile == "lidar":
            evaluation = {
                "enabled": True,
                "samples": 0,
                "projections": 32,
                "ode_substeps": 100,
                "seed": 1234,
                "metric_space": "dataset",
                "batch_size": 128,
                "paired_trajectory_from_initial": True,
                "source_split": "validation",
                "reference_split": "validation",
                "solver": "euler_fixed",
                "rollout_origin": "earliest",
                "raw_coordinates_float64": True,
                "teacher_baseline_dir": str(baseline_dir),
            }
        elif profile == "gom":
            evaluation = {
                "enabled": True,
                "samples": 0,
                "projections": 32,
                "ode_substeps": 100,
                "seed": 1234,
                "metric_space": "dataset",
                "batch_size": 128,
                "paired_trajectory_from_initial": True,
                "source_split": "all",
                "reference_split": "all",
                "solver": "euler_fixed",
                "rollout_origin": "earliest",
                "transport_w2_population_policy": "full",
                "raw_coordinates_float64": True,
                "teacher_baseline_dir": str(baseline_dir),
            }
        elif profile == "beijing":
            evaluation = {
                "enabled": True,
                "samples": 0,
                "projections": 32,
                "ode_substeps": 16,
                "seed": 1234,
                "metric_space": "dataset",
                "batch_size": 128,
                "paired_trajectory_from_initial": True,
                "source_split": "all",
                "reference_split": "all",
                "solver": "dopri5",
                "tolerance": 1e-5,
                "max_nfe": 50000,
                "rollout_origin": "earliest",
                "transport_w2_population_policy": "truncate",
                "raw_coordinates_float64": True,
                "teacher_baseline_dir": str(baseline_dir),
            }
        elif profile == "cell_tracking":
            evaluation = {
                "enabled": True,
                "samples": 0,
                "projections": 32,
                "ode_substeps": 100,
                "seed": 1234,
                "metric_space": "dataset",
                "batch_size": 128,
                "paired_trajectory_from_initial": True,
                "source_split": "all",
                "reference_split": "all",
                "solver": "euler_fixed",
                "rollout_origin": "earliest",
                "teacher_baseline_dir": str(baseline_dir),
                **_cell_tracking_phase1_report_fields("mmfm"),
            }
        elif profile == "knot":
            evaluation = {
                "enabled": True,
                "samples": 0,
                "projections": 32,
                "ode_substeps": 100,
                "seed": 1234,
                "metric_space": "dataset",
                "batch_size": 128,
                "paired_trajectory_from_initial": True,
                "source_split": "validation",
                "reference_split": "validation",
                "solver": "euler_fixed",
                "rollout_origin": "earliest",
                "teacher_baseline_dir": str(baseline_dir),
                "phase1_teacher_pending_reason": (
                    "Independent analytic Knot benchmark evaluates teacher separately; "
                    "checkpoint selected by 240-sample validation bank direct_w1"
                ),
            }
        else:
            evaluation = {
                "enabled": True,
                "samples": 0,
                "projections": 32,
                "ode_substeps": 16,
                "seed": 1234,
                "metric_space": "dataset",
                "batch_size": 128,
                "solver": "rk4",
                "paired_trajectory_from_initial": True,
                "source_split": "all",
                "reference_split": "all",
                "teacher_baseline_dir": str(baseline_dir),
            }
    else:
        raise ValueError(f"Unsupported method: {method}")

    return {
        "stage": "distill",
        "seed": seed,
        "teacher": teacher_cfg,
        "data": data_cfg,
        "student": student,
        "distillation": distillation,
        "output": {"dir": str(destination)},
        "evaluation": evaluation,
        "wandb": wandb_cfg,
    }


def _job_status(run_dir: Path) -> tuple[str, dict]:
    status_path = run_dir / "status.json"
    if not status_path.is_file():
        return "pending", {}
    try:
        payload = json.loads(status_path.read_text())
    except (OSError, ValueError):
        return "corrupted", {}
    return str(payload.get("status", "unknown")), payload


def _job_finished(job: dict, state: str) -> bool:
    if state != "complete":
        return False
    run_dir = Path(job["run"])
    if (run_dir / "evaluation.json").is_file():
        return True
    config = yaml.safe_load(Path(job["config"]).read_text())
    return config.get("evaluation", {}).get("enabled", True) is False


def _infer_best_step_from_metrics(run_dir: Path, best_score: float | None, min_step: int = 1) -> int | None:
    if best_score is None or not math.isfinite(best_score):
        return None
    metrics_csv = run_dir / "metrics.csv"
    if not metrics_csv.is_file():
        return None
    try:
        with metrics_csv.open(newline="") as stream:
            for mrow in csv.DictReader(stream):
                raw_step = mrow.get("step", "")
                raw_score = mrow.get("selection_score", "")
                if not raw_step or not raw_score:
                    continue
                step_val = int(raw_step)
                score_val = float(raw_score)
                if step_val >= min_step and math.isclose(
                    score_val, best_score, rel_tol=1e-12, abs_tol=1e-12
                ):
                    return step_val
    except (OSError, ValueError):
        return None
    return None


def summarize_batch(batch_dir: Path, *, write: bool = True) -> dict:
    """Summarize completed runs by direct-W1/W2 (or validation bank score) per (method, profile, fold)."""
    batch_dir = batch_dir.expanduser().resolve()
    manifest = json.loads((batch_dir / "sweep_manifest.json").read_text())
    rows = []
    for job in manifest["jobs"]:
        run_dir = Path(job["run"])
        state, status = _job_status(run_dir)
        sel_metric = job.get(
            "selection_metric",
            "direct_w2" if job["profile"] in ("beijing", "gom") else "direct_w1",
        )
        row = {
            "method": job["method"],
            "profile": job["profile"],
            "fold": job["fold"],
            "seed": job["seed"],
            "selection_metric": sel_metric,
            "num_latents": job["num_latents"],
            "time_embedding_dim": job.get("time_embedding_dim", 64),
            "lr": job.get("lr", 0.001),
            "lr_schedule": job.get("lr_schedule", "constant"),
            "gradient_clip": job.get("gradient_clip", 1.0),
            "batch_size": job.get("batch_size", 128),
            "min_selection_step": job.get("min_selection_step", 1),
            "source_nll_weight": job["source_nll_weight"],
            "steps": job["steps"],
            "status": state,
            "best_selection_score": status.get("best_selection_score"),
            "best_source_nll_per_dimension": status.get("best_source_nll_per_dimension"),
            "checkpoint_step": None,
            "step1_only": None,
            "direct_pc_w1": None,
            "direct_pc_w1_std": None,
            "teacher_ode_w1": None,
            "direct_pc_w2": None,
            "direct_pc_w2_std": None,
            "teacher_ode_w2": None,
            "student_minus_teacher": None,
            "run": str(run_dir),
            "config": job["config"],
            "error": status.get("error"),
        }
        eval_path = run_dir / "evaluation.json"
        if state == "complete" and eval_path.is_file():
            try:
                report = json.loads(eval_path.read_text())
                ckpt_step = report.get("checkpoint_step")
                row["checkpoint_step"] = ckpt_step
                row["step1_only"] = ckpt_step == 1 if isinstance(ckpt_step, int) else None
                student_direct = report.get("student_direct", {})
                teacher_rep = report.get("teacher", {})
                row["direct_pc_w1"] = student_direct.get("mean_w1")
                row["direct_pc_w1_std"] = student_direct.get("std_w1")
                row["teacher_ode_w1"] = teacher_rep.get("w1")
                row["direct_pc_w2"] = student_direct.get("mean_w2")
                row["direct_pc_w2_std"] = student_direct.get("std_w2")
                row["teacher_ode_w2"] = teacher_rep.get("w2")
                row["student_minus_teacher"] = report.get("student_minus_teacher")
            except (OSError, ValueError) as error:
                row["error"] = f"evaluation.json read error: {error}"
        elif state == "complete":
            inferred = _infer_best_step_from_metrics(
                run_dir,
                row["best_selection_score"],
                int(row["min_selection_step"] or 1),
            )
            row["checkpoint_step"] = inferred
            row["step1_only"] = inferred == 1 if isinstance(inferred, int) else None
        rows.append(row)

    def _rank_value(r: dict) -> float | None:
        # For Knot, independent 240-sample validation bank direct_w1 is the authoritative
        # tuning criterion (observed snapshot marginals only have 10 points per time).
        if manifest.get("ranking_metric") == "validation" or r["profile"] == "knot":
            val = r.get("best_selection_score")
        elif r.get("selection_metric") == "direct_w2":
            val = r.get("direct_pc_w2")
        else:
            val = r.get("direct_pc_w1")
            if val is None:
                val = r.get("best_selection_score")
        return float(val) if isinstance(val, (int, float)) and math.isfinite(val) else None

    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["profile"], row["fold"])].append(row)
    winners = {}
    for (method, profile, fold), entries in sorted(grouped.items(), key=lambda x: (x[0][0], x[0][1], str(x[0][2]))):
        completed = [
            r
            for r in entries
            if r["status"] == "complete" and _rank_value(r) is not None
        ]
        trained_gt1 = [
            r
            for r in completed
            if isinstance(r["checkpoint_step"], int) and r["checkpoint_step"] > 1
        ]
        fold_key = _fold_dir_name(fold)
        winners[f"{method}/{profile}/{fold_key}"] = {
            "completed": len(completed),
            "total": len(entries),
            "best": min(completed, key=lambda r: (_rank_value(r), r["source_nll_weight"], r["lr"])) if completed else None,
            "best_trained_step_gt1": (
                min(trained_gt1, key=lambda r: (_rank_value(r), r["source_nll_weight"], r["lr"])) if trained_gt1 else None
            ),
        }

    report = {
        "batch": str(batch_dir),
        "objective": "velocity_mse + source_nll_weight * source_nll(t=0)",
        "selection_metric": "direct_w1_or_direct_w2_per_dataset",
        "note": (
            "Held-out direct_w1/direct_w2 (or independent Knot validation bank) "
            "selects checkpoints and ranks weights; this is retrospective tuning data, "
            "not an independent test."
        ),
        "best_by_dataset": winners,
        "rows": rows,
    }
    if write:
        summary_json_tmp = batch_dir / "summary.json.tmp"
        summary_json_tmp.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        summary_json_tmp.replace(batch_dir / "summary.json")
        if rows:
            fields = list(rows[0].keys())
            summary_csv_tmp = batch_dir / "summary.csv.tmp"
            with summary_csv_tmp.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            summary_csv_tmp.replace(batch_dir / "summary.csv")
    return report


def _safe_summarize_batch(batch_dir: Path) -> None:
    try:
        summarize_batch(batch_dir)
    except OSError as error:
        print(
            f"[WARN] summarize_batch failed transiently ({error}); continuing worker supervision",
            flush=True,
        )


def _install_ulp_safe_mfm_sampler_patch() -> None:
    """Clamp only float32 ULP rounding overshoots on narrow MFM time intervals.

    ``src/flow2pc/pretrain/models/mfm/adapter.py`` is SHA-256-bound by teacher
    checkpoints, so we patch ``MetricPathSampler.sample`` in memory only (same
    RNG call, dtype, and uniform draw as the original sampler).
    """
    import torch
    from flow2pc.pretrain.models.mfm.adapter import MetricPathSampler

    original_sample = MetricPathSampler.sample
    if getattr(original_sample, "_ulp_safe_patched", False):
        return

    @torch.no_grad()
    def sample(self, x0, x1, left, right, *, time=None, noise=None):
        if time is None:
            time = (
                torch.rand(len(x0), device=x0.device, dtype=x0.dtype) * (right - left)
                + left
            )
            tolerance = torch.finfo(time.dtype).eps * max(abs(left), abs(right), 1.0)
            if bool(((time < left - tolerance) | (time > right + tolerance)).any()):
                raise ValueError(
                    "MFM sample time exceeded its interval beyond rounding tolerance"
                )
            lower = x0.new_tensor(left)
            upper = x0.new_tensor(right)
            if float(lower.item()) < left:
                lower = torch.nextafter(lower, x0.new_tensor(float("inf")))
            if float(upper.item()) > right:
                upper = torch.nextafter(upper, x0.new_tensor(float("-inf")))
            if float(lower.item()) > float(upper.item()):
                raise ValueError(
                    "No representable model time lies inside the MFM interval"
                )
            time = torch.maximum(torch.minimum(time, upper), lower)
        return original_sample(self, x0, x1, left, right, time=time, noise=noise)

    sample._ulp_safe_patched = True  # type: ignore[attr-defined]
    MetricPathSampler.sample = sample


def _prepare_resume_directory(run_dir: Path, last_ckpt: Path) -> None:
    """Clean orphaned atomic tempfiles and trim post-checkpoint metric rows before resume."""
    import shutil
    import tempfile
    import torch

    for folder in (run_dir, run_dir / "checkpoints"):
        if folder.is_dir():
            for item in folder.iterdir():
                if item.is_file() and item.name.startswith("tmp"):
                    item.unlink(missing_ok=True)

    payload = torch.load(last_ckpt, map_location="cpu", weights_only=False)
    ckpt_step = int(payload["step"])

    csv_path = run_dir / "metrics.csv"
    if csv_path.is_file():
        with csv_path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
            fields = list(rows[0].keys()) if rows else []
        if fields and "step" in fields:
            kept_csv = [r for r in rows if int(r["step"]) <= ckpt_step]
            if len(kept_csv) < len(rows):
                backup = csv_path.with_name("metrics.csv.pre_resume_backup")
                if not backup.exists():
                    shutil.copy2(csv_path, backup)
                with tempfile.NamedTemporaryFile(
                    "w", encoding="utf-8", newline="", dir=run_dir, delete=False
                ) as tmp:
                    tmp_path = Path(tmp.name)
                    writer = csv.DictWriter(tmp, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(kept_csv)
                os.replace(tmp_path, csv_path)

    jsonl_path = run_dir / "metrics.jsonl"
    if jsonl_path.is_file():
        raw_lines = jsonl_path.read_text(errors="replace").splitlines()
        kept_jsonl = []
        dropped = False
        for raw in raw_lines:
            try:
                rec = json.loads(raw)
                step_val = rec.get("train/step", rec.get("step"))
                if isinstance(step_val, int) and step_val > ckpt_step:
                    dropped = True
                    continue
                kept_jsonl.append(raw)
            except ValueError:
                dropped = True
        if dropped:
            backup = jsonl_path.with_name("metrics.jsonl.pre_resume_backup")
            if not backup.exists():
                shutil.copy2(jsonl_path, backup)
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", newline="", dir=run_dir, delete=False
            ) as tmp:
                tmp_path = Path(tmp.name)
                if kept_jsonl:
                    tmp.write("\n".join(kept_jsonl) + "\n")
            os.replace(tmp_path, jsonl_path)


def _run_worker_entry(worker_argv: list[str]) -> int:
    """Execute flow2pc.cli.main with runtime ULP-safe MFM sampling & clean resume logs."""
    _install_ulp_safe_mfm_sampler_patch()
    resume_ckpt: Path | None = None
    for idx, token in enumerate(worker_argv):
        if token == "--set" and idx + 1 < len(worker_argv):
            kv = worker_argv[idx + 1]
            if kv.startswith("distillation.resume_checkpoint="):
                resume_ckpt = Path(kv.split("=", 1)[1]).resolve()
    if resume_ckpt is not None and resume_ckpt.is_file():
        _prepare_resume_directory(resume_ckpt.parent.parent, resume_ckpt)
    from flow2pc.cli import main as cli_main

    return int(cli_main(worker_argv))


def _interleave_jobs(jobs: list[dict]) -> list[dict]:
    """Round-robin across (method, profile, fold) so all datasets make early progress."""
    buckets: dict[tuple[str, str, int], deque[dict]] = defaultdict(deque)
    for job in jobs:
        buckets[(job["method"], job["profile"], job["fold"])].append(job)
    queue = deque(buckets.values())
    ordered = []
    while queue:
        bucket = queue.popleft()
        ordered.append(bucket.popleft())
        if bucket:
            queue.append(bucket)
    return ordered


def _job_vram_limits(
    job: dict,
    budget_bytes: int,
    base_allocator_bytes: int,
    base_slot_bytes: int,
) -> tuple[int, int]:
    """Return per-job (allocator_bytes, slot_reserve_bytes) within the 16 GB GPU 1 budget.

    64-latent workers use the base cap (1.0 GB at 16 workers); 128-latent workers
    receive a 2.0 GB allocator cap and reserve 2.0 GB of the combined budget so
    they can share a 16-worker sweep safely without hitting a 1.0 GB OOM cap.
    """
    if int(job.get("num_latents", 64)) > 64:
        cap = min(budget_bytes, max(base_allocator_bytes, 2 * 10**9))
        reserve = min(budget_bytes, max(base_slot_bytes, 2 * 10**9))
        return cap, reserve
    return base_allocator_bytes, base_slot_bytes


def launch_on_gpu1(batch_dir: Path, jobs: list[dict], args: argparse.Namespace) -> None:
    """Schedule jobs on physical GPU 1 only within the <= 16 GB combined VRAM budget."""
    _validate_gpu_options(args)
    batch_lock_path = batch_dir / ".launcher.lock"
    batch_lock = batch_lock_path.open("a+")
    try:
        fcntl.flock(batch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        batch_lock.close()
        raise RuntimeError(
            f"Another launcher is already running on batch {batch_dir} "
            f"(lock held: {batch_lock_path})"
        ) from error
    batch_lock.seek(0)
    batch_lock.truncate()
    batch_lock.write(f"pid={os.getpid()}\n")
    batch_lock.flush()

    inv = gpu_inventory()
    gpu_key = str(PHYSICAL_GPU)
    if gpu_key not in inv:
        batch_lock.close()
        raise RuntimeError(f"Physical GPU {PHYSICAL_GPU} is not visible in nvidia-smi")
    gpu_uuid = inv[gpu_key]["uuid"]
    budget_bytes = int(args.gpu_memory_budget_gb * 10**9)
    allocator_bytes = _allocator_bytes_for_workers(
        args.gpu_memory_budget_gb, args.workers_per_gpu
    )
    slot_reserve_bytes = max(10**9, int(budget_bytes // args.workers_per_gpu))
    min_free_bytes = int(args.min_free_gb * 2**30)

    lock_path = ROOT / "outputs/.gpu_locks/gpu1_budget.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir = batch_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    pending: deque[dict] = deque()
    skipped = 0
    for job in _interleave_jobs(jobs):
        run_dir = Path(job["run"])
        state, _ = _job_status(run_dir)
        if _job_finished(job, state):
            skipped += 1
            continue
        pending.append(job)

    print(
        f"GPU {PHYSICAL_GPU} ({gpu_uuid}) scheduler: {len(pending)} pending, "
        f"{skipped} already complete, workers={args.workers_per_gpu}, "
        f"budget={args.gpu_memory_budget_gb} GB, allocator_cap={allocator_bytes / 1e9:.2f} GB/worker",
        flush=True,
    )
    if not pending:
        summarize_batch(batch_dir)
        batch_lock.close()
        return

    active: list[dict] = []
    failed: list[tuple[str, int]] = []
    interrupted = False

    def _handle_signal(signum, _frame):
        nonlocal interrupted
        interrupted = True
        raise KeyboardInterrupt(f"Received signal {signum}")

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)
    try:
        while pending or active:
            still_active = []
            for worker in active:
                code = worker["process"].poll()
                if code is None:
                    still_active.append(worker)
                    continue
                worker["log"].close()
                tag = worker["job"]["id"]
                if code != 0:
                    failed.append((tag, code))
                    print(f"[FAILED exit={code}] {tag}", flush=True)
                else:
                    print(f"[DONE] {tag}", flush=True)
                _safe_summarize_batch(batch_dir)
            active = still_active

            while pending and len(active) < args.workers_per_gpu:
                with lock_path.open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    try:
                        fresh = gpu_inventory().get(gpu_key)
                        if not fresh or fresh["uuid"] != gpu_uuid:
                            break
                        tracked_pids = (
                            None
                            if getattr(args, "share_gpu_budget", False)
                            else {w["process"].pid for w in active}
                        )
                        used_budgeted = process_memory_bytes(
                            gpu_uuid, tracked_pids, repo_root=ROOT
                        )
                    except RuntimeError as error:
                        print(f"GPU monitoring transient error: {error}", flush=True)
                        break
                    now = time.monotonic()
                    next_job = pending[0]
                    job_allocator_bytes, job_reserve_bytes = _job_vram_limits(
                        next_job, budget_bytes, allocator_bytes, slot_reserve_bytes
                    )
                    warming_workers = [w for w in active if now - w["started"] < 30.0]
                    warming_reserve = sum(w["reserve_bytes"] for w in warming_workers)
                    projected_budget = (
                        used_budgeted + warming_reserve + job_reserve_bytes
                    )
                    effective_free = fresh["free"] - len(warming_workers) * min_free_bytes
                    if effective_free < min_free_bytes or projected_budget > budget_bytes:
                        break
                    job = pending.popleft()
                    run_dir = Path(job["run"])
                    cur_state, _ = _job_status(run_dir)
                    if _job_finished(job, cur_state):
                        continue
                    cmd = [
                        args.python,
                        str(ROOT / "scripts/run_mfm_mmfm_source_nll.py"),
                        "--worker-entry",
                        "--config",
                        job["config"],
                    ]
                    last_ckpt = run_dir / "checkpoints/last.pt"
                    if last_ckpt.is_file():
                        if args.retry_incomplete:
                            cmd.extend(
                                ["--set", f"distillation.resume_checkpoint={last_ckpt}"]
                            )
                        else:
                            print(
                                f"[SKIP incomplete without --retry-incomplete] {job['id']}",
                                flush=True,
                            )
                            continue
                    env = dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=gpu_uuid,
                        FLOW2PC_BUDGET_GPU_UUID=gpu_uuid,
                        FLOW2PC_BUDGET_REPO_ROOT=str(ROOT.resolve()),
                        FLOW2PC_CUDA_TOTAL_BUDGET_BYTES=str(budget_bytes),
                        FLOW2PC_CUDA_MEMORY_LIMIT_BYTES=str(job_allocator_bytes),
                        OMP_NUM_THREADS=str(args.threads),
                        MKL_NUM_THREADS=str(args.threads),
                        PYTHONDONTWRITEBYTECODE="1",
                    )
                    log_path = log_dir / f"{job['id'].replace('/', '__')}.log"
                    log_handle = log_path.open("a")
                    try:
                        proc = subprocess.Popen(
                            cmd,
                            cwd=ROOT,
                            env=env,
                            stdout=log_handle,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                    except BaseException:
                        log_handle.close()
                        raise
                    active.append(
                        {
                            "job": job,
                            "process": proc,
                            "log": log_handle,
                            "device": gpu_key,
                            "started": time.monotonic(),
                            "reserve_bytes": job_reserve_bytes,
                        }
                    )
                    print(
                        f"[STARTED pid={proc.pid} gpu={gpu_key}] {job['id']} -> {log_path}",
                        flush=True,
                    )
            if pending or active:
                time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        print("Interrupted; stopping active GPU-1 workers cleanly...", flush=True)
        stop_workers(active)
        active = []
        _safe_summarize_batch(batch_dir)
        if not interrupted:
            raise
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        if active:
            stop_workers(active)
        batch_lock.close()
    _safe_summarize_batch(batch_dir)
    if failed:
        raise SystemExit(f"Completed with failed jobs: {failed}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--prepare",
        action="store_true",
        help="Generate verified YAML configs & sweep manifest only (no GPU training)",
    )
    mode.add_argument(
        "--launch",
        action="store_true",
        help="Generate configs (or resume --resume-batch) and launch on physical GPU 1",
    )
    mode.add_argument(
        "--summarize",
        type=Path,
        metavar="BATCH_DIR",
        help="Summarize completed runs in an existing batch directory",
    )
    parser.add_argument(
        "--resume-batch",
        type=Path,
        default=None,
        help="Existing prepared batch directory to launch/resume with --launch",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("mfm", "mmfm"),
        default=["mfm", "mmfm"],
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=ALL_PROFILE_CHOICES,
        default=None,
        help="Datasets to include (use 'eb' for both MFM eb5 and MMFM eb_pca5; defaults to preset profiles or initial 8)",
    )
    parser.add_argument("--folds", nargs="+", type=int, default=[1])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--baseline-batch", type=Path,
                        default=DEFAULT_REMAINING_7_OUTPUT_ROOT / "20261214T152400Z-c5b7d62c",
                        help="Pinned historical batch for remaining-7-v2 teacher identities and baseline requests")
    parser.add_argument(
        "--tuning-preset",
        choices=(
            "none",
            "remaining-v2",
            "remaining-v3",
            "remaining-v4",
            "remaining-v5",
            "remaining-7",
            "remaining-7-v2",
            "remaining-7-v3",
            "remaining-7-v4",
        ),
        default="none",
        help=(
            "Per-regime tuning grid preset. 'remaining-v2'..'remaining-v5' target the "
            "initial single-cell/ST pairs; 'remaining-7' targets the 7 remaining datasets "
            "(arch, beijing, cell_tracking, gom, knot, lidar, sphere) x 2 methods x 4 weights (56 runs)."
        ),
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help=(
            "Override source_nll_weight sweep for all profiles. Defaults: "
            "low-dim [0.5, 1.0, 1.5, 2.0], high-dim [1.0, 2.0, 3.0, 5.0]"
        ),
    )
    parser.add_argument("--num-latents", nargs="+", type=int, default=None)
    parser.add_argument(
        "--time-embedding-dims",
        nargs="+",
        type=int,
        default=None,
        help="Fourier time_embedding_dim values for HCLT (positive even ints; default [64])",
    )
    parser.add_argument(
        "--lrs",
        nargs="+",
        type=float,
        default=None,
        help="Optional list of learning rates to sweep (overrides --lr when set)",
    )
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument(
        "--min-selection-step",
        type=int,
        default=None,
        help="Minimum step eligible to update checkpoints/best.pt (default 1; 1000 in remaining-v3)",
    )
    parser.add_argument(
        "--lr-schedule",
        choices=("constant", "cosine"),
        default=None,
        help="Learning-rate schedule (default 'constant'; 'cosine' in remaining-v3)",
    )
    parser.add_argument(
        "--min-lr-ratio",
        type=float,
        default=None,
        help="Cosine schedule final LR ratio eta_min/lr in [0, 1] (default 0.0; 0.05 in remaining-v3)",
    )
    parser.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
        default="offline",
    )
    parser.add_argument("--mfm-input", type=Path, default=DEFAULT_MFM_INPUT)
    parser.add_argument("--mmfm-input", type=Path, default=DEFAULT_MMFM_INPUT)
    parser.add_argument(
        "--mmfm-st-checkpoint",
        type=Path,
        default=DEFAULT_MMFM_ST_CHECKPOINT,
        help="Verified MMFM ST fold-1 (U3) teacher checkpoint for direct_w1 parity",
    )
    parser.add_argument("--mfm-source", type=Path, default=DEFAULT_MFM_SOURCE)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--verify-arrays", action="store_true")
    parser.add_argument("--gpu", default=str(PHYSICAL_GPU), help=f"Physical GPU {PHYSICAL_GPU} only")
    parser.add_argument(
        "--gpu-memory-budget-gb",
        type=float,
        default=16.0,
        help="Combined worker VRAM cap on GPU 1 in decimal GB (<= 16)",
    )
    parser.add_argument(
        "--share-gpu-budget",
        action="store_true",
        help="Count all budgeted workers from this repository on GPU 1 instead of only this launcher's workers",
    )
    parser.add_argument("--workers-per-gpu", type=int, default=2)
    parser.add_argument("--min-free-gb", type=float, default=4.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--poll-seconds", type=int, default=20)
    parser.add_argument("--retry-incomplete", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    return parser


def _resolve_output_root(args: argparse.Namespace) -> Path:
    if args.output_root is not None:
        return args.output_root.expanduser().resolve()
    if args.tuning_preset == "remaining-v2":
        return DEFAULT_TUNING_V2_OUTPUT_ROOT.resolve()
    if args.tuning_preset == "remaining-v3":
        return DEFAULT_TUNING_V3_OUTPUT_ROOT.resolve()
    if args.tuning_preset == "remaining-v4":
        return DEFAULT_TUNING_V4_OUTPUT_ROOT.resolve()
    if args.tuning_preset == "remaining-v5":
        return DEFAULT_TUNING_V5_OUTPUT_ROOT.resolve()
    if args.tuning_preset == "remaining-7-v2":
        return (DEFAULT_OUTPUT_ROOT / "remaining-7-v2").resolve()
    if args.tuning_preset == "remaining-7-v3":
        return (DEFAULT_OUTPUT_ROOT / "remaining-7-v3").resolve()
    if args.tuning_preset == "remaining-7-v4":
        return (DEFAULT_OUTPUT_ROOT / "remaining-7-v4").resolve()
    if args.tuning_preset == "remaining-7":
        return DEFAULT_REMAINING_7_OUTPUT_ROOT.resolve()
    return DEFAULT_OUTPUT_ROOT.resolve()


def _preset_targets(preset: str) -> tuple[tuple[str, str], ...] | None:
    if preset == "remaining-v2":
        return REMAINING_V2_TARGETS
    if preset == "remaining-v3":
        return REMAINING_V3_TARGETS
    if preset == "remaining-v4":
        return REMAINING_V4_TARGETS
    if preset == "remaining-v5":
        return REMAINING_V5_TARGETS
    if preset in ("remaining-7", "remaining-7-v2"):
        return REMAINING_7_TARGETS
    if preset == "remaining-7-v3":
        return REMAINING_7_V3_TARGETS
    if preset == "remaining-7-v4":
        return REMAINING_7_V4_TARGETS
    return None


def _requested_profiles(args: argparse.Namespace) -> list[str]:
    if args.profiles is not None:
        return list(args.profiles)
    preset_targets = _preset_targets(args.tuning_preset)
    if preset_targets is not None:
        ordered: list[str] = []
        for _, prof in preset_targets:
            if prof not in ordered:
                ordered.append(prof)
        return ordered
    return list(DEFAULT_PROFILES)


def _trials_for_teacher(record: dict, args: argparse.Namespace) -> list[dict]:
    method = record["method"]
    profile = record["profile"]
    if args.tuning_preset == "remaining-v2":
        return remaining_v2_trials(
            method,
            profile,
            steps_override=args.steps,
            gradient_clip=args.gradient_clip,
        )
    if args.tuning_preset == "remaining-v3":
        return remaining_v3_trials(
            method,
            profile,
            steps_override=args.steps,
        )
    if args.tuning_preset == "remaining-v4":
        return remaining_v4_trials(
            method,
            profile,
            steps_override=args.steps,
        )
    if args.tuning_preset == "remaining-v5":
        return remaining_v5_trials(
            method,
            profile,
            steps_override=args.steps,
        )
    if args.tuning_preset == "remaining-7-v2":
        return remaining_7_v2_trials(method, profile, steps_override=args.steps)
    if args.tuning_preset == "remaining-7-v3":
        return remaining_7_v3_trials(method, profile, steps_override=args.steps)
    if args.tuning_preset == "remaining-7-v4":
        return remaining_7_v4_trials(method, profile, steps_override=args.steps)
    if args.tuning_preset == "remaining-7":
        return remaining_7_trials(
            method,
            profile,
            steps_override=args.steps,
        )
    weights = (
        tuple(args.weights)
        if args.weights is not None
        else default_weights_for_profile(profile)
    )
    latents_list = args.num_latents if args.num_latents is not None else [64]
    tdims_list = args.time_embedding_dims if args.time_embedding_dims is not None else [64]
    lrs_list = args.lrs if args.lrs is not None else [args.lr]
    steps_val = args.steps if args.steps is not None else 40000
    min_sel = args.min_selection_step if args.min_selection_step is not None else 1
    lr_sched = args.lr_schedule if args.lr_schedule is not None else "constant"
    min_ratio = args.min_lr_ratio if args.min_lr_ratio is not None else 0.0
    return [
        {
            "weight": float(weight),
            "lr": float(lr_val),
            "num_latents": int(latents),
            "time_embedding_dim": int(tdim),
            "steps": int(steps_val),
            "batch_size": int(args.batch_size),
            "gradient_clip": float(args.gradient_clip),
            "min_selection_step": int(min_sel),
            "lr_schedule": str(lr_sched),
            "min_lr_ratio": float(min_ratio),
        }
        for latents in latents_list
        for tdim in tdims_list
        for lr_val in lrs_list
        for weight in weights
    ]


def _trial_rel_path(
    method: str,
    profile: str,
    fold: int | str,
    seed: int,
    trial: dict,
    *,
    extended_layout: bool,
) -> Path:
    w_tag = _weight_tag(trial["weight"])
    latents = int(trial["num_latents"])
    tdim = int(trial["time_embedding_dim"])
    lr_val = float(trial["lr"])
    lr_sched = str(trial.get("lr_schedule", "constant"))
    gclip = float(trial.get("gradient_clip", 1.0))
    bsize = int(trial.get("batch_size", 128))
    has_extra = (
        lr_sched != "constant"
        or not math.isclose(gclip, 1.0, rel_tol=1e-9, abs_tol=1e-12)
        or bsize != 128
    )
    if (
        not extended_layout
        and not has_extra
        and tdim == 64
        and math.isclose(lr_val, 0.001, rel_tol=1e-9, abs_tol=1e-12)
    ):
        variant = f"latent-{latents}"
    else:
        variant = f"latent-{latents}_tdim-{tdim}_lr-{_lr_tag(lr_val)}"
        if lr_sched != "constant":
            variant += f"_{lr_sched[:3]}"
        if not math.isclose(gclip, 1.0, rel_tol=1e-9, abs_tol=1e-12):
            variant += f"_gc-{_weight_tag(gclip)}"
        if bsize != 128:
            variant += f"_bs-{bsize}"
    return Path(method) / profile / _fold_dir_name(fold) / f"seed-{seed}" / variant / f"lambda-{w_tag}"


def prepare_batch(args: argparse.Namespace) -> tuple[Path, list[dict], list[dict]]:
    source_root = args.mfm_source.expanduser().resolve()
    preset_targets = _preset_targets(args.tuning_preset)
    requested_profs = _requested_profiles(args)
    teachers: list[dict] = []
    if "mfm" in args.methods:
        mfm_profiles = expand_profiles("mfm", requested_profs)
        if preset_targets is not None:
            mfm_profiles = [p for p in mfm_profiles if ("mfm", p) in preset_targets]
        teachers.extend(
            collect_mfm_teachers(args.mfm_input, source_root, mfm_profiles, args.folds, args.seed)
        )
    if "mmfm" in args.methods:
        mmfm_profiles = expand_profiles("mmfm", requested_profs)
        if preset_targets is not None:
            mmfm_profiles = [p for p in mmfm_profiles if ("mmfm", p) in preset_targets]
        teachers.extend(
            collect_mmfm_teachers(
                args.mmfm_input,
                args.mmfm_st_checkpoint,
                mmfm_profiles,
                args.folds,
                args.seed,
                verify_arrays=args.verify_arrays,
            )
        )

    baseline_requests = []
    if args.tuning_preset == "remaining-7-v2":
        baseline_root = args.baseline_batch.expanduser().resolve()
        historical = json.loads((baseline_root / "sweep_manifest.json").read_text())
        historical_summary = json.loads((baseline_root / "summary.json").read_text())
        for record in teachers:
            if record.get("status") != "ready":
                continue
            pair = (record["method"], record["profile"])
            previous = [j for j in historical["jobs"] if (j["method"], j["profile"]) == pair]
            current_path = str(Path(record.get("flow") or record.get("checkpoint")).resolve())
            if not previous or any(str(Path(j["teacher"]).resolve()) != current_path for j in previous):
                raise ValueError(f"Teacher checkpoint differs from baseline for {pair}")
            candidates = [r for r in historical_summary["rows"]
                          if (r["method"], r["profile"]) == pair and r["status"] == "complete"
                          and isinstance(r.get("best_selection_score"), (int, float))
                          and math.isfinite(r["best_selection_score"])]
            best = min(candidates, key=lambda r: (r["best_selection_score"], r["source_nll_weight"], r["lr"]))
            checkpoint = Path(best["run"]) / "checkpoints/best.pt"
            baseline_requests.append({"method": pair[0], "profile": pair[1],
                "checkpoint": str(checkpoint), "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "historical_validation_score": best["best_selection_score"],
                "status": "pending_matched_protocol_reevaluation"})
        requested_pairs = {(m, p) for m, p in REMAINING_7_TARGETS
                           if m in args.methods and p in requested_profs}
        ready_pairs = {(r["method"], r["profile"]) for r in teachers if r.get("status") == "ready"}
        if ready_pairs != requested_pairs:
            raise ValueError(f"Incomplete v2 inventory: missing {sorted(requested_pairs - ready_pairs)}")

    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    batch_dir = _resolve_output_root(args) / batch_id
    batch_dir.mkdir(parents=True, exist_ok=False)
    if baseline_requests:
        (batch_dir / "baseline_requests.json").write_text(json.dumps(baseline_requests, indent=2) + "\n")

    knot_bank_path = DEFAULT_KNOT_VALIDATION_BANK
    if any(r.get("status") == "ready" and r.get("profile") == "knot" for r in teachers):
        if not knot_bank_path.is_file():
            from flow2pc.distill.mfm_mmfm_direct_sampling import save_knot_bank

            knot_bank_path = batch_dir / "validation_bank_seed-2025.npz"
            save_knot_bank(knot_bank_path, 2025, 240)

    extended_layout = (
        args.tuning_preset != "none"
        or args.lrs is not None
        or args.time_embedding_dims is not None
        or args.lr_schedule is not None
        or args.min_selection_step is not None
    )
    jobs: list[dict] = []
    native_cache: dict = {}
    for record in teachers:
        if record.get("status") != "ready":
            continue
        method = record["method"]
        profile = record["profile"]
        fold = record["fold"]
        seed = int(record["seed"])
        trials = _trials_for_teacher(record, args)
        if not trials:
            continue
        baseline_dir = batch_dir / method / profile / _fold_dir_name(fold) / "teacher_baseline"
        native_prov = None
        if method == "mfm" and record.get("kind") == "native":
            native_prov = build_mfm_native_provenance(record, source_root, native_cache)

        for trial in trials:
            rel = _trial_rel_path(
                method,
                profile,
                fold,
                seed,
                trial,
                extended_layout=extended_layout,
            )
            run_dir = batch_dir / "runs" / rel
            cfg_path = batch_dir / "configs" / rel.parent / f"{rel.name}.yaml"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            trial_batch_size = int(trial.get("batch_size", args.batch_size))
            trial_min_sel = int(trial.get("min_selection_step", 1))
            trial_lr_sched = str(trial.get("lr_schedule", "constant"))
            trial_min_lr_ratio = float(trial.get("min_lr_ratio", 0.0))
            cfg = make_trial_config(
                record,
                source_root=source_root,
                destination=run_dir,
                baseline_dir=baseline_dir,
                weight=trial["weight"],
                num_latents=trial["num_latents"],
                steps=trial["steps"],
                batch_size=trial_batch_size,
                lr=trial["lr"],
                wandb_mode=args.wandb_mode,
                device="cuda:0",
                native_provenance=native_prov,
                time_embedding_dim=trial["time_embedding_dim"],
                gradient_clip=trial["gradient_clip"],
                min_selection_step=trial_min_sel,
                lr_schedule=trial_lr_sched,
                min_lr_ratio=trial_min_lr_ratio,
                knot_bank_path=knot_bank_path,
            )
            for key in ("early_validate_every", "early_validate_until", "validate_initial"):
                if key in trial:
                    cfg["distillation"][key] = trial[key]
            if args.tuning_preset == "remaining-7-v2":
                # Reports are generated after validation has selected the finalists.
                cfg["evaluation"]["enabled"] = False
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            # Fail-fast schema validation via the real main.py config loader.
            load_config(cfg_path)
            jobs.append(
                {
                    "id": str(rel),
                    "method": method,
                    "profile": profile,
                    "fold": fold,
                    "seed": seed,
                    "selection_metric": cfg["distillation"]["selection_metric"],
                    "num_latents": trial["num_latents"],
                    "time_embedding_dim": trial["time_embedding_dim"],
                    "source_nll_weight": trial["weight"],
                    "steps": trial["steps"],
                    "lr": trial["lr"],
                    "lr_schedule": trial_lr_sched,
                    "min_lr_ratio": trial_min_lr_ratio,
                    "gradient_clip": trial["gradient_clip"],
                    "batch_size": trial_batch_size,
                    "min_selection_step": trial_min_sel,
                    "tuning_preset": args.tuning_preset,
                    "validation_schedule": {k: trial[k] for k in ("early_validate_every", "early_validate_until", "validate_initial") if k in trial},
                    "wandb_group": cfg["wandb"]["group"],
                    "config": str(cfg_path),
                    "run": str(run_dir),
                    "teacher": record.get("flow") or record.get("checkpoint"),
                    "teacher_baseline_dir": str(baseline_dir),
                }
            )

    if len({j["config"] for j in jobs}) != len(jobs) or len({j["run"] for j in jobs}) != len(jobs):
        raise ValueError("Duplicate config or run paths generated; check weight/latent/lr/tdim formatting")

    runtime_files = (
        "scripts/run_mfm_mmfm_source_nll.py",
        "src/flow2pc/distill/runner.py",
        "src/flow2pc/utils/mfm_mmfm_config.py",
        "src/flow2pc/distill/mfm_mmfm_direct_sampling.py",
    )
    parent_batches: dict = {}
    if args.tuning_preset == "remaining-v2":
        parent_batches = {"parent_baseline_batch": BASELINE_SWEEP_BATCH}
    elif args.tuning_preset == "remaining-v3":
        parent_batches = {
            "parent_baseline_batch": BASELINE_SWEEP_BATCH,
            "parent_tuning_batch": TUNING_V2_SWEEP_BATCH,
        }
    elif args.tuning_preset == "remaining-v4":
        parent_batches = {
            "parent_baseline_batch": BASELINE_SWEEP_BATCH,
            "parent_tuning_batches": [TUNING_V2_SWEEP_BATCH, TUNING_V3_SWEEP_BATCH],
        }
    elif args.tuning_preset == "remaining-v5":
        parent_batches = {
            "parent_baseline_batch": BASELINE_SWEEP_BATCH,
            "parent_tuning_batches": [
                TUNING_V2_SWEEP_BATCH,
                TUNING_V3_SWEEP_BATCH,
                TUNING_V4_SWEEP_BATCH,
            ],
        }
    elif args.tuning_preset == "remaining-7-v3":
        parent_batches = {
            "parent_tuning_batch": str(DEFAULT_REMAINING_7_OUTPUT_ROOT / "20261214T152400Z-c5b7d62c"),
            "design_note": "Mild query-shift pairs only (LiDAR/Sphere); see remaining-7 diagnostics.",
        }
    elif args.tuning_preset == "remaining-7-v4":
        parent_batches = {
            "parent_tuning_batches": [
                str(DEFAULT_REMAINING_7_OUTPUT_ROOT / "20261214T152400Z-c5b7d62c"),
                str(DEFAULT_OUTPUT_ROOT / "remaining-7-v3" / "20261217T120303Z-88dd1777"),
            ],
            "design_note": ("Single-phase total loss only (velocity_mse + lambda * source_nll(t=0)), "
                            "method-path queries; varies lambda/LR/schedule/capacity/steps for "
                            "non-promoted pairs. MFM LiDAR/Sphere continue in remaining-7-v3."),
        }
    elif args.tuning_preset == "remaining-7":
        parent_batches = {
            "promoted_initial_8_batches": [
                BASELINE_SWEEP_BATCH,
                TUNING_V2_SWEEP_BATCH,
                TUNING_V4_SWEEP_BATCH,
                TUNING_V5_SWEEP_BATCH,
            ],
        }
    manifest = {
        "baseline_batch": str(args.baseline_batch.resolve()) if args.tuning_preset == "remaining-7-v2" else None,
        "ranking_metric": ("validation" if args.tuning_preset in ("remaining-7-v2", "remaining-7-v3", "remaining-7-v4")
                           else "legacy_report"),
        "schema_version": 1,
        "batch_id": batch_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "tuning_preset": args.tuning_preset,
        **parent_batches,
        "objective": "velocity_mse + source_nll_weight * source_nll(t=0)",
        "selection_metric": (
            "direct_w1_or_direct_w2_per_dataset"
            if args.tuning_preset in ("remaining-7", "remaining-7-v2", "remaining-7-v3", "remaining-7-v4")
            else "direct_w1"
        ),
        "gpu_policy": {
            "physical_gpu": PHYSICAL_GPU,
            "max_combined_budget_gb": 16.0,
        },
        "note": (
            "Held-out direct_w1 selects checkpoints and ranks weights; "
            "retrospective tuning diagnostic, not an independent test."
        ),
        "runtime_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in runtime_files
        },
        "teachers": [
            {
                "method": r["method"],
                "profile": r.get("profile"),
                "fold": r.get("fold"),
                "seed": r.get("seed"),
                "status": r.get("status"),
                "reasons": r.get("reasons", []),
                "checkpoint": r.get("flow") or r.get("checkpoint"),
            }
            for r in teachers
        ],
        "jobs": jobs,
    }
    (batch_dir / "sweep_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    default_workers = (2 if args.tuning_preset == "remaining-7-v2"
                       else 4 if args.tuning_preset in ("remaining-7-v3", "remaining-7-v4")
                       else 8 if args.tuning_preset == "remaining-7" else 16)
    launch_script = batch_dir / "launch.sh"
    launch_script.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n\n"
        + ('export FLOW2PC_ALLOW_MFM_ADAPTER_DRIFT=1\n'
           if args.tuning_preset in ("remaining-7-v2", "remaining-7-v3", "remaining-7-v4") else "")
        + f'ROOT="{ROOT.resolve()}"\n'
        f'BATCH="{batch_dir.resolve()}"\n'
        f'PYTHON="${{FLOW2PC_PYTHON:-{args.python}}}"\n'
        f'WORKERS="${{FLOW2PC_WORKERS_PER_GPU:-{default_workers}}}"\n'
        'BUDGET_GB="${FLOW2PC_GPU_MEMORY_BUDGET_GB:-16.0}"\n'
        'MIN_FREE_GB="${FLOW2PC_MIN_FREE_GB:-2.0}"\n'
        'THREADS="${FLOW2PC_THREADS:-4}"\n'
        'POLL_SECONDS="${FLOW2PC_POLL_SECONDS:-20}"\n\n'
        'cd "$ROOT"\n'
        'setsid "$PYTHON" scripts/run_mfm_mmfm_source_nll.py \\\n'
        '  --python "$PYTHON" \\\n'
        "  --launch \\\n"
        '  --resume-batch "$BATCH" \\\n'
        "  --retry-incomplete \\\n"
        f"  --gpu {PHYSICAL_GPU} \\\n"
        '  --workers-per-gpu "$WORKERS" \\\n'
        '  --gpu-memory-budget-gb "$BUDGET_GB" \\\n'
        "  --share-gpu-budget \\\n"
        '  --min-free-gb "$MIN_FREE_GB" \\\n'
        '  --threads "$THREADS" \\\n'
        '  --poll-seconds "$POLL_SECONDS" \\\n'
        '  </dev/null > "$BATCH/launcher.log" 2>&1 &\n\n'
        'echo "Launched PID=$! -> $BATCH/launcher.log"\n'
    )
    launch_script.chmod(0o755)
    return batch_dir, teachers, jobs


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "--worker-entry":
        return _run_worker_entry(raw_argv[1:])

    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if args.tuning_preset in ("remaining-7-v2", "remaining-7-v3", "remaining-7-v4"):
        # The compatibility loader still verifies the exact reviewed adapter hash.
        os.environ.setdefault("FLOW2PC_ALLOW_MFM_ADAPTER_DRIFT", "1")

    if args.summarize is not None:
        report = summarize_batch(args.summarize)
        print(json.dumps(report["best_by_dataset"], indent=2, allow_nan=False))
        return 0

    try:
        _validate_gpu_options(args)
        if args.tuning_preset != "none" and any(
            opt is not None
            for opt in (
                args.weights,
                args.num_latents,
                args.time_embedding_dims,
                args.lrs,
                args.min_selection_step,
                args.lr_schedule,
                args.min_lr_ratio,
            )
        ):
            raise ValueError(
                f"--tuning-preset {args.tuning_preset} defines per-regime hyperparameters; "
                "do not combine with --weights, --num-latents, --time-embedding-dims, --lrs, "
                "--min-selection-step, --lr-schedule, or --min-lr-ratio"
            )
        if args.weights is not None:
            _positive_unique(args.weights, "weights")
        if args.lrs is not None:
            if (
                not args.lrs
                or len(set(args.lrs)) != len(args.lrs)
                or any(not math.isfinite(v) or v <= 0 for v in args.lrs)
            ):
                raise ValueError("lrs must contain distinct finite positive values")
        latents_check = args.num_latents if args.num_latents is not None else [64]
        tdims_check = args.time_embedding_dims if args.time_embedding_dims is not None else [64]
        if (
            not tdims_check
            or len(set(tdims_check)) != len(tdims_check)
            or any(type(v) is not int or v < 2 or v % 2 != 0 for v in tdims_check)
        ):
            raise ValueError("time-embedding-dims must contain distinct positive even integers")
        steps_check = args.steps if args.steps is not None else 40000
        min_sel_check = args.min_selection_step if args.min_selection_step is not None else 1
        min_lr_ratio_check = args.min_lr_ratio if args.min_lr_ratio is not None else 0.0
        lr_sched_check = args.lr_schedule if args.lr_schedule is not None else "constant"
        if not 1 <= min_sel_check <= steps_check:
            raise ValueError("min-selection-step must be in [1, steps]")
        if not math.isfinite(min_lr_ratio_check) or not 0.0 <= min_lr_ratio_check <= 1.0:
            raise ValueError("min-lr-ratio must be in [0, 1]")
        if lr_sched_check == "constant" and min_lr_ratio_check != 0.0:
            raise ValueError("nonzero --min-lr-ratio requires --lr-schedule cosine")
        if (
            not latents_check
            or len(set(latents_check)) != len(latents_check)
            or min(latents_check) < 2
            or steps_check < 1
            or args.batch_size < 1
            or not math.isfinite(args.lr)
            or args.lr <= 0
            or not math.isfinite(args.gradient_clip)
            or args.gradient_clip <= 0
            or args.seed != 42
        ):
            raise ValueError(
                "direct_w1 requires seed=42, distinct num_latents>=2, positive steps/batch_size/lr/gradient_clip"
            )
    except ValueError as error:
        parser.error(str(error))

    if args.resume_batch is not None:
        if not args.launch:
            parser.error("--resume-batch requires --launch")
        batch_dir = args.resume_batch.expanduser().resolve()
        manifest = json.loads((batch_dir / "sweep_manifest.json").read_text())
        launch_on_gpu1(batch_dir, manifest["jobs"], args)
        return 0

    if not (args.prepare or args.launch):
        source_root = args.mfm_source.expanduser().resolve()
        preset_targets = _preset_targets(args.tuning_preset)
        requested_profs = _requested_profiles(args)
        teachers: list[dict] = []
        if "mfm" in args.methods:
            mfm_profiles = expand_profiles("mfm", requested_profs)
            if preset_targets is not None:
                mfm_profiles = [p for p in mfm_profiles if ("mfm", p) in preset_targets]
            teachers.extend(
                collect_mfm_teachers(
                    args.mfm_input,
                    source_root,
                    mfm_profiles,
                    args.folds,
                    args.seed,
                )
            )
        if "mmfm" in args.methods:
            mmfm_profiles = expand_profiles("mmfm", requested_profs)
            if preset_targets is not None:
                mmfm_profiles = [p for p in mmfm_profiles if ("mmfm", p) in preset_targets]
            teachers.extend(
                collect_mmfm_teachers(
                    args.mmfm_input,
                    args.mmfm_st_checkpoint,
                    mmfm_profiles,
                    args.folds,
                    args.seed,
                    verify_arrays=False,
                )
            )
        preview = []
        for r in teachers:
            trials = _trials_for_teacher(r, args)
            preview.append(
                {
                    "method": r["method"],
                    "profile": r["profile"],
                    "fold": r["fold"],
                    "seed": r["seed"],
                    "status": r["status"],
                    "reasons": r.get("reasons", []),
                    "weights": sorted({t["weight"] for t in trials}),
                    "lrs": sorted({t["lr"] for t in trials}),
                    "num_latents": sorted({t["num_latents"] for t in trials}),
                    "time_embedding_dims": sorted({t["time_embedding_dim"] for t in trials}),
                    "steps": sorted({t["steps"] for t in trials}),
                    "planned_runs": len(trials) if r["status"] == "ready" else 0,
                    "checkpoint": r.get("flow") or r.get("checkpoint"),
                }
            )
        print(
            json.dumps(
                {
                    "mode": "dry_run_inventory",
                    "tuning_preset": args.tuning_preset,
                    "output_root": str(_resolve_output_root(args)),
                    "total_planned_runs": sum(item["planned_runs"] for item in preview),
                    "teachers": preview,
                },
                indent=2,
                allow_nan=False,
            )
        )
        return 0

    batch_dir, teachers, jobs = prepare_batch(args)
    blocked = [t for t in teachers if t.get("status") != "ready"]
    print(f"Batch directory: {batch_dir}", flush=True)
    print(f"Prepared {len(jobs)} validated jobs across {len(teachers) - len(blocked)} ready teachers ({len(blocked)} blocked).", flush=True)
    print(f"Manifest: {batch_dir / 'sweep_manifest.json'}", flush=True)
    if args.launch:
        if not jobs:
            raise SystemExit("No ready jobs to launch; inspect sweep_manifest.json")
        launch_on_gpu1(batch_dir, jobs, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
