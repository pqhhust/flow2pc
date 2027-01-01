"""Torch-free E2.2 configuration schema and defaults."""

from __future__ import annotations

import math

from flow2pc.experiments.e2_1.config import validate_e2_1_device_string

BANDWIDTH_M_MODES = ("effective", "nominal", "cv")

DEFAULTS = {
    "seeds": [0, 1, 2, 3, 4],
    "kde_bank_sizes": [1000],
    "mask_ratios": [0.25, 0.50, 0.75],
    # K: number of random masks per distinct |O| when C(D, |O|) > exhaustive_mask_limit.
    "masks_per_ratio": 5,
    # K_max: enumerate every C(D, |O|) subset (fixed lexicographic order) when
    # C(D, |O|) <= K_max. 10 enumerates every |O| for D <= 5 (max C(5, 2) = 10).
    "exhaustive_mask_limit": 10,
    "n_conditional_samples": 100,
    "query_batch_size": 256,
    "warmup_iters": 20,
    # 0 uses every held-out real point at t; positive values cap at min(N, |X_real(t)|).
    "n_samples": 0,
    "dtype": "float32",
    "source_split": "all",
    "reference_split": "protocol",
    "time_indices": None,
    "include_initial_time": False,
    "batch_size": 256,
    "solver": "dopri5",
    "tolerance": 1e-5,
    "max_nfe": 50000,
    "ode_substeps": 100,
    "std_ddof": 1,
    # effective: M_eff = number of distinct bank rows; nominal: M_eff = M;
    # cv: M_eff chosen per mask by leave-one-out likelihood on distinct bank rows.
    "bandwidth_m_mode": "effective",
    "cv_max_points": 2000,
    # Upper bound on [B, S, nodes, H] elements materialized per HCLT sampling step.
    "pc_sample_chunk_elements": 2**26,
    # "auto" uses one shared ODE rollout across all evaluated times when |T_eval| > 1
    # (and single-time on-demand rollout when |T_eval| == 1); "multi_time" forces shared
    # multi-time rollout; "single_time" forces per-time on-demand rollout from t_0.
    "bank_rollout_mode": "auto",
}


def validate_e2_2_device_string(device: str) -> str:
    """Same physical-GPU-1 policy as E2.1."""
    return validate_e2_1_device_string(device)


def _positive_int(result: dict, key: str, minimum: int = 1) -> None:
    if type(result[key]) is not int or result[key] < minimum:
        raise ValueError(f"evaluation.{key} must be an integer >= {minimum}")


def resolve(value: dict) -> dict:
    from flow2pc.utils.config import mapping

    mapping(value, "E2.2 evaluation", set(DEFAULTS))
    result = {**DEFAULTS, **value}

    seeds = result["seeds"]
    if (
        not isinstance(seeds, list)
        or not seeds
        or seeds != sorted(set(seeds))
        or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
    ):
        raise ValueError("evaluation.seeds must be sorted unique unsigned 32-bit integers")

    bank_sizes = result["kde_bank_sizes"]
    if (
        not isinstance(bank_sizes, list)
        or len(bank_sizes) != 1
        or type(bank_sizes[0]) is not int
        or bank_sizes[0] != 1000
    ):
        raise ValueError("E2.2 evaluation.kde_bank_sizes must be [1000]")

    ratios = result["mask_ratios"]
    if (
        not isinstance(ratios, list)
        or not ratios
        or any(type(r) not in (int, float) or not (0.0 < float(r) < 1.0) for r in ratios)
    ):
        raise ValueError("evaluation.mask_ratios must be a nonempty list of floats in (0, 1)")
    result["mask_ratios"] = [float(r) for r in ratios]

    if type(result["n_samples"]) is not int or result["n_samples"] < 0:
        raise ValueError("evaluation.n_samples must be an integer >= 0 (0 = all real points)")
    if type(result["warmup_iters"]) is not int or result["warmup_iters"] < 0:
        raise ValueError("evaluation.warmup_iters must be an integer >= 0")
    for key in (
        "masks_per_ratio",
        "exhaustive_mask_limit",
        "n_conditional_samples",
        "query_batch_size",
        "batch_size",
        "max_nfe",
        "ode_substeps",
    ):
        _positive_int(result, key)
    _positive_int(result, "cv_max_points", 2)
    _positive_int(result, "pc_sample_chunk_elements", 1024)

    if result["dtype"] not in ("float32", "float64"):
        raise ValueError("evaluation.dtype must be 'float32' or 'float64'")
    if type(result["std_ddof"]) is not int or result["std_ddof"] not in (0, 1):
        raise ValueError("evaluation.std_ddof must be 0 or 1")
    if type(result["include_initial_time"]) is not bool:
        raise ValueError("evaluation.include_initial_time must be boolean")
    if result["source_split"] not in ("all", "train"):
        raise ValueError("evaluation.source_split must be all or train")
    if result["reference_split"] not in ("protocol", "test", "val", "all"):
        raise ValueError("evaluation.reference_split must be protocol, test, val, or all")
    if result["bandwidth_m_mode"] not in BANDWIDTH_M_MODES:
        raise ValueError(f"evaluation.bandwidth_m_mode must be one of {BANDWIDTH_M_MODES}")
    if result["bank_rollout_mode"] not in ("auto", "multi_time", "single_time"):
        raise ValueError("evaluation.bank_rollout_mode must be auto, multi_time, or single_time")

    indices = result["time_indices"]
    if indices is not None and (
        not isinstance(indices, list)
        or not indices
        or indices != sorted(set(indices))
        or any(type(i) is not int or i < 0 for i in indices)
    ):
        raise ValueError("evaluation.time_indices must be sorted unique nonnegative indices")

    if (
        type(result["tolerance"]) not in (int, float)
        or not math.isfinite(result["tolerance"])
        or result["tolerance"] <= 0
        or result["solver"] not in ("dopri5", "rk4", "rk4_global", "euler_fixed")
    ):
        raise ValueError("Invalid E2.2 ODE solver/tolerance settings")

    return result
