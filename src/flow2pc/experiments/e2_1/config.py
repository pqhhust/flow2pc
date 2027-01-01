"""Torch-free E2.1 configuration schema and defaults."""

from __future__ import annotations

import math

from flow2pc.utils.gpu_budget import PHYSICAL_GPU

DEFAULTS = {
    "seeds": [0, 1, 2, 3, 4],
    "kde_bank_sizes": [1000, 10000],
    "mask_ratios": [0.25, 0.50, 0.75],
    "masks_per_ratio": 5,
    "query_batch_size": 256,
    "warmup_iters": 20,
    # 0 uses all held-out real samples at each time t; positive values cap at min(N, |X_real(t)|).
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
    # "random" (historical) draws masks_per_ratio masks per ratio; "exhaustive" enumerates
    # all C(D, |O|) masks and drops ratios that repeat an earlier |O|.
    "mask_mode": "random",
    # "nominal" (historical) uses M in Scott's factor; "unique" uses the number of distinct
    # teacher bank rows (banks larger than the t_0 source pool repeat ODE states).
    "kde_bandwidth_count": "nominal",
    # "auto" uses a single shared ODE rollout across all evaluated times when |T_eval| > 1
    # (and single-time on-demand rollout when |T_eval| == 1); "multi_time" forces shared
    # multi-time rollout; "single_time" forces per-time on-demand rollout from t_0.
    "bank_rollout_mode": "auto",
}


def validate_e2_1_device_string(device: str) -> str:
    """Torch-free validation of E2.1 device string under the physical GPU 1 policy."""
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be a nonempty device string")
    req = device.strip().lower()
    if req in ("cpu", "auto", "cuda", "cuda:0", f"cuda:{PHYSICAL_GPU}"):
        return req
    if req.startswith("cuda:"):
        raise ValueError(
            f"AGENTS.md restricts CUDA execution to physical GPU {PHYSICAL_GPU}; got {device!r}"
        )
    raise ValueError(f"Unsupported device string: {device!r}")


def resolve(value: dict) -> dict:
    from flow2pc.utils.config import mapping

    mapping(value, "E2.1 evaluation", set(DEFAULTS))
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
        or not bank_sizes
        or bank_sizes != sorted(set(bank_sizes))
        or any(type(m) is not int or m < 2 for m in bank_sizes)
    ):
        raise ValueError("evaluation.kde_bank_sizes must be sorted unique integers >= 2")

    ratios = result["mask_ratios"]
    if (
        not isinstance(ratios, list)
        or not ratios
        or any(type(r) not in (int, float) or not (0.0 < float(r) <= 1.0) for r in ratios)
    ):
        raise ValueError("evaluation.mask_ratios must be a nonempty list of floats in (0, 1]")
    result["mask_ratios"] = [float(r) for r in ratios]

    if type(result["n_samples"]) is not int or result["n_samples"] < 0:
        raise ValueError("evaluation.n_samples must be an integer >= 0 (0 = all real points)")
    if type(result["warmup_iters"]) is not int or result["warmup_iters"] < 0:
        raise ValueError("evaluation.warmup_iters must be an integer >= 0")

    for key in (
        "masks_per_ratio",
        "query_batch_size",
        "batch_size",
        "max_nfe",
        "ode_substeps",
    ):
        if type(result[key]) is not int or result[key] < 1:
            raise ValueError(f"evaluation.{key} must be an integer >= 1")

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
    if result["mask_mode"] not in ("random", "exhaustive", "auto"):
        raise ValueError("evaluation.mask_mode must be random, exhaustive, or auto")
    if result["kde_bandwidth_count"] not in ("nominal", "unique"):
        raise ValueError("evaluation.kde_bandwidth_count must be nominal or unique")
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
        raise ValueError("Invalid E2.1 ODE solver/tolerance settings")

    return result
