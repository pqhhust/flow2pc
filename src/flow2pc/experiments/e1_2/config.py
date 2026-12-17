"""Torch-free E1.2 configuration schema and defaults."""

import math

DEFAULTS = {
    "seeds": [0, 1, 2, 3, 4],
    # Default held-out initial condition count N. 0 uses all available held-out
    # points at t_0; positive values cap at min(N, |X_0|).
    "n_samples": 1000,
    "rk4_steps": 100,
    "t_start": None,
    "t_end": None,
    "marginal_times": None,
    "time_indices": None,
    "endpoint_mode": "final",
    "coordinate_space": "raw",
    "initial_split": "protocol",
    "batch_size": 256,
    "std_ddof": 1,
}


def resolve(value):
    from flow2pc.utils.config import mapping

    mapping(value, "E1.2 evaluation", set(DEFAULTS))
    result = {**DEFAULTS, **value}
    seeds = result["seeds"]
    if (
        not isinstance(seeds, list)
        or not seeds
        or seeds != sorted(set(seeds))
        or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
    ):
        raise ValueError("evaluation.seeds must be sorted unique unsigned 32-bit integers")
    if type(result["n_samples"]) is not int or result["n_samples"] < 0:
        raise ValueError("evaluation.n_samples must be an integer >= 0 (0 = all held-out points)")
    for key in ("rk4_steps", "batch_size"):
        if type(result[key]) is not int or result[key] < 1:
            raise ValueError(f"evaluation.{key} must be an integer >= 1")
    if type(result["std_ddof"]) is not int or result["std_ddof"] not in (0, 1):
        raise ValueError("evaluation.std_ddof must be 0 or 1")
    if result["endpoint_mode"] not in ("final", "marginals"):
        raise ValueError("evaluation.endpoint_mode must be 'final' or 'marginals'")
    if result["coordinate_space"] not in ("raw", "model"):
        raise ValueError("evaluation.coordinate_space must be 'raw' or 'model'")
    if result["initial_split"] not in ("protocol", "test", "val", "all", "train"):
        raise ValueError("evaluation.initial_split must be protocol, test, val, all, or train")
    for key in ("t_start", "t_end"):
        bound = result[key]
        if bound is not None and (type(bound) not in (int, float) or not math.isfinite(bound)):
            raise ValueError(f"evaluation.{key} must be a finite number or null")
    if (
        result["t_start"] is not None
        and result["t_end"] is not None
        and float(result["t_start"]) >= float(result["t_end"])
    ):
        raise ValueError("evaluation.t_start must be strictly less than evaluation.t_end")
    marginal_times = result["marginal_times"]
    if marginal_times is not None:
        if (
            not isinstance(marginal_times, list)
            or not marginal_times
            or any(type(t) not in (int, float) or not math.isfinite(t) for t in marginal_times)
        ):
            raise ValueError("evaluation.marginal_times must be a nonempty list of finite floats")
        floats = [float(t) for t in marginal_times]
        if floats != sorted(set(floats)):
            raise ValueError("evaluation.marginal_times must be strictly increasing")
        result["marginal_times"] = floats
    indices = result["time_indices"]
    if indices is not None and (
        not isinstance(indices, list)
        or not indices
        or indices != sorted(set(indices))
        or any(type(i) is not int or i < 0 for i in indices)
    ):
        raise ValueError("evaluation.time_indices must be sorted unique nonnegative indices")
    return result
