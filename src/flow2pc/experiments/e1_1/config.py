"""Torch-free E1.1 configuration schema and defaults."""

import math

DEFAULTS = {
    "seeds": [0, 1, 2, 3, 4],
    # 0 matches Phase-1 evaluation (use all real points at each time t and draw
    # the same count N_eff from the model). Positive values cap at min(N, |X_real(t)|).
    "n_samples": 0,
    # E1.1 always evaluates the student as an exact direct PC (sampling + log-density).
    "student_inference": "direct_pc",
    "source_split": "all",
    "reference_split": "protocol",
    "time_indices": None,
    "include_initial_time": False,
    "batch_size": 256,
    "solver": "dopri5",
    "tolerance": 1e-5,
    "max_nfe": 50000,
    "ode_substeps": 100,
    "ot_max_iter": 10_000_000,
    "std_ddof": 1,
    # Optional teacher density reference: full-dimensional Gaussian KDE on M teacher
    # samples per (t, seed), scored on the same X_real(t) rows as the Flow2PC NLL.
    # Empty (default) keeps the original E1.1 table without KDE rows.
    "teacher_kde_bank_sizes": [],
    # Scott's factor count for those KDE rows: "unique" = distinct teacher bank rows
    # (robust when M exceeds the t_0 source pool), "nominal" = M.
    "teacher_kde_bandwidth_count": "unique",
}


def resolve(value):
    from flow2pc.utils.config import mapping

    mapping(value, "E1.1 evaluation", set(DEFAULTS))
    result = {**DEFAULTS, **value}
    if result["student_inference"] == "one_step":
        raise ValueError(
            "E1.1 student_inference=one_step is not implemented; the student is always "
            "evaluated as an exact direct PC. Use student_inference: direct_pc"
        )
    if result["student_inference"] != "direct_pc":
        raise ValueError("E1.1 student_inference must be direct_pc")
    seeds = result["seeds"]
    if (
        not isinstance(seeds, list)
        or not seeds
        or seeds != sorted(set(seeds))
        or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
    ):
        raise ValueError("evaluation.seeds must be sorted unique unsigned 32-bit integers")
    if type(result["n_samples"]) is not int or result["n_samples"] < 0:
        raise ValueError("evaluation.n_samples must be an integer >= 0 (0 = all real points)")
    for key in ("batch_size", "max_nfe", "ode_substeps", "ot_max_iter"):
        if type(result[key]) is not int or result[key] < 1:
            raise ValueError(f"evaluation.{key} must be an integer >= 1")
    if type(result["std_ddof"]) is not int or result["std_ddof"] not in (0, 1):
        raise ValueError("evaluation.std_ddof must be 0 or 1")
    bank_sizes = result["teacher_kde_bank_sizes"]
    if (
        not isinstance(bank_sizes, list)
        or bank_sizes != sorted(set(bank_sizes))
        or any(type(m) is not int or m < 2 for m in bank_sizes)
    ):
        raise ValueError("evaluation.teacher_kde_bank_sizes must be sorted unique integers >= 2")
    if result["teacher_kde_bandwidth_count"] not in ("nominal", "unique"):
        raise ValueError("evaluation.teacher_kde_bandwidth_count must be nominal or unique")
    if type(result["include_initial_time"]) is not bool:
        raise ValueError("evaluation.include_initial_time must be boolean")
    if result["source_split"] not in ("all", "train"):
        raise ValueError("evaluation.source_split must be all or train")
    if result["reference_split"] not in ("protocol", "test", "val", "all"):
        raise ValueError("evaluation.reference_split must be protocol, test, val, or all")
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
        raise ValueError("Invalid E1.1 ODE solver/tolerance settings")
    return result
