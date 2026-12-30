"""Torch-free E2.3 configuration, matching the E2.1/E2.2 estimators."""

from flow2pc.experiments.e2_1.config import DEFAULTS as MARGINAL_DEFAULTS
from flow2pc.experiments.e2_1.config import resolve as resolve_marginal
from flow2pc.experiments.e2_2.config import BANDWIDTH_M_MODES
from flow2pc.utils.config import mapping

DEFAULTS = {
    **MARGINAL_DEFAULTS,
    "kde_bank_sizes": [1000],
    "mask_mode": "auto",
    "kde_bandwidth_count": "unique",
    "conditional_bandwidth_m_mode": "effective",
    "exhaustive_mask_limit": 10,
    "cv_max_points": 2000,
    "K_values": [1, 10, 100, 1000, 10000],
}


def resolve(value: dict) -> dict:
    mapping(value, "E2.3 evaluation", set(DEFAULTS))
    result = {**DEFAULTS, **value}
    if result["kde_bank_sizes"] != [1000]:
        raise ValueError("E2.3 requires kde_bank_sizes: [1000]")
    if result["K_values"] != [1, 10, 100, 1000, 10000]:
        raise ValueError("E2.3 K_values must be [1, 10, 100, 1000, 10000]")
    if result["conditional_bandwidth_m_mode"] not in BANDWIDTH_M_MODES:
        raise ValueError("Invalid E2.3 conditional bandwidth mode")
    for key in ("exhaustive_mask_limit", "cv_max_points"):
        if type(result[key]) is not int or result[key] < 1:
            raise ValueError(f"E2.3 evaluation.{key} must be a positive integer")
    if result["cv_max_points"] < 2:
        raise ValueError("E2.3 evaluation.cv_max_points must be >= 2")
    marginal = resolve_marginal({key: result[key] for key in MARGINAL_DEFAULTS})
    if any(r >= 1.0 for r in marginal["mask_ratios"]):
        raise ValueError("E2.3 masks must leave at least one hidden coordinate")
    if marginal["warmup_iters"] < 1:
        raise ValueError("E2.3 requires at least one untimed warm-up iteration")
    return {**marginal, **{key: result[key] for key in result if key not in MARGINAL_DEFAULTS}}
