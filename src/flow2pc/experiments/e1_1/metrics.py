"""E1.1 metrics (exact W1, W2 via POT and NLL in nats), aggregation, and Gaussian demo.

Evaluates marginal distribution reconstruction against real data (`to real`) for
Teacher / Student (`+ Flow2PC`) pairs using a clean `sample(n, t, seed)` and
optional `log_prob(x, t)` interface.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Protocol, Sequence, runtime_checkable

import numpy as np
import torch
from scipy.spatial.distance import cdist

from flow2pc.experiments.io import write_csv

EM_DASH = "—"
TABLE_COLUMNS = ("Method", "W1 ↓", "W2 ↓", "NLL ↓")


@runtime_checkable
class MarginalModel(Protocol):
    """Minimal interface for E1.1 Teachers and Flow2PC Students."""

    name: str

    def sample(self, n: int, t: float, seed: int) -> torch.Tensor:
        """Draw `n` marginal samples [n, D] at time `t` using `seed`."""
        ...

    def log_prob(self, x: torch.Tensor, t: float) -> torch.Tensor | None:
        """Evaluate exact log p(x | t) [N] in nats, or return None if unavailable."""
        ...


def _to_float64_matrix(values: torch.Tensor | np.ndarray, label: str) -> np.ndarray:
    if torch.is_tensor(values):
        array = values.detach().cpu().to(dtype=torch.float64).numpy()
    else:
        array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or len(array) == 0 or array.shape[1] == 0:
        raise ValueError(f"{label} must be a nonempty 2D array [N, D], got shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} contains nonfinite values")
    return array


def compute_w1(
    x_real: torch.Tensor | np.ndarray,
    x_gen: torch.Tensor | np.ndarray,
    *,
    max_iter: int = 10_000_000,
) -> float:
    """Exact empirical 1-Wasserstein distance via POT (`ot.emd2`) in float64."""
    import ot

    a = _to_float64_matrix(x_real, "x_real")
    b = _to_float64_matrix(x_gen, "x_gen")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"Dimension mismatch in W1: {a.shape[1]} vs {b.shape[1]}")
    w_a = np.full(len(a), 1.0 / len(a), dtype=np.float64)
    w_b = np.full(len(b), 1.0 / len(b), dtype=np.float64)
    cost = cdist(a, b, metric="euclidean").astype(np.float64, copy=False)
    value, info = ot.emd2(w_a, w_b, cost, numItermax=max_iter, log=True)
    if info.get("warning") or not math.isfinite(float(value)):
        raise RuntimeError(f"POT W1 solver failed: {info.get('warning')}")
    return float(max(float(value), 0.0))


def compute_w2(
    x_real: torch.Tensor | np.ndarray,
    x_gen: torch.Tensor | np.ndarray,
    *,
    max_iter: int = 10_000_000,
) -> float:
    """Exact empirical 2-Wasserstein distance via POT (`sqrt(max(ot.emd2, 0))`) in float64."""
    import ot

    a = _to_float64_matrix(x_real, "x_real")
    b = _to_float64_matrix(x_gen, "x_gen")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"Dimension mismatch in W2: {a.shape[1]} vs {b.shape[1]}")
    w_a = np.full(len(a), 1.0 / len(a), dtype=np.float64)
    w_b = np.full(len(b), 1.0 / len(b), dtype=np.float64)
    cost = cdist(a, b, metric="sqeuclidean").astype(np.float64, copy=False)
    emd2_val, info = ot.emd2(w_a, w_b, cost, numItermax=max_iter, log=True)
    if info.get("warning") or not math.isfinite(float(emd2_val)):
        raise RuntimeError(f"POT W2 solver failed: {info.get('warning')}")
    return float(math.sqrt(max(float(emd2_val), 0.0)))


def compute_nll(model: MarginalModel, x_real: torch.Tensor | np.ndarray, t: float) -> float | None:
    """Evaluate negative log-likelihood -1/N sum log p(x_real | t) in nats, or None."""
    fn = getattr(model, "log_prob", None)
    if fn is None:
        return None
    tensor = x_real if torch.is_tensor(x_real) else torch.as_tensor(x_real, dtype=torch.float64)
    if tensor.ndim == 1:
        tensor = tensor[:, None]
    try:
        log_probs = fn(tensor, float(t))
    except NotImplementedError:
        return None
    if log_probs is None:
        return None
    values = (
        log_probs.detach().cpu().to(dtype=torch.float64).numpy()
        if torch.is_tensor(log_probs)
        else np.asarray(log_probs, dtype=np.float64)
    ).reshape(-1)
    if len(values) != len(tensor) or not np.isfinite(values).all():
        raise FloatingPointError(f"Invalid log_prob output from {getattr(model, 'name', model)}")
    return float(-np.mean(values))


def _mean_std(values: Sequence[float], ddof: int = 1) -> tuple[float | None, float | None]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None, None
    mean = float(np.mean(clean))
    if len(clean) == 1:
        return mean, 0.0
    effective_ddof = ddof if len(clean) > ddof else 0
    return mean, float(np.std(clean, ddof=effective_ddof))


def format_mean_std(mean: float | None, std: float | None, precision: int = 4) -> str:
    if mean is None:
        return EM_DASH
    std_val = 0.0 if std is None else std
    return f"{mean:.{precision}f} ± {std_val:.{precision}f}"


def format_point(mean: float | None, precision: int = 4) -> str:
    """Format a deterministic value without a (meaningless) `± 0` seed std."""
    if mean is None:
        return EM_DASH
    return f"{mean:.{precision}f}"


def _nll_stats(
    values: Sequence[float | None], ddof: int, seed_invariant: bool
) -> tuple[float | None, float | None, str]:
    """NLL mean/std/formatted; no std when every seed scores the identical X_real rows."""
    mean, std = _mean_std(values, ddof=ddof)
    if seed_invariant:
        return mean, None, format_point(mean)
    return mean, std, format_mean_std(mean, std)


def evaluate_models(
    models: Sequence[MarginalModel],
    real_sampler: Callable[[int, float, int], torch.Tensor],
    times: Sequence[float],
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    *,
    n_samples: int = 2000,
    max_iter: int = 10_000_000,
    std_ddof: int = 1,
    physical_times: Sequence[float] | None = None,
    time_indices: Sequence[int] | None = None,
    metadata: dict | None = None,
) -> dict[str, list[dict]]:
    """Run E1.1 marginal reconstruction (`to real`) over times and seeds.

    At each `(t, seed)`, `real_sampler(n_samples, t, seed)` returns `X_real(t)` of
    size `N_eff` (equal to `n_samples` when `n_samples > 0` and enough real points
    exist, or all real points when `n_samples == 0`). Each model then draws the
    exact same count `N_eff` via `model.sample(N_eff, t, seed)`.

    If `X_real(t)` is identical for every seed (e.g. `n_samples == 0`, all real
    points), an exact deterministic `log_prob` gives the same NLL for every seed, so
    the across-seed std is structurally zero. Such NLLs are reported without `±`
    (`nll_std = None`, `nll_seed_invariant = True`). W1/W2 keep their seed std, which
    reflects only model-side sampling in that case.
    """
    if not models:
        raise ValueError("models must be nonempty")
    if not times:
        raise ValueError("times must be nonempty")
    if not seeds:
        raise ValueError("seeds must be nonempty")
    if physical_times is not None and len(physical_times) != len(times):
        raise ValueError("physical_times must match times length")
    if time_indices is not None and len(time_indices) != len(times):
        raise ValueError("time_indices must match times length")

    extra = dict(metadata or {})
    per_seed_rows: list[dict] = []
    # time_index -> whether every seed drew the identical X_real(t) rows.
    real_seed_invariant: dict[int, bool] = {}

    for pos, t in enumerate(times):
        t_float = float(t)
        t_phys = float(physical_times[pos]) if physical_times is not None else t_float
        t_idx = int(time_indices[pos]) if time_indices is not None else pos
        first_real: torch.Tensor | None = None
        invariant = True
        for seed in seeds:
            seed_int = int(seed)
            x_real = real_sampler(int(n_samples), t_float, seed_int)
            x_real_t = x_real if torch.is_tensor(x_real) else torch.as_tensor(x_real, dtype=torch.float64)
            if x_real_t.ndim == 1:
                x_real_t = x_real_t[:, None]
            n_eff = int(len(x_real_t))
            if n_eff < 1:
                raise ValueError(f"Empty real population at time {t_float}, seed {seed_int}")
            if first_real is None:
                first_real = x_real_t
            elif invariant and not (
                first_real.shape == x_real_t.shape and torch.equal(first_real, x_real_t)
            ):
                invariant = False

            for model in models:
                x_gen = model.sample(n_eff, t_float, seed_int)
                x_gen_t = x_gen if torch.is_tensor(x_gen) else torch.as_tensor(x_gen, dtype=torch.float64)
                if x_gen_t.ndim == 1:
                    x_gen_t = x_gen_t[:, None]
                if len(x_gen_t) != n_eff:
                    raise ValueError(
                        f"Model {model.name} returned {len(x_gen_t)} samples, expected {n_eff}"
                    )
                w1 = compute_w1(x_real_t, x_gen_t, max_iter=max_iter)
                w2 = compute_w2(x_real_t, x_gen_t, max_iter=max_iter)
                nll = compute_nll(model, x_real_t, t_float)
                per_seed_rows.append(
                    {
                        **extra,
                        "method": model.name,
                        "time_index": t_idx,
                        "model_time": t_float,
                        "physical_time": t_phys,
                        "seed": seed_int,
                        "n_requested": int(n_samples),
                        "n_real": n_eff,
                        "n_gen": len(x_gen_t),
                        "w1": w1,
                        "w2": w2,
                        "nll": nll,
                    }
                )
        real_seed_invariant[t_idx] = invariant

    all_real_seed_invariant = all(real_seed_invariant.values())
    model_order = [m.name for m in models]
    by_time_rows: list[dict] = []
    for pos, t in enumerate(times):
        t_float = float(t)
        t_phys = float(physical_times[pos]) if physical_times is not None else t_float
        t_idx = int(time_indices[pos]) if time_indices is not None else pos
        for name in model_order:
            group = [
                r for r in per_seed_rows
                if r["method"] == name and r["time_index"] == t_idx
            ]
            w1_m, w1_s = _mean_std([r["w1"] for r in group], ddof=std_ddof)
            w2_m, w2_s = _mean_std([r["w2"] for r in group], ddof=std_ddof)
            nll_m, nll_s, nll_fmt_t = _nll_stats(
                [r["nll"] for r in group], std_ddof, real_seed_invariant[t_idx]
            )
            by_time_rows.append(
                {
                    **extra,
                    "method": name,
                    "time_index": t_idx,
                    "model_time": t_float,
                    "physical_time": t_phys,
                    "n_seeds": len(group),
                    "n_samples": group[0]["n_real"],
                    "w1_mean": w1_m,
                    "w1_std": w1_s,
                    "w1_formatted": format_mean_std(w1_m, w1_s),
                    "w2_mean": w2_m,
                    "w2_std": w2_s,
                    "w2_formatted": format_mean_std(w2_m, w2_s),
                    "nll_mean": nll_m,
                    "nll_std": nll_s,
                    "nll_formatted": nll_fmt_t,
                    "nll_seed_invariant": real_seed_invariant[t_idx],
                }
            )

    summary_rows: list[dict] = []
    table_rows: list[dict] = []
    for name in model_order:
        group = [r for r in per_seed_rows if r["method"] == name]
        # Macro-average across t for each seed, then compute mean ± std across seeds
        # (matching E3.1 and E4 summary conventions).
        w1_per_seed, w2_per_seed, nll_per_seed = [], [], []
        for seed in seeds:
            seed_rows = [r for r in group if r["seed"] == int(seed)]
            w1_per_seed.append(float(np.mean([r["w1"] for r in seed_rows])))
            w2_per_seed.append(float(np.mean([r["w2"] for r in seed_rows])))
            nlls = [r["nll"] for r in seed_rows if r["nll"] is not None]
            if len(nlls) == len(seed_rows) and nlls:
                nll_per_seed.append(float(np.mean(nlls)))
        w1_m, w1_s = _mean_std(w1_per_seed, ddof=std_ddof)
        w2_m, w2_s = _mean_std(w2_per_seed, ddof=std_ddof)
        nll_m, nll_s, nll_fmt = _nll_stats(nll_per_seed, std_ddof, all_real_seed_invariant)
        w1_fmt = format_mean_std(w1_m, w1_s)
        w2_fmt = format_mean_std(w2_m, w2_s)
        summary_rows.append(
            {
                **extra,
                "method": name,
                "n_times": len(times),
                "n_seeds": len(seeds),
                "w1_mean": w1_m,
                "w1_std": w1_s,
                "w1_formatted": w1_fmt,
                "w2_mean": w2_m,
                "w2_std": w2_s,
                "w2_formatted": w2_fmt,
                "nll_mean": nll_m,
                "nll_std": nll_s,
                "nll_formatted": nll_fmt,
                "nll_seed_invariant": all_real_seed_invariant,
                "uncertainty_note": (
                    "MC sampling std across seeds on fixed checkpoints; NLL has no std "
                    "because every seed scores the identical X_real rows"
                    if all_real_seed_invariant
                    else "MC sampling std across seeds on fixed checkpoints"
                ),
            }
        )
        table_rows.append(
            {
                "Method": name,
                "W1 ↓": w1_fmt,
                "W2 ↓": w2_fmt,
                "NLL ↓": nll_fmt,
            }
        )

    return {
        "per_seed": per_seed_rows,
        "by_time": by_time_rows,
        "summary": summary_rows,
        "table": table_rows,
    }


def format_summary_table(table_rows: Sequence[dict]) -> str:
    """Format the 4-column E1.1 summary table (`Method | W1 ↓ | W2 ↓ | NLL ↓`)."""
    headers = list(TABLE_COLUMNS)
    rows = [[str(row.get(col, EM_DASH)) for col in headers] for row in table_rows]
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    header_line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    body_lines = [
        "| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(headers))) + " |"
        for r in rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])


class _SyntheticGaussianModel:
    """Gaussian toy model for verifying the E1.1 pipeline end-to-end."""

    def __init__(
        self,
        name: str,
        *,
        dim: int,
        mean_bias: float,
        scale_factor: float,
        has_log_prob: bool,
        salt: int,
    ):
        self.name = name
        self.dim = dim
        self.mean_bias = float(mean_bias)
        self.scale_factor = float(scale_factor)
        self.has_log_prob = bool(has_log_prob)
        self.salt = int(salt)

    def _params(self, t: float) -> tuple[torch.Tensor, float]:
        mean = torch.full((self.dim,), 2.0 * float(t) + self.mean_bias, dtype=torch.float64)
        std = (0.5 + 0.3 * float(t)) * self.scale_factor
        return mean, std

    def sample(self, n: int, t: float, seed: int) -> torch.Tensor:
        mean, std = self._params(t)
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(round(t * 10_000)), self.salt]))
        gen = torch.Generator().manual_seed(int(rng.integers(0, 2**63 - 1)))
        return mean[None, :] + std * torch.randn((n, self.dim), generator=gen, dtype=torch.float64)

    def log_prob(self, x: torch.Tensor, t: float) -> torch.Tensor | None:
        if not self.has_log_prob:
            return None
        mean, std = self._params(t)
        x64 = x.to(dtype=torch.float64)
        z = (x64 - mean[None, :]) / std
        const = -0.5 * math.log(2.0 * math.pi) - math.log(std)
        return (-0.5 * z.square() + const).sum(dim=-1)


def run_gaussian_demo(
    *,
    n_samples: int = 2000,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    times: Sequence[float] = (0.25, 0.5, 0.75, 1.0),
    dim: int = 2,
    output_dir: str | Path | None = None,
    std_ddof: int = 1,
    print_table: bool = True,
) -> dict[str, list[dict]]:
    """Quick end-to-end verification using synthetic time-varying Gaussian marginals."""

    def real_sampler(n: int, t: float, seed: int) -> torch.Tensor:
        count = n if n > 0 else 2000
        mean = torch.full((dim,), 2.0 * float(t), dtype=torch.float64)
        std = 0.5 + 0.3 * float(t)
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(round(t * 10_000)), 9001]))
        gen = torch.Generator().manual_seed(int(rng.integers(0, 2**63 - 1)))
        return mean[None, :] + std * torch.randn((count, dim), generator=gen, dtype=torch.float64)

    models: list[MarginalModel] = [
        _SyntheticGaussianModel("MFM", dim=dim, mean_bias=0.05, scale_factor=1.02, has_log_prob=False, salt=11),
        _SyntheticGaussianModel("MFM + Flow2PC", dim=dim, mean_bias=0.06, scale_factor=1.03, has_log_prob=True, salt=12),
        _SyntheticGaussianModel("MMFM", dim=dim, mean_bias=0.04, scale_factor=1.01, has_log_prob=False, salt=21),
        _SyntheticGaussianModel("MMFM + Flow2PC", dim=dim, mean_bias=0.05, scale_factor=1.02, has_log_prob=True, salt=22),
        _SyntheticGaussianModel("OTP-FM", dim=dim, mean_bias=0.03, scale_factor=1.01, has_log_prob=False, salt=31),
        _SyntheticGaussianModel("OTP-FM + Flow2PC", dim=dim, mean_bias=0.04, scale_factor=1.02, has_log_prob=True, salt=32),
        _SyntheticGaussianModel("ALI-CFM", dim=dim, mean_bias=0.02, scale_factor=1.00, has_log_prob=False, salt=41),
        _SyntheticGaussianModel("ALI-CFM + Flow2PC", dim=dim, mean_bias=0.03, scale_factor=1.01, has_log_prob=True, salt=42),
    ]
    results = evaluate_models(
        models,
        real_sampler,
        times,
        seeds=seeds,
        n_samples=n_samples,
        std_ddof=std_ddof,
        metadata={"dataset": "synthetic_gaussian"},
    )
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "per_seed.csv", results["per_seed"])
        write_csv(out / "by_time.csv", results["by_time"])
        write_csv(out / "summary.csv", results["summary"])
        write_csv(out / "table.csv", results["table"])
    if print_table:
        print(format_summary_table(results["table"]))
    return results
