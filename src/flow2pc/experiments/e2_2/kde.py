"""Teacher-bank conditional KDE (Nadaraya--Watson) consistent with the E2.1 marginal KDE.

E2.1 (`e2_1/metrics.py::_kde_single_mask`) uses a *diagonal* product Gaussian KDE with
per-column Scott bandwidths on the sliced bank, not a full-covariance `gaussian_kde`:

    h_d = n^(-1/(|O|+4)) * (std(S_O[:, d]) + 1e-6),   d in O.

Conditioning a product-kernel joint KDE on x_O keeps the same observed-block kernel, so the
weights below are exactly the normalized E2.1 kernel terms (softmax of the log-sum-exp
summands of `kde_marginal_log_prob`):

    w_j(x_O) = softmax_j( -1/2 sum_{d in O} ((x_d - s_{j,d}) / h_d)^2 )
    E_hat[x_U | x_O] = sum_j w_j(x_O) s_{j,U}
    x_U ~ sum_j w_j(x_O) N(s_{j,U}, diag(h_U^2)),  h_u = n^(-1/(D+4)) * (std(S[:, u]) + 1e-6).

Here n = M_eff (see `effective_bank_count`). The hidden-block exponent D + 4 follows the E2.2
specification (joint-KDE Scott rule) while the observed block keeps E2.1's |O| + 4.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from flow2pc.experiments.e2_2.config import BANDWIDTH_M_MODES

LOG_2PI = math.log(2.0 * math.pi)
CV_MULTIPLIERS = tuple(float(c) for c in np.geomspace(0.25, 4.0, 17))


def _bank_std(columns: torch.Tensor) -> torch.Tensor:
    corr = 1 if columns.shape[0] > 1 else 0
    return columns.std(dim=0, correction=corr) + 1e-6


def _check_inputs(x: torch.Tensor, bank: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if x.ndim != 2 or bank.ndim != 2 or x.shape[1] != bank.shape[1] or len(bank) < 1:
        raise ValueError(f"x [B, D] and bank [M, D] mismatch: {tuple(x.shape)}, {tuple(bank.shape)}")
    mask_bool = mask.to(device=x.device, dtype=torch.bool)
    if mask_bool.ndim != 1 or mask_bool.shape[0] != x.shape[1]:
        raise ValueError("E2.2 KDE expects a single 1D observation mask of length D")
    n_obs = int(mask_bool.sum())
    if not 1 <= n_obs <= x.shape[1] - 1:
        raise ValueError("Observation mask must leave both O and U nonempty")
    return mask_bool


def kde_conditional_weights(
    x: torch.Tensor,
    bank: torch.Tensor,
    mask: torch.Tensor,
    effective_m: float,
) -> torch.Tensor:
    """Nadaraya--Watson weights W [B, M] via fused `torch.cdist` (no [B, M, |O|] tensor)."""
    mask_bool = _check_inputs(x, bank, mask)
    x_obs = x[:, mask_bool]
    s_obs = bank[:, mask_bool]
    obs_dim = s_obs.shape[1]
    m_val = float(effective_m)
    if not (math.isfinite(m_val) and m_val > 0.0):
        raise ValueError(f"effective_m must be finite and > 0, got {effective_m!r}")
    h_obs = math.exp(-math.log(m_val) / float(obs_dim + 4)) * _bank_std(s_obs)
    sq_dist = torch.cdist(
        x_obs / h_obs,
        s_obs / h_obs,
        p=2.0,
        compute_mode="donot_use_mm_for_euclid_dist",
    ).square()
    return torch.softmax(-0.5 * sq_dist, dim=-1)


def kde_conditional_mean(
    x: torch.Tensor,
    bank: torch.Tensor,
    mask: torch.Tensor,
    effective_m: float,
) -> torch.Tensor:
    """Task 1: E_hat[x_U | x_O] = W S_U, shape [B, |U|]."""
    mask_bool = mask.to(device=x.device, dtype=torch.bool)
    weights = kde_conditional_weights(x, bank, mask_bool, effective_m)
    return weights @ bank[:, ~mask_bool]


def kde_conditional_sample(
    x: torch.Tensor,
    bank: torch.Tensor,
    mask: torch.Tensor,
    effective_m: float,
    n_samples: int = 100,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Task 2: [B, n_samples, |U|] draws, recomputing W from x_O (no reuse of Task 1)."""
    mask_bool = mask.to(device=x.device, dtype=torch.bool)
    weights = kde_conditional_weights(x, bank, mask_bool, effective_m)
    s_hid = bank[:, ~mask_bool]
    dim = bank.shape[1]
    h_hid = math.exp(-math.log(float(effective_m)) / float(dim + 4)) * _bank_std(s_hid)
    indices = torch.multinomial(weights, int(n_samples), replacement=True, generator=generator)
    centers = s_hid[indices]  # [B, S, |U|]
    noise = torch.randn(
        centers.shape, device=centers.device, dtype=centers.dtype, generator=generator
    )
    return centers + noise * h_hid


def cv_effective_count(
    bank: torch.Tensor,
    mask: torch.Tensor,
    *,
    max_points: int = 2000,
    seed: int = 0,
    chunk: int = 512,
) -> tuple[float, float]:
    """Choose M_eff by leave-one-out log-likelihood of the observed-block KDE on distinct rows.

    The candidate bandwidths are c * Scott(n_unique) for c in `CV_MULTIPLIERS`; exact repeated
    rows (and rows coinciding on O) are excluded from each LOO sum so duplicated ODE states
    cannot collapse the bandwidth. Returns `(M_eff, c*)` with
    M_eff = n_unique * c*^(-(|O| + 4)), i.e. the count whose Scott factor equals c* times the
    distinct-row Scott factor; the same M_eff then sets the hidden-block noise bandwidth.
    """
    mask_bool = mask.to(device=bank.device, dtype=torch.bool)
    unique_rows = torch.unique(bank.detach(), dim=0)
    n_unique = int(unique_rows.shape[0])
    obs_dim = int(mask_bool.sum())
    if n_unique < 3:
        return float(max(n_unique, 1)), 1.0
    s_obs = unique_rows[:, mask_bool].to(torch.float64)
    h_base = float(n_unique) ** (-1.0 / float(obs_dim + 4)) * _bank_std(s_obs)
    scaled = s_obs / h_base
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    n_eval = min(int(max_points), n_unique)
    eval_idx = torch.randperm(n_unique, generator=gen)[:n_eval].to(bank.device)
    mult = torch.tensor(CV_MULTIPLIERS, device=bank.device, dtype=torch.float64)
    scores = torch.zeros(len(CV_MULTIPLIERS), device=bank.device, dtype=torch.float64)
    for start in range(0, n_eval, chunk):
        rows = eval_idx[start : start + chunk]
        sq = torch.cdist(
            scaled[rows], scaled, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
        ).square()  # [P, n_unique]
        excluded = sq <= 0.0  # self and exact duplicates on O
        counts = (~excluded).sum(dim=1).clamp_min(1).to(torch.float64)
        for k in range(len(CV_MULTIPLIERS)):
            c = mult[k]
            logits = (-0.5 * sq / c.square()).masked_fill(excluded, float("-inf"))
            loo = torch.logsumexp(logits, dim=1) - torch.log(counts)
            loo = loo - (0.5 * LOG_2PI + torch.log(h_base * c)).sum()
            scores[k] += torch.where(torch.isfinite(loo), loo, torch.full_like(loo, -1e30)).sum()
    best = int(torch.argmax(scores))
    c_star = float(CV_MULTIPLIERS[best])
    m_eff = float(n_unique) * c_star ** (-(obs_dim + 4))
    # Guard against float64 underflow to 0.0 on extreme dimensions while preserving exact c*.
    m_eff = max(m_eff, float(np.finfo(np.float64).tiny))
    return m_eff, c_star


def effective_bank_count(mode: str, *, bank_size: int, n_unique: int) -> float | None:
    """M_eff for `effective` / `nominal`; `cv` is mask dependent (see `cv_effective_count`)."""
    if mode not in BANDWIDTH_M_MODES:
        raise ValueError(f"bandwidth_m_mode must be one of {BANDWIDTH_M_MODES}")
    if mode == "nominal":
        return float(bank_size)
    if mode == "effective":
        return float(max(n_unique, 1))
    return None


__all__ = [
    "CV_MULTIPLIERS",
    "cv_effective_count",
    "effective_bank_count",
    "kde_conditional_mean",
    "kde_conditional_sample",
    "kde_conditional_weights",
]
