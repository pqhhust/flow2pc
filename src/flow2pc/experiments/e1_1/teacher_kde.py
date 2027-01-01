"""Optional E1.1 teacher density reference: full-dimensional Gaussian KDE on teacher samples.

Frozen ODE teachers (`MFM`, `MMFM`, ...) start from the empirical earliest-time population,
so they expose no exact `log p_t(x)` (see `ODETeacherAdapter.log_prob -> None`). This module
adds an explicit, clearly labelled *estimate* of the teacher marginal density so the
Flow2PC student NLL has a teacher-side reference in identical units:

    {Teacher} + KDE (M):  bank S ~ Teacher.sample(M, t, seed)   (raw feature coordinates)
                          NLL = -1/N sum_i log p_hat_KDE(x_real_i | S)   (total nats, all D dims)

The KDE estimator, bandwidth rule (per-dimension Scott) and sample bank construction are
shared verbatim with E2.1 (`kde_marginal_log_prob`, `TeacherSampleAdapter` semantics), but
every coordinate is observed, so values are directly comparable to E1.1's Flow2PC NLL on the
exact same `X_real(t)` rows. The KDE result is an estimator of the teacher density (biased by
bandwidth and bank size), not an exact teacher likelihood.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch

from flow2pc.experiments.e1_1.metrics import EM_DASH, _mean_std, format_mean_std
from flow2pc.experiments.e2_1.metrics import count_unique_rows


def format_kde_name(teacher_name: str, bank_size: int) -> str:
    """`MFM + KDE (1k)`-style display name, matching E2.1's convention."""
    tag = f"{bank_size // 1000}k" if bank_size >= 1000 and bank_size % 1000 == 0 else str(bank_size)
    return f"{teacher_name} + KDE ({tag})"


@torch.no_grad()
def kde_full_log_prob(
    x: torch.Tensor,
    bank: torch.Tensor,
    *,
    chunk: int = 1024,
    bandwidth_count: int | None = None,
) -> torch.Tensor:
    """Full-dimensional Gaussian KDE log-density (E2.1 estimator with every coordinate observed)."""
    from flow2pc.experiments.e2_1.metrics import kde_marginal_log_prob

    if x.ndim != 2 or bank.ndim != 2 or x.shape[1] != bank.shape[1]:
        raise ValueError(f"KDE shapes must be [N, D] and [M, D], got {tuple(x.shape)} and {tuple(bank.shape)}")
    x64 = x.detach().to(device="cpu", dtype=torch.float64)
    bank64 = bank.detach().to(device="cpu", dtype=torch.float64)
    full_mask = torch.ones(x64.shape[1], dtype=torch.bool)
    pieces = [
        kde_marginal_log_prob(
            x64[start : start + chunk], bank64, full_mask, bandwidth_count=bandwidth_count
        )
        for start in range(0, len(x64), int(chunk))
    ]
    return torch.cat(pieces)


def evaluate_teacher_kde_nll(
    teacher,
    real_sampler: Callable[[int, float, int], torch.Tensor],
    times: Sequence[float],
    seeds: Sequence[int],
    bank_sizes: Sequence[int],
    *,
    n_samples: int,
    std_ddof: int = 1,
    physical_times: Sequence[float] | None = None,
    time_indices: Sequence[int] | None = None,
    metadata: dict | None = None,
    source_pool_size: int | None = None,
    bandwidth_count: str = "unique",
) -> dict[str, list[dict]]:
    """Compute `{Teacher} + KDE (M)` NLL rows aligned with `evaluate_models` outputs.

    For every `(t, seed)` the real rows come from the same `real_sampler(n_samples, t, seed)`
    call used by E1.1, so the KDE NLL and the Flow2PC NLL score identical observations.
    W1/W2 are intentionally left empty: these rows only provide a teacher density reference.
    `bandwidth_count="unique"` uses the number of distinct bank rows in Scott's factor
    (same option as E2.1); `"nominal"` uses M.
    """
    if bandwidth_count not in ("nominal", "unique"):
        raise ValueError("bandwidth_count must be nominal or unique")
    if not bank_sizes:
        return {"per_seed": [], "by_time": [], "summary": [], "table": []}
    extra = dict(metadata or {})
    teacher_name = getattr(teacher, "name", "Teacher")
    names = {int(m): format_kde_name(teacher_name, int(m)) for m in bank_sizes}
    per_seed: list[dict] = []

    use_multi = len(times) > 1 and callable(getattr(teacher, "sample_many", None))
    banks_by_key: dict[tuple[int, int, int], torch.Tensor] = {}
    if use_multi:
        time_floats = [float(t) for t in times]
        for seed in seeds:
            seed_int = int(seed)
            for m_size in bank_sizes:
                m_int = int(m_size)
                banks_list = teacher.sample_many(m_int, time_floats, seed_int)
                if len(banks_list) != len(time_floats):
                    raise ValueError(
                        f"Teacher sample_many returned {len(banks_list)} banks, expected {len(time_floats)}"
                    )
                for pos, bank in enumerate(banks_list):
                    banks_by_key[(pos, seed_int, m_int)] = bank

    for pos, t in enumerate(times):
        t_float = float(t)
        t_phys = float(physical_times[pos]) if physical_times is not None else t_float
        t_idx = int(time_indices[pos]) if time_indices is not None else pos
        for seed in seeds:
            seed_int = int(seed)
            x_real = real_sampler(int(n_samples), t_float, seed_int)
            x_real = x_real if torch.is_tensor(x_real) else torch.as_tensor(x_real, dtype=torch.float64)
            if x_real.ndim == 1:
                x_real = x_real[:, None]
            for m_size in bank_sizes:
                m_int = int(m_size)
                bank = (
                    banks_by_key.pop((pos, seed_int, m_int))
                    if use_multi
                    else teacher.sample(m_int, t_float, seed_int)
                )
                bank = bank if torch.is_tensor(bank) else torch.as_tensor(bank, dtype=torch.float64)
                if bank.ndim == 1:
                    bank = bank[:, None]
                if len(bank) != m_int:
                    raise ValueError(f"Teacher returned {len(bank)} bank samples, expected {m_int}")
                log_probs = kde_full_log_prob(
                    x_real,
                    bank,
                    bandwidth_count=(count_unique_rows(bank) if bandwidth_count == "unique" else None),
                ).numpy()
                if not np.isfinite(log_probs).all():
                    raise FloatingPointError(f"Nonfinite KDE log-density for {names[m_int]} at t={t_float}")
                nll = float(-np.mean(log_probs))
                unique_initial = (
                    min(m_int, int(source_pool_size)) if source_pool_size is not None else None
                )
                per_seed.append(
                    {
                        **extra,
                        "method": names[m_int],
                        "time_index": t_idx,
                        "model_time": t_float,
                        "physical_time": t_phys,
                        "seed": seed_int,
                        "n_requested": int(n_samples),
                        "n_real": int(len(x_real)),
                        "n_gen": m_int,
                        "w1": None,
                        "w2": None,
                        "nll": nll,
                        "nll_per_dim": nll / float(x_real.shape[1]),
                        "kde_bank_size": m_int,
                        "kde_bank_unique_rows": count_unique_rows(bank),
                        "kde_bandwidth_count": bandwidth_count,
                        "kde_max_unique_initial_states": unique_initial,
                    }
                )

    by_time: list[dict] = []
    summary: list[dict] = []
    table: list[dict] = []
    for m_size in bank_sizes:
        name = names[int(m_size)]
        group = [r for r in per_seed if r["method"] == name]
        for pos, t in enumerate(times):
            t_idx = int(time_indices[pos]) if time_indices is not None else pos
            rows = [r for r in group if r["time_index"] == t_idx]
            nll_m, nll_s = _mean_std([r["nll"] for r in rows], ddof=std_ddof)
            by_time.append(
                {
                    **extra,
                    "method": name,
                    "time_index": t_idx,
                    "model_time": float(t),
                    "physical_time": rows[0]["physical_time"],
                    "n_seeds": len(rows),
                    "n_samples": rows[0]["n_real"],
                    "w1_mean": None,
                    "w1_std": None,
                    "w1_formatted": EM_DASH,
                    "w2_mean": None,
                    "w2_std": None,
                    "w2_formatted": EM_DASH,
                    "nll_mean": nll_m,
                    "nll_std": nll_s,
                    "nll_formatted": format_mean_std(nll_m, nll_s),
                    "kde_bank_size": int(m_size),
                    "kde_max_unique_initial_states": rows[0]["kde_max_unique_initial_states"],
                }
            )
        # Macro-average over t per seed, then mean ± std across seeds (E1.1 convention).
        per_seed_nll = [
            float(np.mean([r["nll"] for r in group if r["seed"] == int(seed)])) for seed in seeds
        ]
        nll_m, nll_s = _mean_std(per_seed_nll, ddof=std_ddof)
        nll_fmt = format_mean_std(nll_m, nll_s)
        summary.append(
            {
                **extra,
                "method": name,
                "n_times": len(times),
                "n_seeds": len(seeds),
                "w1_mean": None,
                "w1_std": None,
                "w1_formatted": EM_DASH,
                "w2_mean": None,
                "w2_std": None,
                "w2_formatted": EM_DASH,
                "nll_mean": nll_m,
                "nll_std": nll_s,
                "nll_formatted": nll_fmt,
                "kde_bank_size": int(m_size),
                "uncertainty_note": "teacher sample-bank KDE std across seeds on fixed checkpoints",
            }
        )
        table.append({"Method": name, "W1 ↓": EM_DASH, "W2 ↓": EM_DASH, "NLL ↓": nll_fmt})

    return {"per_seed": per_seed, "by_time": by_time, "summary": summary, "table": table}


def merge_after_teacher(base_rows: list[dict], kde_rows: list[dict], teacher_name: str, key: str) -> list[dict]:
    """Insert KDE rows right after the teacher rows (keeps `Teacher, Teacher + KDE, Teacher + Flow2PC`)."""
    if not kde_rows:
        return list(base_rows)
    last_teacher = max((i for i, r in enumerate(base_rows) if r.get(key) == teacher_name), default=-1)
    return [*base_rows[: last_teacher + 1], *kde_rows, *base_rows[last_teacher + 1 :]]
