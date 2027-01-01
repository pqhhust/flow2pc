"""E2.1: Marginal Query Efficiency (Table 3) metrics, GPU KDE baseline, and 16D GMM dummy demo.

Compares three marginal-density query methods per backbone (`MFM`, `MMFM`, `OTP-FM`, `ALI-CFM`)
on held-out real observations X_real(t):
  1. `{Teacher} + KDE (1k)`   (sample bank M = 1,000)
  2. `{Teacher} + KDE (10k)`  (sample bank M = 10,000)
  3. `{Teacher} + Flow2PC`    (single-forward exact circuit marginalization)
"""

from __future__ import annotations

import gc
import itertools
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

import numpy as np
import torch

from flow2pc.experiments.io import write_csv

EM_DASH = "—"
LOG_2PI = math.log(2.0 * math.pi)
TABLE_COLUMNS = (
    "Method",
    "Marginal NLL ↓",
    "Latency (ms/q) ↓",
    "Speedup ↑",
    "Cold latency (ms/q) ↓",
    "Cold speedup ↑",
    "ODE bank per t (ms) ↓",
    "Time-to-first-batch (ms) ↓",
    "Time-to-first-batch speedup ↑",
    "Peak VRAM (GB) ↓",
    "Cold VRAM (GB) ↓",
)
MASK_MODES = ("random", "exhaustive", "auto")
KDE_BANDWIDTH_COUNTS = ("nominal", "unique")
BANK_ROLLOUT_MODES = ("auto", "multi_time", "single_time")
MAX_EXHAUSTIVE_MASKS = 100_000
AUTO_EXHAUSTIVE_MAX_DIM = 5


@runtime_checkable
class Teacher(Protocol):
    """Minimal Teacher interface for E2.1 offline sample-bank generation."""

    name: str

    def sample(self, M: int, t: float, seed: int) -> torch.Tensor:
        """Draw sample bank S of shape [M, D] at time `t` using `seed`."""
        ...


@runtime_checkable
class Student(Protocol):
    """Minimal Flow2PC Student interface for E2.1 single-forward exact marginalization."""

    name: str

    def marginal_log_prob(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        t: float,
    ) -> torch.Tensor:
        """Evaluate exact log p_t(x_O) of shape [B] in one forward pass.

        Unobserved coordinates U = {1, ..., D} \\ O (`~mask`) are integrated out
        analytically (leaf integral = 1, i.e., log-emission = 0).
        """
        ...


@runtime_checkable
class RealData(Protocol):
    """Minimal held-out real data interface for E2.1."""

    def get_samples(self, t: float, N: int, seed: int) -> torch.Tensor:
        """Return held-out real samples X_real(t) of shape [N_eff, D] for `(t, seed)`."""
        ...


@dataclass(frozen=True)
class BackboneBundle:
    """Matched `(backbone, teacher, student)` evaluated under E2.1."""

    backbone: str
    teacher: Teacher
    student: Student


def format_kde_method_name(backbone: str, bank_size: int) -> str:
    """Format KDE baseline display name (e.g. `MFM + KDE (1k)`, `MFM + KDE (10k)`)."""
    size = int(bank_size)
    if size >= 1000 and size % 1000 == 0:
        tag = f"{size // 1000}k"
    else:
        tag = str(size)
    return f"{backbone} + KDE ({tag})"


def format_student_method_name(backbone: str) -> str:
    """Format Flow2PC student display name (e.g. `MFM + Flow2PC`)."""
    return f"{backbone} + Flow2PC"


def _mean_std(values: Sequence[float | None], ddof: int = 1) -> tuple[float | None, float | None]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return None, None
    mean = float(np.mean(clean))
    if len(clean) == 1:
        return mean, 0.0
    effective_ddof = ddof if len(clean) > ddof else 0
    return mean, float(np.std(clean, ddof=effective_ddof))


def format_mean_std(
    mean: float | None,
    std: float | None,
    precision: int = 4,
    *,
    suffix: str = "",
) -> str:
    if mean is None:
        return EM_DASH
    std_val = 0.0 if std is None else std
    return f"{mean:.{precision}f} ± {std_val:.{precision}f}{suffix}"


def format_summary_table(table_rows: Sequence[dict]) -> str:
    """Format the E2.1 Table 3 summary (`TABLE_COLUMNS`) in GitHub-flavored Markdown."""
    headers = list(TABLE_COLUMNS)
    rows = [[str(row.get(col, EM_DASH)) for col in headers] for row in table_rows]
    widths = [
        max(len(h), *(len(r[i]) for r in rows)) if rows else len(h)
        for i, h in enumerate(headers)
    ]
    header_line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    body_lines = [
        "| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(headers))) + " |"
        for r in rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def observed_count(dim: int, ratio: float) -> int:
    """|O| = clip(round(r * D), 1, D - 1) for D >= 2 (Python banker's rounding), 1 for D == 1."""
    if dim == 1:
        return 1
    return max(1, min(dim - 1, int(round(float(ratio) * dim))))


def resolve_mask_mode(dim: int, mode: str) -> str:
    """Use all masks through 5D and seeded random masks above 5D in auto mode."""
    if type(dim) is not int or dim < 1:
        raise ValueError(f"dim must be a positive integer, got {dim!r}")
    if mode not in MASK_MODES:
        raise ValueError(f"mask mode must be one of {MASK_MODES}, got {mode!r}")
    if mode == "auto":
        return "exhaustive" if dim <= AUTO_EXHAUSTIVE_MAX_DIM else "random"
    return mode


def generate_observation_masks(
    dim: int,
    ratios: Sequence[float] = (0.25, 0.50, 0.75),
    masks_per_ratio: int = 5,
    seed: int = 0,
    *,
    mode: str = "random",
) -> list[tuple[float, torch.Tensor]]:
    """Generate deterministic binary observation masks O subset {0, ..., D-1}.

    For D >= 2, each ratio r in `ratios` maps to |O| = clip(round(r * D), 1, D - 1)
    observed coordinates (so both O and hidden U = {0, ..., D-1} \\ O are nonempty).
    For D == 1, |O| = 1.

    - `mode="random"` (historical default): `masks_per_ratio` random masks per ratio.
    - `mode="exhaustive"`: every one of the C(D, |O|) subsets, independent of `seed` and
      `masks_per_ratio`. Ratios whose |O| repeats an earlier ratio's |O| are dropped, so
      each reported ratio is a distinct query type (e.g. D=2 keeps a single ratio).
    - `mode="auto"`: exhaustive through D=5; random above D=5.
    """
    if type(dim) is not int or dim < 1:
        raise ValueError(f"dim must be a positive integer, got {dim!r}")
    if type(masks_per_ratio) is not int or masks_per_ratio < 1:
        raise ValueError(f"masks_per_ratio must be a positive integer, got {masks_per_ratio!r}")
    if not ratios:
        raise ValueError("ratios must be nonempty")
    mode = resolve_mask_mode(dim, mode)

    masks: list[tuple[float, torch.Tensor]] = []
    if mode == "exhaustive":
        used_counts: set[int] = set()
        for raw_ratio in ratios:
            ratio = float(raw_ratio)
            if not (0.0 < ratio <= 1.0):
                raise ValueError(f"Observation mask ratio must lie in (0, 1], got {ratio!r}")
            n_obs = observed_count(dim, ratio)
            if n_obs in used_counts:
                continue
            n_subsets = math.comb(dim, n_obs)
            if len(masks) + n_subsets > MAX_EXHAUSTIVE_MASKS:
                raise ValueError(
                    f"Exhaustive observation masks exceed {MAX_EXHAUSTIVE_MASKS} for D={dim}; "
                    "use random mask mode or restrict the evaluated datasets"
                )
            used_counts.add(n_obs)
            for chosen in itertools.combinations(range(dim), n_obs):
                mask = torch.zeros(dim, dtype=torch.bool)
                mask[list(chosen)] = True
                masks.append((ratio, mask))
        return masks

    for ratio_idx, raw_ratio in enumerate(ratios):
        ratio = float(raw_ratio)
        if not (0.0 < ratio <= 1.0):
            raise ValueError(f"Observation mask ratio must lie in (0, 1], got {ratio!r}")
        n_obs = observed_count(dim, ratio)
        max_unique = math.comb(dim, n_obs)
        rng = np.random.default_rng(
            np.random.SeedSequence([int(seed), int(round(ratio * 10_000)), ratio_idx, 2101])
        )
        seen: set[tuple[int, ...]] = set()
        for _ in range(masks_per_ratio):
            if len(seen) < max_unique:
                while True:
                    chosen = tuple(sorted(int(i) for i in rng.choice(dim, size=n_obs, replace=False)))
                    if chosen not in seen:
                        seen.add(chosen)
                        break
            else:
                chosen = tuple(sorted(int(i) for i in rng.choice(dim, size=n_obs, replace=False)))
            mask = torch.zeros(dim, dtype=torch.bool)
            mask[list(chosen)] = True
            masks.append((ratio, mask))
    return masks


def count_unique_rows(sample_bank: torch.Tensor) -> int:
    """Number of distinct rows in a sample bank (deterministic ODE banks repeat reused sources)."""
    return int(torch.unique(sample_bank.detach(), dim=0).shape[0])


def _kde_single_mask(
    x: torch.Tensor,
    sample_bank: torch.Tensor,
    mask_1d: torch.Tensor,
    bandwidth_count: int | None = None,
) -> torch.Tensor:
    x_obs = x[:, mask_1d]
    s_obs = sample_bank[:, mask_1d]
    m_count, obs_dim = s_obs.shape
    if m_count < 1:
        raise ValueError("KDE sample_bank must contain at least one sample")
    if obs_dim < 1:
        raise ValueError("Observation mask must select at least one observed dimension")

    corr = 1 if m_count > 1 else 0
    sigma = s_obs.std(dim=0, correction=corr) + 1e-6
    # Scott's factor uses the nominal bank size M unless an effective sample count is given
    # (e.g. the number of distinct bank rows when M exceeds the teacher source pool).
    n_bw = m_count if bandwidth_count is None else int(bandwidth_count)
    if n_bw < 1:
        raise ValueError("bandwidth_count must be >= 1")
    scott_factor = float(n_bw) ** (-1.0 / float(obs_dim + 4))
    h = scott_factor * sigma  # [|O|]

    x_scaled = x_obs / h
    s_scaled = s_obs / h
    # Fused pairwise Euclidean distance kernel avoids materializing [B, M, |O|] in VRAM.
    sq_dist = torch.cdist(
        x_scaled,
        s_scaled,
        p=2.0,
        compute_mode="donot_use_mm_for_euclid_dist",
    ).square()  # [B, M]
    log_norm = -math.log(float(m_count)) - (0.5 * LOG_2PI + torch.log(h)).sum()
    return log_norm + torch.logsumexp(-0.5 * sq_dist, dim=-1)


def kde_marginal_log_prob(
    x: torch.Tensor,
    sample_bank: torch.Tensor,
    mask: torch.Tensor,
    *,
    bandwidth_count: int | None = None,
) -> torch.Tensor:
    """Evaluate marginalized Gaussian KDE log-density log p_hat_t(x_O) on GPU/CPU.

    Uses per-dimension Scott's rule bandwidth on the sliced bank S_O:
        h_d = n^(-1 / (|O| + 4)) * (std(S_O[:, d]) + 1e-6)
    with n = M (default) or n = `bandwidth_count` (effective distinct-sample count).
    and numerically stable `torch.logsumexp`:
        log p_hat(x_O) = -log M - sum_{d in O} log(sqrt(2*pi) * h_d)
                         + logsumexp_j( -0.5 * sum_{d in O} ((x_d - s_{j,d}) / h_d)^2 )
    """
    if x.ndim != 2 or len(x) == 0:
        raise ValueError(f"x must be a nonempty 2D tensor [B, D], got shape {tuple(x.shape)}")
    if sample_bank.ndim != 2 or len(sample_bank) == 0:
        raise ValueError(
            f"sample_bank must be a nonempty 2D tensor [M, D], got shape {tuple(sample_bank.shape)}"
        )
    if x.shape[1] != sample_bank.shape[1]:
        raise ValueError(
            f"Dimension mismatch between x ({x.shape[1]}) and sample_bank ({sample_bank.shape[1]})"
        )

    mask_bool = mask.to(device=x.device, dtype=torch.bool)
    if mask_bool.ndim == 1:
        if mask_bool.shape[0] != x.shape[1]:
            raise ValueError(
                f"Mask length {mask_bool.shape[0]} does not match dimension {x.shape[1]}"
            )
        return _kde_single_mask(x, sample_bank, mask_bool, bandwidth_count)

    if mask_bool.ndim == 2 and mask_bool.shape == x.shape:
        if torch.equal(mask_bool, mask_bool[0:1].expand_as(mask_bool)):
            return _kde_single_mask(x, sample_bank, mask_bool[0], bandwidth_count)
        out = x.new_empty(len(x))
        unique_masks, inverse = torch.unique(mask_bool, dim=0, return_inverse=True)
        for idx in range(len(unique_masks)):
            rows = inverse == idx
            out[rows] = _kde_single_mask(x[rows], sample_bank, unique_masks[idx], bandwidth_count)
        return out

    raise ValueError(
        f"mask must have shape [D] or [B, D] matching x {tuple(x.shape)}, got {tuple(mask.shape)}"
    )


def _as_clean_2d_cpu(values: torch.Tensor | np.ndarray, dtype: torch.dtype, label: str) -> torch.Tensor:
    tensor = (
        values.detach().to(device="cpu", dtype=dtype)
        if torch.is_tensor(values)
        else torch.as_tensor(values, dtype=dtype, device="cpu")
    )
    if tensor.ndim == 1:
        tensor = tensor[:, None]
    if tensor.ndim != 2 or len(tensor) == 0 or tensor.shape[1] == 0:
        raise ValueError(f"{label} must be a nonempty 2D tensor [N, D], got shape {tuple(tensor.shape)}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{label} contains nonfinite values")
    return tensor.contiguous()


def _move_if_supported(obj: object, device: torch.device | str) -> None:
    mover = getattr(obj, "to", None)
    if callable(mover):
        mover(device)


def resolve_bank_rollout_mode(mode: str, n_times: int, teacher: object) -> str:
    """Resolve Phase-1 ODE bank rollout mode for a given evaluation grid and teacher."""
    if mode not in BANK_ROLLOUT_MODES:
        raise ValueError(f"bank_rollout_mode must be one of {BANK_ROLLOUT_MODES}, got {mode!r}")
    if int(n_times) <= 1 or mode == "single_time":
        return "single_time"
    has_multi = callable(getattr(teacher, "sample_many", None))
    if mode == "multi_time":
        if not has_multi:
            raise ValueError(
                "bank_rollout_mode='multi_time' requires the teacher adapter to implement "
                "sample_many(M, times, seed)"
            )
        return "multi_time"
    return "multi_time" if has_multi else "single_time"


def _clear_teacher_caches(teacher: object) -> None:
    for obj in (teacher, getattr(teacher, "_ode_adapter", None)):
        if obj is None:
            continue
        for attr in ("_cache", "_multi_cache"):
            cache = getattr(obj, attr, None)
            if isinstance(cache, dict):
                cache.clear()


def _release_teacher_gpu(teacher: object, is_cuda: bool) -> None:
    _clear_teacher_caches(teacher)
    _move_if_supported(teacher, "cpu")
    inner = getattr(teacher, "teacher", None)
    if inner is not None:
        _move_if_supported(inner, "cpu")
        _move_if_supported(getattr(inner, "model", None), "cpu")
        path_sampler = getattr(inner, "path_sampler", None)
        if path_sampler is not None:
            _move_if_supported(getattr(path_sampler, "network", None), "cpu")
    if is_cuda:
        gc.collect()
        torch.cuda.empty_cache()


def _benchmark_single_method_at_time(
    query_fn,
    x_real_gpu: torch.Tensor,
    masks_by_ratio_gpu: Sequence[tuple[float, list[torch.Tensor]]],
    *,
    query_batch_size: int,
    warmup_iters: int,
    target_device: torch.device,
    unrelated_bytes: int,
) -> list[dict]:
    """Run warm-up and timed batched marginal queries across mask ratios at one `(t, seed)`."""
    is_cuda = target_device.type == "cuda"
    n_eff = int(x_real_gpu.shape[0])
    b_size = int(query_batch_size)
    first_mask = masks_by_ratio_gpu[0][1][0]
    warm_batch = x_real_gpu[: min(b_size, n_eff)]

    with torch.no_grad():
        for _ in range(int(warmup_iters)):
            _ = query_fn(warm_batch, first_mask)

    ratio_records: list[dict] = []
    for ratio, mask_list in masks_by_ratio_gpu:
        if is_cuda:
            torch.cuda.synchronize(target_device)
            torch.cuda.reset_peak_memory_stats(target_device)
            torch.cuda.synchronize(target_device)

        t0 = time.perf_counter()
        raw_outputs: list[list[torch.Tensor]] = []
        n_batches = 0
        with torch.no_grad():
            for mask_gpu in mask_list:
                chunks: list[torch.Tensor] = []
                for start in range(0, n_eff, b_size):
                    x_batch = x_real_gpu[start : start + b_size]
                    chunks.append(query_fn(x_batch, mask_gpu))
                    n_batches += 1
                raw_outputs.append(chunks)

        if is_cuda:
            torch.cuda.synchronize(target_device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if is_cuda:
            peak_alloc = int(torch.cuda.max_memory_allocated(target_device))
            peak_bytes = max(0, peak_alloc - int(unrelated_bytes))
            peak_vram_gb = float(peak_bytes) / float(1024**3)
        else:
            peak_vram_gb = 0.0

        # Compute Marginal NLL (nats / obs. dim) outside the timed & peak-VRAM block.
        mask_nlls: list[float] = []
        obs_dim = int(mask_list[0].sum().item())
        for chunks in raw_outputs:
            log_probs = torch.cat(chunks, dim=0).detach().to(device="cpu", dtype=torch.float64)
            if log_probs.shape != (n_eff,) or not torch.isfinite(log_probs).all():
                raise FloatingPointError("Nonfinite or invalid marginal log-density values")
            nll_per_obs_dim = float(-log_probs.sum().item() / float(n_eff * obs_dim))
            mask_nlls.append(nll_per_obs_dim)

        n_points = len(mask_list) * n_eff
        ratio_records.append(
            {
                "mask_ratio": float(ratio),
                "obs_dim": obs_dim,
                "n_masks": len(mask_list),
                "n_real": n_eff,
                "n_points_queried": n_points,
                "n_batches_queried": n_batches,
                "marginal_nll": float(np.mean(mask_nlls)),
                "elapsed_ms": float(elapsed_ms),
                "latency_ms_per_query": float(elapsed_ms / float(n_points)),
                "latency_ms_per_batch": float(elapsed_ms / float(n_batches)),
                "peak_vram_gb": float(peak_vram_gb),
            }
        )
    return ratio_records


def benchmark_marginal_queries(
    bundles: Sequence[BackboneBundle],
    real_data: RealData,
    times: Sequence[float],
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    *,
    n_samples: int = 512,
    kde_bank_sizes: Sequence[int] = (1_000, 10_000),
    mask_ratios: Sequence[float] = (0.25, 0.50, 0.75),
    masks_per_ratio: int = 5,
    query_batch_size: int = 256,
    warmup_iters: int = 20,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    std_ddof: int = 1,
    physical_times: Sequence[float] | None = None,
    time_indices: Sequence[int] | None = None,
    release_teachers_after_sampling: bool = True,
    metadata: dict | None = None,
    mask_mode: str = "random",
    kde_bandwidth_count: str = "nominal",
    bank_rollout_mode: str = "auto",
) -> dict[str, list[dict]]:
    """Run E2.1 Marginal Query Efficiency evaluation across backbones, times, ratios, and seeds.

    Latency is reported twice:
      - warm (`latency_ms_per_query`): query loop only, teacher sample banks pre-generated;
      - cold (`cold_latency_ms_per_query`): query loop plus the timed teacher ODE sample-bank
        generation that a KDE baseline needs for every new time t (Flow2PC needs none).
        The bank cost is amortized over every (mask, point) query at t, so it depends on the
        query workload; it is therefore also reported unamortized:
      - `bank_generation_ms_per_time`: ODE bank generation time for one time point t
        (total over evaluated times / number of times);
      - time-to-first-batch (`time_to_first_batch_ms`): a query arrives at a t with no cached
        bank; KDE must generate the ODE bank for that t and then answer one query batch of
        `query_batch_size` points, Flow2PC answers the batch directly.
    `bank_rollout_mode` separates multi-time shared rollout from single-time on-demand rollout:
      - `"auto"` (default): uses `"multi_time"` when `len(times) > 1` and the teacher exposes
        `sample_many(M, times, seed)`, and `"single_time"` otherwise (`len(times) == 1` is
        always `"single_time"` to preserve single-holdout semantics);
      - `"multi_time"`: runs ONE shared ODE rollout through all `times` per `(seed, M)` and
        charges each time point its amortized share `rollout_ms / len(times)` in `by_time.csv`;
      - `"single_time"`: integrates `t_0 -> t` independently per time point `t` on demand.
    VRAM is reported as both warm query peak (`peak_vram_gb`) and cold peak
    (`cold_vram_gb = max(ode_bank_peak_vram_gb, peak_vram_gb)`), where `ode_bank_peak_vram_gb`
    is the PyTorch `max_memory_allocated` peak during Phase-1 teacher ODE sample-bank generation
    (0 for Flow2PC, which needs no teacher ODE bank).
    `kde_bandwidth_count="unique"` sets Scott's factor from the number of distinct bank rows
    instead of the nominal M (banks larger than the teacher source pool repeat states).
    """
    if not bundles:
        raise ValueError("bundles must be nonempty")
    if not times:
        raise ValueError("times must be nonempty")
    if not seeds:
        raise ValueError("seeds must be nonempty")
    if not kde_bank_sizes or any(int(m) < 2 for m in kde_bank_sizes):
        raise ValueError("kde_bank_sizes must contain integers >= 2")
    if type(query_batch_size) is not int or query_batch_size < 1:
        raise ValueError("query_batch_size must be a positive integer")
    if type(warmup_iters) is not int or warmup_iters < 0:
        raise ValueError("warmup_iters must be an integer >= 0")
    if physical_times is not None and len(physical_times) != len(times):
        raise ValueError("physical_times must match times length")
    if time_indices is not None and len(time_indices) != len(times):
        raise ValueError("time_indices must match times length")
    if mask_mode not in MASK_MODES:
        raise ValueError(f"mask_mode must be one of {MASK_MODES}")
    if kde_bandwidth_count not in KDE_BANDWIDTH_COUNTS:
        raise ValueError(f"kde_bandwidth_count must be one of {KDE_BANDWIDTH_COUNTS}")
    if bank_rollout_mode not in BANK_ROLLOUT_MODES:
        raise ValueError(f"bank_rollout_mode must be one of {BANK_ROLLOUT_MODES}")

    target_device = torch.device(device)
    is_cuda = target_device.type == "cuda"
    bank_sizes = [int(m) for m in kde_bank_sizes]
    ref_bank_size = max(bank_sizes)
    ratios = [float(r) for r in mask_ratios]
    seed_list = [int(s) for s in seeds]
    extra = dict(metadata or {})

    # 1. Pre-fetch shared held-out real observations X_real(t) across all (time, seed).
    real_cache: dict[tuple[int, int], torch.Tensor] = {}
    dim: int | None = None
    for pos, t in enumerate(times):
        t_float = float(t)
        for seed_int in seed_list:
            x_real = _as_clean_2d_cpu(
                real_data.get_samples(t_float, int(n_samples), seed_int),
                dtype,
                f"X_real(t={t_float}, seed={seed_int})",
            )
            if dim is None:
                dim = int(x_real.shape[1])
            elif x_real.shape[1] != dim:
                raise ValueError(
                    f"Inconsistent state dimension in X_real: expected {dim}, got {x_real.shape[1]}"
                )
            real_cache[(pos, seed_int)] = x_real
    assert dim is not None
    mask_mode = resolve_mask_mode(dim, mask_mode)

    # 2. Pre-generate shared binary masks O per seed across ratios.
    masks_by_seed: dict[int, list[tuple[float, list[torch.Tensor]]]] = {}
    for seed_int in seed_list:
        flat_masks = generate_observation_masks(
            dim,
            ratios=ratios,
            masks_per_ratio=int(masks_per_ratio),
            seed=seed_int,
            mode=mask_mode,
        )
        grouped: list[tuple[float, list[torch.Tensor]]] = []
        for r in ratios:
            r_masks = [m for mr, m in flat_masks if abs(mr - r) <= 1e-12]
            if r_masks:
                grouped.append((r, r_masks))
        masks_by_seed[seed_int] = grouped
    # Exhaustive mode drops ratios that repeat an earlier |O|; keep only realized ratios.
    ratios = [r for r, _ in masks_by_seed[seed_list[0]]]

    raw_rows: list[dict] = []
    method_order: list[tuple[str, str]] = []
    # Timed teacher sample-bank generation (ms), peak VRAM (GB), and distinct-row counts
    # per (backbone, t, seed, M), plus resolved Phase-1 rollout mode per backbone.
    bank_ms: dict[tuple[str, int, int, int], float] = {}
    bank_vram_gb: dict[tuple[str, int, int, int], float] = {}
    bank_unique: dict[tuple[str, int, int, int], int] = {}
    bundle_rollout_mode: dict[str, str] = {}

    # Park all students on CPU upfront so they do not occupy GPU VRAM during KDE runs.
    for bundle in bundles:
        _move_if_supported(bundle.student, "cpu")
    if is_cuda:
        gc.collect()
        torch.cuda.empty_cache()

    time_floats = [float(t) for t in times]

    for bundle in bundles:
        backbone = bundle.backbone
        kde_names = {m: format_kde_method_name(backbone, m) for m in bank_sizes}
        student_name = format_student_method_name(backbone)
        for m in bank_sizes:
            method_order.append((backbone, kde_names[m]))
        method_order.append((backbone, student_name))

        effective_rollout_mode = resolve_bank_rollout_mode(
            bank_rollout_mode, len(time_floats), bundle.teacher
        )
        bundle_rollout_mode[backbone] = effective_rollout_mode

        # Phase 1 (separately timed & peak-VRAM measured): pre-generate Teacher sample banks,
        # store on CPU. One untimed warm-up draw with an unused (n, seed) key absorbs CUDA/kernel
        # start-up without populating the adapter cache for the timed (M, t, seed) keys.
        if effective_rollout_mode == "multi_time":
            _ = bundle.teacher.sample_many(2, time_floats, 2**32 - 1)
        else:
            _ = bundle.teacher.sample(2, time_floats[0], 2**32 - 1)
        _clear_teacher_caches(bundle.teacher)
        if is_cuda:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(target_device)
        banks_cpu: dict[tuple[int, int, int], torch.Tensor] = {}
        if effective_rollout_mode == "multi_time":
            for seed_int in seed_list:
                for m_size in bank_sizes:
                    if is_cuda:
                        torch.cuda.synchronize(target_device)
                        torch.cuda.reset_peak_memory_stats(target_device)
                    t_bank = time.perf_counter()
                    banks_list = bundle.teacher.sample_many(m_size, time_floats, seed_int)
                    if is_cuda:
                        torch.cuda.synchronize(target_device)
                        ode_peak_gb = float(torch.cuda.max_memory_allocated(target_device)) / float(
                            1024**3
                        )
                    else:
                        ode_peak_gb = 0.0
                    rollout_ms = (time.perf_counter() - t_bank) * 1000.0
                    if len(banks_list) != len(time_floats):
                        raise ValueError(
                            f"Teacher {backbone}.sample_many returned {len(banks_list)} banks, "
                            f"expected {len(time_floats)}"
                        )
                    share_ms = rollout_ms / float(len(time_floats))
                    for pos, bank in enumerate(banks_list):
                        bank_clean = _as_clean_2d_cpu(
                            bank,
                            dtype,
                            f"{backbone}.sample_many(M={m_size}, t={time_floats[pos]}, seed={seed_int})",
                        )
                        if bank_clean.shape != (m_size, dim):
                            raise ValueError(
                                f"Teacher {backbone} returned bank shape {tuple(bank_clean.shape)}, "
                                f"expected {(m_size, dim)}"
                            )
                        banks_cpu[(pos, seed_int, m_size)] = bank_clean
                        bank_ms[(backbone, pos, seed_int, m_size)] = share_ms
                        bank_vram_gb[(backbone, pos, seed_int, m_size)] = ode_peak_gb
                        bank_unique[(backbone, pos, seed_int, m_size)] = count_unique_rows(bank_clean)
                    del banks_list
        else:
            for pos, t in enumerate(time_floats):
                t_float = float(t)
                for seed_int in seed_list:
                    for m_size in bank_sizes:
                        if is_cuda:
                            torch.cuda.synchronize(target_device)
                            torch.cuda.reset_peak_memory_stats(target_device)
                        t_bank = time.perf_counter()
                        bank = bundle.teacher.sample(m_size, t_float, seed_int)
                        if is_cuda:
                            torch.cuda.synchronize(target_device)
                            ode_peak_gb = float(torch.cuda.max_memory_allocated(target_device)) / float(
                                1024**3
                            )
                        else:
                            ode_peak_gb = 0.0
                        bank_ms[(backbone, pos, seed_int, m_size)] = (time.perf_counter() - t_bank) * 1000.0
                        bank_vram_gb[(backbone, pos, seed_int, m_size)] = ode_peak_gb
                        bank_clean = _as_clean_2d_cpu(
                            bank,
                            dtype,
                            f"{backbone}.sample(M={m_size}, t={t_float}, seed={seed_int})",
                        )
                        del bank
                        if bank_clean.shape != (m_size, dim):
                            raise ValueError(
                                f"Teacher {backbone} returned bank shape {tuple(bank_clean.shape)}, "
                                f"expected {(m_size, dim)}"
                            )
                        banks_cpu[(pos, seed_int, m_size)] = bank_clean
                        bank_unique[(backbone, pos, seed_int, m_size)] = count_unique_rows(bank_clean)

        if release_teachers_after_sampling:
            _release_teacher_gpu(bundle.teacher, is_cuda)

        # Phase 2A: Benchmark KDE baselines (one resident sample bank on GPU at a time).
        for m_size in bank_sizes:
            m_name = kde_names[m_size]
            for pos, t in enumerate(times):
                t_float = float(t)
                t_phys = float(physical_times[pos]) if physical_times is not None else t_float
                t_idx = int(time_indices[pos]) if time_indices is not None else pos
                for seed_int in seed_list:
                    if is_cuda:
                        torch.cuda.synchronize(target_device)
                        unrelated_bytes = int(torch.cuda.memory_allocated(target_device))
                    else:
                        unrelated_bytes = 0

                    bank_gpu = banks_cpu[(pos, seed_int, m_size)].to(
                        device=target_device, dtype=dtype
                    )
                    x_real_gpu = real_cache[(pos, seed_int)].to(device=target_device, dtype=dtype)
                    masks_gpu = [
                        (r, [m.to(device=target_device) for m in m_list])
                        for r, m_list in masks_by_seed[seed_int]
                    ]

                    bw_count = (
                        bank_unique[(backbone, pos, seed_int, m_size)]
                        if kde_bandwidth_count == "unique"
                        else None
                    )
                    ratio_stats = _benchmark_single_method_at_time(
                        lambda xb, mb, _bank=bank_gpu, _bw=bw_count: kde_marginal_log_prob(
                            xb, _bank, mb, bandwidth_count=_bw
                        ),
                        x_real_gpu,
                        masks_gpu,
                        query_batch_size=query_batch_size,
                        warmup_iters=warmup_iters,
                        target_device=target_device,
                        unrelated_bytes=unrelated_bytes,
                    )
                    for st in ratio_stats:
                        raw_rows.append(
                            {
                                **extra,
                                "backbone": backbone,
                                "method": m_name,
                                "method_kind": f"kde_{m_size}",
                                "bank_size": m_size,
                                "bank_unique_rows": bank_unique[(backbone, pos, seed_int, m_size)],
                                "kde_bandwidth_count": kde_bandwidth_count,
                                "query_batch_size": int(query_batch_size),
                                "state_dim": dim,
                                "time_index": t_idx,
                                "model_time": t_float,
                                "physical_time": t_phys,
                                "seed": seed_int,
                                **st,
                            }
                        )
                    del bank_gpu, x_real_gpu, masks_gpu
                    if is_cuda:
                        torch.cuda.synchronize(target_device)

        del banks_cpu
        if is_cuda:
            gc.collect()
            torch.cuda.empty_cache()

        # Phase 2B: Benchmark Flow2PC Student (resident PC parameters/buffers on GPU).
        if is_cuda:
            torch.cuda.synchronize(target_device)
            unrelated_bytes = int(torch.cuda.memory_allocated(target_device))
        else:
            unrelated_bytes = 0

        _move_if_supported(bundle.student, target_device)
        try:
            for pos, t in enumerate(times):
                t_float = float(t)
                t_phys = float(physical_times[pos]) if physical_times is not None else t_float
                t_idx = int(time_indices[pos]) if time_indices is not None else pos
                for seed_int in seed_list:
                    x_real_gpu = real_cache[(pos, seed_int)].to(device=target_device, dtype=dtype)
                    masks_gpu = [
                        (r, [m.to(device=target_device) for m in m_list])
                        for r, m_list in masks_by_seed[seed_int]
                    ]
                    ratio_stats = _benchmark_single_method_at_time(
                        lambda xb, mb, _t=t_float, _stu=bundle.student: _stu.marginal_log_prob(
                            xb, mb, _t
                        ),
                        x_real_gpu,
                        masks_gpu,
                        query_batch_size=query_batch_size,
                        warmup_iters=warmup_iters,
                        target_device=target_device,
                        unrelated_bytes=unrelated_bytes,
                    )
                    for st in ratio_stats:
                        raw_rows.append(
                            {
                                **extra,
                                "backbone": backbone,
                                "method": student_name,
                                "method_kind": "flow2pc",
                                "bank_size": 0,
                                "query_batch_size": int(query_batch_size),
                                "state_dim": dim,
                                "time_index": t_idx,
                                "model_time": t_float,
                                "physical_time": t_phys,
                                "seed": seed_int,
                                **st,
                            }
                        )
                    del x_real_gpu, masks_gpu
                    if is_cuda:
                        torch.cuda.synchronize(target_device)
        finally:
            _move_if_supported(bundle.student, "cpu")
            if is_cuda:
                gc.collect()
                torch.cuda.empty_cache()

    # 3. Aggregate per-(method, seed), compute Speedup vs `{backbone} + KDE (max_M)`, then summarize.
    per_seed_summary: list[dict] = []
    ref_latency_lookup: dict[tuple[str, int], float] = {}
    ref_cold_lookup: dict[tuple[str, int], float] = {}
    ref_ttfb_lookup: dict[tuple[str, int], float] = {}

    for backbone, method_name in method_order:
        for seed_int in seed_list:
            group = [
                r
                for r in raw_rows
                if r["backbone"] == backbone and r["method"] == method_name and r["seed"] == seed_int
            ]
            total_ms = float(sum(r["elapsed_ms"] for r in group))
            total_pts = int(sum(r["n_points_queried"] for r in group))
            total_batches = int(sum(r["n_batches_queried"] for r in group))
            lat_q = total_ms / float(total_pts)
            lat_b = total_ms / float(total_batches)
            m_size = int(group[0]["bank_size"])
            gen_ms = (
                float(sum(bank_ms[(backbone, pos, seed_int, m_size)] for pos in range(len(times))))
                if m_size > 0
                else 0.0
            )
            cold_lat_q = (total_ms + gen_ms) / float(total_pts)
            gen_ms_per_t = gen_ms / float(len(times))
            ttfb_ms = gen_ms_per_t + lat_b
            unique_rows = (
                float(np.mean([bank_unique[(backbone, pos, seed_int, m_size)] for pos in range(len(times))]))
                if m_size > 0
                else None
            )
            query_vram_gb = float(max(r["peak_vram_gb"] for r in group))
            ode_bank_vram_gb = (
                float(max(bank_vram_gb[(backbone, pos, seed_int, m_size)] for pos in range(len(times))))
                if m_size > 0
                else 0.0
            )
            cold_vram_gb = float(max(ode_bank_vram_gb, query_vram_gb))
            if method_name == format_kde_method_name(backbone, ref_bank_size):
                ref_latency_lookup[(backbone, seed_int)] = lat_q
                ref_cold_lookup[(backbone, seed_int)] = cold_lat_q
                ref_ttfb_lookup[(backbone, seed_int)] = ttfb_ms
            per_seed_summary.append(
                {
                    **extra,
                    "backbone": backbone,
                    "method": method_name,
                    "seed": seed_int,
                    "query_batch_size": int(query_batch_size),
                    "state_dim": dim,
                    "n_times": len(times),
                    "n_ratios": len(ratios),
                    "masks_per_ratio": int(masks_per_ratio),
                    "n_points_queried": total_pts,
                    "n_batches_queried": total_batches,
                    "marginal_nll": float(np.mean([r["marginal_nll"] for r in group])),
                    "latency_ms_per_query": lat_q,
                    "latency_ms_per_batch": lat_b,
                    "bank_generation_ms": gen_ms,
                    "bank_rollout_mode": bundle_rollout_mode[backbone],
                    "cold_latency_ms_per_query": cold_lat_q,
                    "bank_generation_ms_per_time": gen_ms_per_t,
                    "time_to_first_batch_ms": ttfb_ms,
                    "bank_unique_rows": unique_rows,
                    "peak_vram_gb": query_vram_gb,
                    "ode_bank_peak_vram_gb": ode_bank_vram_gb,
                    "cold_vram_gb": cold_vram_gb,
                }
            )

    for row in per_seed_summary:
        ref_lat = ref_latency_lookup[(row["backbone"], row["seed"])]
        cur_lat = row["latency_ms_per_query"]
        row["speedup"] = float(ref_lat / cur_lat) if cur_lat > 0.0 else None
        ref_cold = ref_cold_lookup[(row["backbone"], row["seed"])]
        cur_cold = row["cold_latency_ms_per_query"]
        row["cold_speedup"] = float(ref_cold / cur_cold) if cur_cold > 0.0 else None
        ref_ttfb = ref_ttfb_lookup[(row["backbone"], row["seed"])]
        cur_ttfb = row["time_to_first_batch_ms"]
        row["time_to_first_batch_speedup"] = float(ref_ttfb / cur_ttfb) if cur_ttfb > 0.0 else None

    # Enrich granular raw_rows with per-(backbone, seed, time, ratio) speedup as well.
    raw_ref_lookup = {
        (r["backbone"], r["seed"], r["time_index"], r["mask_ratio"]): r["latency_ms_per_query"]
        for r in raw_rows
        if r["method"] == format_kde_method_name(r["backbone"], ref_bank_size)
    }
    for r in raw_rows:
        ref_lat = raw_ref_lookup[(r["backbone"], r["seed"], r["time_index"], r["mask_ratio"])]
        r["speedup"] = (
            float(ref_lat / r["latency_ms_per_query"]) if r["latency_ms_per_query"] > 0.0 else None
        )

    # Breakdown by mask ratio |O|/D.
    by_ratio_rows: list[dict] = []
    for r in ratios:
        for backbone, method_name in method_order:
            per_seed_r_nll, per_seed_r_lat, per_seed_r_spd, per_seed_r_vram = [], [], [], []
            per_seed_r_ode_vram, per_seed_r_cold_vram = [], []
            obs_dim_val = 0
            for seed_int in seed_list:
                sub = [
                    x
                    for x in raw_rows
                    if x["backbone"] == backbone
                    and x["method"] == method_name
                    and x["seed"] == seed_int
                    and abs(x["mask_ratio"] - r) <= 1e-12
                ]
                obs_dim_val = sub[0]["obs_dim"]
                per_seed_r_nll.append(float(np.mean([x["marginal_nll"] for x in sub])))
                lat_s = float(sum(x["elapsed_ms"] for x in sub)) / float(
                    sum(x["n_points_queried"] for x in sub)
                )
                per_seed_r_lat.append(lat_s)
                ref_sub = [
                    x
                    for x in raw_rows
                    if x["backbone"] == backbone
                    and x["method"] == format_kde_method_name(backbone, ref_bank_size)
                    and x["seed"] == seed_int
                    and abs(x["mask_ratio"] - r) <= 1e-12
                ]
                ref_lat_s = float(sum(x["elapsed_ms"] for x in ref_sub)) / float(
                    sum(x["n_points_queried"] for x in ref_sub)
                )
                if lat_s > 0.0:
                    per_seed_r_spd.append(ref_lat_s / lat_s)
                r_vram = float(max(x["peak_vram_gb"] for x in sub))
                m_size_r = int(sub[0]["bank_size"])
                ode_r_vram = (
                    float(max(bank_vram_gb[(backbone, pos, seed_int, m_size_r)] for pos in range(len(times))))
                    if m_size_r > 0
                    else 0.0
                )
                per_seed_r_vram.append(r_vram)
                per_seed_r_ode_vram.append(ode_r_vram)
                per_seed_r_cold_vram.append(float(max(ode_r_vram, r_vram)))
            nll_m, nll_s = _mean_std(per_seed_r_nll, ddof=std_ddof)
            lat_m, lat_s = _mean_std(per_seed_r_lat, ddof=std_ddof)
            spd_m, spd_s = _mean_std(per_seed_r_spd, ddof=std_ddof)
            vram_m, vram_s = _mean_std(per_seed_r_vram, ddof=std_ddof)
            ode_vram_m, ode_vram_s = _mean_std(per_seed_r_ode_vram, ddof=std_ddof)
            cold_vram_m, cold_vram_s = _mean_std(per_seed_r_cold_vram, ddof=std_ddof)
            by_ratio_rows.append(
                {
                    **extra,
                    "backbone": backbone,
                    "method": method_name,
                    "mask_ratio": r,
                    "obs_dim": obs_dim_val,
                    "state_dim": dim,
                    "n_seeds": len(seed_list),
                    "marginal_nll_mean": nll_m,
                    "marginal_nll_std": nll_s,
                    "marginal_nll_formatted": format_mean_std(nll_m, nll_s, precision=4),
                    "latency_ms_per_query_mean": lat_m,
                    "latency_ms_per_query_std": lat_s,
                    "latency_ms_per_query_formatted": format_mean_std(lat_m, lat_s, precision=4),
                    "speedup_mean": spd_m,
                    "speedup_std": spd_s,
                    "speedup_formatted": format_mean_std(spd_m, spd_s, precision=2, suffix="×"),
                    "peak_vram_gb_mean": vram_m,
                    "peak_vram_gb_std": vram_s,
                    "peak_vram_gb_formatted": format_mean_std(vram_m, vram_s, precision=4),
                    "ode_bank_peak_vram_gb_mean": ode_vram_m,
                    "ode_bank_peak_vram_gb_std": ode_vram_s,
                    "cold_vram_gb_mean": cold_vram_m,
                    "cold_vram_gb_std": cold_vram_s,
                    "cold_vram_gb_formatted": format_mean_std(cold_vram_m, cold_vram_s, precision=4),
                }
            )

    # Breakdown by time t in T.
    by_time_rows: list[dict] = []
    for pos, t in enumerate(times):
        t_float = float(t)
        t_phys = float(physical_times[pos]) if physical_times is not None else t_float
        t_idx = int(time_indices[pos]) if time_indices is not None else pos
        for backbone, method_name in method_order:
            per_seed_t_nll, per_seed_t_lat, per_seed_t_lat_b, per_seed_t_spd = [], [], [], []
            per_seed_t_bank: list[float] = []
            per_seed_t_cold_lat: list[float] = []
            per_seed_t_cold_spd: list[float] = []
            per_seed_t_ttfb: list[float] = []
            per_seed_t_ttfb_spd: list[float] = []
            per_seed_t_vram: list[float] = []
            per_seed_t_ode_vram: list[float] = []
            per_seed_t_cold_vram: list[float] = []
            for seed_int in seed_list:
                sub = [
                    x
                    for x in raw_rows
                    if x["backbone"] == backbone
                    and x["method"] == method_name
                    and x["seed"] == seed_int
                    and x["time_index"] == t_idx
                ]
                per_seed_t_nll.append(float(np.mean([x["marginal_nll"] for x in sub])))
                total_ms_t = float(sum(x["elapsed_ms"] for x in sub))
                total_pts_t = int(sum(x["n_points_queried"] for x in sub))
                total_batches_t = int(sum(x["n_batches_queried"] for x in sub))
                lat_s = total_ms_t / float(total_pts_t)
                lat_b_s = total_ms_t / float(total_batches_t)
                m_size_t = int(sub[0]["bank_size"])
                bank_t = bank_ms[(backbone, pos, seed_int, m_size_t)] if m_size_t > 0 else 0.0
                cold_lat_s = (total_ms_t + bank_t) / float(total_pts_t)
                ttfb_s = bank_t + lat_b_s

                per_seed_t_lat.append(lat_s)
                per_seed_t_lat_b.append(lat_b_s)
                per_seed_t_bank.append(bank_t)
                per_seed_t_cold_lat.append(cold_lat_s)
                per_seed_t_ttfb.append(ttfb_s)

                ref_sub = [
                    x
                    for x in raw_rows
                    if x["backbone"] == backbone
                    and x["method"] == format_kde_method_name(backbone, ref_bank_size)
                    and x["seed"] == seed_int
                    and x["time_index"] == t_idx
                ]
                ref_total_ms_t = float(sum(x["elapsed_ms"] for x in ref_sub))
                ref_total_pts_t = int(sum(x["n_points_queried"] for x in ref_sub))
                ref_total_batches_t = int(sum(x["n_batches_queried"] for x in ref_sub))
                ref_lat_s = ref_total_ms_t / float(ref_total_pts_t)
                ref_lat_b_s = ref_total_ms_t / float(ref_total_batches_t)
                ref_bank_t = bank_ms[(backbone, pos, seed_int, ref_bank_size)]
                ref_cold_lat_s = (ref_total_ms_t + ref_bank_t) / float(ref_total_pts_t)
                ref_ttfb_s = ref_bank_t + ref_lat_b_s

                if lat_s > 0.0:
                    per_seed_t_spd.append(ref_lat_s / lat_s)
                if cold_lat_s > 0.0:
                    per_seed_t_cold_spd.append(ref_cold_lat_s / cold_lat_s)
                if ttfb_s > 0.0:
                    per_seed_t_ttfb_spd.append(ref_ttfb_s / ttfb_s)

                t_vram = float(max(x["peak_vram_gb"] for x in sub))
                ode_t_vram = bank_vram_gb[(backbone, pos, seed_int, m_size_t)] if m_size_t > 0 else 0.0
                per_seed_t_vram.append(t_vram)
                per_seed_t_ode_vram.append(ode_t_vram)
                per_seed_t_cold_vram.append(float(max(ode_t_vram, t_vram)))
            nll_m, nll_s = _mean_std(per_seed_t_nll, ddof=std_ddof)
            bank_t_m, bank_t_s = _mean_std(per_seed_t_bank, ddof=std_ddof)
            lat_m, lat_s = _mean_std(per_seed_t_lat, ddof=std_ddof)
            lat_b_m, lat_b_s = _mean_std(per_seed_t_lat_b, ddof=std_ddof)
            spd_m, spd_s = _mean_std(per_seed_t_spd, ddof=std_ddof)
            cold_lat_m, cold_lat_s = _mean_std(per_seed_t_cold_lat, ddof=std_ddof)
            cold_spd_m, cold_spd_s = _mean_std(per_seed_t_cold_spd, ddof=std_ddof)
            ttfb_m, ttfb_s = _mean_std(per_seed_t_ttfb, ddof=std_ddof)
            ttfb_spd_m, ttfb_spd_s = _mean_std(per_seed_t_ttfb_spd, ddof=std_ddof)
            vram_m, vram_s = _mean_std(per_seed_t_vram, ddof=std_ddof)
            ode_vram_m, ode_vram_s = _mean_std(per_seed_t_ode_vram, ddof=std_ddof)
            cold_vram_m, cold_vram_s = _mean_std(per_seed_t_cold_vram, ddof=std_ddof)
            by_time_rows.append(
                {
                    **extra,
                    "backbone": backbone,
                    "method": method_name,
                    "time_index": t_idx,
                    "model_time": t_float,
                    "physical_time": t_phys,
                    "state_dim": dim,
                    "n_seeds": len(seed_list),
                    "bank_rollout_mode": bundle_rollout_mode[backbone],
                    "marginal_nll_mean": nll_m,
                    "marginal_nll_std": nll_s,
                    "marginal_nll_formatted": format_mean_std(nll_m, nll_s, precision=4),
                    "latency_ms_per_query_mean": lat_m,
                    "latency_ms_per_query_std": lat_s,
                    "latency_ms_per_query_formatted": format_mean_std(lat_m, lat_s, precision=4),
                    "latency_ms_per_batch_mean": lat_b_m,
                    "latency_ms_per_batch_std": lat_b_s,
                    "latency_ms_per_batch_formatted": format_mean_std(lat_b_m, lat_b_s, precision=4),
                    "speedup_mean": spd_m,
                    "speedup_std": spd_s,
                    "speedup_formatted": format_mean_std(spd_m, spd_s, precision=2, suffix="×"),
                    "bank_generation_ms_mean": bank_t_m,
                    "bank_generation_ms_std": bank_t_s,
                    "bank_generation_ms_formatted": format_mean_std(bank_t_m, bank_t_s, precision=2),
                    "cold_latency_ms_per_query_mean": cold_lat_m,
                    "cold_latency_ms_per_query_std": cold_lat_s,
                    "cold_latency_ms_per_query_formatted": format_mean_std(
                        cold_lat_m, cold_lat_s, precision=4
                    ),
                    "cold_speedup_mean": cold_spd_m,
                    "cold_speedup_std": cold_spd_s,
                    "cold_speedup_formatted": format_mean_std(
                        cold_spd_m, cold_spd_s, precision=2, suffix="×"
                    ),
                    "time_to_first_batch_ms_mean": ttfb_m,
                    "time_to_first_batch_ms_std": ttfb_s,
                    "time_to_first_batch_ms_formatted": format_mean_std(
                        ttfb_m, ttfb_s, precision=2
                    ),
                    "time_to_first_batch_speedup_mean": ttfb_spd_m,
                    "time_to_first_batch_speedup_std": ttfb_spd_s,
                    "time_to_first_batch_speedup_formatted": format_mean_std(
                        ttfb_spd_m, ttfb_spd_s, precision=2, suffix="×"
                    ),
                    "peak_vram_gb_mean": vram_m,
                    "peak_vram_gb_std": vram_s,
                    "peak_vram_gb_formatted": format_mean_std(vram_m, vram_s, precision=4),
                    "ode_bank_peak_vram_gb_mean": ode_vram_m,
                    "ode_bank_peak_vram_gb_std": ode_vram_s,
                    "ode_bank_peak_vram_gb_formatted": format_mean_std(
                        ode_vram_m, ode_vram_s, precision=4
                    ),
                    "cold_vram_gb_mean": cold_vram_m,
                    "cold_vram_gb_std": cold_vram_s,
                    "cold_vram_gb_formatted": format_mean_std(
                        cold_vram_m, cold_vram_s, precision=4
                    ),
                }
            )

    # Final Table 3 summary across all masks, times, and 5 seeds.
    summary_rows: list[dict] = []
    table_rows: list[dict] = []
    for backbone, method_name in method_order:
        group = [
            r
            for r in per_seed_summary
            if r["backbone"] == backbone and r["method"] == method_name
        ]
        nll_m, nll_s = _mean_std([r["marginal_nll"] for r in group], ddof=std_ddof)
        lat_q_m, lat_q_s = _mean_std([r["latency_ms_per_query"] for r in group], ddof=std_ddof)
        lat_b_m, lat_b_s = _mean_std([r["latency_ms_per_batch"] for r in group], ddof=std_ddof)
        spd_m, spd_s = _mean_std([r["speedup"] for r in group], ddof=std_ddof)
        vram_m, vram_s = _mean_std([r["peak_vram_gb"] for r in group], ddof=std_ddof)
        ode_vram_m, ode_vram_s = _mean_std(
            [r["ode_bank_peak_vram_gb"] for r in group], ddof=std_ddof
        )
        cold_vram_m, cold_vram_s = _mean_std([r["cold_vram_gb"] for r in group], ddof=std_ddof)
        cold_m, cold_s = _mean_std([r["cold_latency_ms_per_query"] for r in group], ddof=std_ddof)
        cspd_m, cspd_s = _mean_std([r["cold_speedup"] for r in group], ddof=std_ddof)
        gen_m, gen_s = _mean_std([r["bank_generation_ms"] for r in group], ddof=std_ddof)
        gen_t_m, gen_t_s = _mean_std(
            [r["bank_generation_ms_per_time"] for r in group], ddof=std_ddof
        )
        ttfb_m, ttfb_s = _mean_std([r["time_to_first_batch_ms"] for r in group], ddof=std_ddof)
        ttfb_spd_m, ttfb_spd_s = _mean_std(
            [r["time_to_first_batch_speedup"] for r in group], ddof=std_ddof
        )
        uniq_m, _ = _mean_std([r["bank_unique_rows"] for r in group], ddof=std_ddof)

        ref_group = [
            r
            for r in per_seed_summary
            if r["backbone"] == backbone
            and r["method"] == format_kde_method_name(backbone, ref_bank_size)
        ]
        ref_lat_mean, _ = _mean_std([r["latency_ms_per_query"] for r in ref_group], ddof=std_ddof)
        ratio_of_means = (
            float(ref_lat_mean / lat_q_m)
            if (ref_lat_mean is not None and lat_q_m is not None and lat_q_m > 0.0)
            else None
        )

        nll_fmt = format_mean_std(nll_m, nll_s, precision=4)
        lat_q_fmt = format_mean_std(lat_q_m, lat_q_s, precision=4)
        lat_b_fmt = format_mean_std(lat_b_m, lat_b_s, precision=4)
        spd_fmt = format_mean_std(spd_m, spd_s, precision=2, suffix="×")
        vram_fmt = format_mean_std(vram_m, vram_s, precision=4)
        ode_vram_fmt = format_mean_std(ode_vram_m, ode_vram_s, precision=4)
        cold_vram_fmt = format_mean_std(cold_vram_m, cold_vram_s, precision=4)
        cold_fmt = format_mean_std(cold_m, cold_s, precision=4)
        cspd_fmt = format_mean_std(cspd_m, cspd_s, precision=2, suffix="×")
        gen_t_fmt = format_mean_std(gen_t_m, gen_t_s, precision=2)
        ttfb_fmt = format_mean_std(ttfb_m, ttfb_s, precision=2)
        ttfb_spd_fmt = format_mean_std(ttfb_spd_m, ttfb_spd_s, precision=2, suffix="×")

        summary_rows.append(
            {
                **extra,
                "backbone": backbone,
                "method": method_name,
                "state_dim": dim,
                "query_batch_size": int(query_batch_size),
                "n_times": len(times),
                "n_ratios": len(ratios),
                "masks_per_ratio": int(masks_per_ratio),
                "n_seeds": len(seed_list),
                "marginal_nll_mean": nll_m,
                "marginal_nll_std": nll_s,
                "marginal_nll_formatted": nll_fmt,
                "latency_ms_per_query_mean": lat_q_m,
                "latency_ms_per_query_std": lat_q_s,
                "latency_ms_per_query_formatted": lat_q_fmt,
                "latency_ms_per_batch_mean": lat_b_m,
                "latency_ms_per_batch_std": lat_b_s,
                "latency_ms_per_batch_formatted": lat_b_fmt,
                "speedup_mean": spd_m,
                "speedup_std": spd_s,
                "speedup_ratio_of_means": ratio_of_means,
                "speedup_formatted": spd_fmt,
                "bank_generation_ms_mean": gen_m,
                "bank_generation_ms_std": gen_s,
                "cold_latency_ms_per_query_mean": cold_m,
                "cold_latency_ms_per_query_std": cold_s,
                "cold_latency_ms_per_query_formatted": cold_fmt,
                "cold_speedup_mean": cspd_m,
                "cold_speedup_std": cspd_s,
                "cold_speedup_formatted": cspd_fmt,
                "bank_generation_ms_per_time_mean": gen_t_m,
                "bank_generation_ms_per_time_std": gen_t_s,
                "bank_generation_ms_per_time_formatted": gen_t_fmt,
                "time_to_first_batch_ms_mean": ttfb_m,
                "time_to_first_batch_ms_std": ttfb_s,
                "time_to_first_batch_ms_formatted": ttfb_fmt,
                "time_to_first_batch_speedup_mean": ttfb_spd_m,
                "time_to_first_batch_speedup_std": ttfb_spd_s,
                "time_to_first_batch_speedup_formatted": ttfb_spd_fmt,
                "bank_unique_rows_mean": uniq_m,
                "mask_mode": mask_mode,
                "kde_bandwidth_count": kde_bandwidth_count,
                "bank_rollout_mode": bundle_rollout_mode[backbone],
                "peak_vram_gb_mean": vram_m,
                "peak_vram_gb_std": vram_s,
                "peak_vram_gb_formatted": vram_fmt,
                "ode_bank_peak_vram_gb_mean": ode_vram_m,
                "ode_bank_peak_vram_gb_std": ode_vram_s,
                "ode_bank_peak_vram_gb_formatted": ode_vram_fmt,
                "cold_vram_gb_mean": cold_vram_m,
                "cold_vram_gb_std": cold_vram_s,
                "cold_vram_gb_formatted": cold_vram_fmt,
            }
        )
        table_rows.append(
            {
                "Method": method_name,
                "Marginal NLL ↓": nll_fmt,
                "Latency (ms/q) ↓": lat_q_fmt,
                "Speedup ↑": spd_fmt,
                "Cold latency (ms/q) ↓": cold_fmt,
                "Cold speedup ↑": cspd_fmt,
                "ODE bank per t (ms) ↓": gen_t_fmt,
                "Time-to-first-batch (ms) ↓": ttfb_fmt,
                "Time-to-first-batch speedup ↑": ttfb_spd_fmt,
                "Peak VRAM (GB) ↓": vram_fmt,
                "Cold VRAM (GB) ↓": cold_vram_fmt,
            }
        )

    return {
        "raw": raw_rows,
        "per_seed": per_seed_summary,
        "by_ratio": by_ratio_rows,
        "by_time": by_time_rows,
        "summary": summary_rows,
        "table": table_rows,
    }


class GaussianMixtureRealData:
    """Time-evolving multi-modal D-dimensional Gaussian Mixture for `--dummy` verification."""

    def __init__(self, dim: int = 16, num_components: int = 8, base_seed: int = 2026):
        if dim < 2:
            raise ValueError("Dummy Gaussian Mixture requires dim >= 2")
        if num_components < 2:
            raise ValueError("Dummy Gaussian Mixture requires num_components >= 2")
        self.dim = int(dim)
        self.num_components = int(num_components)
        rng = np.random.default_rng(base_seed)
        raw_logits = torch.as_tensor(
            rng.normal(loc=0.0, scale=0.25, size=(self.num_components,)), dtype=torch.float64
        )
        self.weights = torch.softmax(raw_logits, dim=0)
        self.log_weights = torch.log_softmax(raw_logits, dim=0)
        # Well-separated multi-modal directions in R^D with tight component scales.
        directions = rng.normal(loc=0.0, scale=2.2, size=(self.num_components, self.dim))
        self.mean_slopes = torch.as_tensor(directions, dtype=torch.float64)
        log_scales = rng.uniform(low=-0.75, high=-0.35, size=(self.num_components, self.dim))
        self.log_scale_slopes = torch.as_tensor(log_scales, dtype=torch.float64)

    def component_params(self, t: float) -> tuple[torch.Tensor, torch.Tensor]:
        t_val = float(t)
        means = t_val * self.mean_slopes  # [C, D]
        log_scales = t_val * self.log_scale_slopes  # [C, D]
        return means, log_scales

    def get_samples(self, t: float, N: int, seed: int) -> torch.Tensor:
        count = int(N) if int(N) > 0 else 512
        means, log_scales = self.component_params(t)
        scales = torch.exp(log_scales)
        rng = np.random.default_rng(
            np.random.SeedSequence([int(seed), int(round(float(t) * 100_000)), 9101])
        )
        gen = torch.Generator().manual_seed(int(rng.integers(0, 2**63 - 1)))
        comp_idx = torch.multinomial(self.weights, count, replacement=True, generator=gen)
        noise = torch.randn((count, self.dim), generator=gen, dtype=torch.float64)
        return (means[comp_idx] + scales[comp_idx] * noise).to(dtype=torch.float32)

    def exact_marginal_log_prob(
        self, x: torch.Tensor, mask: torch.Tensor, t: float
    ) -> torch.Tensor:
        """Analytical ground-truth marginal log-density log p_t(x_O) for verification."""
        means, log_scales = self.component_params(t)
        x64 = x.detach().to(device="cpu", dtype=torch.float64)
        mask_bool = mask.detach().to(device="cpu", dtype=torch.bool)
        x_obs = x64[:, mask_bool]  # [B, |O|]
        m_obs = means[:, mask_bool]  # [C, |O|]
        ls_obs = log_scales[:, mask_bool]  # [C, |O|]
        z = (x_obs[:, None, :] - m_obs[None, :, :]) * torch.exp(-ls_obs)[None, :, :]
        comp_ll = (-0.5 * (z.square() + LOG_2PI) - ls_obs[None, :, :]).sum(dim=-1)  # [B, C]
        return torch.logsumexp(self.log_weights[None, :] + comp_ll, dim=-1)


class _DummyGMMTeacher:
    """Synthetic Teacher generating sample banks from a slightly perturbed 16D GMM."""

    def __init__(
        self,
        name: str,
        gmm: GaussianMixtureRealData,
        *,
        mean_shift: float,
        log_scale_shift: float,
        salt: int,
    ):
        self.name = name
        self.gmm = gmm
        rng = np.random.default_rng(salt)
        self.mean_delta = torch.as_tensor(
            rng.normal(0.0, mean_shift, size=gmm.mean_slopes.shape), dtype=torch.float64
        )
        self.log_scale_delta = torch.full_like(gmm.log_scale_slopes, float(log_scale_shift))
        self.salt = int(salt)

    def _params(self, t: float) -> tuple[torch.Tensor, torch.Tensor]:
        t_val = float(t)
        means = t_val * (self.gmm.mean_slopes + self.mean_delta)
        log_scales = t_val * (self.gmm.log_scale_slopes + self.log_scale_delta)
        return means, log_scales

    def sample(self, M: int, t: float, seed: int) -> torch.Tensor:
        means, log_scales = self._params(t)
        scales = torch.exp(log_scales)
        rng = np.random.default_rng(
            np.random.SeedSequence([int(seed), int(M), int(round(float(t) * 100_000)), self.salt])
        )
        gen = torch.Generator().manual_seed(int(rng.integers(0, 2**63 - 1)))
        comp_idx = torch.multinomial(self.gmm.weights, int(M), replacement=True, generator=gen)
        noise = torch.randn((int(M), self.gmm.dim), generator=gen, dtype=torch.float64)
        return (means[comp_idx] + scales[comp_idx] * noise).to(dtype=torch.float32)


def _build_dummy_pc_student(
    backbone: str,
    teacher: _DummyGMMTeacher,
    *,
    pc_kind: str = "hclt",
    num_latents: int = 32,
):
    """Build a genuine TimeDependentHCLTPC or TimeDependentGaussianPC matching the dummy 16D GMM."""
    from flow2pc.experiments.e2_1.adapters import Flow2PCMarginalStudent
    from flow2pc.pc.gaussian_pc import TimeDependentGaussianPC
    from flow2pc.pc.hclt_pc import TimeDependentHCLTPC

    dim = teacher.gmm.dim
    n_comp = teacher.gmm.num_components
    latents = max(int(num_latents), n_comp)
    mean_slopes = (teacher.gmm.mean_slopes + teacher.mean_delta).to(dtype=torch.float32)
    ls_slopes = (teacher.gmm.log_scale_slopes + teacher.log_scale_delta).to(dtype=torch.float32)

    group_counts = [sum(1 for h in range(latents) if h % n_comp == c) for c in range(n_comp)]
    latent_log_weights = torch.tensor(
        [
            float(teacher.gmm.log_weights[h % n_comp].item()) - math.log(group_counts[h % n_comp])
            for h in range(latents)
        ],
        dtype=torch.float32,
    )

    if pc_kind == "hclt":
        parents = [-1] + list(range(dim - 1))
        pc = TimeDependentHCLTPC(
            parents=parents,
            num_latents=latents,
            time_order=4,
            sum_layer="dense",
            time_conditioning="polynomial",
            leaf_distribution="gaussian",
        )
        with torch.no_grad():
            pc.root_logits.copy_(latent_log_weights)
            # Strong diagonal transitions couple all D coordinates to the shared mixture mode.
            eye = torch.eye(latents, dtype=torch.float32)
            pc.transition_logits.copy_(14.0 * eye[None, :, :] - 14.0 * (1.0 - eye[None, :, :]))
            pc.mean_coefficients.zero_()
            pc.log_scale_coefficients.zero_()
            for h in range(latents):
                c = h % n_comp
                pc.mean_coefficients[:, h, 0].copy_(mean_slopes[c])
                pc.log_scale_coefficients[:, h, 0].copy_(ls_slopes[c])
    elif pc_kind == "gaussian":
        pc = TimeDependentGaussianPC(num_components=latents, dim=dim, time_order=4)
        with torch.no_grad():
            pc.mixture_logits.copy_(latent_log_weights)
            pc.mean_coefficients.zero_()
            pc.log_scale_coefficients.zero_()
            for h in range(latents):
                c = h % n_comp
                pc.mean_coefficients[h, :, 0].copy_(mean_slopes[c])
                pc.log_scale_coefficients[h, :, 0].copy_(ls_slopes[c])
    else:
        raise ValueError(f"Unsupported dummy pc_kind: {pc_kind!r}")

    pc.eval()
    return Flow2PCMarginalStudent(backbone, pc, dim=dim)


def run_dummy_demo(
    *,
    dim: int = 16,
    n_samples: int = 512,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    times: Sequence[float] = (0.25, 0.50, 0.75, 1.0),
    kde_bank_sizes: Sequence[int] = (1_000, 10_000),
    mask_ratios: Sequence[float] = (0.25, 0.50, 0.75),
    masks_per_ratio: int = 5,
    query_batch_size: int = 256,
    warmup_iters: int = 20,
    pc_kind: str = "hclt",
    device: str = "auto",
    output_dir: str | Path | None = None,
    std_ddof: int = 1,
    print_table: bool = True,
) -> dict[str, list[dict]]:
    """End-to-end verification on a 16D time-evolving Gaussian Mixture across all 4 backbones."""
    from flow2pc.experiments.e2_1.adapters import resolve_e2_1_device

    resolved_device = resolve_e2_1_device(device, allow_cpu_fallback=True)
    real_data = GaussianMixtureRealData(dim=dim, num_components=8, base_seed=2026)

    specs = (
        ("MFM", 0.06, 0.03, 101),
        ("MMFM", 0.05, 0.02, 202),
        ("OTP-FM", 0.04, 0.02, 303),
        ("ALI-CFM", 0.03, 0.01, 404),
    )
    bundles: list[BackboneBundle] = []
    for backbone, m_shift, ls_shift, salt in specs:
        teacher = _DummyGMMTeacher(
            backbone,
            real_data,
            mean_shift=m_shift,
            log_scale_shift=ls_shift,
            salt=salt,
        )
        student = _build_dummy_pc_student(backbone, teacher, pc_kind=pc_kind)
        bundles.append(BackboneBundle(backbone=backbone, teacher=teacher, student=student))

    results = benchmark_marginal_queries(
        bundles,
        real_data,
        times,
        seeds=seeds,
        n_samples=n_samples,
        kde_bank_sizes=kde_bank_sizes,
        mask_ratios=mask_ratios,
        masks_per_ratio=masks_per_ratio,
        query_batch_size=query_batch_size,
        warmup_iters=warmup_iters,
        device=resolved_device,
        dtype=torch.float32,
        std_ddof=std_ddof,
        metadata={
            "experiment": "e2_1",
            "dataset": f"dummy_gmm_{dim}d",
            "dummy_pc": pc_kind,
            "device": str(resolved_device),
        },
    )

    if print_table:
        print(
            f"\n=== E2.1 Dummy Verification ({dim}D GMM, pc={pc_kind}, "
            f"batch_size={query_batch_size}, K={masks_per_ratio}, device={resolved_device}) ==="
        )
        print(format_summary_table(results["table"]), flush=True)

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "table.csv", results["table"])
        write_csv(out / "summary.csv", results["summary"])
        write_csv(out / "by_ratio.csv", results["by_ratio"])
        write_csv(out / "by_time.csv", results["by_time"])
        write_csv(out / "per_seed.csv", results["per_seed"])
        write_csv(out / "raw_records.csv", results["raw"])
    return results
