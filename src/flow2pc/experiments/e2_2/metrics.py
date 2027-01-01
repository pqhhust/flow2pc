"""E2.2: Conditional Inference Efficiency (Table 4) benchmark and aggregation.

Per backbone (`MFM`, `MMFM`, `OTP-FM`, `ALI-CFM`) two methods answer p_hat_t(x_U | x_O) at
held-out times t on every held-out real point X_real(t):
  1. `{Teacher} + Cond. KDE (1k)`   (Teacher ODE sample bank, M = 1,000)
  2. `{Teacher} + Flow2PC`          (exact circuit conditioning, no ODE)

The 1k KDE is the speedup reference.

Task 1 = conditional mean (Cond. RMSE / MAE, Infer. latency); Task 2 = 100 conditional
samples per point (Sampling time). Errors are aggregated hierarchically: mean over masks in
one |O| group -> equal-weight mean over distinct |O| groups -> (mean over evaluated times) ->
mean ± std over seeds. Query peak VRAM = static resident bytes (KDE bank S / PC parameters,
buffers and prepared tensors) + dynamic peak increase while the query batches run; Cold VRAM =
max(ODE Bank peak VRAM, Query peak VRAM), where ODE Bank peak VRAM is PyTorch
max_memory_allocated during Phase-1 teacher ODE sample-bank generation (0 for Flow2PC).
Cold Infer. latency amortizes the per-t setup / ODE bank time over all conditional-mean
queries at t.
"""

from __future__ import annotations

import contextlib
import gc
import inspect
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, Sequence, runtime_checkable

import numpy as np
import torch

from flow2pc.experiments.e2_1.metrics import (
    BANK_ROLLOUT_MODES,
    EM_DASH,
    _as_clean_2d_cpu,
    _clear_teacher_caches,
    _mean_std,
    _move_if_supported,
    _release_teacher_gpu,
    count_unique_rows,
    format_mean_std,
    resolve_bank_rollout_mode,
)
from flow2pc.experiments.e2_2.config import BANDWIDTH_M_MODES
from flow2pc.experiments.e2_2.kde import (
    cv_effective_count,
    effective_bank_count,
    kde_conditional_mean,
    kde_conditional_sample,
)
from flow2pc.experiments.e2_2.masks import MaskGroup, build_mask_groups, mask_tensor
from flow2pc.experiments.io import write_csv

TABLE4_COLUMNS = (
    "Method",
    "Cond_RMSE",
    "Cond_MAE",
    "Infer_Latency_ms",
    "Infer_Speedup",
    "Cold_Infer_Latency_ms",
    "Cold_Infer_Speedup",
    "Sampling_Time_100_ms",
    "Sampling_Speedup",
    "Setup_Time_s",
    "Peak_VRAM_GB",
    "Cold_VRAM_GB",
)
GIB = float(1024**3)


@runtime_checkable
class Teacher(Protocol):
    name: str

    def sample(self, M: int, t: float, seed: int) -> torch.Tensor: ...


@runtime_checkable
class ConditionalStudent(Protocol):
    name: str

    def prepare(self, t: float) -> dict: ...

    def conditional_mean(self, x: torch.Tensor, mask: torch.Tensor, t: float) -> torch.Tensor: ...

    def conditional_sample(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        t: float,
        n_samples: int = 100,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor: ...

    def static_bytes(self) -> int: ...


@runtime_checkable
class RealData(Protocol):
    def get_samples(self, t: float, N: int, seed: int) -> torch.Tensor: ...


@dataclass(frozen=True)
class ConditionalBundle:
    backbone: str
    teacher: Teacher
    student: ConditionalStudent


def format_kde_method_name(backbone: str, bank_size: int) -> str:
    size = int(bank_size)
    tag = f"{size // 1000}k" if size >= 1000 and size % 1000 == 0 else str(size)
    return f"{backbone} + Cond. KDE ({tag})"


def format_student_method_name(backbone: str) -> str:
    return f"{backbone} + Flow2PC"


def format_table4_markdown(rows: Sequence[dict]) -> str:
    headers = list(TABLE4_COLUMNS)
    body = [[str(row.get(col, EM_DASH)) for col in headers] for row in rows]
    widths = [max(len(h), *(len(r[i]) for r in body)) if body else len(h) for i, h in enumerate(headers)]
    lines = [
        "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |",
        "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |",
    ]
    lines += ["| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(headers))) + " |" for r in body]
    return "\n".join(lines)


def _derived_seed(*parts: int) -> int:
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(1, dtype=np.uint64)[0] >> 1)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _move_student(obj: object, device: torch.device | str, dtype: torch.dtype | None = None) -> None:
    mover = getattr(obj, "to", None)
    if not callable(mover):
        return
    if dtype is not None:
        try:
            params = inspect.signature(mover).parameters
        except (TypeError, ValueError):
            params = {}
        if "dtype" in params:
            mover(device, dtype=dtype)
            return
    mover(device)


@dataclass
class _GroupMasks:
    group: MaskGroup
    specs: list[tuple[torch.Tensor, float | None]]  # (gpu mask, KDE M_eff or None)


def _timed_loop(
    fn: Callable[[torch.Tensor, tuple], torch.Tensor | None],
    x_gpu: torch.Tensor,
    specs: Sequence[tuple],
    *,
    batch_size: int,
    device: torch.device,
    keep_outputs: bool,
    context,
) -> tuple[float, int, list[list[torch.Tensor]]]:
    """Run fn over every (mask, batch); return (elapsed_s, dynamic_peak_delta_bytes, outputs)."""
    is_cuda = device.type == "cuda"
    n_eff = int(x_gpu.shape[0])
    _sync(device)
    base = int(torch.cuda.memory_allocated(device)) if is_cuda else 0
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    _sync(device)
    outputs: list[list[torch.Tensor]] = []
    start_time = time.perf_counter()
    with context():
        for spec in specs:
            chunks = []
            for start in range(0, n_eff, batch_size):
                result = fn(x_gpu[start : start + batch_size], spec)
                if keep_outputs:
                    chunks.append(result)
            outputs.append(chunks)
    _sync(device)
    elapsed = time.perf_counter() - start_time
    dynamic = max(0, int(torch.cuda.max_memory_allocated(device)) - base) if is_cuda else 0
    return elapsed, dynamic, outputs


def _benchmark_method_at_time(
    *,
    mean_fn,
    sample_fn,
    x_real_cpu: torch.Tensor,
    x_real_gpu: torch.Tensor,
    groups: Sequence[_GroupMasks],
    query_batch_size: int,
    warmup_iters: int,
    n_cond_samples: int,
    device: torch.device,
    task1_inference_mode: bool,
    generator_seed: Callable[[int], int],
) -> list[dict]:
    """Warm-up, then separately timed Task 1 (means) and Task 2 (samples) per |O| group."""
    n_eff = int(x_real_gpu.shape[0])
    warm_batch = x_real_gpu[: min(query_batch_size, n_eff)]
    first_spec = groups[0].specs[0]
    task1_ctx = torch.inference_mode if task1_inference_mode else contextlib.nullcontext
    warm_gen = torch.Generator(device=device).manual_seed(generator_seed(-1))
    with task1_ctx():
        for _ in range(int(warmup_iters)):
            mean_fn(warm_batch, first_spec)
    with torch.inference_mode():
        for _ in range(int(warmup_iters)):
            sample_fn(warm_batch, first_spec, warm_gen)
        # Untimed shape/finite check of the sampler on the warm-up batch.
        probe = sample_fn(warm_batch, first_spec, warm_gen)
    n_hidden = int((~first_spec[0]).sum())
    if probe.shape != (len(warm_batch), n_cond_samples, n_hidden) or not torch.isfinite(probe).all():
        raise FloatingPointError(f"Invalid conditional samples of shape {tuple(probe.shape)}")
    del probe

    records = []
    for group_pos, gm in enumerate(groups):
        infer_s, infer_dyn, outputs = _timed_loop(
            mean_fn,
            x_real_gpu,
            gm.specs,
            batch_size=query_batch_size,
            device=device,
            keep_outputs=True,
            context=task1_ctx,
        )
        generator = torch.Generator(device=device).manual_seed(generator_seed(group_pos))
        samp_s, samp_dyn, _ = _timed_loop(
            lambda xb, spec, _g=generator: sample_fn(xb, spec, _g),
            x_real_gpu,
            gm.specs,
            batch_size=query_batch_size,
            device=device,
            keep_outputs=False,
            context=torch.inference_mode,
        )
        # Errors are computed outside every timed / peak-VRAM block, in float64 on CPU.
        per_mask = []
        for (mask_gpu, m_eff), chunks in zip(gm.specs, outputs):
            hidden = (~mask_gpu).cpu()
            pred = torch.cat(chunks, dim=0).detach().to(device="cpu", dtype=torch.float64)
            target = x_real_cpu[:, hidden].to(torch.float64)
            if pred.shape != target.shape or not torch.isfinite(pred).all():
                raise FloatingPointError("Nonfinite or misshaped conditional mean predictions")
            err = pred - target
            per_mask.append(
                {
                    "observed": ";".join(str(i) for i in mask_gpu.nonzero().flatten().tolist()),
                    "rmse": float(err.square().mean().sqrt()),
                    "mae": float(err.abs().mean()),
                    "effective_m": m_eff,
                }
            )
        n_points = len(gm.specs) * n_eff
        n_batches = len(gm.specs) * ((n_eff + query_batch_size - 1) // query_batch_size)
        records.append(
            {
                "group": gm.group,
                "per_mask": per_mask,
                "cond_rmse": float(np.mean([m["rmse"] for m in per_mask])),
                "cond_mae": float(np.mean([m["mae"] for m in per_mask])),
                "n_points": n_points,
                "n_batches": n_batches,
                "infer_elapsed_s": float(infer_s),
                "sampling_elapsed_s": float(samp_s),
                "infer_dynamic_bytes": int(infer_dyn),
                "sampling_dynamic_bytes": int(samp_dyn),
            }
        )
    return records


def benchmark_conditional_queries(
    bundles: Sequence[ConditionalBundle],
    real_data: RealData,
    times: Sequence[float],
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    *,
    n_samples: int = 0,
    kde_bank_sizes: Sequence[int] = (1_000,),
    mask_ratios: Sequence[float] = (0.25, 0.50, 0.75),
    masks_per_ratio: int = 5,
    exhaustive_mask_limit: int = 10,
    n_conditional_samples: int = 100,
    query_batch_size: int = 256,
    warmup_iters: int = 20,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    std_ddof: int = 1,
    physical_times: Sequence[float] | None = None,
    time_indices: Sequence[int] | None = None,
    release_teachers_after_sampling: bool = True,
    metadata: dict | None = None,
    bandwidth_m_mode: str = "effective",
    cv_max_points: int = 2000,
    bank_rollout_mode: str = "auto",
) -> dict[str, list[dict]]:
    """Run E2.2 and return `raw`, `per_seed`, `by_ratio`, `by_time`, `summary_detailed`, `table` rows."""
    if not bundles or not times or not seeds:
        raise ValueError("bundles, times and seeds must be nonempty")
    if (
        len(kde_bank_sizes) != 1
        or type(kde_bank_sizes[0]) is not int
        or kde_bank_sizes[0] != 1000
    ):
        raise ValueError("E2.2 kde_bank_sizes must contain only 1000")
    if bandwidth_m_mode not in BANDWIDTH_M_MODES:
        raise ValueError(f"bandwidth_m_mode must be one of {BANDWIDTH_M_MODES}")
    if bank_rollout_mode not in BANK_ROLLOUT_MODES:
        raise ValueError(f"bank_rollout_mode must be one of {BANK_ROLLOUT_MODES}")
    for name, value in (
        ("query_batch_size", query_batch_size),
        ("n_conditional_samples", n_conditional_samples),
        ("masks_per_ratio", masks_per_ratio),
        ("exhaustive_mask_limit", exhaustive_mask_limit),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(warmup_iters) is not int or warmup_iters < 0:
        raise ValueError("warmup_iters must be an integer >= 0")
    if physical_times is not None and len(physical_times) != len(times):
        raise ValueError("physical_times must match times length")
    if time_indices is not None and len(time_indices) != len(times):
        raise ValueError("time_indices must match times length")

    target = torch.device(device)
    is_cuda = target.type == "cuda"
    bank_sizes = sorted(int(m) for m in kde_bank_sizes)
    ref_bank = bank_sizes[-1]
    seed_list = [int(s) for s in seeds]
    extra = dict(metadata or {})
    t_models = [float(t) for t in times]
    t_phys = [float(p) for p in physical_times] if physical_times is not None else list(t_models)
    t_idx = [int(i) for i in time_indices] if time_indices is not None else list(range(len(times)))

    # 1. Held-out real observations (all N points when n_samples == 0).
    real_cache: dict[tuple[int, int], torch.Tensor] = {}
    dim = None
    for pos, t in enumerate(t_models):
        for seed in seed_list:
            x_real = _as_clean_2d_cpu(
                real_data.get_samples(t, int(n_samples), seed), dtype, f"X_real(t={t}, seed={seed})"
            )
            if dim is None:
                dim = int(x_real.shape[1])
            elif x_real.shape[1] != dim:
                raise ValueError("Inconsistent state dimension in X_real")
            real_cache[(pos, seed)] = x_real
    assert dim is not None
    if dim < 2:
        raise ValueError("E2.2 conditional queries need D >= 2")

    # 2. |O|-deduplicated mask groups per seed (exhaustive groups are seed independent).
    groups_by_seed = {
        seed: build_mask_groups(
            dim,
            mask_ratios,
            seed=seed,
            masks_per_group=masks_per_ratio,
            exhaustive_limit=exhaustive_mask_limit,
        )
        for seed in seed_list
    }

    group_rows: list[dict] = []  # one row per (method, time, seed, |O| group)
    setup_rows: dict[tuple[str, int, int], dict] = {}  # (method, pos, seed) -> setup stats
    method_order: list[tuple[str, str, str, int]] = []  # (backbone, method, kind, bank size)
    bundle_rollout_mode: dict[str, str] = {}

    for bundle in bundles:
        _move_if_supported(bundle.student, "cpu")
    if is_cuda:
        gc.collect()
        torch.cuda.empty_cache()

    for bundle in bundles:
        backbone = bundle.backbone
        kde_names = {m: format_kde_method_name(backbone, m) for m in bank_sizes}
        student_name = format_student_method_name(backbone)
        method_order += [(backbone, kde_names[m], f"kde_{m}", m) for m in bank_sizes]
        method_order.append((backbone, student_name, "flow2pc", 0))

        effective_rollout_mode = resolve_bank_rollout_mode(
            bank_rollout_mode, len(t_models), bundle.teacher
        )
        bundle_rollout_mode[backbone] = effective_rollout_mode

        # Phase 1: separately timed & peak-VRAM measured Teacher ODE banks, stored on CPU.
        if effective_rollout_mode == "multi_time":
            bundle.teacher.sample_many(2, t_models, 2**32 - 1)  # untimed CUDA / kernel warm-up
        else:
            bundle.teacher.sample(2, t_models[0], 2**32 - 1)  # untimed CUDA / kernel warm-up
        _clear_teacher_caches(bundle.teacher)
        if is_cuda:
            gc.collect()
            torch.cuda.empty_cache()
            _sync(target)
        banks: dict[tuple[int, int, int], torch.Tensor] = {}
        bank_time: dict[tuple[int, int, int], float] = {}
        bank_vram_gb: dict[tuple[int, int, int], float] = {}
        bank_unique: dict[tuple[int, int, int], int] = {}
        if effective_rollout_mode == "multi_time":
            for seed in seed_list:
                for m_size in bank_sizes:
                    _sync(target)
                    if is_cuda:
                        torch.cuda.reset_peak_memory_stats(target)
                    tic = time.perf_counter()
                    banks_list = bundle.teacher.sample_many(m_size, t_models, seed)
                    _sync(target)
                    rollout_s = time.perf_counter() - tic
                    ode_peak_gb = (
                        float(torch.cuda.max_memory_allocated(target)) / GIB if is_cuda else 0.0
                    )
                    if len(banks_list) != len(t_models):
                        raise ValueError(
                            f"Teacher {backbone}.sample_many returned {len(banks_list)} banks, "
                            f"expected {len(t_models)}"
                        )
                    share_s = rollout_s / float(len(t_models))
                    for pos, bank in enumerate(banks_list):
                        clean = _as_clean_2d_cpu(
                            bank, dtype, f"{backbone}.sample_many(M={m_size}, t={t_models[pos]}, seed={seed})"
                        )
                        if clean.shape != (m_size, dim):
                            raise ValueError(f"Teacher bank shape {tuple(clean.shape)} != {(m_size, dim)}")
                        banks[(pos, seed, m_size)] = clean
                        bank_time[(pos, seed, m_size)] = share_s
                        bank_vram_gb[(pos, seed, m_size)] = ode_peak_gb
                        bank_unique[(pos, seed, m_size)] = count_unique_rows(clean)
                    del banks_list
        else:
            for pos, t in enumerate(t_models):
                for seed in seed_list:
                    for m_size in bank_sizes:
                        _sync(target)
                        if is_cuda:
                            torch.cuda.reset_peak_memory_stats(target)
                        tic = time.perf_counter()
                        bank = bundle.teacher.sample(m_size, t, seed)
                        _sync(target)
                        bank_time[(pos, seed, m_size)] = time.perf_counter() - tic
                        bank_vram_gb[(pos, seed, m_size)] = (
                            float(torch.cuda.max_memory_allocated(target)) / GIB if is_cuda else 0.0
                        )
                        clean = _as_clean_2d_cpu(bank, dtype, f"{backbone}.sample(M={m_size}, t={t}, seed={seed})")
                        del bank
                        if clean.shape != (m_size, dim):
                            raise ValueError(f"Teacher bank shape {tuple(clean.shape)} != {(m_size, dim)}")
                        banks[(pos, seed, m_size)] = clean
                        bank_unique[(pos, seed, m_size)] = count_unique_rows(clean)
        if release_teachers_after_sampling:
            _release_teacher_gpu(bundle.teacher, is_cuda)

        # Phase 2A: conditional KDE with one resident bank at a time.
        for m_size in bank_sizes:
            name = kde_names[m_size]
            for pos, t in enumerate(t_models):
                for seed in seed_list:
                    bank_gpu = banks[(pos, seed, m_size)].to(device=target, dtype=dtype)
                    n_unique = bank_unique[(pos, seed, m_size)]
                    x_gpu = real_cache[(pos, seed)].to(device=target, dtype=dtype)
                    base_m = effective_bank_count(bandwidth_m_mode, bank_size=m_size, n_unique=n_unique)
                    _sync(target)
                    tic = time.perf_counter()
                    groups = []
                    for group in groups_by_seed[seed]:
                        specs = []
                        for observed in group.masks:
                            mask_gpu = mask_tensor(dim, observed).to(target)
                            m_eff = base_m
                            if m_eff is None:
                                m_eff, _ = cv_effective_count(
                                    bank_gpu, mask_gpu, max_points=cv_max_points, seed=seed
                                )
                            specs.append((mask_gpu, float(m_eff)))
                        groups.append(_GroupMasks(group, specs))
                    _sync(target)
                    bw_time = time.perf_counter() - tic if bandwidth_m_mode == "cv" else 0.0
                    records = _benchmark_method_at_time(
                        mean_fn=lambda xb, spec, _b=bank_gpu: kde_conditional_mean(xb, _b, spec[0], spec[1]),
                        sample_fn=lambda xb, spec, g, _b=bank_gpu: kde_conditional_sample(
                            xb, _b, spec[0], spec[1], n_conditional_samples, g
                        ),
                        x_real_cpu=real_cache[(pos, seed)],
                        x_real_gpu=x_gpu,
                        groups=groups,
                        query_batch_size=query_batch_size,
                        warmup_iters=warmup_iters,
                        n_cond_samples=n_conditional_samples,
                        device=target,
                        task1_inference_mode=True,
                        generator_seed=lambda gp, _s=seed, _p=pos, _m=m_size: _derived_seed(_s, _p, gp + 1, _m, 2203),
                    )
                    bank_setup = bank_time[(pos, seed, m_size)]
                    setup_rows[(name, pos, seed)] = {
                        "bank_setup_time_s": bank_setup,
                        "bandwidth_selection_time_s": bw_time,
                        "setup_time_s": bank_setup + bw_time,
                        "static_bytes": int(bank_gpu.numel() * bank_gpu.element_size()),
                        "ode_bank_peak_vram_gb": float(bank_vram_gb[(pos, seed, m_size)]),
                        "n_unique_bank": n_unique,
                    }
                    for rec in records:
                        group_rows.append(
                            {"backbone": backbone, "method": name, "kind": f"kde_{m_size}", "bank_size": m_size,
                             "pos": pos, "seed": seed, **rec}
                        )
                    del bank_gpu, x_gpu, groups
                    if is_cuda:
                        gc.collect()
                        torch.cuda.empty_cache()
        del banks

        # Phase 2B: Flow2PC; keep frozen circuit resident on device in matching `dtype` (symmetric
        # with KDE, whose H2D bank transfer is outside the timer) and time per-t `prepare(t)`.
        student = bundle.student
        original_dtype = getattr(student, "dtype", None)
        _move_student(student, target, dtype)  # untimed move & kernel warm-up
        student.prepare(t_models[0])
        try:
            for pos, t in enumerate(t_models):
                for seed in seed_list:
                    if hasattr(student, "clear_cache"):
                        student.clear_cache()
                    _sync(target)
                    tic = time.perf_counter()
                    student.prepare(t)
                    _sync(target)
                    setup_s = time.perf_counter() - tic
                    x_gpu = real_cache[(pos, seed)].to(device=target, dtype=dtype)
                    groups = [
                        _GroupMasks(g, [(mask_tensor(dim, o).to(target), None) for o in g.masks])
                        for g in groups_by_seed[seed]
                    ]
                    records = _benchmark_method_at_time(
                        mean_fn=lambda xb, spec, _t=t: student.conditional_mean(xb, spec[0], _t),
                        sample_fn=lambda xb, spec, g, _t=t: student.conditional_sample(
                            xb, spec[0], _t, n_conditional_samples, g
                        ),
                        x_real_cpu=real_cache[(pos, seed)],
                        x_real_gpu=x_gpu,
                        groups=groups,
                        query_batch_size=query_batch_size,
                        warmup_iters=warmup_iters,
                        n_cond_samples=n_conditional_samples,
                        device=target,
                        task1_inference_mode=False,  # exact responsibilities use leaf-only autograd
                        generator_seed=lambda gp, _s=seed, _p=pos: _derived_seed(_s, _p, gp + 1, 0, 2203),
                    )
                    setup_rows[(student_name, pos, seed)] = {
                        "bank_setup_time_s": 0.0,
                        "bandwidth_selection_time_s": 0.0,
                        "setup_time_s": setup_s,
                        "static_bytes": int(student.static_bytes()),
                        "ode_bank_peak_vram_gb": 0.0,
                        "n_unique_bank": None,
                    }
                    for rec in records:
                        group_rows.append(
                            {"backbone": backbone, "method": student_name, "kind": "flow2pc", "bank_size": 0,
                             "pos": pos, "seed": seed, **rec}
                        )
                    del x_gpu, groups
        finally:
            _move_student(student, "cpu", original_dtype)
            if is_cuda:
                gc.collect()
                torch.cuda.empty_cache()

    return _aggregate(
        group_rows,
        setup_rows,
        method_order,
        bundle_rollout_mode=bundle_rollout_mode,
        seed_list=seed_list,
        n_times=len(t_models),
        t_models=t_models,
        t_phys=t_phys,
        t_idx=t_idx,
        dim=dim,
        ref_bank=ref_bank,
        std_ddof=std_ddof,
        extra=extra,
        settings={
            "query_batch_size": int(query_batch_size),
            "warmup_iters": int(warmup_iters),
            "n_conditional_samples": int(n_conditional_samples),
            "masks_per_ratio": int(masks_per_ratio),
            "exhaustive_mask_limit": int(exhaustive_mask_limit),
            "bandwidth_m_mode": bandwidth_m_mode,
        },
    )


def _ms_per_point(rows: Sequence[dict], key: str) -> float:
    return 1000.0 * float(sum(r[key] for r in rows)) / float(sum(r["n_points"] for r in rows))


def _aggregate(
    group_rows,
    setup_rows,
    method_order,
    *,
    bundle_rollout_mode,
    seed_list,
    n_times,
    t_models,
    t_phys,
    t_idx,
    dim,
    ref_bank,
    std_ddof,
    extra,
    settings,
) -> dict[str, list[dict]]:
    def rows_for(method, seed=None, pos=None, obs_dim=None):
        return [
            r
            for r in group_rows
            if r["method"] == method
            and (seed is None or r["seed"] == seed)
            and (pos is None or r["pos"] == pos)
            and (obs_dim is None or r["group"].obs_dim == obs_dim)
        ]

    def m_eff_of(rows):
        values = [m["effective_m"] for r in rows for m in r["per_mask"] if m["effective_m"] is not None]
        return float(np.mean(values)) if values else None

    ref_name = {b: format_kde_method_name(b, ref_bank) for b, *_ in method_order}

    # Raw per-mask records.
    raw: list[dict] = []
    for r in group_rows:
        g = r["group"]
        for m in r["per_mask"]:
            raw.append(
                {
                    **extra,
                    "backbone": r["backbone"],
                    "method": r["method"],
                    "method_kind": r["kind"],
                    "bank_size": r["bank_size"],
                    "time_index": t_idx[r["pos"]],
                    "model_time": t_models[r["pos"]],
                    "physical_time": t_phys[r["pos"]],
                    "seed": r["seed"],
                    "state_dim": dim,
                    "obs_dim": g.obs_dim,
                    "hidden_dim": g.hidden_dim,
                    "mask_ratios": g.ratio_label,
                    "mask_selection": g.selection,
                    "observed_coords": m["observed"],
                    "cond_rmse": m["rmse"],
                    "cond_mae": m["mae"],
                    "effective_m": m["effective_m"],
                    "n_unique_bank": setup_rows[(r["method"], r["pos"], r["seed"])]["n_unique_bank"],
                }
            )

    # Per (method, seed).
    per_seed: list[dict] = []
    for backbone, method, kind, bank_size in method_order:
        for seed in seed_list:
            rows = rows_for(method, seed=seed)
            per_time_rmse, per_time_mae, per_time_loop, setups, peaks, infer_peaks, samp_peaks = [], [], [], [], [], [], []
            for pos in range(n_times):
                rt = [r for r in rows if r["pos"] == pos]
                per_time_rmse.append(float(np.mean([r["cond_rmse"] for r in rt])))  # equal weight per |O|
                per_time_mae.append(float(np.mean([r["cond_mae"] for r in rt])))
                per_time_loop.append(float(sum(r["infer_elapsed_s"] for r in rt)))
                st = setup_rows[(method, pos, seed)]
                setups.append(st)
                infer_dyn = max(r["infer_dynamic_bytes"] for r in rt)
                samp_dyn = max(r["sampling_dynamic_bytes"] for r in rt)
                infer_peaks.append(st["static_bytes"] + infer_dyn)
                samp_peaks.append(st["static_bytes"] + samp_dyn)
                peaks.append(st["static_bytes"] + max(infer_dyn, samp_dyn))
            setup_s = float(np.mean([s["setup_time_s"] for s in setups]))
            loop_s = float(np.mean(per_time_loop))
            total_points = int(sum(r["n_points"] for r in rows))
            total_setup_s = float(sum(s["setup_time_s"] for s in setups))
            total_infer_s = float(sum(r["infer_elapsed_s"] for r in rows))
            cold_infer_ms = 1000.0 * (total_setup_s + total_infer_s) / float(total_points)
            query_peak_vram_gb = max(peaks) / GIB
            ode_bank_peak_vram_gb = float(max(s["ode_bank_peak_vram_gb"] for s in setups))
            cold_vram_gb = float(max(ode_bank_peak_vram_gb, query_peak_vram_gb))
            uniq = [s["n_unique_bank"] for s in setups if s["n_unique_bank"] is not None]
            per_seed.append(
                {
                    **extra,
                    "backbone": backbone,
                    "method": method,
                    "method_kind": kind,
                    "bank_size": bank_size,
                    "seed": seed,
                    "state_dim": dim,
                    "n_times": n_times,
                    "n_obs_groups": len({r["group"].obs_dim for r in rows}),
                    "n_points_queried": total_points,
                    "cond_rmse": float(np.mean(per_time_rmse)),
                    "cond_mae": float(np.mean(per_time_mae)),
                    "infer_latency_ms": _ms_per_point(rows, "infer_elapsed_s"),
                    "cold_infer_latency_ms": cold_infer_ms,
                    "sampling_time_ms": _ms_per_point(rows, "sampling_elapsed_s"),
                    "bank_setup_time_s": float(np.mean([s["bank_setup_time_s"] for s in setups])),
                    "bandwidth_selection_time_s": float(np.mean([s["bandwidth_selection_time_s"] for s in setups])),
                    "setup_time_s": setup_s,
                    "bank_rollout_mode": bundle_rollout_mode[backbone],
                    "query_loop_time_s": loop_s,
                    "cold_total_time_s": setup_s + loop_s,
                    "static_bytes": int(max(s["static_bytes"] for s in setups)),
                    "infer_peak_vram_gb": max(infer_peaks) / GIB,
                    "sampling_peak_vram_gb": max(samp_peaks) / GIB,
                    "peak_vram_gb": query_peak_vram_gb,
                    "ode_bank_peak_vram_gb": ode_bank_peak_vram_gb,
                    "cold_vram_gb": cold_vram_gb,
                    "n_unique_bank": float(np.mean(uniq)) if uniq else None,
                    "effective_m": m_eff_of(rows),
                    **settings,
                }
            )
    ref_lookup = {(r["backbone"], r["seed"]): r for r in per_seed if r["method"] == ref_name[r["backbone"]]}
    for row in per_seed:
        ref = ref_lookup[(row["backbone"], row["seed"])]
        row["infer_speedup"] = ref["infer_latency_ms"] / row["infer_latency_ms"] if row["infer_latency_ms"] > 0 else None
        row["cold_infer_speedup"] = (
            ref["cold_infer_latency_ms"] / row["cold_infer_latency_ms"]
            if row["cold_infer_latency_ms"] > 0
            else None
        )
        row["sampling_speedup"] = (
            ref["sampling_time_ms"] / row["sampling_time_ms"] if row["sampling_time_ms"] > 0 else None
        )

    # By distinct |O| group.
    by_ratio: list[dict] = []
    obs_dims = sorted({r["group"].obs_dim for r in group_rows})
    for obs_dim in obs_dims:
        for backbone, method, kind, bank_size in method_order:
            vals: dict[str, list] = {
                k: [] for k in ("rmse", "mae", "lat", "spd", "samp", "sspd", "vram", "ode_vram", "cold_vram")
            }
            uniq, meff, n_masks, groups_seen = [], [], [], []
            for seed in seed_list:
                rows = rows_for(method, seed=seed, obs_dim=obs_dim)
                ref_rows = rows_for(ref_name[backbone], seed=seed, obs_dim=obs_dim)
                if not rows:
                    continue
                groups_seen.append(rows[0]["group"])
                n_masks.append(len(rows[0]["per_mask"]))
                vals["rmse"].append(float(np.mean([r["cond_rmse"] for r in rows])))  # mean over times
                vals["mae"].append(float(np.mean([r["cond_mae"] for r in rows])))
                lat = _ms_per_point(rows, "infer_elapsed_s")
                samp = _ms_per_point(rows, "sampling_elapsed_s")
                vals["lat"].append(lat)
                vals["samp"].append(samp)
                vals["spd"].append(_ms_per_point(ref_rows, "infer_elapsed_s") / lat if lat > 0 else None)
                vals["sspd"].append(_ms_per_point(ref_rows, "sampling_elapsed_s") / samp if samp > 0 else None)
                r_vram = (
                    max(
                        setup_rows[(method, r["pos"], seed)]["static_bytes"]
                        + max(r["infer_dynamic_bytes"], r["sampling_dynamic_bytes"])
                        for r in rows
                    )
                    / GIB
                )
                r_ode_vram = float(
                    max(setup_rows[(method, r["pos"], seed)]["ode_bank_peak_vram_gb"] for r in rows)
                )
                vals["vram"].append(r_vram)
                vals["ode_vram"].append(r_ode_vram)
                vals["cold_vram"].append(float(max(r_ode_vram, r_vram)))
                u = [setup_rows[(method, r["pos"], seed)]["n_unique_bank"] for r in rows]
                uniq += [v for v in u if v is not None]
                m = m_eff_of(rows)
                if m is not None:
                    meff.append(m)
            g = groups_seen[0]
            stats = {k: _mean_std(v, ddof=std_ddof) for k, v in vals.items()}
            by_ratio.append(
                {
                    **extra,
                    "backbone": backbone,
                    "method": method,
                    "obs_dim": obs_dim,
                    "hidden_dim": g.hidden_dim,
                    "mask_ratios": g.ratio_label,
                    "mask_selection": g.selection,
                    "n_subsets": g.n_subsets,
                    "n_masks": int(np.max(n_masks)),
                    "state_dim": dim,
                    "n_seeds": len(groups_seen),
                    "cond_rmse_mean": stats["rmse"][0],
                    "cond_rmse_std": stats["rmse"][1],
                    "cond_rmse_formatted": format_mean_std(*stats["rmse"], precision=4),
                    "cond_mae_mean": stats["mae"][0],
                    "cond_mae_std": stats["mae"][1],
                    "cond_mae_formatted": format_mean_std(*stats["mae"], precision=4),
                    "infer_latency_ms_mean": stats["lat"][0],
                    "infer_latency_ms_std": stats["lat"][1],
                    "infer_speedup_mean": stats["spd"][0],
                    "infer_speedup_std": stats["spd"][1],
                    "sampling_time_ms_mean": stats["samp"][0],
                    "sampling_time_ms_std": stats["samp"][1],
                    "sampling_speedup_mean": stats["sspd"][0],
                    "sampling_speedup_std": stats["sspd"][1],
                    "peak_vram_gb_mean": stats["vram"][0],
                    "peak_vram_gb_std": stats["vram"][1],
                    "ode_bank_peak_vram_gb_mean": stats["ode_vram"][0],
                    "ode_bank_peak_vram_gb_std": stats["ode_vram"][1],
                    "cold_vram_gb_mean": stats["cold_vram"][0],
                    "cold_vram_gb_std": stats["cold_vram"][1],
                    "n_unique_bank": float(np.mean(uniq)) if uniq else None,
                    "effective_m": float(np.mean(meff)) if meff else None,
                    "bandwidth_m_mode": settings["bandwidth_m_mode"] if kind != "flow2pc" else None,
                }
            )

    # Breakdown by time t in T.
    by_time: list[dict] = []
    for pos in range(n_times):
        for backbone, method, kind, bank_size in method_order:
            t_vals: dict[str, list] = {
                k: []
                for k in (
                    "rmse",
                    "mae",
                    "lat",
                    "spd",
                    "cold_lat",
                    "cold_spd",
                    "samp",
                    "sspd",
                    "bank_setup",
                    "bw_sel",
                    "setup",
                    "vram",
                    "ode_vram",
                    "cold_vram",
                )
            }
            uniq_t, meff_t = [], []
            for seed in seed_list:
                rt = rows_for(method, seed=seed, pos=pos)
                ref_rt = rows_for(ref_name[backbone], seed=seed, pos=pos)
                st = setup_rows[(method, pos, seed)]
                ref_st = setup_rows[(ref_name[backbone], pos, seed)]
                t_vals["rmse"].append(float(np.mean([r["cond_rmse"] for r in rt])))
                t_vals["mae"].append(float(np.mean([r["cond_mae"] for r in rt])))
                lat = _ms_per_point(rt, "infer_elapsed_s")
                samp = _ms_per_point(rt, "sampling_elapsed_s")
                total_pts_t = int(sum(r["n_points"] for r in rt))
                total_infer_s_t = float(sum(r["infer_elapsed_s"] for r in rt))
                cold_lat = 1000.0 * (float(st["setup_time_s"]) + total_infer_s_t) / float(total_pts_t)

                ref_lat = _ms_per_point(ref_rt, "infer_elapsed_s")
                ref_samp = _ms_per_point(ref_rt, "sampling_elapsed_s")
                ref_total_pts_t = int(sum(r["n_points"] for r in ref_rt))
                ref_total_infer_s_t = float(sum(r["infer_elapsed_s"] for r in ref_rt))
                ref_cold_lat = (
                    1000.0 * (float(ref_st["setup_time_s"]) + ref_total_infer_s_t) / float(ref_total_pts_t)
                )

                t_vals["lat"].append(lat)
                t_vals["cold_lat"].append(cold_lat)
                t_vals["samp"].append(samp)
                t_vals["spd"].append(ref_lat / lat if lat > 0.0 else None)
                t_vals["cold_spd"].append(ref_cold_lat / cold_lat if cold_lat > 0.0 else None)
                t_vals["sspd"].append(ref_samp / samp if samp > 0.0 else None)
                t_vals["bank_setup"].append(float(st["bank_setup_time_s"]))
                t_vals["bw_sel"].append(float(st["bandwidth_selection_time_s"]))
                t_vals["setup"].append(float(st["setup_time_s"]))

                infer_dyn = max(r["infer_dynamic_bytes"] for r in rt)
                samp_dyn = max(r["sampling_dynamic_bytes"] for r in rt)
                q_vram = (st["static_bytes"] + max(infer_dyn, samp_dyn)) / GIB
                ode_vram = float(st["ode_bank_peak_vram_gb"])
                t_vals["vram"].append(q_vram)
                t_vals["ode_vram"].append(ode_vram)
                t_vals["cold_vram"].append(float(max(ode_vram, q_vram)))
                if st["n_unique_bank"] is not None:
                    uniq_t.append(st["n_unique_bank"])
                m_val = m_eff_of(rt)
                if m_val is not None:
                    meff_t.append(m_val)
            stats_t = {k: _mean_std(v, ddof=std_ddof) for k, v in t_vals.items()}
            by_time.append(
                {
                    **extra,
                    "backbone": backbone,
                    "method": method,
                    "method_kind": kind,
                    "bank_size": bank_size,
                    "time_index": t_idx[pos],
                    "model_time": t_models[pos],
                    "physical_time": t_phys[pos],
                    "state_dim": dim,
                    "n_seeds": len(seed_list),
                    "bank_rollout_mode": bundle_rollout_mode[backbone],
                    "cond_rmse_mean": stats_t["rmse"][0],
                    "cond_rmse_std": stats_t["rmse"][1],
                    "cond_rmse_formatted": format_mean_std(*stats_t["rmse"], precision=4),
                    "cond_mae_mean": stats_t["mae"][0],
                    "cond_mae_std": stats_t["mae"][1],
                    "cond_mae_formatted": format_mean_std(*stats_t["mae"], precision=4),
                    "infer_latency_ms_mean": stats_t["lat"][0],
                    "infer_latency_ms_std": stats_t["lat"][1],
                    "infer_latency_ms_formatted": format_mean_std(*stats_t["lat"], precision=5),
                    "infer_speedup_mean": stats_t["spd"][0],
                    "infer_speedup_std": stats_t["spd"][1],
                    "infer_speedup_formatted": format_mean_std(*stats_t["spd"], precision=2, suffix="×"),
                    "cold_infer_latency_ms_mean": stats_t["cold_lat"][0],
                    "cold_infer_latency_ms_std": stats_t["cold_lat"][1],
                    "cold_infer_latency_ms_formatted": format_mean_std(*stats_t["cold_lat"], precision=5),
                    "cold_infer_speedup_mean": stats_t["cold_spd"][0],
                    "cold_infer_speedup_std": stats_t["cold_spd"][1],
                    "cold_infer_speedup_formatted": format_mean_std(
                        *stats_t["cold_spd"], precision=2, suffix="×"
                    ),
                    "sampling_time_ms_mean": stats_t["samp"][0],
                    "sampling_time_ms_std": stats_t["samp"][1],
                    "sampling_time_ms_formatted": format_mean_std(*stats_t["samp"], precision=5),
                    "sampling_speedup_mean": stats_t["sspd"][0],
                    "sampling_speedup_std": stats_t["sspd"][1],
                    "sampling_speedup_formatted": format_mean_std(*stats_t["sspd"], precision=2, suffix="×"),
                    "bank_setup_time_s_mean": stats_t["bank_setup"][0],
                    "bank_setup_time_s_std": stats_t["bank_setup"][1],
                    "bandwidth_selection_time_s_mean": stats_t["bw_sel"][0],
                    "bandwidth_selection_time_s_std": stats_t["bw_sel"][1],
                    "setup_time_s_mean": stats_t["setup"][0],
                    "setup_time_s_std": stats_t["setup"][1],
                    "setup_time_s_formatted": format_mean_std(*stats_t["setup"], precision=4),
                    "peak_vram_gb_mean": stats_t["vram"][0],
                    "peak_vram_gb_std": stats_t["vram"][1],
                    "peak_vram_gb_formatted": format_mean_std(*stats_t["vram"], precision=4),
                    "ode_bank_peak_vram_gb_mean": stats_t["ode_vram"][0],
                    "ode_bank_peak_vram_gb_std": stats_t["ode_vram"][1],
                    "cold_vram_gb_mean": stats_t["cold_vram"][0],
                    "cold_vram_gb_std": stats_t["cold_vram"][1],
                    "cold_vram_gb_formatted": format_mean_std(*stats_t["cold_vram"], precision=4),
                    "n_unique_bank": float(np.mean(uniq_t)) if uniq_t else None,
                    "effective_m": float(np.mean(meff_t)) if meff_t else None,
                    "bandwidth_m_mode": settings["bandwidth_m_mode"] if kind != "flow2pc" else None,
                }
            )

    # Final Table 4 (mean ± std over seeds) plus a numeric detailed summary.
    detailed: list[dict] = []
    table: list[dict] = []
    keys = (
        "cond_rmse",
        "cond_mae",
        "infer_latency_ms",
        "infer_speedup",
        "cold_infer_latency_ms",
        "cold_infer_speedup",
        "sampling_time_ms",
        "sampling_speedup",
        "bank_setup_time_s",
        "bandwidth_selection_time_s",
        "setup_time_s",
        "query_loop_time_s",
        "cold_total_time_s",
        "infer_peak_vram_gb",
        "sampling_peak_vram_gb",
        "peak_vram_gb",
        "ode_bank_peak_vram_gb",
        "cold_vram_gb",
    )
    for backbone, method, kind, bank_size in method_order:
        group = [r for r in per_seed if r["method"] == method]
        stats = {k: _mean_std([r[k] for r in group], ddof=std_ddof) for k in keys}
        uniq = [r["n_unique_bank"] for r in group if r["n_unique_bank"] is not None]
        meff = [r["effective_m"] for r in group if r["effective_m"] is not None]
        row = {**extra, "backbone": backbone, "method": method, "method_kind": kind, "bank_size": bank_size,
               "state_dim": dim, "n_seeds": len(group), "n_times": n_times}
        for k in keys:
            row[f"{k}_mean"], row[f"{k}_std"] = stats[k]
        row["static_bytes"] = int(max(r["static_bytes"] for r in group))
        row["n_unique_bank"] = float(np.mean(uniq)) if uniq else None
        row["effective_m"] = float(np.mean(meff)) if meff else None
        row["bank_rollout_mode"] = bundle_rollout_mode[backbone]
        row.update(settings)
        detailed.append(row)
        table.append(
            {
                "Method": method,
                "Cond_RMSE": format_mean_std(*stats["cond_rmse"], precision=4),
                "Cond_MAE": format_mean_std(*stats["cond_mae"], precision=4),
                "Infer_Latency_ms": format_mean_std(*stats["infer_latency_ms"], precision=5),
                "Infer_Speedup": format_mean_std(*stats["infer_speedup"], precision=2, suffix="×"),
                "Cold_Infer_Latency_ms": format_mean_std(*stats["cold_infer_latency_ms"], precision=5),
                "Cold_Infer_Speedup": format_mean_std(*stats["cold_infer_speedup"], precision=2, suffix="×"),
                "Sampling_Time_100_ms": format_mean_std(*stats["sampling_time_ms"], precision=5),
                "Sampling_Speedup": format_mean_std(*stats["sampling_speedup"], precision=2, suffix="×"),
                "Setup_Time_s": format_mean_std(*stats["setup_time_s"], precision=4),
                "Peak_VRAM_GB": format_mean_std(*stats["peak_vram_gb"], precision=4),
                "Cold_VRAM_GB": format_mean_std(*stats["cold_vram_gb"], precision=4),
            }
        )
    return {
        "raw": raw,
        "per_seed": per_seed,
        "by_ratio": by_ratio,
        "by_time": by_time,
        "summary_detailed": detailed,
        "table": table,
    }


def write_outputs(output_dir: str | Path, results: dict[str, list[dict]]) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "summary.csv", results["table"])  # Table 4
    write_csv(out / "by_ratio.csv", results["by_ratio"])
    if "by_time" in results:
        write_csv(out / "by_time.csv", results["by_time"])
    write_csv(out / "summary_detailed.csv", results["summary_detailed"])
    write_csv(out / "per_seed.csv", results["per_seed"])
    write_csv(out / "raw_records.csv", results["raw"])
    (out / "table.md").write_text(format_table4_markdown(results["table"]) + "\n")


def run_dummy_demo(
    *,
    dim: int = 8,
    n_samples: int = 512,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    times: Sequence[float] = (1.0,),
    kde_bank_sizes: Sequence[int] = (1_000,),
    mask_ratios: Sequence[float] = (0.25, 0.50, 0.75),
    masks_per_ratio: int = 5,
    exhaustive_mask_limit: int = 10,
    n_conditional_samples: int = 100,
    query_batch_size: int = 256,
    warmup_iters: int = 20,
    pc_kind: str = "hclt",
    device: str = "auto",
    bandwidth_m_mode: str = "effective",
    output_dir: str | Path | None = None,
    print_table: bool = True,
) -> dict[str, list[dict]]:
    """Synthetic end-to-end check on E2.1's time-evolving GMM (no checkpoints, no ODE)."""
    from flow2pc.experiments.e2_1.adapters import resolve_e2_1_device
    from flow2pc.experiments.e2_1.metrics import (
        GaussianMixtureRealData,
        _build_dummy_pc_student,
        _DummyGMMTeacher,
    )
    from flow2pc.experiments.e2_2.adapters import Flow2PCConditionalStudent

    resolved = resolve_e2_1_device(device, allow_cpu_fallback=True)
    real = GaussianMixtureRealData(dim=dim, num_components=8, base_seed=2026)
    bundles = []
    for backbone, m_shift, ls_shift, salt in (("MFM", 0.06, 0.03, 101), ("ALI-CFM", 0.03, 0.01, 404)):
        teacher = _DummyGMMTeacher(backbone, real, mean_shift=m_shift, log_scale_shift=ls_shift, salt=salt)
        marginal = _build_dummy_pc_student(backbone, teacher, pc_kind=pc_kind)
        student = Flow2PCConditionalStudent(backbone, marginal.pc, dim=dim)
        bundles.append(ConditionalBundle(backbone=backbone, teacher=teacher, student=student))
    results = benchmark_conditional_queries(
        bundles,
        real,
        times,
        seeds=seeds,
        n_samples=n_samples,
        kde_bank_sizes=kde_bank_sizes,
        mask_ratios=mask_ratios,
        masks_per_ratio=masks_per_ratio,
        exhaustive_mask_limit=exhaustive_mask_limit,
        n_conditional_samples=n_conditional_samples,
        query_batch_size=query_batch_size,
        warmup_iters=warmup_iters,
        device=resolved,
        bandwidth_m_mode=bandwidth_m_mode,
        metadata={"experiment": "e2_2", "dataset": f"dummy_gmm_{dim}d", "dummy_pc": pc_kind, "device": resolved},
    )
    if print_table:
        print(f"\n=== E2.2 dummy ({dim}D GMM, pc={pc_kind}, device={resolved}) ===")
        print(format_table4_markdown(results["table"]), flush=True)
    if output_dir is not None:
        write_outputs(output_dir, results)
    return results


__all__ = [
    "TABLE4_COLUMNS",
    "ConditionalBundle",
    "ConditionalStudent",
    "RealData",
    "Teacher",
    "benchmark_conditional_queries",
    "format_kde_method_name",
    "format_student_method_name",
    "format_table4_markdown",
    "run_dummy_demo",
    "write_outputs",
]
