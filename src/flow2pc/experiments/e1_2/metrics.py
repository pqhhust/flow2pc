"""E1.2 metrics (Global Rel-L2 Velocity, Trajectory RMSE, Endpoint RMSE), RK4 solver, and dummy demo.

Evaluates continuous-time dynamics preservation for `Teacher → Flow2PC` pairs using a
minimal `velocity(x, t) -> (N, D)` interface and a shared fixed classical RK4 integrator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, Sequence, runtime_checkable

import numpy as np
import torch

from flow2pc.experiments.io import write_csv

EM_DASH = "—"
TABLE_COLUMNS = (
    "Source → Reconfiguration",
    "Rel-L2 Velocity ↓",
    "Trajectory RMSE ↓",
    "Endpoint RMSE ↓",
)


@runtime_checkable
class VelocityField(Protocol):
    """Minimal velocity interface for E1.2 Teachers and Flow2PC Students."""

    def velocity(self, x: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
        """Evaluate velocity field v(x, t) of shape [N, D] at state `x` [N, D] and scalar time `t`."""
        ...


VelocityCallable = VelocityField | Callable[[torch.Tensor, float | torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class VelocityPair:
    """A matched (Teacher, Student) pair evaluated under E1.2."""

    name: str
    teacher: VelocityCallable
    student: VelocityCallable


def _call_velocity(
    field: VelocityCallable,
    x: torch.Tensor,
    t: float,
    *,
    batch_size: int | None = None,
) -> torch.Tensor:
    fn = field.velocity if isinstance(field, VelocityField) else field
    if batch_size is None or batch_size >= len(x):
        out = fn(x, float(t))
        if not torch.is_tensor(out):
            out = torch.as_tensor(out, dtype=x.dtype, device=x.device)
        if out.shape != x.shape:
            raise ValueError(f"Velocity output shape {tuple(out.shape)} != input shape {tuple(x.shape)}")
        if not torch.isfinite(out).all():
            raise FloatingPointError(f"Nonfinite velocity at t={float(t)}")
        return out

    chunks = []
    for start in range(0, len(x), int(batch_size)):
        x_chunk = x[start : start + int(batch_size)]
        v_chunk = fn(x_chunk, float(t))
        if not torch.is_tensor(v_chunk):
            v_chunk = torch.as_tensor(v_chunk, dtype=x_chunk.dtype, device=x_chunk.device)
        if v_chunk.shape != x_chunk.shape:
            raise ValueError(
                f"Velocity output shape {tuple(v_chunk.shape)} != input shape {tuple(x_chunk.shape)}"
            )
        if not torch.isfinite(v_chunk).all():
            raise FloatingPointError(f"Nonfinite velocity at t={float(t)}")
        chunks.append(v_chunk)
    return torch.cat(chunks, dim=0)


def _as_2d_tensor(values: torch.Tensor | np.ndarray, label: str) -> torch.Tensor:
    tensor = values if torch.is_tensor(values) else torch.as_tensor(values, dtype=torch.float64)
    if tensor.ndim == 1:
        tensor = tensor[:, None]
    if tensor.ndim != 2 or len(tensor) == 0 or tensor.shape[1] == 0:
        raise ValueError(f"{label} must be a nonempty 2D tensor [N, D], got shape {tuple(tensor.shape)}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{label} contains nonfinite values")
    return tensor


def rk4_integrate(
    velocity_fn: VelocityCallable,
    x0: torch.Tensor | np.ndarray,
    times: torch.Tensor | Sequence[float],
    *,
    batch_size: int | None = None,
) -> torch.Tensor:
    """Classical 4th-order Runge-Kutta integrator on a shared fixed time grid.

    Uses `torch.no_grad()` (never `torch.inference_mode()`) so Flow2PC students whose
    `velocity(x, t)` internally calls `torch.autograd.grad` inside `enable_grad()` work.

    Returns:
        Trajectory tensor of shape `(len(times), N, D)` on the same device/dtype as `x0`.
    """
    state = _as_2d_tensor(x0, "x0").clone()
    time_grid = (
        times.detach().cpu().to(dtype=torch.float64).tolist()
        if torch.is_tensor(times)
        else [float(t) for t in times]
    )
    if len(time_grid) < 2:
        raise ValueError("times must contain at least 2 time points")
    if any(not math.isfinite(t) for t in time_grid):
        raise ValueError("times contains nonfinite values")
    if any(time_grid[i + 1] < time_grid[i] for i in range(len(time_grid) - 1)):
        raise ValueError("times must be non-decreasing")

    states = [state.clone()]
    with torch.no_grad():
        for idx in range(len(time_grid) - 1):
            t0 = time_grid[idx]
            dt = time_grid[idx + 1] - t0
            if dt == 0.0:
                states.append(state.clone())
                continue
            k1 = _call_velocity(velocity_fn, state, t0, batch_size=batch_size).to(
                device=state.device, dtype=state.dtype
            )
            k2 = _call_velocity(
                velocity_fn, state + 0.5 * dt * k1, t0 + 0.5 * dt, batch_size=batch_size
            ).to(device=state.device, dtype=state.dtype)
            k3 = _call_velocity(
                velocity_fn, state + 0.5 * dt * k2, t0 + 0.5 * dt, batch_size=batch_size
            ).to(device=state.device, dtype=state.dtype)
            k4 = _call_velocity(
                velocity_fn, state + dt * k3, t0 + dt, batch_size=batch_size
            ).to(device=state.device, dtype=state.dtype)
            state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not torch.isfinite(state).all():
                raise FloatingPointError(f"Nonfinite RK4 trajectory state at step {idx + 1} (t={t0 + dt})")
            states.append(state.clone())
    return torch.stack(states, dim=0)


def _to_float64_array(values: torch.Tensor | np.ndarray, label: str) -> np.ndarray:
    array = (
        values.detach().cpu().to(dtype=torch.float64).numpy()
        if torch.is_tensor(values)
        else np.asarray(values, dtype=np.float64)
    )
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError(f"{label} must be nonempty and finite")
    return array


def compute_rel_l2_velocity(
    v_pc: torch.Tensor | np.ndarray,
    v_src: torch.Tensor | np.ndarray,
) -> float:
    """Global Relative-L2 Velocity error: ||v_pc - v_src||_F / ||v_src||_F."""
    pc = _to_float64_array(v_pc, "v_pc")
    src = _to_float64_array(v_src, "v_src")
    if pc.shape != src.shape:
        raise ValueError(f"Velocity shape mismatch: {pc.shape} vs {src.shape}")
    denom = float(np.sqrt(np.sum(np.square(src))))
    if denom <= 0.0:
        raise ValueError("Teacher velocity has zero global L2 norm; Rel-L2 is undefined")
    numer = float(np.sqrt(np.sum(np.square(pc - src))))
    return numer / denom


def compute_trajectory_rmse(
    traj_pc: torch.Tensor | np.ndarray,
    traj_src: torch.Tensor | np.ndarray,
) -> float:
    """Trajectory RMSE over all non-initial steps t_1 .. t_K (excludes t_0)."""
    pc = _to_float64_array(traj_pc, "traj_pc")
    src = _to_float64_array(traj_src, "traj_src")
    if pc.shape != src.shape or pc.ndim != 3 or pc.shape[0] < 2:
        raise ValueError(
            f"Trajectories must have identical 3D shape (K+1, N, D) with K >= 1, got {pc.shape} vs {src.shape}"
        )
    diff = pc[1:] - src[1:]
    return float(np.sqrt(np.mean(np.square(diff))))


def compute_endpoint_rmse(
    x_pc: torch.Tensor | np.ndarray,
    x_src: torch.Tensor | np.ndarray,
) -> float:
    """Endpoint RMSE at a single time slice (N, D)."""
    pc = _to_float64_array(x_pc, "x_pc")
    src = _to_float64_array(x_src, "x_src")
    if pc.shape != src.shape or pc.ndim != 2:
        raise ValueError(f"Endpoint states must have identical 2D shape (N, D), got {pc.shape} vs {src.shape}")
    return float(np.sqrt(np.mean(np.square(pc - src))))


def _build_integration_grid(
    t_start: float,
    t_end: float,
    rk4_steps: int,
    marginal_times: Sequence[float] | None = None,
    *,
    tol: float = 1e-10,
) -> tuple[list[float], list[int], list[float], list[int] | None]:
    """Construct the shared RK4 grid merging uniform steps and optional marginal times."""
    if rk4_steps < 1:
        raise ValueError("rk4_steps must be >= 1")
    if t_start >= t_end:
        raise ValueError("t_start must be strictly less than t_end")

    uniform = np.linspace(float(t_start), float(t_end), int(rk4_steps) + 1, dtype=np.float64).tolist()
    if marginal_times is None:
        return uniform, list(range(len(uniform))), uniform, None

    clean_marginals: list[float] = []
    for raw_t in marginal_times:
        t = float(raw_t)
        if t < t_start - 1e-9 or t > t_end + 1e-9:
            raise ValueError(f"Marginal time {t} lies outside [{t_start}, {t_end}]")
        clean_marginals.append(min(max(t, float(t_start)), float(t_end)))

    merged_raw = sorted(uniform + clean_marginals)
    grid: list[float] = []
    for t in merged_raw:
        if not grid or abs(t - grid[-1]) > tol:
            grid.append(t)

    def _locate(targets: Sequence[float]) -> list[int]:
        indices = []
        for target in targets:
            best_idx = min(range(len(grid)), key=lambda i: abs(grid[i] - target))
            if abs(grid[best_idx] - target) > 1e-8:
                raise RuntimeError(f"Failed to align time {target} on merged RK4 grid")
            indices.append(best_idx)
        return indices

    return grid, _locate(uniform), uniform, _locate(clean_marginals)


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


def evaluate_pairs(
    pairs: Sequence[VelocityPair],
    x0_sampler: Callable[[int, int], torch.Tensor],
    *,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    n_samples: int = 1000,
    rk4_steps: int = 100,
    t_start: float = 0.0,
    t_end: float = 1.0,
    marginal_times: Sequence[float] | None = None,
    marginal_physical_times: Sequence[float] | None = None,
    marginal_time_indices: Sequence[int] | None = None,
    endpoint_mode: str = "final",
    batch_size: int | None = None,
    std_ddof: int = 1,
    coordinate_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    velocity_scale: torch.Tensor | Sequence[float] | None = None,
    metadata: dict | None = None,
) -> dict[str, list[dict]]:
    """Run E1.2 Continuous-Time & Dynamics Preservation over pairs and seeds.

    For each seed, draws one shared held-out initial condition batch `X_0` [N, D]:
      1. Integrates teacher `v_src` with fixed RK4 -> `X_src[0:K]`.
      2. Evaluates `v_src` and `v_pc` at the exact same states `X_src[t_k]` -> `Rel-L2 Velocity`.
      3. Integrates student `v_pc` from the same `X_0` -> `X_pc[0:K]` -> `Trajectory RMSE` & `Endpoint RMSE`.
    """
    if not pairs:
        raise ValueError("pairs must be nonempty")
    if not seeds:
        raise ValueError("seeds must be nonempty")
    if endpoint_mode not in ("final", "marginals"):
        raise ValueError("endpoint_mode must be 'final' or 'marginals'")
    if endpoint_mode == "marginals" and not marginal_times:
        raise ValueError("endpoint_mode='marginals' requires non-empty marginal_times")
    if marginal_times is not None:
        if marginal_physical_times is not None and len(marginal_physical_times) != len(marginal_times):
            raise ValueError("marginal_physical_times must match marginal_times length")
        if marginal_time_indices is not None and len(marginal_time_indices) != len(marginal_times):
            raise ValueError("marginal_time_indices must match marginal_times length")

    grid, uniform_indices, uniform_times, marginal_indices = _build_integration_grid(
        t_start, t_end, rk4_steps, marginal_times
    )
    v_scale_tensor = (
        torch.as_tensor(velocity_scale, dtype=torch.float64).reshape(1, 1, -1)
        if velocity_scale is not None
        else None
    )
    extra = dict(metadata or {})

    per_seed_rows: list[dict] = []
    per_seed_marginal_rows: list[dict] = []

    for seed in seeds:
        seed_int = int(seed)
        x0 = _as_2d_tensor(x0_sampler(int(n_samples), seed_int), "x0")
        n_eff, state_dim = int(x0.shape[0]), int(x0.shape[1])

        for pair in pairs:
            # 1. Teacher reference trajectory under fixed RK4
            traj_src_full = rk4_integrate(pair.teacher, x0, grid, batch_size=batch_size)
            traj_src_uniform = traj_src_full[uniform_indices]

            # 2. Evaluate both velocity fields on the exact same teacher trajectory states
            v_src_steps = []
            v_pc_steps = []
            with torch.no_grad():
                for k, t_k in enumerate(uniform_times):
                    x_k = traj_src_uniform[k]
                    v_src_steps.append(
                        _call_velocity(pair.teacher, x_k, t_k, batch_size=batch_size)
                        .detach()
                        .cpu()
                        .to(dtype=torch.float64)
                    )
                    v_pc_steps.append(
                        _call_velocity(pair.student, x_k, t_k, batch_size=batch_size)
                        .detach()
                        .cpu()
                        .to(dtype=torch.float64)
                    )
            v_src_all = torch.stack(v_src_steps, dim=0)
            v_pc_all = torch.stack(v_pc_steps, dim=0)
            if v_scale_tensor is not None:
                v_src_all = v_src_all * v_scale_tensor
                v_pc_all = v_pc_all * v_scale_tensor
            rel_l2 = compute_rel_l2_velocity(v_pc_all, v_src_all)

            # 3. Student trajectory from the exact same X_0 under the same fixed RK4
            traj_pc_full = rk4_integrate(pair.student, x0, grid, batch_size=batch_size)

            if coordinate_transform is not None:
                traj_src_eval = coordinate_transform(traj_src_full)
                traj_pc_eval = coordinate_transform(traj_pc_full)
            else:
                traj_src_eval = traj_src_full.detach().cpu().to(dtype=torch.float64)
                traj_pc_eval = traj_pc_full.detach().cpu().to(dtype=torch.float64)

            traj_src_u_eval = traj_src_eval[uniform_indices]
            traj_pc_u_eval = traj_pc_eval[uniform_indices]
            traj_rmse = compute_trajectory_rmse(traj_pc_u_eval, traj_src_u_eval)
            endpoint_rmse = compute_endpoint_rmse(traj_pc_u_eval[-1], traj_src_u_eval[-1])

            marginal_rmse_mean: float | None = None
            if marginal_indices is not None and marginal_times is not None:
                m_rmses = []
                for pos, m_idx in enumerate(marginal_indices):
                    m_rmse = compute_endpoint_rmse(traj_pc_eval[m_idx], traj_src_eval[m_idx])
                    m_rmses.append(m_rmse)
                    t_mod = float(marginal_times[pos])
                    t_phys = (
                        float(marginal_physical_times[pos])
                        if marginal_physical_times is not None
                        else t_mod
                    )
                    t_index = (
                        int(marginal_time_indices[pos])
                        if marginal_time_indices is not None
                        else pos
                    )
                    per_seed_marginal_rows.append(
                        {
                            **extra,
                            "pair": pair.name,
                            "time_index": t_index,
                            "model_time": t_mod,
                            "physical_time": t_phys,
                            "seed": seed_int,
                            "n_samples": n_eff,
                            "state_dim": state_dim,
                            "marginal_rmse": m_rmse,
                        }
                    )
                marginal_rmse_mean = float(np.mean(m_rmses))

            per_seed_rows.append(
                {
                    **extra,
                    "pair": pair.name,
                    "seed": seed_int,
                    "n_requested": int(n_samples),
                    "n_samples": n_eff,
                    "state_dim": state_dim,
                    "rk4_steps": int(rk4_steps),
                    "t_start": float(t_start),
                    "t_end": float(t_end),
                    "rel_l2_velocity": rel_l2,
                    "trajectory_rmse": traj_rmse,
                    "endpoint_rmse": endpoint_rmse,
                    "marginal_rmse_mean": marginal_rmse_mean,
                }
            )

    pair_order = [p.name for p in pairs]
    by_time_rows: list[dict] = []
    if marginal_times is not None:
        for pos, raw_t in enumerate(marginal_times):
            t_mod = float(raw_t)
            t_phys = (
                float(marginal_physical_times[pos])
                if marginal_physical_times is not None
                else t_mod
            )
            t_index = int(marginal_time_indices[pos]) if marginal_time_indices is not None else pos
            for name in pair_order:
                group = [
                    r
                    for r in per_seed_marginal_rows
                    if r["pair"] == name and r["time_index"] == t_index
                ]
                m_mean, m_std = _mean_std([r["marginal_rmse"] for r in group], ddof=std_ddof)
                by_time_rows.append(
                    {
                        **extra,
                        "pair": name,
                        "time_index": t_index,
                        "model_time": t_mod,
                        "physical_time": t_phys,
                        "n_seeds": len(group),
                        "n_samples": group[0]["n_samples"],
                        "marginal_rmse_mean": m_mean,
                        "marginal_rmse_std": m_std,
                        "marginal_rmse_formatted": format_mean_std(m_mean, m_std),
                    }
                )

    summary_rows: list[dict] = []
    table_rows: list[dict] = []
    for name in pair_order:
        group = [r for r in per_seed_rows if r["pair"] == name]
        rel_m, rel_s = _mean_std([r["rel_l2_velocity"] for r in group], ddof=std_ddof)
        traj_m, traj_s = _mean_std([r["trajectory_rmse"] for r in group], ddof=std_ddof)
        end_m, end_s = _mean_std([r["endpoint_rmse"] for r in group], ddof=std_ddof)
        marg_vals = [r["marginal_rmse_mean"] for r in group if r["marginal_rmse_mean"] is not None]
        marg_m, marg_s = _mean_std(marg_vals, ddof=std_ddof)

        rel_fmt = format_mean_std(rel_m, rel_s)
        traj_fmt = format_mean_std(traj_m, traj_s)
        end_fmt = format_mean_std(end_m, end_s)
        marg_fmt = format_mean_std(marg_m, marg_s)
        table_endpoint = marg_fmt if endpoint_mode == "marginals" else end_fmt

        summary_rows.append(
            {
                **extra,
                "pair": name,
                "n_seeds": len(group),
                "n_samples": group[0]["n_samples"],
                "rk4_steps": int(rk4_steps),
                "endpoint_mode": endpoint_mode,
                "rel_l2_velocity_mean": rel_m,
                "rel_l2_velocity_std": rel_s,
                "rel_l2_velocity_formatted": rel_fmt,
                "trajectory_rmse_mean": traj_m,
                "trajectory_rmse_std": traj_s,
                "trajectory_rmse_formatted": traj_fmt,
                "endpoint_rmse_mean": end_m,
                "endpoint_rmse_std": end_s,
                "endpoint_rmse_formatted": end_fmt,
                "marginal_rmse_mean": marg_m,
                "marginal_rmse_std": marg_s,
                "marginal_rmse_formatted": marg_fmt,
                "uncertainty_note": "std across seeds over held-out initial condition draws",
            }
        )
        table_rows.append(
            {
                "Source → Reconfiguration": name,
                "Rel-L2 Velocity ↓": rel_fmt,
                "Trajectory RMSE ↓": traj_fmt,
                "Endpoint RMSE ↓": table_endpoint,
            }
        )

    return {
        "per_seed": per_seed_rows,
        "by_time": by_time_rows,
        "summary": summary_rows,
        "table": table_rows,
    }


def format_summary_table(table_rows: Sequence[dict]) -> str:
    """Format the 4-column E1.2 summary table."""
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


class _SyntheticVelocityField:
    """Smooth time-dependent synthetic velocity field for `--dummy` pipeline verification."""

    def __init__(
        self,
        *,
        dim: int,
        drift_scale: float,
        rotation_strength: float,
        rel_perturbation: float = 0.0,
        bias_amp: float = 0.0,
    ):
        self.dim = int(dim)
        self.drift_scale = float(drift_scale)
        self.rotation_strength = float(rotation_strength)
        self.rel_perturbation = float(rel_perturbation)
        self.bias_amp = float(bias_amp)

    def velocity(self, x: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
        t_val = float(t)
        # Smooth linear-plus-rotational dynamics: v_src(x, t) = a(t)*x + R*x + b(t)
        a_t = self.drift_scale * (0.5 - t_val)
        v = a_t * x + math.sin(math.pi * t_val) * 0.4
        if self.dim >= 2 and self.rotation_strength != 0.0:
            rot = torch.zeros_like(x)
            rot[:, 0] = -self.rotation_strength * x[:, 1]
            rot[:, 1] = self.rotation_strength * x[:, 0]
            v = v + rot
        if self.rel_perturbation != 0.0 or self.bias_amp != 0.0:
            v = (1.0 + self.rel_perturbation) * v + self.bias_amp * math.cos(math.pi * t_val)
        return v


def run_dummy_demo(
    *,
    n_samples: int = 1000,
    rk4_steps: int = 100,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    dim: int = 2,
    marginal_times: Sequence[float] | None = None,
    endpoint_mode: str = "final",
    output_dir: str | Path | None = None,
    std_ddof: int = 1,
    print_table: bool = True,
) -> dict[str, list[dict]]:
    """End-to-end verification using synthetic continuous-time velocity fields."""

    def x0_sampler(n: int, seed: int) -> torch.Tensor:
        count = n if n > 0 else 1000
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1201]))
        gen = torch.Generator().manual_seed(int(rng.integers(0, 2**63 - 1)))
        return torch.randn((count, dim), generator=gen, dtype=torch.float64)

    specs = [
        ("MFM → Flow2PC", 0.60, 0.80, 0.045, 0.020),
        ("MMFM → Flow2PC", 0.55, 0.70, 0.038, 0.015),
        ("OTP-FM → Flow2PC", 0.50, 0.60, 0.030, 0.012),
        ("ALI-CFM → Flow2PC", 0.45, 0.50, 0.025, 0.010),
    ]
    pairs = [
        VelocityPair(
            name=label,
            teacher=_SyntheticVelocityField(
                dim=dim, drift_scale=drift, rotation_strength=rot
            ),
            student=_SyntheticVelocityField(
                dim=dim,
                drift_scale=drift,
                rotation_strength=rot,
                rel_perturbation=eps,
                bias_amp=bias,
            ),
        )
        for label, drift, rot, eps, bias in specs
    ]

    results = evaluate_pairs(
        pairs,
        x0_sampler,
        seeds=seeds,
        n_samples=n_samples,
        rk4_steps=rk4_steps,
        t_start=0.0,
        t_end=1.0,
        marginal_times=marginal_times,
        endpoint_mode=endpoint_mode,
        std_ddof=std_ddof,
        metadata={"dataset": "synthetic_dummy"},
    )
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "per_seed.csv", results["per_seed"])
        if results["by_time"]:
            write_csv(out / "by_time.csv", results["by_time"])
        write_csv(out / "summary.csv", results["summary"])
        write_csv(out / "table.csv", results["table"])
    if print_table:
        print(format_summary_table(results["table"]))
    return results
