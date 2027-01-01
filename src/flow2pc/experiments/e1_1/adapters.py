"""Frozen Teacher and Flow2PC Student adapters exposing E1.1's MarginalModel interface."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from flow2pc.evaluation.ode import fixed_subset, raw_coordinates, rollout
from flow2pc.experiments.pc_queries import DirectPC

METHOD_DISPLAY_NAMES = {
    "mfm": "MFM",
    "mmfm": "MMFM",
    "otpfm": "OTP-FM",
    "alicfm": "ALI-CFM",
}


def display_name(method: str, *, is_student: bool = False) -> str:
    base = METHOD_DISPLAY_NAMES.get(method.lower(), method.upper())
    return f"{base} + Flow2PC" if is_student else base


def affine_preprocessing(dataset) -> dict[str, list[float]]:
    """Extract affine raw-coordinate parameters (`shift`, `scale`) for DirectPC."""
    dim = int(dataset.dim)
    if hasattr(dataset, "preprocessing"):
        prep = dataset.preprocessing
        if "shift" in prep and "scale" in prep:
            return {
                "shift": [float(v) for v in prep["shift"]],
                "scale": [float(v) for v in prep["scale"]],
            }
        raise ValueError(
            f"Unsupported non-affine preprocessing kind {prep.get('kind')!r} for exact DirectPC raw NLL"
        )
    norm = getattr(dataset, "normalization", {}) or {}
    if "mean" in norm and "scale" in norm:
        shift = torch.as_tensor(norm["mean"], dtype=torch.float64).reshape(-1)
        scale = torch.as_tensor(norm["scale"], dtype=torch.float64).reshape(-1)
        if shift.numel() == 1:
            shift = shift.expand(dim)
        if scale.numel() == 1:
            scale = scale.expand(dim)
        return {"shift": shift.tolist(), "scale": scale.tolist()}
    return {"shift": [0.0] * dim, "scale": [1.0] * dim}


def to_raw_tensor(values: torch.Tensor, dataset) -> torch.Tensor:
    if hasattr(dataset, "preprocessing"):
        return raw_coordinates(values.detach().cpu().flatten(1), dataset.preprocessing).double()
    from flow2pc.evaluation.metric_flow import _raw

    return _raw(values, dataset, float64_statistics=True).double()


def dataset_times(dataset) -> tuple[list[float], list[float], list[int]]:
    """Return `(model_times, physical_times, heldout_indices)` for either dataset family."""
    if hasattr(dataset, "metadata"):
        from flow2pc.data.base import heldout_indices

        return (
            [float(t) for t in dataset.metadata.model_times],
            [float(t) for t in dataset.metadata.physical_times],
            list(heldout_indices(dataset)),
        )
    model_times = [float(t) for t in dataset.times.tolist()]
    info = getattr(dataset, "source_info", {}) or {}
    physical = info.get("physical_times")
    physical_times = [float(t) for t in physical] if physical is not None else list(model_times)
    return model_times, physical_times, list(getattr(dataset, "heldout_indices", []))


def select_time_indices(dataset, settings: dict) -> list[int]:
    model_times, _, heldout = dataset_times(dataset)
    chosen = settings["time_indices"]
    if chosen is None:
        chosen = heldout or list(range(0 if settings["include_initial_time"] else 1, len(model_times)))
    if any(index >= len(model_times) for index in chosen):
        raise ValueError("Evaluation time index outside the saved dataset grid")
    if not settings["include_initial_time"]:
        chosen = [index for index in chosen if index != 0]
    if not chosen:
        raise ValueError("No evaluation times selected")
    return chosen


def raw_population(dataset, index: int, split: str) -> tuple[torch.Tensor, str]:
    """Return `(raw_float64_tensor, resolved_split)` for either ALI/OTP or MFM/MMFM dataset."""
    if hasattr(dataset, "metadata"):
        from flow2pc.evaluation.runner import population

        resolved = split
        if resolved == "protocol":
            counts = dataset.contract()["split_counts"][index]
            resolved = "test" if counts.get("test", 0) else "val"
        values = population(dataset, index, resolved)
        return to_raw_tensor(values, dataset), resolved

    from flow2pc.evaluation.metric_flow import _population

    resolved = split
    if resolved == "protocol":
        resolved = "test" if index in getattr(dataset, "heldout_indices", []) else "validation"
    elif resolved == "val":
        resolved = "validation"
    values = _population(dataset, index, resolved)
    return to_raw_tensor(values, dataset), resolved


class RealMarginalSampler:
    """Draws real observations `X_real(t)` using the repo's `fixed_subset` convention."""

    def __init__(self, dataset, time_indices: list[int], reference_split: str):
        model_times, _, _ = dataset_times(dataset)
        self.pools: dict[float, torch.Tensor] = {}
        self.splits: dict[int, str] = {}
        self.counts: dict[int, int] = {}
        for idx in time_indices:
            raw, resolved_split = raw_population(dataset, idx, reference_split)
            if len(raw) == 0:
                raise ValueError(f"Empty real population for time index {idx} (split={resolved_split!r})")
            self.pools[float(model_times[idx])] = raw
            self.splits[idx] = resolved_split
            self.counts[idx] = int(len(raw))

    def __call__(self, n: int, t: float, seed: int) -> torch.Tensor:
        pool = self.pools[float(t)]
        if n <= 0 or n >= len(pool):
            return pool
        # Deterministic per-(seed, t) subset without replacement, matching fixed_subset.
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(round(float(t) * 100_000)), 1101]))
        sub_seed = int(rng.integers(0, 2**31 - 1))
        return fixed_subset(pool, n, sub_seed)


class Flow2PCStudentAdapter:
    """`one_step` / `direct_pc` Flow2PC student adapter in raw feature coordinates."""

    def __init__(self, method: str, student, dataset, *, batch_size: int = 256):
        self.name = display_name(method, is_student=True)
        self.student = student
        self.student.eval()
        self.dim = int(dataset.dim)
        prep = affine_preprocessing(dataset)
        self.direct_pc = DirectPC(
            student,
            prep,
            center=np.zeros(self.dim, dtype=np.float64),
            scale=np.ones(self.dim, dtype=np.float64),
            chunk=batch_size,
        )
        self._distributions: dict[float, object] = {}

    def _dist(self, t: float):
        key = float(t)
        if key not in self._distributions:
            self._distributions[key] = self.direct_pc.at(key)
        return self._distributions[key]

    @torch.no_grad()
    def sample(self, n: int, t: float, seed: int) -> torch.Tensor:
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(round(float(t) * 100_000)), 2202]))
        draws = self._dist(t).sample(int(n), rng)
        return torch.from_numpy(draws).to(dtype=torch.float64)

    @torch.no_grad()
    def log_prob(self, x: torch.Tensor, t: float) -> torch.Tensor:
        values = x.detach().cpu().to(dtype=torch.float64).numpy()
        scores = self._dist(t).log_prob(values)
        return torch.from_numpy(scores).to(dtype=torch.float64)


def _set_eval(model_or_wrapper) -> None:
    if hasattr(model_or_wrapper, "eval"):
        model_or_wrapper.eval()
    elif hasattr(getattr(model_or_wrapper, "model", None), "eval"):
        model_or_wrapper.model.eval()


def _build_uniform_grid(
    t0: float,
    targets: Sequence[float],
    t_ref_max: float,
    ode_substeps: int,
) -> tuple[torch.Tensor, list[int]]:
    """Build a uniform-Δt grid on [t0, t_ref_max] truncated at max(targets) with exact target knots."""
    t_start = float(t0)
    sorted_targets = [float(t) for t in targets]
    t_end = sorted_targets[-1]
    span = max(float(t_ref_max) - t_start, t_end - t_start)
    if span <= 1e-12:
        return torch.tensor([t_start], dtype=torch.float32), [0 for _ in sorted_targets]
    steps = int(ode_substeps)
    tol = 1e-6 * max(1.0, abs(span))
    base = [t_start + span * (i / steps) for i in range(steps + 1)]
    interior = [
        b
        for b in base
        if b > t_start + tol
        and b < t_end - tol
        and all(abs(b - tk) > tol for tk in sorted_targets)
    ]
    grid_f64 = sorted([t_start, *interior, *sorted_targets])
    wanted = [min(range(len(grid_f64)), key=lambda i: abs(grid_f64[i] - tk)) for tk in sorted_targets]
    return torch.tensor(grid_f64, dtype=torch.float32), wanted


@torch.no_grad()
def _rollout_fixed_grid(
    velocity,
    initial: torch.Tensor,
    dense_grid: torch.Tensor,
    wanted_indices: Sequence[int],
    settings: dict,
) -> list[torch.Tensor]:
    """Batched fixed-step Euler/RK4 rollout recording states only at `wanted_indices`."""
    solver = settings.get("solver", "rk4")
    if solver not in ("euler_fixed", "rk4", "rk4_global"):
        raise ValueError(f"Unsupported fixed-grid ODE solver: {solver!r}")
    batch_size = int(settings.get("batch_size", 128))
    max_nfe = int(settings.get("max_nfe", 20000))
    wanted_list = [int(i) for i in wanted_indices]
    wanted_positions: dict[int, list[int]] = {}
    for slot, grid_idx in enumerate(wanted_list):
        wanted_positions.setdefault(grid_idx, []).append(slot)
    per_target_batches: list[list[torch.Tensor]] = [[] for _ in wanted_list]

    for batch in initial.split(batch_size):
        evaluations = 0

        def checked_velocity(x, t):
            nonlocal evaluations
            evaluations += 1
            if evaluations > max_nfe:
                raise RuntimeError("ODE function-evaluation budget exceeded")
            result = velocity(x, t)
            if not torch.isfinite(result).all():
                raise FloatingPointError("Nonfinite ODE velocity")
            return result

        values = batch.clone()
        if 0 in wanted_positions:
            cpu_vals = values.detach().cpu()
            for slot in wanted_positions[0]:
                per_target_batches[slot].append(cpu_vals)

        for step in range(len(dense_grid) - 1):
            t = dense_grid[step]
            h = dense_grid[step + 1] - t
            if solver == "euler_fixed":
                values = values + h * checked_velocity(values, t)
            else:
                k1 = checked_velocity(values, t)
                k2 = checked_velocity(values + h * k1 / 2, t + h / 2)
                k3 = checked_velocity(values + h * k2 / 2, t + h / 2)
                k4 = checked_velocity(values + h * k3, t + h)
                values = values + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            if not torch.isfinite(values).all():
                raise FloatingPointError("Nonfinite ODE trajectory; reduce the step size")
            next_idx = step + 1
            if next_idx in wanted_positions:
                cpu_vals = values.detach().cpu()
                for slot in wanted_positions[next_idx]:
                    per_target_batches[slot].append(cpu_vals)

    return [torch.cat(chunks, dim=0) for chunks in per_target_batches]


class ODETeacherAdapter:
    """Frozen ODE Teacher adapter (`MFM`, `MMFM`, `OTP-FM`, `ALI-CFM`) with `log_prob=None`."""

    def __init__(
        self,
        method: str,
        teacher,
        dataset,
        settings: dict,
        *,
        device: str,
        eval_times: Sequence[float] | None = None,
    ):
        self.method = method.lower()
        self.name = display_name(self.method, is_student=False)
        self.teacher = teacher
        _set_eval(self.teacher)
        self.dataset = dataset
        self.settings = settings
        self.device = torch.device(device)
        self.model_times, _, _ = dataset_times(dataset)
        if eval_times is not None:
            self.eval_times = [float(t) for t in eval_times]
        elif "time_indices" in settings and "include_initial_time" in settings:
            indices = select_time_indices(dataset, settings)
            self.eval_times = [float(self.model_times[i]) for i in indices]
        else:
            self.eval_times = [float(t) for t in self.model_times[1:]] or [float(self.model_times[0])]
        self._is_single_time_eval = len(self.eval_times) <= 1
        # Option B: for multi-time evaluation (|T_eval| > 1), fix Δt = (t_max - t_0) / ode_substeps
        # to the dataset's full distillation axis [t_0, model_times[-1]] so teacher integration
        # resolution is uniform across t and invariant to which subset of times is evaluated.
        self._t_max = float(self.model_times[-1])
        if hasattr(dataset, "metadata"):
            from flow2pc.evaluation.runner import population

            self.source_pool = population(dataset, 0, settings["source_split"])
            self._is_ali_family = True
        else:
            from flow2pc.evaluation.metric_flow import _population

            self.source_pool = _population(dataset, 0, settings["source_split"])
            self._is_ali_family = False
        if len(self.source_pool) == 0:
            raise ValueError("Teacher initial source split at t_0 is empty")
        self._cache: dict[tuple[int, int, float], torch.Tensor] = {}
        self._multi_cache: dict[tuple[int, int, tuple[float, ...]], list[torch.Tensor]] = {}

    def initial_sampling(self, n: int) -> str:
        """How `n` initial t_0 states are drawn from the source pool (audit only)."""
        return "without_replacement" if len(self.source_pool) >= int(n) else "with_replacement"

    def _initial_batch(self, n: int, t: float, seed: int) -> torch.Tensor:
        pool = self.source_pool
        if self.initial_sampling(n) == "without_replacement":
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(round(float(t) * 100_000)), 3303]))
            indices = rng.choice(len(pool), size=n, replace=False)
        else:
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(round(float(t) * 100_000)), 3303]))
            indices = rng.integers(len(pool), size=n)
        return pool[torch.as_tensor(indices, dtype=torch.long)]

    def _integrate_targets(
        self,
        initial: torch.Tensor,
        pos_targets: list[float],
        *,
        preserve_single_interval: bool,
    ) -> list[torch.Tensor]:
        t0 = float(self.model_times[0])
        if preserve_single_interval:
            grid = torch.tensor([t0, pos_targets[0]], dtype=torch.float32)
            if self._is_ali_family:
                ode_settings = {
                    "batch_size": self.settings["batch_size"],
                    "solver": self.settings["solver"] if self.settings["solver"] in ("dopri5", "rk4") else "dopri5",
                    "tolerance": self.settings["tolerance"],
                    "max_nfe": self.settings["max_nfe"],
                    "ode_steps": self.settings["ode_substeps"],
                }
                path, _ = rollout(self.teacher, initial, grid, ode_settings, student=False)
                return [path[-1]]

            from flow2pc.evaluation.metric_flow import _rollout, _teacher_ode_field

            velocity = _teacher_ode_field(self.teacher)
            path = _rollout(
                velocity,
                initial.flatten(1).to(self.device),
                grid.to(self.device),
                {
                    "batch_size": self.settings["batch_size"],
                    "solver": self.settings["solver"],
                    "tolerance": self.settings["tolerance"],
                    "max_nfe": self.settings["max_nfe"],
                    "ode_substeps": self.settings["ode_substeps"],
                },
            )
            return [path[-1]]

        t_ref_max = max(self._t_max, pos_targets[-1])
        if self._is_ali_family:
            solver = self.settings["solver"] if self.settings["solver"] in ("dopri5", "rk4") else "dopri5"
            ode_steps = int(self.settings["ode_substeps"])
            if solver == "rk4" and t_ref_max > t0 + 1e-12:
                span_ratio = (pos_targets[-1] - t0) / (t_ref_max - t0)
                ode_steps = max(1, int(round(ode_steps * span_ratio)))
            ode_settings = {
                "batch_size": self.settings["batch_size"],
                "solver": solver,
                "tolerance": self.settings["tolerance"],
                "max_nfe": self.settings["max_nfe"],
                "ode_steps": ode_steps,
            }
            grid = torch.tensor([t0, *pos_targets], dtype=torch.float32)
            path, _ = rollout(self.teacher, initial, grid, ode_settings, student=False)
            return [path[idx + 1] for idx in range(len(pos_targets))]

        from flow2pc.evaluation.metric_flow import _rollout, _teacher_ode_field

        velocity = _teacher_ode_field(self.teacher)
        solver = self.settings["solver"]
        if solver == "dopri5":
            grid = torch.tensor([t0, *pos_targets], dtype=torch.float32)
            path = _rollout(
                velocity,
                initial.flatten(1).to(self.device),
                grid.to(self.device),
                {
                    "batch_size": self.settings["batch_size"],
                    "solver": solver,
                    "tolerance": self.settings["tolerance"],
                    "max_nfe": self.settings["max_nfe"],
                    "ode_substeps": self.settings["ode_substeps"],
                },
            )
            return [path[idx + 1] for idx in range(len(pos_targets))]

        dense_grid, wanted = _build_uniform_grid(
            t0,
            pos_targets,
            t_ref_max,
            int(self.settings["ode_substeps"]),
        )
        return _rollout_fixed_grid(
            velocity,
            initial.flatten(1).to(self.device),
            dense_grid.to(self.device),
            wanted,
            self.settings,
        )

    @torch.no_grad()
    def sample(self, n: int, t: float, seed: int) -> torch.Tensor:
        key = (int(seed), int(n), float(t))
        if key in self._cache:
            return self._cache[key]
        t0 = float(self.model_times[0])
        t_target = float(t)
        if t_target < t0 - 1e-12:
            raise ValueError(f"Requested time {t_target} precedes initial time t_0={t0}")
        initial = self._initial_batch(int(n), t_target, int(seed))
        if abs(t_target - t0) <= 1e-12:
            result = to_raw_tensor(initial, self.dataset)
            self._cache[key] = result
            return result
        preserve_single = self._is_single_time_eval and (
            not self.eval_times or abs(t_target - self.eval_times[0]) <= 1e-12
        )
        [final] = self._integrate_targets(
            initial,
            [t_target],
            preserve_single_interval=preserve_single,
        )
        result = to_raw_tensor(final, self.dataset)
        self._cache[key] = result
        return result

    @torch.no_grad()
    def sample_many(self, n: int, times: Sequence[float], seed: int) -> list[torch.Tensor]:
        """Single-pass ODE rollout from t_0 through all requested `times` with uniform Δt."""
        req_times = [float(t) for t in times]
        if not req_times:
            return []
        if len(req_times) == 1:
            return [self.sample(int(n), req_times[0], int(seed))]

        key = (int(seed), int(n), tuple(req_times))
        if key in self._multi_cache:
            return self._multi_cache[key]

        t0 = float(self.model_times[0])
        if any(t < t0 - 1e-12 for t in req_times):
            raise ValueError(f"Requested times {req_times} include a time preceding t_0={t0}")

        initial = self._initial_batch(int(n), t0, int(seed))
        initial_raw = to_raw_tensor(initial, self.dataset) if any(t <= t0 + 1e-12 for t in req_times) else None
        pos_times = sorted({t for t in req_times if t > t0 + 1e-12})
        raw_by_time: dict[float, torch.Tensor] = {}
        if pos_times:
            states = self._integrate_targets(
                initial,
                pos_times,
                preserve_single_interval=False,
            )
            for t_val, state in zip(pos_times, states):
                raw_by_time[t_val] = to_raw_tensor(state, self.dataset)

        results = [
            initial_raw if t <= t0 + 1e-12 else raw_by_time[t]
            for t in req_times
        ]
        self._multi_cache[key] = results
        return results

    def log_prob(self, x: torch.Tensor, t: float) -> torch.Tensor | None:
        return None


def load_e1_1_pair(config: dict, selection: dict):
    """Load frozen `(teacher, student, dataset)` for ALI-CFM/OTP-FM or MFM/MMFM."""
    method = config["teacher"]["name"]
    if method in ("alicfm", "otpfm"):
        from flow2pc.experiments.adapters import load_pair

        return load_pair(config, selection)

    if method in ("mfm", "mmfm"):
        from flow2pc.distill.runner import (
            _identity,
            load_reevaluation_resources,
            load_resources,
            verify_student_identity,
        )
        from flow2pc.distill.student import build_student_from_config
        from flow2pc.experiments.selection import digest
        from flow2pc.utils.checkpoint import strict_source_provenance
        from flow2pc.utils.experiment import ExperimentConfig
        from flow2pc.utils.mfm_mmfm_config import checkpoint_training_config, validate_config

        checkpoint_path = Path(selection["checkpoint"])
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("model_type") not in {"metric_pc_distill", "mmfm_pc_distill"}:
            raise ValueError("Expected an MFM- or MMFM-distilled student checkpoint")
        train_config = ExperimentConfig(**checkpoint_training_config(checkpoint))
        validate_config(train_config)
        bound_teacher_ckpt = Path(train_config.teacher["checkpoint_path"])
        requested_teacher_ckpt = Path(config["teacher"]["checkpoint"])
        if digest(requested_teacher_ckpt) != digest(bound_teacher_ckpt):
            raise ValueError(
                f"Configured teacher checkpoint {requested_teacher_ckpt} differs from "
                f"student-bound teacher {bound_teacher_ckpt}"
            )
        device = torch.device(config["device"])
        if strict_source_provenance() or not isinstance(checkpoint.get("identity"), dict):
            teacher, data = load_resources(train_config, device)
            verify_student_identity(
                checkpoint.get("identity"), _identity(teacher, data), label="Student checkpoint"
            )
        else:
            teacher, data, _ = load_reevaluation_resources(
                train_config, device, checkpoint["identity"]
            )
        student = build_student_from_config(checkpoint["model_config"]).to(device)
        student.load_state_dict(checkpoint["state_dict"], strict=True)
        _set_eval(teacher)
        student.eval()
        return teacher, student, data

    raise ValueError(f"Unsupported E1.1 teacher method: {method!r}")
