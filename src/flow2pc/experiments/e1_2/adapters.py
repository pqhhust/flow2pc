"""Frozen Teacher and Flow2PC Student adapters exposing E1.2's velocity(x, t) interface."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from flow2pc.evaluation.ode import fixed_subset
from flow2pc.experiments.e1_1.adapters import (
    METHOD_DISPLAY_NAMES,
    _set_eval,
    affine_preprocessing,
    dataset_times,
    load_e1_1_pair,
    to_raw_tensor,
)


def pair_display_name(method: str) -> str:
    base = METHOD_DISPLAY_NAMES.get(method.lower(), method.upper())
    return f"{base} → Flow2PC"


def model_population(dataset, index: int, split: str) -> tuple[torch.Tensor, str]:
    """Return `(model_space_float32_tensor, resolved_split)` for either dataset family."""
    if hasattr(dataset, "metadata"):
        from flow2pc.evaluation.runner import population

        resolved = split
        if resolved == "protocol":
            counts = dataset.contract()["split_counts"][index]
            resolved = "test" if counts.get("test", 0) else "val"
        values = population(dataset, index, resolved)
        return values.detach().cpu().flatten(1).to(dtype=torch.float32), resolved

    from flow2pc.evaluation.metric_flow import _population

    resolved = split
    if resolved == "protocol":
        resolved = "test" if index in getattr(dataset, "heldout_indices", []) else "validation"
    elif resolved == "val":
        resolved = "validation"
    values = _population(dataset, index, resolved)
    return values.detach().cpu().flatten(1).to(dtype=torch.float32), resolved


class InitialStateSampler:
    """Draws shared held-out initial conditions `X_0` at `t_0` in model coordinates."""

    def __init__(self, dataset, initial_split: str = "protocol"):
        pool, resolved_split = model_population(dataset, 0, initial_split)
        if len(pool) == 0:
            raise ValueError(
                f"Initial held-out pool at t_0 is empty (initial_split={resolved_split!r})"
            )
        self.pool = pool
        self.resolved_split = resolved_split
        self.n_available = int(len(pool))

    def __call__(self, n: int, seed: int) -> torch.Tensor:
        if n <= 0 or n >= len(self.pool):
            return self.pool.clone()
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1207]))
        sub_seed = int(rng.integers(0, 2**31 - 1))
        return fixed_subset(self.pool, int(n), sub_seed).clone()


class TeacherVelocityAdapter:
    """Frozen Teacher adapter (`MFM`, `MMFM`, `OTP-FM`, `ALI-CFM`) exposing `velocity(x, t)`."""

    def __init__(self, teacher, *, device: str | torch.device, batch_size: int = 256):
        self.teacher = teacher
        _set_eval(self.teacher)
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self._ode_velocity = getattr(teacher, "ode_velocity", None)

    @torch.no_grad()
    def velocity(self, x: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
        x_in = x.to(device=self.device, dtype=torch.float32)
        t_tensor = torch.tensor(float(t), device=self.device, dtype=torch.float32)
        chunks = []
        for start in range(0, len(x_in), self.batch_size):
            batch = x_in[start : start + self.batch_size]
            if self._ode_velocity is not None:
                out = self._ode_velocity(t_tensor, batch)
            else:
                out = self.teacher.velocity(batch, t_tensor)
            chunks.append(out.detach().to(device=x.device, dtype=x.dtype))
        return torch.cat(chunks, dim=0)


class StudentVelocityAdapter:
    """Frozen Flow2PC Student adapter (`HCLT` / `TimeDependentGaussianPC`) exposing `velocity(x, t)`.

    Uses `torch.no_grad()` (never `torch.inference_mode()`) so HCLT's internal
    `torch.autograd.grad` inside `with torch.enable_grad():` remains valid.
    """

    def __init__(self, student, *, device: str | torch.device, batch_size: int = 256):
        self.student = student
        self.student.eval()
        self.device = torch.device(device)
        self.batch_size = int(batch_size)

    @torch.no_grad()
    def velocity(self, x: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
        x_in = x.to(device=self.device, dtype=torch.float32)
        t_tensor = torch.tensor(float(t), device=self.device, dtype=torch.float32)
        chunks = []
        for start in range(0, len(x_in), self.batch_size):
            batch = x_in[start : start + self.batch_size]
            out = self.student.velocity(batch, t_tensor)
            chunks.append(out.detach().to(device=x.device, dtype=x.dtype))
        return torch.cat(chunks, dim=0)


def coordinate_transforms(
    dataset, coordinate_space: str
) -> tuple[Callable[[torch.Tensor], torch.Tensor] | None, list[float] | None]:
    """Return `(trajectory_transform, velocity_scale)` for `'raw'` or `'model'` space."""
    if coordinate_space == "model":
        return None, None
    if coordinate_space != "raw":
        raise ValueError(f"Unsupported coordinate_space: {coordinate_space!r}")

    prep = affine_preprocessing(dataset)
    scale = [float(s) for s in prep["scale"]]

    def _transform(trajectory: torch.Tensor) -> torch.Tensor:
        steps, count, dim = trajectory.shape
        flat = trajectory.reshape(steps * count, dim)
        raw_flat = to_raw_tensor(flat, dataset)
        return raw_flat.reshape(steps, count, dim)

    return _transform, scale


def load_e1_2_pair(config: dict, selection: dict):
    """Load frozen `(teacher, student, dataset)` reusing E1.1's validated loader."""
    return load_e1_1_pair(config, selection)


__all__ = [
    "InitialStateSampler",
    "StudentVelocityAdapter",
    "TeacherVelocityAdapter",
    "coordinate_transforms",
    "dataset_times",
    "load_e1_2_pair",
    "model_population",
    "pair_display_name",
]
