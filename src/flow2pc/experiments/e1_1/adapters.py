"""Frozen Teacher and Flow2PC Student adapters exposing E1.1's MarginalModel interface."""

from __future__ import annotations

from pathlib import Path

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


class ODETeacherAdapter:
    """Frozen ODE Teacher adapter (`MFM`, `MMFM`, `OTP-FM`, `ALI-CFM`) with `log_prob=None`."""

    def __init__(self, method: str, teacher, dataset, settings: dict, *, device: str):
        self.method = method.lower()
        self.name = display_name(self.method, is_student=False)
        self.teacher = teacher
        _set_eval(self.teacher)
        self.dataset = dataset
        self.settings = settings
        self.device = torch.device(device)
        self.model_times, _, _ = dataset_times(dataset)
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

    @torch.no_grad()
    def sample(self, n: int, t: float, seed: int) -> torch.Tensor:
        key = (int(seed), int(n), float(t))
        if key in self._cache:
            return self._cache[key]
        t0 = float(self.model_times[0])
        t_target = float(t)
        initial = self._initial_batch(int(n), t_target, int(seed))
        if abs(t_target - t0) <= 1e-12:
            result = to_raw_tensor(initial, self.dataset)
            self._cache[key] = result
            return result
        grid = torch.tensor([t0, t_target], dtype=torch.float32)
        if self._is_ali_family:
            ode_settings = {
                "batch_size": self.settings["batch_size"],
                "solver": self.settings["solver"] if self.settings["solver"] in ("dopri5", "rk4") else "dopri5",
                "tolerance": self.settings["tolerance"],
                "max_nfe": self.settings["max_nfe"],
                "ode_steps": self.settings["ode_substeps"],
            }
            path, _ = rollout(self.teacher, initial, grid, ode_settings, student=False)
            final = path[-1]
        else:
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
            final = path[-1]
        result = to_raw_tensor(final, self.dataset)
        self._cache[key] = result
        return result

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
