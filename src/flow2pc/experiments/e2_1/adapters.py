"""E2.1 adapters for frozen Teachers, Flow2PC exact single-forward Students, and held-out RealData."""

from __future__ import annotations

import math
import os
from typing import Sequence

import torch

from flow2pc.experiments.e1_1.adapters import (
    METHOD_DISPLAY_NAMES,
    ODETeacherAdapter,
    RealMarginalSampler,
    affine_preprocessing,
    dataset_times,
    load_e1_1_pair,
    select_time_indices,
)
from flow2pc.experiments.e2_1.config import validate_e2_1_device_string
from flow2pc.pc.gaussian_pc import TimeDependentGaussianPC
from flow2pc.pc.hclt_pc import TimeDependentHCLTPC
from flow2pc.utils.gpu_budget import PHYSICAL_GPU

LOG_2PI = math.log(2.0 * math.pi)


def backbone_display_name(method: str) -> str:
    """Return canonical backbone display name (`MFM`, `MMFM`, `OTP-FM`, `ALI-CFM`)."""
    return METHOD_DISPLAY_NAMES.get(method.lower(), method.upper())


def _find_gpu1_visible_slot(tokens: list[str]) -> int:
    target_idx = str(PHYSICAL_GPU)
    if target_idx in tokens:
        return tokens.index(target_idx)

    budget_uuid = os.environ.get("FLOW2PC_BUDGET_GPU_UUID", "").strip()
    if budget_uuid:
        for pos, tok in enumerate(tokens):
            if tok and (budget_uuid == tok or budget_uuid.startswith(tok)):
                return pos

    try:
        from flow2pc.utils.gpu_queue import gpu_inventory

        inventory = gpu_inventory()
    except RuntimeError:
        inventory = {}

    gpu1_info = inventory.get(target_idx)
    if gpu1_info:
        gpu1_uuid = gpu1_info["uuid"]
        for pos, tok in enumerate(tokens):
            if tok and gpu1_uuid.startswith(tok):
                return pos

    raise ValueError(
        f"AGENTS.md restricts CUDA execution to physical GPU {PHYSICAL_GPU}, "
        f"but CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r} does not expose GPU {PHYSICAL_GPU}"
    )


def resolve_e2_1_device(
    requested: str | None = "auto",
    *,
    allow_cpu_fallback: bool = False,
) -> str:
    """Resolve runtime device while enforcing physical GPU 1 only for CUDA."""
    req = validate_e2_1_device_string(requested or "auto")
    if req == "cpu":
        return "cpu"

    visible_raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_raw is not None and not visible_raw.strip():
        if req == "auto" and allow_cpu_fallback:
            return "cpu"
        raise ValueError("CUDA_VISIBLE_DEVICES is empty while a CUDA device was requested")

    if not torch.cuda.is_available():
        if req == "auto" and allow_cpu_fallback:
            return "cpu"
        raise RuntimeError(
            "CUDA is not available; pass --device cpu explicitly for CPU-only execution"
        )

    if visible_raw is None:
        target = f"cuda:{PHYSICAL_GPU}"
        if req not in ("auto", "cuda", target):
            raise ValueError(
                f"AGENTS.md restricts CUDA execution to physical GPU {PHYSICAL_GPU} ({target} "
                f"when CUDA_VISIBLE_DEVICES is unset); got {requested!r}"
            )
        if torch.cuda.device_count() <= PHYSICAL_GPU:
            raise RuntimeError(
                f"Physical GPU {PHYSICAL_GPU} ({target}) is unavailable "
                f"(torch.cuda.device_count() == {torch.cuda.device_count()})"
            )
        return target

    tokens = [tok.strip() for tok in visible_raw.split(",") if tok.strip()]
    slot = _find_gpu1_visible_slot(tokens)
    target = f"cuda:{slot}"
    if req not in ("auto", "cuda", target):
        raise ValueError(
            f"AGENTS.md restricts CUDA execution to physical GPU {PHYSICAL_GPU} "
            f"(mapped to {target} under CUDA_VISIBLE_DEVICES={visible_raw!r}); got {requested!r}"
        )
    if torch.cuda.device_count() <= slot:
        raise RuntimeError(
            f"Resolved device {target} exceeds visible CUDA device count {torch.cuda.device_count()}"
        )
    return target


class RealHeldoutData:
    """Held-out real observations adapter implementing `RealData.get_samples(t, N, seed)`."""

    def __init__(self, dataset, time_indices: list[int], reference_split: str = "protocol"):
        self._sampler = RealMarginalSampler(dataset, time_indices, reference_split)
        self.splits = self._sampler.splits
        self.counts = self._sampler.counts

    def get_samples(self, t: float, N: int, seed: int) -> torch.Tensor:
        return self._sampler(int(N), float(t), int(seed))


class TeacherSampleAdapter:
    """Frozen ODE Teacher adapter (`MFM`, `MMFM`, `OTP-FM`, `ALI-CFM`) implementing `Teacher.sample(M, t, seed)`."""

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
        self.backbone = backbone_display_name(method)
        self.name = self.backbone
        self._ode_adapter = ODETeacherAdapter(
            method,
            teacher,
            dataset,
            settings,
            device=device,
            eval_times=eval_times,
        )
        self.teacher = teacher
        self._cache = self._ode_adapter._cache
        self._multi_cache = self._ode_adapter._multi_cache

    @torch.no_grad()
    def sample(self, M: int, t: float, seed: int) -> torch.Tensor:
        return self._ode_adapter.sample(int(M), float(t), int(seed))

    @torch.no_grad()
    def sample_many(self, M: int, times: Sequence[float], seed: int) -> list[torch.Tensor]:
        return self._ode_adapter.sample_many(int(M), times, int(seed))


class Flow2PCMarginalStudent:
    """Single-forward GPU exact marginalization adapter implementing `Student.marginal_log_prob(x, mask, t)`.

    Evaluates exact log p_t(x_O) on `TimeDependentHCLTPC` (`dense` / `monarch`,
    `gaussian` / `gaussian-mixture`) or `TimeDependentGaussianPC` by assigning
    integral = 1 (log-emission = 0) at hidden variables U = {1, ..., D} \\ O in a
    single upward circuit forward pass, including the raw-coordinate Jacobian
    `-sum_{d in O} log(scale_d)` when affine dataset preprocessing is present.
    """

    def __init__(
        self,
        method_or_backbone: str,
        student,
        dataset=None,
        *,
        dim: int | None = None,
        preprocessing: dict[str, Sequence[float]] | None = None,
    ):
        if not isinstance(student, (TimeDependentHCLTPC, TimeDependentGaussianPC)):
            raise ValueError(
                "Flow2PCMarginalStudent supports TimeDependentHCLTPC and TimeDependentGaussianPC only"
            )
        if (
            isinstance(student, TimeDependentHCLTPC)
            and getattr(student, "leaf_distribution", "gaussian") == "categorical"
        ):
            raise ValueError(
                "Continuous E2.1 marginal NLL requires Gaussian or Gaussian-mixture HCLT leaves"
            )

        self.backbone = backbone_display_name(method_or_backbone)
        self.name = f"{self.backbone} + Flow2PC"
        self.pc = student
        self.pc.eval()
        self.is_hclt = isinstance(student, TimeDependentHCLTPC)
        self.dim = int(student.dim if dim is None else dim)
        if self.dim != int(student.dim):
            raise ValueError(
                f"Student dimension {student.dim} does not match expected dimension {self.dim}"
            )

        if preprocessing is None and dataset is not None:
            preprocessing = affine_preprocessing(dataset)

        param = next(self.pc.parameters())
        dev, p_dtype = param.device, param.dtype
        if preprocessing is not None:
            shift = torch.as_tensor(preprocessing["shift"], dtype=torch.float64)
            scale = torch.as_tensor(preprocessing["scale"], dtype=torch.float64)
            if shift.shape != (self.dim,) or scale.shape != (self.dim,):
                raise ValueError("Affine preprocessing shift/scale must have shape (D,)")
            if not torch.isfinite(shift).all() or not torch.isfinite(scale).all():
                raise ValueError("Affine preprocessing shift/scale must be finite")
            if (scale <= 0.0).any():
                raise ValueError("Affine preprocessing scale must be strictly positive")
            is_identity = bool(
                torch.allclose(shift, torch.zeros_like(shift))
                and torch.allclose(scale, torch.ones_like(scale))
            )
            self.has_affine = not is_identity
            self.raw_shift = shift.to(device=dev, dtype=p_dtype)
            self.inv_raw_scale = (1.0 / scale).to(device=dev, dtype=p_dtype)
            self.log_raw_scale = torch.log(scale).to(device=dev, dtype=p_dtype)
        else:
            self.has_affine = False
            self.raw_shift = torch.zeros(self.dim, device=dev, dtype=p_dtype)
            self.inv_raw_scale = torch.ones(self.dim, device=dev, dtype=p_dtype)
            self.log_raw_scale = torch.zeros(self.dim, device=dev, dtype=p_dtype)

    def to(self, device: torch.device | str) -> "Flow2PCMarginalStudent":
        target = torch.device(device)
        self.pc.to(target)
        p_dtype = next(self.pc.parameters()).dtype
        self.raw_shift = self.raw_shift.to(device=target, dtype=p_dtype)
        self.inv_raw_scale = self.inv_raw_scale.to(device=target, dtype=p_dtype)
        self.log_raw_scale = self.log_raw_scale.to(device=target, dtype=p_dtype)
        return self

    @torch.no_grad()
    def marginal_log_prob(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        t: float,
    ) -> torch.Tensor:
        if x.ndim != 2 or len(x) == 0 or x.shape[1] != self.dim:
            raise ValueError(
                f"x must have shape [B, {self.dim}] with B >= 1, got {tuple(x.shape)}"
            )

        param = next(self.pc.parameters())
        dev, p_dtype = param.device, param.dtype
        mask_bool = mask.to(device=dev, dtype=torch.bool)
        if mask_bool.ndim == 1:
            if mask_bool.shape[0] != self.dim:
                raise ValueError(
                    f"mask length {mask_bool.shape[0]} does not match dimension {self.dim}"
                )
            mask_2d = mask_bool.unsqueeze(0).expand(len(x), self.dim)
        elif mask_bool.ndim == 2 and mask_bool.shape == (len(x), self.dim):
            mask_2d = mask_bool
        else:
            raise ValueError(
                f"mask must have shape [{self.dim}] or [{len(x)}, {self.dim}], got {tuple(mask.shape)}"
            )

        x_cast = x.to(device=dev, dtype=p_dtype)
        # Replace hidden entries before leaf evaluation so arbitrary/NaN values on U never propagate.
        x_clean = torch.where(mask_2d, x_cast, torch.zeros_like(x_cast))
        z = (x_clean - self.raw_shift) * self.inv_raw_scale if self.has_affine else x_clean
        t_tensor = torch.as_tensor(float(t), device=dev, dtype=p_dtype)

        if self.is_hclt:
            leaf_lp = self.pc._leaf_log_prob(z, t_tensor)  # [B, D, H]
            # Integral over R of normalized hidden leaf density is 1 -> log(1) = 0.
            leaf_lp = torch.where(
                mask_2d.unsqueeze(-1),
                leaf_lp,
                torch.zeros_like(leaf_lp),
            )
            log_p = self.pc._circuit_log_prob(leaf_lp)  # [B]
        else:
            mean, _, log_scale, _ = self.pc.leaf_parameters(t_tensor)  # [K, D]
            inv_var = torch.exp(-2.0 * log_scale)
            m = mask_2d.to(dtype=z.dtype)
            zm = z * m
            quad = zm.square() @ inv_var.T - 2.0 * zm @ (mean * inv_var).T
            const = m @ (mean.square() * inv_var + 2.0 * log_scale + LOG_2PI).T
            comp_ll = -0.5 * (quad + const)  # [B, K]
            log_weights = torch.log_softmax(self.pc.mixture_logits, dim=0)
            log_p = torch.logsumexp(log_weights[None, :] + comp_ll, dim=1)  # [B]

        if self.has_affine:
            jacobian = (mask_2d.to(dtype=log_p.dtype) * self.log_raw_scale).sum(dim=-1)
            log_p = log_p - jacobian
        return log_p


def load_e2_1_pair(config: dict, selection: dict):
    """Load frozen `(teacher, student, dataset)` for ALI-CFM, OTP-FM, MFM, or MMFM."""
    return load_e1_1_pair(config, selection)


__all__ = [
    "Flow2PCMarginalStudent",
    "RealHeldoutData",
    "TeacherSampleAdapter",
    "backbone_display_name",
    "dataset_times",
    "load_e2_1_pair",
    "resolve_e2_1_device",
    "select_time_indices",
    "validate_e2_1_device_string",
]
