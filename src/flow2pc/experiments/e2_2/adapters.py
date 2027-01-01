"""E2.2 adapters: frozen Teachers / held-out RealData (reused from E2.1) and a Flow2PC
conditional-query Student implementing exact conditional means and vectorized
conditional ancestral sampling on `TimeDependentHCLTPC` / `TimeDependentGaussianPC`.

Coordinates. Students live in circuit coordinates z; held-out data and Teacher banks in raw
coordinates x. Every supported preprocessing is a *separable* per-coordinate affine map
(`affine_preprocessing`: shift/scale vectors of shape (D,); the native whitening + min-max
summary is also per feature):

    z_d = a_d x_d + b_d,   a_d = 1 / scale_d,   b_d = -shift_d / scale_d,
    x_u = (z_u - b_u) / a_u = scale_u * z_u + shift_u.

Conditioning is invariant to the constant observed-block Jacobian, so posteriors computed in
z equal those in x; only the hidden outputs are mapped back with the inverse affine.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch

from flow2pc.experiments.e1_1.adapters import affine_preprocessing
from flow2pc.experiments.e2_1.adapters import (
    RealHeldoutData,
    TeacherSampleAdapter,
    backbone_display_name,
    dataset_times,
    load_e2_1_pair,
    resolve_e2_1_device,
    select_time_indices,
)
from flow2pc.pc.gaussian_pc import TimeDependentGaussianPC
from flow2pc.pc.hclt_pc import TimeDependentHCLTPC

LOG_2PI = math.log(2.0 * math.pi)
_NON_SEPARABLE_KEYS = ("matrix", "components", "rotation", "whitening_matrix", "projection")


def _sample_categorical(logits: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    """Exact Gumbel-max categorical draw over the last dimension (handles -inf logits)."""
    uniform = torch.rand(logits.shape, device=logits.device, dtype=logits.dtype, generator=generator)
    tiny = torch.finfo(logits.dtype).tiny
    uniform = uniform.clamp_(min=tiny, max=1.0 - torch.finfo(logits.dtype).eps)
    return torch.argmax(logits - torch.log(-torch.log(uniform)), dim=-1)


def _tensor_bytes(tensors) -> int:
    return int(sum(t.numel() * t.element_size() for t in tensors if torch.is_tensor(t)))


class Flow2PCConditionalStudent:
    """Exact conditional queries p_hat_t(x_U | x_O) on a frozen Flow2PC student.

    - `conditional_mean(x, mask, t)`: one upward pass with hidden leaves set to log V = 0,
      posterior latent responsibilities alpha_l = d log p(z_O) / d log V(l) by autograd on the
      leaf log-densities only (all circuit parameters are frozen, `requires_grad=False`), and
      z_hat_u = sum_l alpha_l(z_O) mu_l, then x_hat_u = scale_u z_hat_u + shift_u.
    - `conditional_sample(x, mask, t, n_samples)`: in `torch.inference_mode()`, one upward pass
      storing every node's evidence score, then top-down ancestral sampling with posterior
      sum weights theta_{n,c | z_O} = theta_{n,c} V(c) / V(n), vectorized per tree level over
      all [B, n_samples] draws; hidden leaves draw z_u ~ N(mu_l, sigma_l^2).
    """

    def __init__(
        self,
        method_or_backbone: str,
        student,
        dataset=None,
        *,
        dim: int | None = None,
        preprocessing: dict[str, Sequence[float]] | None = None,
        sample_chunk_elements: int = 2**26,
    ):
        if not isinstance(student, (TimeDependentHCLTPC, TimeDependentGaussianPC)):
            raise ValueError(
                "Flow2PCConditionalStudent supports TimeDependentHCLTPC and TimeDependentGaussianPC only"
            )
        if isinstance(student, TimeDependentHCLTPC) and student.leaf_distribution == "categorical":
            raise ValueError("Continuous E2.2 conditional queries need Gaussian(-mixture) HCLT leaves")
        self.backbone = backbone_display_name(method_or_backbone)
        self.name = f"{self.backbone} + Flow2PC"
        self.pc = student
        self.pc.eval()
        # Frozen evaluation: no parameter gradients, so autograd only tracks leaf log-densities.
        for parameter in self.pc.parameters():
            parameter.requires_grad_(False)
        self.is_hclt = isinstance(student, TimeDependentHCLTPC)
        self.dim = int(student.dim if dim is None else dim)
        if self.dim != int(student.dim):
            raise ValueError(f"Student dimension {student.dim} differs from expected {self.dim}")
        if self.dim < 2:
            raise ValueError("Conditional queries need D >= 2")
        self.sample_chunk_elements = int(sample_chunk_elements)

        if preprocessing is None and dataset is not None:
            preprocessing = affine_preprocessing(dataset)
        if preprocessing is None:
            preprocessing = {"shift": [0.0] * self.dim, "scale": [1.0] * self.dim}
        bad_keys = [key for key in _NON_SEPARABLE_KEYS if key in preprocessing]
        assert not bad_keys, f"Non-separable preprocessing keys {bad_keys}; E2.2 needs z_d = a_d x_d + b_d"
        shift = torch.as_tensor(preprocessing["shift"], dtype=torch.float64)
        scale = torch.as_tensor(preprocessing["scale"], dtype=torch.float64)
        # Separable (diagonal) affine: one (a_d, b_d) pair per coordinate, nothing mixes coordinates.
        assert shift.ndim == 1 and scale.ndim == 1, "Affine shift/scale must be vectors (diagonal map)"
        assert shift.shape == (self.dim,) and scale.shape == (self.dim,), (
            f"Affine shift/scale must have shape ({self.dim},), got {tuple(shift.shape)}, {tuple(scale.shape)}"
        )
        assert torch.isfinite(shift).all() and torch.isfinite(scale).all(), "Affine parameters must be finite"
        assert (scale > 0).all(), "Affine scale must be strictly positive"
        self.affine_a = 1.0 / scale  # z = a x + b
        self.affine_b = -shift / scale
        param = next(self.pc.parameters())
        self.raw_shift = shift.to(device=param.device, dtype=param.dtype)
        self.raw_scale = scale.to(device=param.device, dtype=param.dtype)
        self._prepared: dict[float, dict] = {}

    # ------------------------------------------------------------------ housekeeping
    @property
    def device(self) -> torch.device:
        return next(self.pc.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.pc.parameters()).dtype

    def to(
        self,
        device: torch.device | str,
        dtype: torch.dtype | None = None,
    ) -> "Flow2PCConditionalStudent":
        target = torch.device(device)
        if dtype is None:
            self.pc.to(target)
        else:
            self.pc.to(device=target, dtype=dtype)
        self.raw_shift = self.raw_shift.to(device=target, dtype=self.dtype)
        self.raw_scale = self.raw_scale.to(device=target, dtype=self.dtype)
        self._prepared.clear()
        return self

    def clear_cache(self) -> None:
        self._prepared.clear()

    def static_bytes(self) -> int:
        """Resident bytes: PC parameters + buffers + per-time prepared leaf/transition tensors."""
        tensors = [*self.pc.parameters(), *self.pc.buffers(), self.raw_shift, self.raw_scale]
        for cache in self._prepared.values():
            for value in cache.values():
                if torch.is_tensor(value):
                    tensors.append(value)
                elif isinstance(value, list):
                    for level in value:
                        tensors.extend(v for v in level.values() if torch.is_tensor(v))
        return _tensor_bytes(tensors)

    def _hclt_log_transitions(self) -> torch.Tensor:
        """Normalized parent->child log weights [D-1, H_parent, H_child] indexed by edge."""
        pc = self.pc
        if pc.sum_layer == "dense":
            return torch.log_softmax(pc.transition_logits, dim=-1)
        # Materialize the existing normalized Monarch operator (same construction as
        # experiments.pc_queries.DirectPC), batched over edges; rows are parents.
        n_edges, channels = pc.dim - 1, pc.num_latents
        operator = (
            torch.eye(channels, device=self.device, dtype=torch.float64)
            .expand(n_edges, channels, channels)
            .contiguous()
        )
        for layer in range(3):
            if layer:
                operator = operator.index_select(-1, pc.monarch_permutation)
            blocked = operator.reshape(n_edges, channels, pc.num_blocks, pc.block_size)
            weights = pc.monarch_logits[:, layer].double().softmax(-1)
            operator = torch.einsum("enoi,ebni->ebno", weights, blocked).flatten(2)
        return operator.transpose(1, 2).log().to(self.dtype)

    @torch.no_grad()
    def prepare(self, t: float) -> dict:
        """Cache time-t leaf parameters and (HCLT) log transitions / level schedules."""
        key = float(t)
        cached = self._prepared.get(key)
        if cached is not None:
            return cached
        dev, dtype = self.device, self.dtype
        t_tensor = torch.as_tensor(key, device=dev, dtype=dtype)
        if self.is_hclt:
            pc = self.pc
            mean, _, log_scale, _ = pc._leaf_component_parameters(t_tensor)
            mean, log_scale = mean[0], log_scale[0]  # [D, H, K]
            if pc.leaf_distribution == "gaussian-mixture":
                leaf_logw = torch.log_softmax(pc.leaf_mixture_logits, dim=-1)
            else:
                leaf_logw = torch.zeros_like(mean)
            mu_bar = (leaf_logw.exp() * mean).sum(dim=-1)  # E[z_d | h_d], [D, H]
            up_levels, down_levels = [], []
            for nodes in pc.levels:
                node_t = torch.tensor(nodes, device=dev, dtype=torch.long)
                is_root = nodes == [pc.root]
                level = {"nodes": node_t}
                if not is_root:
                    level["edges"] = pc.edge_by_node.index_select(0, node_t)
                    level["parents"] = pc.parents.index_select(0, node_t)
                up_levels.append(level)
                if not is_root:
                    down_levels.append(level)
            down_levels.reverse()
            cached = {
                "mean": mean,
                "log_scale": log_scale,
                "leaf_logw": leaf_logw,
                "mu_bar": mu_bar,
                "root_logw": torch.log_softmax(pc.root_logits, dim=0),
                "log_trans": self._hclt_log_transitions(),
                "up_levels": up_levels,
                "down_levels": down_levels,
            }
        else:
            mean, _, log_scale, _ = self.pc.leaf_parameters(t_tensor)  # [K, D]
            cached = {
                "mean": mean,
                "log_scale": log_scale,
                "mix_logw": torch.log_softmax(self.pc.mixture_logits, dim=0),
            }
        self._prepared[key] = cached
        return cached

    # ------------------------------------------------------------------ helpers
    def _split(self, x: torch.Tensor, mask: torch.Tensor):
        if x.ndim != 2 or len(x) == 0 or x.shape[1] != self.dim:
            raise ValueError(f"x must have shape [B, {self.dim}], got {tuple(x.shape)}")
        mask_bool = mask.to(device=self.device, dtype=torch.bool)
        if mask_bool.ndim != 1 or mask_bool.shape[0] != self.dim:
            raise ValueError("E2.2 expects one 1D observation mask of length D per call")
        hidden = (~mask_bool).nonzero(as_tuple=True)[0]
        if hidden.numel() == 0 or hidden.numel() == self.dim:
            raise ValueError("Observation mask must leave both O and U nonempty")
        x_cast = x.to(device=self.device, dtype=self.dtype)
        # Only observed coordinates are transformed; hidden entries never reach a leaf.
        z_obs = (x_cast - self.raw_shift) / self.raw_scale
        z = torch.where(mask_bool[None, :], z_obs, torch.zeros_like(z_obs))
        return mask_bool, hidden, z

    def _to_raw(self, z_hidden: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        return z_hidden * self.raw_scale[hidden] + self.raw_shift[hidden]

    def _masked_leaf(self, z: torch.Tensor, mask_bool: torch.Tensor, t: float) -> torch.Tensor:
        t_tensor = torch.as_tensor(float(t), device=self.device, dtype=self.dtype)
        leaf = self.pc._leaf_log_prob(z, t_tensor)  # [B, D, H]
        # log V(l) = 0 at hidden leaves: a normalized leaf integrates to one.
        return torch.where(mask_bool[None, :, None], leaf, torch.zeros_like(leaf))

    def _gaussian_posterior_logits(self, z, mask_bool, prep) -> torch.Tensor:
        mean_o = prep["mean"][:, mask_bool]  # [K, |O|]
        ls_o = prep["log_scale"][:, mask_bool]
        z_o = z[:, mask_bool]
        normalized = (z_o[:, None, :] - mean_o[None]) * torch.exp(-ls_o)[None]
        comp_ll = (-0.5 * (normalized.square() + LOG_2PI) - ls_o[None]).sum(dim=-1)  # [B, K]
        return prep["mix_logw"][None] + comp_ll

    def _upward_scores(self, leaf: torch.Tensor, prep: dict) -> torch.Tensor:
        """Per-node evidence scores log V(node, h) = leaf + incoming child messages, [B, D, H]."""
        incoming = torch.zeros_like(leaf)
        scores = torch.empty_like(leaf)
        log_trans = prep["log_trans"]
        for level in prep["up_levels"]:
            nodes = level["nodes"]
            node_scores = leaf.index_select(1, nodes) + incoming.index_select(1, nodes)
            scores[:, nodes] = node_scores
            if "edges" not in level:
                break
            # Reuse the circuit's own normalized sum layer (softmax of log-probs is identity).
            messages = self.pc._dense_sum(
                node_scores.transpose(0, 1).contiguous(), log_trans.index_select(0, level["edges"])
            )  # [n, B, H_parent]
            incoming.index_add_(1, level["parents"], messages.transpose(0, 1))
        return scores

    # ------------------------------------------------------------------ Task 1
    def conditional_mean(self, x: torch.Tensor, mask: torch.Tensor, t: float) -> torch.Tensor:
        """Exact E_hat_t[x_U | x_O] in raw coordinates, shape [B, |U|]."""
        prep = self.prepare(t)
        with torch.inference_mode(False):
            x = x.clone() if x.is_inference() else x
            mask_bool, hidden, z = self._split(x, mask)
            if self.is_hclt:
                with torch.no_grad():
                    leaf = self._masked_leaf(z, mask_bool, t)
                with torch.enable_grad():
                    leaf = leaf.detach().requires_grad_(True)
                    log_p = self.pc._circuit_log_prob(leaf)
                    (alpha,) = torch.autograd.grad(log_p.sum(), leaf)
                z_hat = (alpha.index_select(1, hidden) * prep["mu_bar"].index_select(0, hidden)[None]).sum(-1)
            else:
                with torch.no_grad():
                    posterior = torch.softmax(self._gaussian_posterior_logits(z, mask_bool, prep), dim=-1)
                    z_hat = posterior @ prep["mean"].index_select(1, hidden)
            return self._to_raw(z_hat.detach(), hidden)

    # ------------------------------------------------------------------ Task 2
    def conditional_sample(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        t: float,
        n_samples: int = 100,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw x_U ~ p_hat_t(x_U | x_O) in raw coordinates, shape [B, n_samples, |U|]."""
        n_samples = int(n_samples)
        if n_samples < 1:
            raise ValueError("n_samples must be positive")
        prep = self.prepare(t)
        with torch.inference_mode():
            mask_bool, hidden, z = self._split(x, mask)
            batch = z.shape[0]
            if not self.is_hclt:
                logits = self._gaussian_posterior_logits(z, mask_bool, prep)
                comps = torch.multinomial(
                    torch.softmax(logits, dim=-1), n_samples, replacement=True, generator=generator
                )  # [B, S]
                mean = prep["mean"].index_select(1, hidden)[comps]  # [B, S, |U|]
                log_scale = prep["log_scale"].index_select(1, hidden)[comps]
            else:
                pc = self.pc
                leaf = self._masked_leaf(z, mask_bool, t)
                scores = self._upward_scores(leaf, prep)
                channels = pc.num_latents
                states = torch.empty((batch, n_samples, self.dim), device=self.device, dtype=torch.long)
                root_logits = prep["root_logw"][None] + scores[:, pc.root]
                states[:, :, pc.root] = torch.multinomial(
                    torch.softmax(root_logits, dim=-1), n_samples, replacement=True, generator=generator
                )
                log_trans = prep["log_trans"]
                per_node = batch * n_samples * channels
                chunk = max(1, self.sample_chunk_elements // max(per_node, 1))
                for level in prep["down_levels"]:
                    nodes, edges, parents = level["nodes"], level["edges"], level["parents"]
                    for start in range(0, nodes.numel(), chunk):
                        n_piece = nodes[start : start + chunk]
                        e_piece = edges[start : start + chunk]
                        p_states = states.index_select(2, parents[start : start + chunk])  # [B, S, n]
                        # theta_{n,c|z_O} ∝ theta_{n,c} V(c): parent row of log weights + child score.
                        rows = log_trans[e_piece[None, None, :], p_states]  # [B, S, n, H]
                        logits = rows + scores.index_select(1, n_piece)[:, None]
                        states[:, :, n_piece] = _sample_categorical(logits, generator)
                h_states = states.index_select(2, hidden)  # [B, S, |U|]
                h_index = hidden[None, None, :]
                mean = prep["mean"][h_index, h_states]  # [B, S, |U|, K]
                log_scale = prep["log_scale"][h_index, h_states]
                if pc.leaf_distribution == "gaussian-mixture":
                    # Hidden leaf has no evidence: component posterior equals its prior weights.
                    comp = _sample_categorical(prep["leaf_logw"][h_index, h_states], generator)
                    mean = mean.gather(-1, comp[..., None])[..., 0]
                    log_scale = log_scale.gather(-1, comp[..., None])[..., 0]
                else:
                    mean, log_scale = mean[..., 0], log_scale[..., 0]
            noise = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)
            z_hidden = mean + torch.exp(log_scale) * noise
            return self._to_raw(z_hidden, hidden)


def load_e2_2_pair(config: dict, selection: dict):
    """Load frozen `(teacher, student, dataset)` for ALI-CFM, OTP-FM, MFM, or MMFM."""
    return load_e2_1_pair(config, selection)


__all__ = [
    "Flow2PCConditionalStudent",
    "RealHeldoutData",
    "TeacherSampleAdapter",
    "backbone_display_name",
    "dataset_times",
    "load_e2_2_pair",
    "resolve_e2_1_device",
    "select_time_indices",
]
