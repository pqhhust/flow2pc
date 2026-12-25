"""E2.2 observation-mask selection with |O| de-duplication (torch-free except tensors out)."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


def observed_count(dim: int, ratio: float) -> int:
    """|O| = max(1, min(D - 1, round(r * D))) (Python banker's rounding, as in E2.1)."""
    if type(dim) is not int or dim < 2:
        raise ValueError(f"E2.2 conditional queries need D >= 2, got {dim!r}")
    return max(1, min(dim - 1, int(round(float(ratio) * dim))))


@dataclass(frozen=True)
class MaskGroup:
    """All masks sharing one distinct observed count |O|."""

    obs_dim: int
    hidden_dim: int
    ratios: tuple[float, ...]  # every requested ratio that maps to this |O|
    selection: str  # "exhaustive" or "random"
    n_subsets: int  # C(D, |O|)
    masks: tuple[tuple[int, ...], ...]  # sorted observed coordinates per mask

    @property
    def ratio_label(self) -> str:
        return ",".join(f"{r:g}" for r in self.ratios)


def deduplicated_observed_counts(dim: int, ratios: Sequence[float]) -> list[tuple[int, tuple[float, ...]]]:
    """Map ratios to |O| and merge ratios that collide (e.g. D = 2 -> one group |O| = 1)."""
    if not ratios:
        raise ValueError("mask ratios must be nonempty")
    groups: dict[int, list[float]] = {}
    for raw in ratios:
        ratio = float(raw)
        if not 0.0 < ratio < 1.0:
            raise ValueError(f"mask ratio must lie in (0, 1), got {ratio!r}")
        groups.setdefault(observed_count(dim, ratio), []).append(ratio)
    return [(n_obs, tuple(rs)) for n_obs, rs in groups.items()]


def select_masks(
    dim: int,
    obs_dim: int,
    *,
    seed: int,
    masks_per_group: int = 5,
    exhaustive_limit: int = 10,
) -> tuple[str, list[tuple[int, ...]]]:
    """Exhaustive lexicographic enumeration if C(D,|O|) <= K_max, else K distinct seeded draws."""
    if not 1 <= obs_dim <= dim - 1:
        raise ValueError(f"|O| must lie in [1, D-1], got {obs_dim} for D={dim}")
    if masks_per_group < 1 or exhaustive_limit < 1:
        raise ValueError("masks_per_group and exhaustive_limit must be positive")
    n_subsets = math.comb(dim, obs_dim)
    if n_subsets <= exhaustive_limit:
        return "exhaustive", list(itertools.combinations(range(dim), obs_dim))
    if n_subsets <= masks_per_group:  # only reachable when K > K_max
        return "exhaustive", list(itertools.combinations(range(dim), obs_dim))
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(dim), int(obs_dim), 2202]))
    chosen: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    while len(chosen) < masks_per_group:
        subset = tuple(sorted(int(i) for i in rng.choice(dim, size=obs_dim, replace=False)))
        if subset not in seen:
            seen.add(subset)
            chosen.append(subset)
    return "random", chosen


def build_mask_groups(
    dim: int,
    ratios: Sequence[float],
    *,
    seed: int,
    masks_per_group: int = 5,
    exhaustive_limit: int = 10,
) -> list[MaskGroup]:
    groups = []
    for obs_dim, merged in deduplicated_observed_counts(dim, ratios):
        mode, masks = select_masks(
            dim,
            obs_dim,
            seed=seed,
            masks_per_group=masks_per_group,
            exhaustive_limit=exhaustive_limit,
        )
        groups.append(
            MaskGroup(
                obs_dim=obs_dim,
                hidden_dim=dim - obs_dim,
                ratios=merged,
                selection=mode,
                n_subsets=math.comb(dim, obs_dim),
                masks=tuple(masks),
            )
        )
    return groups


def mask_tensor(dim: int, observed: Sequence[int]):
    import torch

    mask = torch.zeros(dim, dtype=torch.bool)
    mask[list(observed)] = True
    return mask
