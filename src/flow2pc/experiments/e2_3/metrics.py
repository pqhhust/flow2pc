"""E2.3 query worklists, synchronized timings, and observed break-even intervals."""

from __future__ import annotations

import math
import time
from collections import defaultdict

import torch

K_VALUES = (1, 10, 100, 1000, 10000)
METHODS = ("KDE 1k", "Flow2PC")


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(device: torch.device, fn):
    synchronize(device)
    start = time.perf_counter()
    value = fn()
    synchronize(device)
    return (time.perf_counter() - start) * 1000.0, value


def query_worklist(n_real: int, n_masks: int) -> list[tuple[int, int]]:
    """Deterministic cyclic Cartesian list; prefixes are shared by both methods."""
    if n_real < 1 or n_masks < 1:
        raise ValueError("E2.3 needs real points and observation masks")
    return [((i // n_masks) % n_real, i % n_masks) for i in range(K_VALUES[-1])]


def run_prefixes(query_fn, x_gpu, masks_gpu, worklist, batch_size, device):
    """Run every K from zero; pre-group/pre-stage batches outside the timer."""
    rows = []
    for k in K_VALUES:
        groups: dict[int, list[int]] = defaultdict(list)
        for point, mask_id in worklist[:k]:
            groups[mask_id].append(point)
        staged_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for mask_id, indices in groups.items():
            mask = masks_gpu[mask_id]
            for start in range(0, len(indices), batch_size):
                selected = torch.as_tensor(
                    indices[start : start + batch_size],
                    dtype=torch.long,
                    device=device,
                )
                staged_batches.append((x_gpu.index_select(0, selected), mask))

        def run_all():
            n_done = 0
            for x_batch, mask in staged_batches:
                output = query_fn(x_batch, mask)
                if len(output) != len(x_batch):
                    raise ValueError("E2.3 query returned the wrong batch length")
                n_done += len(x_batch)
            return n_done

        query_ms, n_done = timed(device, run_all)
        del staged_batches
        if n_done != k:
            raise ValueError(f"E2.3 ran {n_done} queries, expected {k}")
        rows.append((k, n_done, query_ms))
    return rows


def _winner(kde_ms: float, pc_ms: float) -> str:
    if kde_ms < pc_ms:
        return METHODS[0]
    if pc_ms < kde_ms:
        return METHODS[1]
    return "tie"


def _mean_std(values: list[float], ddof: int = 1) -> tuple[float, float]:
    n = len(values)
    mean = sum(values) / float(n)
    if n <= 1:
        return mean, 0.0
    effective_ddof = ddof if n > ddof else 0
    variance = sum((v - mean) ** 2 for v in values) / float(n - effective_ddof)
    return mean, math.sqrt(max(variance, 0.0))


def _format_pair(kde_stats: tuple[float, float], pc_stats: tuple[float, float]) -> str:
    return (
        f"{kde_stats[0]:.3f} ± {kde_stats[1]:.3f} / "
        f"{pc_stats[0]:.3f} ± {pc_stats[1]:.3f}"
    )


def _summarize_subset(
    subset: list[dict],
    *,
    base_row: dict,
    std_ddof: int = 1,
) -> dict:
    by_method_k = defaultdict(list)
    for row in subset:
        by_method_k[(row["method"], row["K"])].append(row)
    expected = {(r["time_index"], r["seed"]) for r in subset}
    for method in METHODS:
        for k in K_VALUES:
            actual = {(r["time_index"], r["seed"]) for r in by_method_k[(method, k)]}
            if actual != expected:
                raise ValueError(f"Incomplete E2.3 measurements for {method}, K={k}")

    seeds = sorted({r["seed"] for r in subset})
    result = dict(base_row)

    # Setup is measured once per (time_index, seed, method) and shared across all K.
    setup_stats: dict[str, tuple[float, float]] = {}
    for method in METHODS:
        per_seed_setup = []
        for seed in seeds:
            seed_rows = [r for r in by_method_k[(method, K_VALUES[0])] if r["seed"] == seed]
            per_seed_setup.append(sum(r["setup_ms"] for r in seed_rows) / float(len(seed_rows)))
        setup_stats[method] = _mean_std(per_seed_setup, ddof=std_ddof)
    result["Setup (KDE 1k / Flow2PC) ms"] = _format_pair(
        setup_stats[METHODS[0]], setup_stats[METHODS[1]]
    )

    for k in K_VALUES:
        total_stats: dict[str, tuple[float, float]] = {}
        for method in METHODS:
            per_seed_total = []
            for seed in seeds:
                seed_rows = [r for r in by_method_k[(method, k)] if r["seed"] == seed]
                per_seed_total.append(sum(r["total_ms"] for r in seed_rows) / float(len(seed_rows)))
            total_stats[method] = _mean_std(per_seed_total, ddof=std_ddof)
        result[f"Total K={k} (KDE 1k / Flow2PC) ms"] = _format_pair(
            total_stats[METHODS[0]], total_stats[METHODS[1]]
        )
        result[f"Winner K={k}"] = _winner(total_stats[METHODS[0]][0], total_stats[METHODS[1]][0])

    changes = []
    previous_k, previous_winner = K_VALUES[0], result[f"Winner K={K_VALUES[0]}"]
    for k in K_VALUES[1:]:
        winner = result[f"Winner K={k}"]
        if winner != previous_winner:
            changes.append(f"{winner} bắt đầu tại ({previous_k}, {k}] (từ {previous_winner})")
        previous_k, previous_winner = k, winner
    result["Break-even K"] = "; ".join(changes) if changes else (
        f"{previous_winner} nhanh hơn trên dải đã đo" if previous_winner != "tie"
        else "Hòa trên dải đã đo"
    )
    return result


def summarize(rows: list[dict], *, std_ddof: int = 1) -> list[dict]:
    """One table row per dataset/backbone/query type; macro-averaged over t per seed, mean ± std over seeds."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["backbone"], row["query_type"])].append(row)
    table = []
    for (dataset, backbone, query_type), subset in sorted(grouped.items()):
        table.append(
            _summarize_subset(
                subset,
                base_row={"Dataset": dataset, "Backbone": backbone, "Query type": query_type},
                std_ddof=std_ddof,
            )
        )
    return table


def summarize_by_time(rows: list[dict], *, std_ddof: int = 1) -> list[dict]:
    """One table row per dataset/backbone/query type/time index; mean ± std over seeds."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["backbone"], row["query_type"], row["time_index"])].append(row)
    table = []
    for (dataset, backbone, query_type, time_index), subset in sorted(grouped.items()):
        table.append(
            _summarize_subset(
                subset,
                base_row={
                    "Dataset": dataset,
                    "Backbone": backbone,
                    "Query type": query_type,
                    "Time index": time_index,
                    "Model time": subset[0]["model_time"],
                    "Physical time": subset[0]["physical_time"],
                },
                std_ddof=std_ddof,
            )
        )
    return table


def markdown(rows: list[dict]) -> str:
    if not rows:
        return "_No E2.3 results._\n"
    keys = list(rows[0])
    lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join("---" for _ in keys) + " |"]
    lines.extend("| " + " | ".join(str(row[key]) for key in keys) + " |" for row in rows)
    return "\n".join(lines) + "\n"
