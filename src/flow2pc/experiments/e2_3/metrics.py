"""E2.3 query worklists, synchronized timings, and observed break-even intervals."""

from __future__ import annotations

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
    """Run every K from zero; group equal masks to use the same batch cap for both methods."""
    rows = []
    for k in K_VALUES:
        def run_all():
            groups = defaultdict(list)
            for point, mask in worklist[:k]:
                groups[mask].append(point)
            n_done = 0
            for mask_id, indices in groups.items():
                mask = masks_gpu[mask_id]
                for start in range(0, len(indices), batch_size):
                    selected = torch.as_tensor(indices[start:start + batch_size], device=device)
                    output = query_fn(x_gpu.index_select(0, selected), mask)
                    if len(output) != len(selected):
                        raise ValueError("E2.3 query returned the wrong batch length")
                    n_done += len(selected)
            return n_done

        query_ms, n_done = timed(device, run_all)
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


def summarize(rows: list[dict]) -> list[dict]:
    """One table row per dataset/backbone/query type; mean across measured t and seeds."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["backbone"], row["query_type"])].append(row)
    table = []
    for (dataset, backbone, query_type), subset in sorted(grouped.items()):
        by_method_k = defaultdict(list)
        for row in subset:
            by_method_k[(row["method"], row["K"])].append(row)
        result = {"Dataset": dataset, "Backbone": backbone, "Query type": query_type}
        for method in METHODS:
            for k in K_VALUES:
                expected = {(r["time_index"], r["seed"]) for r in subset}
                actual = {(r["time_index"], r["seed"]) for r in by_method_k[(method, k)]}
                if actual != expected:
                    raise ValueError(f"Incomplete E2.3 measurements for {method}, K={k}")
        for k in K_VALUES:
            pairs = []
            for key in ("setup_ms", "total_ms"):
                vals = [sum(r[key] for r in by_method_k[(m, k)]) / len(by_method_k[(m, k)])
                        for m in METHODS]
                pairs.append(vals)
            result[f"Setup K={k} (KDE 1k / Flow2PC) ms"] = f"{pairs[0][0]:.3f} / {pairs[0][1]:.3f}"
            result[f"Total K={k} (KDE 1k / Flow2PC) ms"] = f"{pairs[1][0]:.3f} / {pairs[1][1]:.3f}"
            result[f"Winner K={k}"] = _winner(*pairs[1])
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
        table.append(result)
    return table


def markdown(rows: list[dict]) -> str:
    if not rows:
        return "_No E2.3 results._\n"
    keys = list(rows[0])
    lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join("---" for _ in keys) + " |"]
    lines.extend("| " + " | ".join(str(row[key]) for key in keys) + " |" for row in rows)
    return "\n".join(lines) + "\n"
