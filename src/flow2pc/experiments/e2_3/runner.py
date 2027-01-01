"""Checkpoint-bound E2.3 amortized query benchmark (MFM/MMFM phase)."""

from __future__ import annotations

import fcntl
from pathlib import Path

import torch
import yaml

from flow2pc.experiments.e2_1.adapters import (
    Flow2PCMarginalStudent, RealHeldoutData, TeacherSampleAdapter,
    backbone_display_name, dataset_times, load_e2_1_pair,
    resolve_e2_1_device, select_time_indices,
)
from flow2pc.experiments.e2_1.metrics import (
    _as_clean_2d_cpu, _clear_teacher_caches, _release_teacher_gpu, count_unique_rows,
    generate_observation_masks, kde_marginal_log_prob,
)
from flow2pc.experiments.e2_1.runner import _resolve_selection
from flow2pc.experiments.e2_2.adapters import Flow2PCConditionalStudent
from flow2pc.experiments.e2_2.kde import (
    cv_effective_count, effective_bank_count, kde_conditional_mean,
)
from flow2pc.experiments.e2_2.masks import build_mask_groups, mask_tensor
from flow2pc.experiments.e2_3.metrics import (
    K_VALUES, markdown, query_worklist, run_prefixes, summarize, summarize_by_time, timed,
)
from flow2pc.experiments.io import write_csv
from flow2pc.experiments.selection import identity, implementation_identity, read_json
from flow2pc.utils.checkpoint import atomic_json, atomic_path


def _masks(dim: int, seed: int, query_type: str, settings: dict) -> list[torch.Tensor]:
    if query_type == "marginal_log_prob":
        return [mask for _, mask in generate_observation_masks(
            dim, settings["mask_ratios"], settings["masks_per_ratio"], seed,
            mode=settings["mask_mode"],
        )]
    groups = build_mask_groups(
        dim, settings["mask_ratios"], seed=seed,
        masks_per_group=settings["masks_per_ratio"],
        exhaustive_limit=settings["exhaustive_mask_limit"],
    )
    return [mask_tensor(dim, observed) for group in groups for observed in group.masks]


def _record(results, *, config, backbone, query_type, time_index, model_time,
            physical_time, seed, method, setup_ms, query_rows):
    for k, n_queries, query_ms in query_rows:
        results.append({
            "dataset": config["dataset"], "backbone": backbone,
            "query_type": query_type, "time_index": time_index,
            "seed": seed, "K": k, "method": method,
            "n_queries": n_queries, "setup_ms": setup_ms,
            "query_ms": query_ms, "total_ms": setup_ms + query_ms,
            "model_time": model_time, "physical_time": physical_time,
        })


def _teacher_workload(adapter, x_cpu, masks_cpu, worklist, t, seed, kind,
                      settings, device, dtype):
    # Warm-up key is disjoint from the timed bank key. Clear cache to prevent a
    # previous workload at the same t/seed from making the ODE setup a cache hit.
    adapter.sample(2, t, 2**32 - 1)
    _clear_teacher_caches(adapter)
    masks_gpu = [mask.to(device) for mask in masks_cpu]
    x_gpu = x_cpu.to(device=device, dtype=dtype)

    def setup():
        bank_cpu = _as_clean_2d_cpu(adapter.sample(1000, t, seed), dtype, "E2.3 teacher bank")
        if bank_cpu.shape != (1000, x_cpu.shape[1]):
            raise ValueError("E2.3 teacher bank has the wrong shape")
        unique = count_unique_rows(bank_cpu)
        bank_gpu = bank_cpu.to(device=device, dtype=dtype)
        if kind == "marginal_log_prob":
            counts = unique if settings["kde_bandwidth_count"] == "unique" else None
        else:
            mode = settings["conditional_bandwidth_m_mode"]
            base = effective_bank_count(mode, bank_size=1000, n_unique=unique)
            counts = [
                float(base) if base is not None else cv_effective_count(
                    bank_gpu, mask, max_points=settings["cv_max_points"], seed=seed,
                )[0]
                for mask in masks_gpu
            ]
        return bank_gpu, unique, counts

    setup_ms, (bank_gpu, unique, counts) = timed(device, setup)
    if kind == "marginal_log_prob":
        query = lambda xb, mask: kde_marginal_log_prob(
            xb, bank_gpu, mask, bandwidth_count=counts,
        )
    else:
        mask_ids = {id(mask): i for i, mask in enumerate(masks_gpu)}
        query = lambda xb, mask: kde_conditional_mean(
            xb, bank_gpu, mask, counts[mask_ids[id(mask)]],
        )
    warm_batch = x_gpu[: min(int(settings["query_batch_size"]), len(x_gpu))]
    with torch.no_grad():
        for _ in range(settings["warmup_iters"]):
            query(warm_batch, masks_gpu[0])  # query-kernel warm-up at query batch size, outside clock
        rows = run_prefixes(query, x_gpu, masks_gpu, worklist,
                            settings["query_batch_size"], device)
    del bank_gpu, x_gpu
    _clear_teacher_caches(adapter)
    return setup_ms, rows, unique


def _student_workload(student, x_cpu, masks_cpu, worklist, t, kind,
                      settings, device, dtype):
    # The two adapters share the same frozen PC but own separate affine tensors.
    student.to("cpu")
    if hasattr(student, "clear_cache"):
        student.clear_cache()
    masks_gpu = [mask.to(device) for mask in masks_cpu]
    x_gpu = x_cpu.to(device=device, dtype=dtype)

    def prepare():
        student.to(device)
        if kind == "conditional_mean":
            with torch.no_grad():
                student.prepare(t)

    # Separate untimed warm-up of the transfer and preparation kernels.
    prepare()
    student.to("cpu")
    if hasattr(student, "clear_cache"):
        student.clear_cache()
    setup_ms, _ = timed(device, prepare)
    query = (lambda xb, mask: student.marginal_log_prob(xb, mask, t)) if kind == "marginal_log_prob" \
        else (lambda xb, mask: student.conditional_mean(xb, mask, t))
    warm_batch = x_gpu[: min(int(settings["query_batch_size"]), len(x_gpu))]
    for _ in range(settings["warmup_iters"]):
        query(warm_batch, masks_gpu[0])  # separate untimed query warm-up at query batch size
    rows = run_prefixes(query, x_gpu, masks_gpu, worklist,
                        settings["query_batch_size"], device)
    student.to("cpu")
    if hasattr(student, "clear_cache"):
        student.clear_cache()
    del x_gpu
    return setup_ms, rows


def run(config: dict) -> dict:
    selection = _resolve_selection(config)
    output = Path(config["output"]["dir"])
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".experiment.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another experiment worker owns {output}") from error
        return _run(config, selection, output)


def _run(config: dict, selection: dict, output: Path) -> dict:
    scientific = {k: v for k, v in config.items() if k not in ("device", "logging", "output")}
    binding = {"config": scientific, "selection": selection,
               "implementation": implementation_identity()}
    fingerprint = identity(binding)
    previous = read_json(output / "status.json")
    saved = read_json(output / "binding.json")
    if saved and saved != binding:
        raise ValueError("E2.3 inputs/code differ from this output; select a new output.dir")
    if previous.get("status") == "complete":
        if (previous.get("binding_sha256") != fingerprint or
                not all((output / p).is_file() for p in
                        ("raw_records.csv", "table.csv", "table.md", "results.json"))):
            raise ValueError("Completed E2.3 artifacts are inconsistent")
        return read_json(output / "results.json")
    atomic_json(output / "binding.json", binding)
    atomic_json(output / "selection.json", selection)
    with atomic_path(output / "resolved_config.yaml") as path:
        path.write_text(yaml.safe_dump(config, sort_keys=False))
    atomic_json(output / "status.json", {"status": "running", "binding_sha256": fingerprint})
    try:
        settings = config["evaluation"]
        resolved_device = resolve_e2_1_device(config["device"], allow_cpu_fallback=False)
        device = torch.device(resolved_device)
        dtype = torch.float64 if settings["dtype"] == "float64" else torch.float32
        runtime_config = {**config, "device": resolved_device}
        teacher, pc, dataset = load_e2_1_pair(runtime_config, selection)
        model_times, physical_times, _ = dataset_times(dataset)
        indices = select_time_indices(dataset, settings)
        eval_model_times = [float(model_times[i]) for i in indices]
        data = RealHeldoutData(dataset, indices, settings["reference_split"])
        method = config["teacher"]["name"]
        backbone = backbone_display_name(method)
        adapter = TeacherSampleAdapter(
            method,
            teacher,
            dataset,
            settings,
            device=resolved_device,
            eval_times=eval_model_times,
        )
        pc.to("cpu")
        records, audit = [], []
        cases = []
        for index in indices:
            t = float(model_times[index])
            for seed in settings["seeds"]:
                x_cpu = _as_clean_2d_cpu(data.get_samples(t, settings["n_samples"], seed),
                                         dtype, "E2.3 held-out real points")
                for kind in ("marginal_log_prob", "conditional_mean"):
                    if kind == "conditional_mean" and dataset.dim < 2:
                        audit.append({"dataset": config["dataset"], "backbone": backbone,
                                      "query_type": kind, "time_index": index,
                                      "model_time": t, "physical_time": physical_times[index],
                                      "seed": seed, "status": "not_applicable",
                                      "reason": "D=1 has no nonempty observed/hidden split"})
                        continue
                    masks = _masks(int(dataset.dim), seed, kind, settings)
                    worklist = query_worklist(len(x_cpu), len(masks))
                    cases.append((index, t, seed, x_cpu, kind, masks, worklist))
                    point_ids = torch.unique(x_cpu, dim=0, return_inverse=True)[1].tolist()
                    unique_pairs = len({(point_ids[p], m) for p, m in worklist})
                    audit.append({"dataset": config["dataset"], "backbone": backbone,
                                  "query_type": kind, "time_index": index,
                                  "model_time": t, "physical_time": physical_times[index],
                                  "seed": seed, "reference_split": data.splits[index],
                                  "n_real": len(x_cpu), "n_masks": len(masks),
                                  "n_unique_pairs": unique_pairs,
                                  "n_repeated_pairs": len(worklist) - unique_pairs,
                                  "source_split": settings["source_split"],
                                  "status": "ready"})
        # Teacher workloads first: release the ODE model before placing the PC on GPU.
        for index, t, seed, x_cpu, kind, masks, worklist in cases:
            setup, rows, unique = _teacher_workload(adapter, x_cpu, masks, worklist,
                                                    t, seed, kind, settings, device, dtype)
            _record(records, config=config, backbone=backbone, query_type=kind,
                    time_index=index, model_time=t, physical_time=physical_times[index],
                    seed=seed, method="KDE 1k", setup_ms=setup, query_rows=rows)
            for item in audit:
                if (item.get("time_index"), item.get("seed"), item.get("query_type")) == (index, seed, kind):
                    item["bank_unique_rows"] = unique
                    item["bandwidth_mode"] = (settings["kde_bandwidth_count"] if kind == "marginal_log_prob"
                                               else settings["conditional_bandwidth_m_mode"])
                    break
        _release_teacher_gpu(adapter, device.type == "cuda")
        del teacher, adapter
        for index, t, seed, x_cpu, kind, masks, worklist in cases:
            student = (Flow2PCMarginalStudent(method, pc, dataset) if kind == "marginal_log_prob"
                       else Flow2PCConditionalStudent(method, pc, dataset))
            setup, rows = _student_workload(student, x_cpu, masks, worklist, t,
                                            kind, settings, device, dtype)
            _record(records, config=config, backbone=backbone, query_type=kind,
                    time_index=index, model_time=t, physical_time=physical_times[index],
                    seed=seed, method="Flow2PC", setup_ms=setup, query_rows=rows)
            del student
        table = summarize(records, std_ddof=settings["std_ddof"])
        seen_na: set[tuple[str, str, str]] = set()
        for item in audit:
            if item["status"] == "not_applicable":
                na_key = (item["dataset"], item["backbone"], item["query_type"])
                if na_key in seen_na:
                    continue
                seen_na.add(na_key)
                na = {
                    "Dataset": item["dataset"],
                    "Backbone": item["backbone"],
                    "Query type": item["query_type"],
                    "Setup (KDE 1k / Flow2PC) ms": "N/A",
                }
                for k in K_VALUES:
                    na[f"Total K={k} (KDE 1k / Flow2PC) ms"] = "N/A"
                    na[f"Winner K={k}"] = "N/A"
                na["Break-even K"] = item["reason"]
                table.append(na)
        table.sort(key=lambda row: (row["Dataset"], row["Backbone"], row["Query type"]))
        write_csv(output / "raw_records.csv", records)
        write_csv(output / "dataset_audit.csv", audit)
        write_csv(output / "table.csv", table)
        if len(indices) > 1:
            by_time = summarize_by_time(records, std_ddof=settings["std_ddof"])
            seen_na_time: set[tuple[str, str, str, int]] = set()
            for item in audit:
                if item["status"] == "not_applicable":
                    na_t_key = (
                        item["dataset"],
                        item["backbone"],
                        item["query_type"],
                        int(item["time_index"]),
                    )
                    if na_t_key in seen_na_time:
                        continue
                    seen_na_time.add(na_t_key)
                    t_idx_val = int(item["time_index"])
                    na_t = {
                        "Dataset": item["dataset"],
                        "Backbone": item["backbone"],
                        "Query type": item["query_type"],
                        "Time index": t_idx_val,
                        "Model time": float(model_times[t_idx_val]),
                        "Physical time": float(physical_times[t_idx_val]),
                        "Setup (KDE 1k / Flow2PC) ms": "N/A",
                    }
                    for k in K_VALUES:
                        na_t[f"Total K={k} (KDE 1k / Flow2PC) ms"] = "N/A"
                        na_t[f"Winner K={k}"] = "N/A"
                    na_t["Break-even K"] = item["reason"]
                    by_time.append(na_t)
            by_time.sort(
                key=lambda row: (row["Dataset"], row["Backbone"], row["Query type"], row["Time index"])
            )
            write_csv(output / "by_time.csv", by_time)
        with atomic_path(output / "table.md") as path:
            path.write_text(markdown(table))
        result = {"experiment": "e2_3", "dataset": config["dataset"],
                  "backbone": backbone, "time_indices": indices, "seeds": settings["seeds"],
                  "K_values": list(K_VALUES), "query_batch_size": settings["query_batch_size"],
                  "selection": selection, "output_dir": str(output), "table": table}
        atomic_json(output / "results.json", result)
        atomic_json(output / "status.json", {"status": "complete", "binding_sha256": fingerprint})
        print(markdown(table), flush=True)
        return result
    except BaseException as error:
        atomic_json(output / "status.json", {"status": "failed", "binding_sha256": fingerprint,
                                              "error": str(error)})
        raise
