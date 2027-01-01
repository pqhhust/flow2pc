"""E2.2 runner following Flow2PC Experiment conventions (locking, SHA256 binding, CSV/JSON)."""

from __future__ import annotations

import fcntl
from pathlib import Path

import torch
import yaml

from flow2pc.experiments.e2_1.metrics import resolve_bank_rollout_mode
from flow2pc.experiments.e2_1.runner import _resolve_selection
from flow2pc.experiments.e2_2.adapters import (
    Flow2PCConditionalStudent,
    RealHeldoutData,
    TeacherSampleAdapter,
    backbone_display_name,
    dataset_times,
    load_e2_2_pair,
    resolve_e2_1_device,
    select_time_indices,
)
from flow2pc.experiments.e2_2.metrics import (
    TABLE4_COLUMNS,
    ConditionalBundle,
    benchmark_conditional_queries,
    format_kde_method_name,
    format_student_method_name,
    format_table4_markdown,
    write_outputs,
)
from flow2pc.experiments.io import write_csv
from flow2pc.experiments.selection import identity, implementation_identity, read_json
from flow2pc.utils.checkpoint import atomic_json, atomic_path
from flow2pc.utils.tracking import LocalLogger


def _not_applicable_table(backbone: str, bank_sizes: list[int]) -> list[dict]:
    methods = [format_kde_method_name(backbone, m) for m in bank_sizes] + [
        format_student_method_name(backbone)
    ]
    return [
        {"Method": name, **{col: "N/A" for col in TABLE4_COLUMNS if col != "Method"}}
        for name in methods
    ]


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
    settings = config["evaluation"]
    scientific = {k: v for k, v in config.items() if k not in ("device", "logging", "output")}
    binding = {
        "config": scientific,
        "teacher_sha256": selection["teacher_sha256"],
        "student_sha256": selection["student_sha256"],
        "implementation": implementation_identity(),
    }
    fingerprint = identity(binding)
    previous = read_json(output / "status.json")
    saved_binding = read_json(output / "binding.json")
    if saved_binding and saved_binding != binding:
        raise ValueError("Experiment inputs/code differ from saved outputs; select a new output.dir")
    if previous.get("status") == "complete":
        result = read_json(output / "results.json")
        if (
            previous.get("binding_sha256") != fingerprint
            or not (output / "summary.csv").is_file()
            or not (output / "table.csv").is_file()
            or not (output / "table.md").is_file()
            or result.get("selection", {}).get("student_sha256") != selection["student_sha256"]
        ):
            raise ValueError("Completed E2.2 artifacts are inconsistent")
        return result

    atomic_json(output / "binding.json", binding)
    atomic_json(output / "selection.json", selection)
    with atomic_path(output / "resolved_config.yaml") as temporary:
        temporary.write_text(yaml.safe_dump(config, sort_keys=False))
    atomic_json(output / "status.json", {"status": "running", "binding_sha256": fingerprint})

    logger = None
    try:
        exec_device = resolve_e2_1_device(config["device"], allow_cpu_fallback=False)
        runtime_config = {**config, "device": exec_device}
        teacher, student, dataset = load_e2_2_pair(runtime_config, selection)
        model_times_all, physical_times_all, _ = dataset_times(dataset)
        indices = select_time_indices(dataset, settings)
        eval_model_times = [model_times_all[i] for i in indices]
        eval_physical_times = [physical_times_all[i] for i in indices]
        method = config["teacher"]["name"]
        backbone = backbone_display_name(method)
        state_dim = int(dataset.dim)

        if state_dim < 2:
            reason = "D=1 has no nonempty observed/hidden split"
            audit = [
                {
                    "experiment": "e2_2",
                    "method": method,
                    "dataset": config["dataset"],
                    "time_index": idx,
                    "model_time": model_times_all[idx],
                    "physical_time": physical_times_all[idx],
                    "state_dim": state_dim,
                    "status": "not_applicable",
                    "reason": reason,
                    "device": exec_device,
                    "teacher_checkpoint": config["teacher"]["checkpoint"],
                    "student_checkpoint": selection["checkpoint"],
                }
                for idx in indices
            ]
            write_csv(output / "dataset_audit.csv", audit)
            if hasattr(dataset, "contract"):
                atomic_json(output / "dataset_contract.json", dataset.contract())
            na_table = _not_applicable_table(backbone, settings["kde_bank_sizes"])
            write_csv(output / "summary.csv", na_table)
            write_csv(output / "table.csv", na_table)
            with atomic_path(output / "table.md") as temporary:
                temporary.write_text(format_table4_markdown(na_table) + "\n")
            result = {
                "schema_version": 1,
                "experiment": "e2_2",
                "evaluation_mode": "heldout_real_conditional_queries",
                "applicable": False,
                "reason": reason,
                "method": method,
                "backbone": backbone,
                "dataset": config["dataset"],
                "device": exec_device,
                "output_dir": str(output),
                "seeds": settings["seeds"],
                "time_indices": indices,
                "selection": selection,
                "summary": [],
                "table": na_table,
            }
            atomic_json(output / "results.json", result)
            atomic_json(output / "status.json", {"status": "complete", "binding_sha256": fingerprint})
            print(format_table4_markdown(na_table), flush=True)
            return result

        real_data = RealHeldoutData(dataset, indices, settings["reference_split"])
        teacher_adapter = TeacherSampleAdapter(
            method,
            teacher,
            dataset,
            settings,
            device=exec_device,
            eval_times=eval_model_times,
        )
        effective_rollout_mode = resolve_bank_rollout_mode(
            settings["bank_rollout_mode"], len(eval_model_times), teacher_adapter
        )
        audit = [
            {
                "experiment": "e2_2",
                "method": method,
                "dataset": config["dataset"],
                "time_index": idx,
                "model_time": model_times_all[idx],
                "physical_time": physical_times_all[idx],
                "state_dim": state_dim,
                "reference_split": real_data.splits[idx],
                "n_available": real_data.counts[idx],
                "n_requested": settings["n_samples"],
                "n_effective": (
                    real_data.counts[idx]
                    if settings["n_samples"] == 0
                    else min(settings["n_samples"], real_data.counts[idx])
                ),
                "source_split": settings["source_split"],
                "query_batch_size": settings["query_batch_size"],
                "mask_ratios": ",".join(str(r) for r in settings["mask_ratios"]),
                "masks_per_ratio": settings["masks_per_ratio"],
                "exhaustive_mask_limit": settings["exhaustive_mask_limit"],
                "n_conditional_samples": settings["n_conditional_samples"],
                "bandwidth_m_mode": settings["bandwidth_m_mode"],
                "cv_max_points": settings["cv_max_points"],
                "bank_rollout_mode_requested": settings["bank_rollout_mode"],
                "bank_rollout_mode": effective_rollout_mode,
                "kde_bank_sizes": ",".join(str(m) for m in settings["kde_bank_sizes"]),
                "device": exec_device,
                "status": "ready",
                "teacher_checkpoint": config["teacher"]["checkpoint"],
                "student_checkpoint": selection["checkpoint"],
            }
            for idx in indices
        ]
        write_csv(output / "dataset_audit.csv", audit)
        if hasattr(dataset, "contract"):
            atomic_json(output / "dataset_contract.json", dataset.contract())

        logger = LocalLogger(output, config, append=(output / "metrics.jsonl").is_file())
        student_adapter = Flow2PCConditionalStudent(
            method,
            student,
            dataset,
            sample_chunk_elements=settings["pc_sample_chunk_elements"],
        )
        # Drop local handle so benchmark_conditional_queries can release teacher GPU memory.
        del teacher

        eval_dtype = torch.float64 if settings["dtype"] == "float64" else torch.float32
        print(
            f"E2.2 {method}/{config['dataset']}: benchmarking {backbone} Cond. KDE "
            f"{settings['kde_bank_sizes']} vs Flow2PC at {len(indices)} times x "
            f"{len(settings['mask_ratios'])} ratios (K={settings['masks_per_ratio']}, "
            f"S={settings['n_conditional_samples']}, batch={settings['query_batch_size']}, "
            f"rollout={effective_rollout_mode}, {len(settings['seeds'])} seeds, device={exec_device})",
            flush=True,
        )
        evaluation = benchmark_conditional_queries(
            [ConditionalBundle(backbone=backbone, teacher=teacher_adapter, student=student_adapter)],
            real_data,
            eval_model_times,
            seeds=settings["seeds"],
            n_samples=settings["n_samples"],
            kde_bank_sizes=settings["kde_bank_sizes"],
            mask_ratios=settings["mask_ratios"],
            masks_per_ratio=settings["masks_per_ratio"],
            exhaustive_mask_limit=settings["exhaustive_mask_limit"],
            n_conditional_samples=settings["n_conditional_samples"],
            query_batch_size=settings["query_batch_size"],
            warmup_iters=settings["warmup_iters"],
            device=exec_device,
            dtype=eval_dtype,
            std_ddof=settings["std_ddof"],
            physical_times=eval_physical_times,
            time_indices=indices,
            metadata={"experiment": "e2_2", "dataset": config["dataset"], "device": exec_device},
            bandwidth_m_mode=settings["bandwidth_m_mode"],
            cv_max_points=settings["cv_max_points"],
            bank_rollout_mode=settings["bank_rollout_mode"],
        )

        write_outputs(output, evaluation)
        write_csv(output / "table.csv", evaluation["table"])

        rendered_table = format_table4_markdown(evaluation["table"])
        print(rendered_table, flush=True)

        for row in evaluation["summary_detailed"]:
            logger.log(
                {
                    f"e2_2/summary/{row['method']}/{k}": v
                    for k, v in row.items()
                    if isinstance(v, (int, float))
                }
            )

        result = {
            "schema_version": 1,
            "experiment": "e2_2",
            "evaluation_mode": "heldout_real_conditional_queries",
            "applicable": True,
            "method": method,
            "backbone": backbone,
            "dataset": config["dataset"],
            "device": exec_device,
            "output_dir": str(output),
            "n_samples": settings["n_samples"],
            "kde_bank_sizes": settings["kde_bank_sizes"],
            "mask_ratios": settings["mask_ratios"],
            "masks_per_ratio": settings["masks_per_ratio"],
            "exhaustive_mask_limit": settings["exhaustive_mask_limit"],
            "n_conditional_samples": settings["n_conditional_samples"],
            "bandwidth_m_mode": settings["bandwidth_m_mode"],
            "cv_max_points": settings["cv_max_points"],
            "bank_rollout_mode_requested": settings["bank_rollout_mode"],
            "bank_rollout_mode": effective_rollout_mode,
            "latency_note": (
                "Infer_Latency_ms = warm conditional-mean latency (ms/q). Cold_Infer_Latency_ms "
                "amortizes per-t Setup_Time_s (ODE bank generation + optional CV for Cond. KDE; "
                "per-t prepare(t) for resident Flow2PC) over all conditional-mean queries at t. "
                "Under bank_rollout_mode='multi_time' (used by 'auto' when |T_eval| > 1), one "
                "shared ODE rollout from t_0 covers all evaluated times per (seed, M) and each t "
                "receives its equal share rollout_s / |T_eval| in by_time.csv; under 'single_time' "
                "(always used when |T_eval| == 1), each t integrates on demand from t_0."
            ),
            "vram_note": (
                "Peak_VRAM_GB = query-time static + dynamic peak VRAM. ode_bank_peak_vram_gb = "
                "PyTorch max_memory_allocated during Phase-1 teacher ODE sample-bank generation "
                "(0 for Flow2PC). Cold_VRAM_GB = max(ode_bank_peak_vram_gb, Peak_VRAM_GB)."
            ),
            "query_batch_size": settings["query_batch_size"],
            "warmup_iters": settings["warmup_iters"],
            "seeds": settings["seeds"],
            "time_indices": indices,
            "selection": selection,
            "summary": evaluation["summary_detailed"],
            "table": evaluation["table"],
        }
        atomic_json(output / "results.json", result)
        logger.close()
        logger = None
        atomic_json(output / "status.json", {"status": "complete", "binding_sha256": fingerprint})
        return result
    except BaseException as error:
        atomic_json(
            output / "status.json",
            {"status": "failed", "binding_sha256": fingerprint, "error": str(error)},
        )
        if logger is not None:
            logger.close(failed=True)
        raise
