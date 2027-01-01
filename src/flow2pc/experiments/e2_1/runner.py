"""E2.1 runner following Flow2PC Experiment conventions (locking, SHA256 binding, CSV/JSON)."""

from __future__ import annotations

import fcntl
from pathlib import Path

import torch
import yaml

from flow2pc.experiments.e2_1.adapters import (
    Flow2PCMarginalStudent,
    RealHeldoutData,
    TeacherSampleAdapter,
    backbone_display_name,
    dataset_times,
    load_e2_1_pair,
    resolve_e2_1_device,
    select_time_indices,
)
from flow2pc.experiments.e2_1.metrics import (
    BackboneBundle,
    benchmark_marginal_queries,
    format_summary_table,
    resolve_bank_rollout_mode,
    resolve_mask_mode,
)
from flow2pc.experiments.io import write_csv
from flow2pc.experiments.selection import (
    digest,
    identity,
    implementation_identity,
    read_json,
    select_student,
)
from flow2pc.utils.checkpoint import atomic_json, atomic_path
from flow2pc.utils.tracking import LocalLogger


def _resolve_selection(config: dict) -> dict:
    method = config["teacher"]["name"]
    if method in ("alicfm", "otpfm") and config["selection"].get("student_roots"):
        selection = select_student(config)
        selection["student_sha256"] = digest(selection["checkpoint"])
        return selection

    pinned = config["selection"].get("pinned_checkpoint")
    if not pinned:
        raise ValueError(
            f"For {method}, set selection.pinned_checkpoint to the frozen student best.pt"
        )
    student_path = Path(pinned)
    teacher_path = Path(config["teacher"]["checkpoint"])
    if not student_path.is_file():
        raise ValueError(f"Missing student checkpoint: {student_path}")
    if not teacher_path.is_file():
        raise ValueError(f"Missing teacher checkpoint: {teacher_path}")
    student_sha = digest(student_path)
    expected_sha = config["selection"].get("pinned_checkpoint_sha256")
    if expected_sha and student_sha != expected_sha:
        raise ValueError("Pinned student checkpoint SHA256 mismatch")
    return {
        "checkpoint": str(student_path.resolve()),
        "run_dir": str(student_path.resolve().parent.parent),
        "teacher_sha256": digest(teacher_path),
        "student_sha256": student_sha,
        "metric": config["selection"]["metric"],
        "across_runs_selection": "explicit pinned checkpoint",
        "data_reuse": "retrospective evaluation on frozen checkpoints",
    }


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
            or result.get("selection", {}).get("student_sha256") != selection["student_sha256"]
        ):
            raise ValueError("Completed E2.1 artifacts are inconsistent")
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
        teacher, student, dataset = load_e2_1_pair(runtime_config, selection)
        model_times_all, physical_times_all, _ = dataset_times(dataset)
        indices = select_time_indices(dataset, settings)
        eval_model_times = [model_times_all[i] for i in indices]
        eval_physical_times = [physical_times_all[i] for i in indices]
        effective_mask_mode = resolve_mask_mode(int(dataset.dim), settings["mask_mode"])

        real_data = RealHeldoutData(dataset, indices, settings["reference_split"])
        method = config["teacher"]["name"]
        backbone = backbone_display_name(method)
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
                "experiment": "e2_1",
                "method": config["teacher"]["name"],
                "dataset": config["dataset"],
                "time_index": idx,
                "model_time": model_times_all[idx],
                "physical_time": physical_times_all[idx],
                "state_dim": int(dataset.dim),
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
                "mask_mode_requested": settings["mask_mode"],
                "mask_mode": effective_mask_mode,
                "kde_bandwidth_count": settings["kde_bandwidth_count"],
                "bank_rollout_mode_requested": settings["bank_rollout_mode"],
                "bank_rollout_mode": effective_rollout_mode,
                "kde_bank_sizes": ",".join(str(m) for m in settings["kde_bank_sizes"]),
                "device": exec_device,
                "teacher_checkpoint": config["teacher"]["checkpoint"],
                "student_checkpoint": selection["checkpoint"],
            }
            for idx in indices
        ]
        write_csv(output / "dataset_audit.csv", audit)
        if hasattr(dataset, "contract"):
            atomic_json(output / "dataset_contract.json", dataset.contract())

        logger = LocalLogger(output, config, append=(output / "metrics.jsonl").is_file())
        student_adapter = Flow2PCMarginalStudent(method, student, dataset)
        # Drop local handle so benchmark_marginal_queries can move/release teacher after sampling.
        del teacher

        eval_dtype = torch.float64 if settings["dtype"] == "float64" else torch.float32
        print(
            f"E2.1 {method}/{config['dataset']}: benchmarking {backbone} KDE {settings['kde_bank_sizes']} "
            f"vs Flow2PC at {len(indices)} times x {len(settings['mask_ratios'])} ratios "
            f"(K={settings['masks_per_ratio']}, batch={settings['query_batch_size']}, "
            f"rollout={effective_rollout_mode}, {len(settings['seeds'])} seeds, device={exec_device})",
            flush=True,
        )
        evaluation = benchmark_marginal_queries(
            [BackboneBundle(backbone=backbone, teacher=teacher_adapter, student=student_adapter)],
            real_data,
            eval_model_times,
            seeds=settings["seeds"],
            n_samples=settings["n_samples"],
            kde_bank_sizes=settings["kde_bank_sizes"],
            mask_ratios=settings["mask_ratios"],
            masks_per_ratio=settings["masks_per_ratio"],
            query_batch_size=settings["query_batch_size"],
            warmup_iters=settings["warmup_iters"],
            device=exec_device,
            dtype=eval_dtype,
            std_ddof=settings["std_ddof"],
            physical_times=eval_physical_times,
            time_indices=indices,
            metadata={"experiment": "e2_1", "dataset": config["dataset"], "device": exec_device},
            mask_mode=settings["mask_mode"],
            kde_bandwidth_count=settings["kde_bandwidth_count"],
            bank_rollout_mode=settings["bank_rollout_mode"],
        )

        write_csv(output / "raw_records.csv", evaluation["raw"])
        write_csv(output / "per_seed.csv", evaluation["per_seed"])
        write_csv(output / "by_ratio.csv", evaluation["by_ratio"])
        write_csv(output / "by_time.csv", evaluation["by_time"])
        write_csv(output / "summary.csv", evaluation["summary"])
        write_csv(output / "table.csv", evaluation["table"])

        rendered_table = format_summary_table(evaluation["table"])
        print(rendered_table, flush=True)

        for row in evaluation["summary"]:
            logger.log(
                {
                    f"e2_1/summary/{row['method']}/{k}": v
                    for k, v in row.items()
                    if isinstance(v, (int, float))
                }
            )

        result = {
            "schema_version": 1,
            "experiment": "e2_1",
            "evaluation_mode": "heldout_real_marginal_queries",
            "method": method,
            "backbone": backbone,
            "dataset": config["dataset"],
            "device": exec_device,
            "output_dir": str(output),
            "n_samples": settings["n_samples"],
            "kde_bank_sizes": settings["kde_bank_sizes"],
            "mask_ratios": settings["mask_ratios"],
            "masks_per_ratio": settings["masks_per_ratio"],
            "mask_mode_requested": settings["mask_mode"],
            "mask_mode": effective_mask_mode,
            "kde_bandwidth_count": settings["kde_bandwidth_count"],
            "bank_rollout_mode_requested": settings["bank_rollout_mode"],
            "bank_rollout_mode": effective_rollout_mode,
            "latency_note": (
                "Latency = timed query loop on pre-generated teacher banks (warm). Cold latency adds "
                "the timed teacher ODE sample-bank generation that KDE needs (Flow2PC has no bank, so "
                "its cold and warm latency coincide). Cold latency amortizes the bank over all "
                "(mask, point) queries at t. Under bank_rollout_mode='multi_time' (used by 'auto' "
                "when |T_eval| > 1), one shared ODE rollout from t_0 covers all evaluated times per "
                "(seed, M) and each t receives its equal share rollout_ms / |T_eval| in by_time.csv; "
                "under 'single_time' (always used when |T_eval| == 1), each t integrates on demand "
                "from t_0. ODE bank per t (ms) = bank generation time per time point t (not amortized "
                "over queries). Time-to-first-batch (ms) = ODE bank per t + one query batch for KDE, "
                "one query batch for Flow2PC."
            ),
            "vram_note": (
                "Peak VRAM (GB) = warm query-loop peak allocated VRAM. ODE bank peak VRAM (GB) = "
                "PyTorch max_memory_allocated during Phase-1 teacher ODE sample-bank generation "
                "(0 for Flow2PC). Cold VRAM (GB) = max(ODE bank peak VRAM, Query peak VRAM)."
            ),
            "query_batch_size": settings["query_batch_size"],
            "warmup_iters": settings["warmup_iters"],
            "seeds": settings["seeds"],
            "time_indices": indices,
            "selection": selection,
            "summary": evaluation["summary"],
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
