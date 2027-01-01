"""E1.1 runner following Flow2PC Experiment 3 conventions (locking, binding, CSV/JSON)."""

from __future__ import annotations

import fcntl
from pathlib import Path

import yaml

from flow2pc.experiments.e1_1.adapters import (
    Flow2PCStudentAdapter,
    ODETeacherAdapter,
    RealMarginalSampler,
    dataset_times,
    load_e1_1_pair,
    select_time_indices,
)
from flow2pc.experiments.e1_1.metrics import evaluate_models, format_summary_table
from flow2pc.experiments.e1_1.teacher_kde import evaluate_teacher_kde_nll, merge_after_teacher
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


def _attach_teacher_kde(evaluation: dict, kde: dict, teacher_name: str, bank_size: int) -> dict:
    """Put one KDE estimate in the teacher NLL column and retain other bank rows."""
    kde_name = next(
        row["method"] for row in kde["summary"] if row["kde_bank_size"] == bank_size
    )
    per_seed = {
        (row["time_index"], row["seed"]): row
        for row in kde["per_seed"] if row["method"] == kde_name
    }
    by_time = {
        row["time_index"]: row for row in kde["by_time"] if row["method"] == kde_name
    }
    kde_summary = next(row for row in kde["summary"] if row["method"] == kde_name)
    kde_table = next(row for row in kde["table"] if row["Method"] == kde_name)

    def extra(rows: list[dict], key: str) -> list[dict]:
        return [row for row in rows if row[key] != kde_name]

    return {
        "per_seed": [
            {**row, "nll": per_seed[row["time_index"], row["seed"]]["nll"],
             "nll_estimator": "gaussian_kde_full_dim", "kde_bank_size": bank_size}
            if row["method"] == teacher_name else row
            for row in evaluation["per_seed"]
        ] + extra(kde["per_seed"], "method"),
        "by_time": [
            {**row, "nll_mean": by_time[row["time_index"]]["nll_mean"],
             "nll_std": by_time[row["time_index"]]["nll_std"],
             "nll_formatted": by_time[row["time_index"]]["nll_formatted"],
             "nll_estimator": "gaussian_kde_full_dim", "kde_bank_size": bank_size}
            if row["method"] == teacher_name else row
            for row in evaluation["by_time"]
        ] + extra(kde["by_time"], "method"),
        "summary": merge_after_teacher(
            [{**row, "nll_mean": kde_summary["nll_mean"],
              "nll_std": kde_summary["nll_std"],
              "nll_formatted": kde_summary["nll_formatted"],
              "nll_estimator": "gaussian_kde_full_dim", "kde_bank_size": bank_size,
              "uncertainty_note": kde_summary["uncertainty_note"]}
             if row["method"] == teacher_name else row for row in evaluation["summary"]],
            extra(kde["summary"], "method"), teacher_name, "method"
        ),
        "table": merge_after_teacher(
            [{**row, "NLL ↓": kde_table["NLL ↓"]}
             if row["Method"] == teacher_name else row for row in evaluation["table"]],
            extra(kde["table"], "Method"), teacher_name, "Method"
        ),
    }


def _resolve_selection(config: dict) -> dict:
    method = config["teacher"]["name"]
    if method in ("alicfm", "otpfm"):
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
            raise ValueError("Completed E1.1 artifacts are inconsistent")
        return result

    atomic_json(output / "binding.json", binding)
    atomic_json(output / "selection.json", selection)
    with atomic_path(output / "resolved_config.yaml") as temporary:
        temporary.write_text(yaml.safe_dump(config, sort_keys=False))
    atomic_json(output / "status.json", {"status": "running", "binding_sha256": fingerprint})

    logger = None
    try:
        from flow2pc.experiments.e2_1.adapters import resolve_e2_1_device

        exec_device = resolve_e2_1_device(config["device"], allow_cpu_fallback=True)
        runtime_config = {**config, "device": exec_device}
        teacher, student, dataset = load_e1_1_pair(runtime_config, selection)
        model_times_all, physical_times_all, _ = dataset_times(dataset)
        indices = select_time_indices(dataset, settings)
        eval_model_times = [model_times_all[i] for i in indices]
        eval_physical_times = [physical_times_all[i] for i in indices]

        real_sampler = RealMarginalSampler(dataset, indices, settings["reference_split"])
        method = config["teacher"]["name"]
        teacher_adapter = ODETeacherAdapter(
            method,
            teacher,
            dataset,
            settings,
            device=exec_device,
            eval_times=eval_model_times,
        )
        student_adapter = Flow2PCStudentAdapter(
            method, student, dataset, batch_size=settings["batch_size"]
        )
        teacher_pool_size = int(len(teacher_adapter.source_pool))

        def _n_effective(idx: int) -> int:
            if settings["n_samples"] == 0:
                return real_sampler.counts[idx]
            return min(settings["n_samples"], real_sampler.counts[idx])

        audit = [
            {
                "experiment": "e1_1",
                "method": config["teacher"]["name"],
                "dataset": config["dataset"],
                "time_index": idx,
                "model_time": model_times_all[idx],
                "physical_time": physical_times_all[idx],
                "state_dim": int(dataset.dim),
                "reference_split": real_sampler.splits[idx],
                "n_available": real_sampler.counts[idx],
                "n_requested": settings["n_samples"],
                "n_effective": _n_effective(idx),
                "source_split": settings["source_split"],
                # Teacher seed std reflects only which t_0 states start the ODE rollouts.
                "teacher_source_pool_size": teacher_pool_size,
                "teacher_initial_sampling": teacher_adapter.initial_sampling(_n_effective(idx)),
                "teacher_checkpoint": config["teacher"]["checkpoint"],
                "student_checkpoint": selection["checkpoint"],
            }
            for idx in indices
        ]
        write_csv(output / "dataset_audit.csv", audit)
        if hasattr(dataset, "contract"):
            atomic_json(output / "dataset_contract.json", dataset.contract())

        logger = LocalLogger(output, config, append=(output / "metrics.jsonl").is_file())

        print(
            f"E1.1 {method}/{config['dataset']}: evaluating {teacher_adapter.name} vs "
            f"{student_adapter.name} at {len(indices)} times x {len(settings['seeds'])} seeds",
            flush=True,
        )
        evaluation = evaluate_models(
            [teacher_adapter, student_adapter],
            real_sampler,
            eval_model_times,
            seeds=settings["seeds"],
            n_samples=settings["n_samples"],
            max_iter=settings["ot_max_iter"],
            std_ddof=settings["std_ddof"],
            physical_times=eval_physical_times,
            time_indices=indices,
            metadata={"experiment": "e1_1", "dataset": config["dataset"]},
        )

        bank_sizes = settings.get("teacher_kde_bank_sizes") or [1000]
        teacher_density = None
        if bank_sizes:
            print(
                f"E1.1 {method}/{config['dataset']}: teacher density reference "
                f"{teacher_adapter.name} + KDE {bank_sizes} (full {int(dataset.dim)}D, "
                f"t_0 source pool={len(teacher_adapter.source_pool)})",
                flush=True,
            )
            kde = evaluate_teacher_kde_nll(
                teacher_adapter,
                real_sampler,
                eval_model_times,
                settings["seeds"],
                bank_sizes,
                n_samples=settings["n_samples"],
                std_ddof=settings["std_ddof"],
                physical_times=eval_physical_times,
                time_indices=indices,
                metadata={"experiment": "e1_1", "dataset": config["dataset"]},
                source_pool_size=len(teacher_adapter.source_pool),
                bandwidth_count=settings["teacher_kde_bandwidth_count"],
            )
            evaluation = _attach_teacher_kde(
                evaluation, kde, teacher_adapter.name, bank_sizes[0]
            )
            teacher_density = {
                "estimator": "gaussian_kde_full_dim",
                "bandwidth": (
                    "per-dimension Scott rule (shared with E2.1 kde_marginal_log_prob), count="
                    + settings["teacher_kde_bandwidth_count"]
                ),
                "coordinate_space": "raw",
                "bank_sizes": list(bank_sizes),
                "teacher_row_bank_size": int(bank_sizes[0]),
                "bank_source": "teacher ODE samples from t_0 source pool (E2.1 TeacherSampleAdapter semantics)",
                "t0_source_pool_size": int(len(teacher_adapter.source_pool)),
                "nll_units": "total nats over all D coordinates (same as Flow2PC NLL)",
                "note": (
                    "Teacher-row KDE NLL is an estimator of the teacher marginal density (bandwidth/bank-size "
                    "dependent), not an exact teacher likelihood. Banks larger than the t_0 source "
                    "pool reuse initial states with replacement."
                ),
            }

        write_csv(output / "per_seed.csv", evaluation["per_seed"])
        nll_seed_invariant = bool(
            next(
                (
                    row.get("nll_seed_invariant", False)
                    for row in evaluation["summary"]
                    if row["method"] == student_adapter.name
                ),
                False,
            )
        )
        write_csv(output / "by_time.csv", evaluation["by_time"])
        write_csv(output / "summary.csv", evaluation["summary"])
        write_csv(output / "table.csv", evaluation["table"])

        rendered_table = format_summary_table(evaluation["table"])
        print(rendered_table, flush=True)

        for row in evaluation["summary"]:
            logger.log(
                {
                    f"e1_1/summary/{row['method']}/{k}": v
                    for k, v in row.items()
                    if isinstance(v, (int, float))
                }
            )

        result = {
            "schema_version": 1,
            "experiment": "e1_1",
            "evaluation_mode": "to_real",
            "method": method,
            "dataset": config["dataset"],
            "output_dir": str(output),
            "student_inference": settings["student_inference"],
            "n_samples": settings["n_samples"],
            "seeds": settings["seeds"],
            "time_indices": indices,
            "selection": selection,
            **({"teacher_density": teacher_density} if teacher_density is not None else {}),
            "coordinates": {
                "w1_w2": "raw_feature_coordinates",
                "nll": "raw_feature_coordinates, total nats over all D coordinates",
            },
            "notes": {
                "n_eval_times": len(indices),
                "eval_physical_times": eval_physical_times,
                "time_aggregation": (
                    "per-seed macro-average over the evaluated times, then mean ± std across "
                    "seeds; with a single held-out time this is the metric at that time"
                ),
                "nll_seed_invariant": nll_seed_invariant,
                "nll_std": (
                    "student std omitted: every seed scores the identical X_real rows with a "
                    "deterministic exact log-density"
                    if nll_seed_invariant
                    else "student std across seeds of per-seed NLL on resampled X_real rows"
                ),
                "teacher_vs_student": (
                    "Teacher = ODE rollout from real t_0 states; Student = direct PC sampling/"
                    "density at t. Both are compared to real X_real(t), not to each other."
                ),
                "teacher_nll": (
                    f"full-dimensional Gaussian KDE on {bank_sizes[0]} teacher ODE samples; "
                    "estimated density, not exact likelihood"
                ),
                "teacher_seed_std": (
                    "W1/W2 reflect t_0 initial-state subsampling; KDE NLL also reflects "
                    "the sampled density bank (see dataset_audit.csv)"
                ),
            },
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
