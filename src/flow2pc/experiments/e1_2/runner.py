"""E1.2 runner following Flow2PC Experiment conventions (locking, binding, CSV/JSON)."""

from __future__ import annotations

import fcntl
from pathlib import Path

import yaml

from flow2pc.experiments.e1_1.runner import _resolve_selection
from flow2pc.experiments.e1_2.adapters import (
    InitialStateSampler,
    StudentVelocityAdapter,
    TeacherVelocityAdapter,
    coordinate_transforms,
    dataset_times,
    load_e1_2_pair,
    pair_display_name,
)
from flow2pc.experiments.e1_2.metrics import VelocityPair, evaluate_pairs, format_summary_table
from flow2pc.experiments.io import write_csv
from flow2pc.experiments.selection import identity, implementation_identity, read_json
from flow2pc.utils.checkpoint import atomic_json, atomic_path
from flow2pc.utils.tracking import LocalLogger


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


def _resolve_marginals(dataset, settings: dict, t_start: float, t_end: float):
    model_times_all, physical_times_all, _ = dataset_times(dataset)
    if settings["marginal_times"] is not None:
        m_times = list(settings["marginal_times"])
        return m_times, list(m_times), list(range(len(m_times)))
    if settings["time_indices"] is not None:
        indices = list(settings["time_indices"])
        if any(idx >= len(model_times_all) for idx in indices):
            raise ValueError("Evaluation time index outside the saved dataset grid")
        m_times = [model_times_all[i] for i in indices]
        p_times = [physical_times_all[i] for i in indices]
        return m_times, p_times, indices
    if len(model_times_all) > 2:
        indices = [
            i for i, t in enumerate(model_times_all) if i > 0 and t_start - 1e-9 <= t <= t_end + 1e-9
        ]
        if indices:
            return (
                [model_times_all[i] for i in indices],
                [physical_times_all[i] for i in indices],
                indices,
            )
    return None, None, None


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
            raise ValueError("Completed E1.2 artifacts are inconsistent")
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
        teacher, student, dataset = load_e1_2_pair(runtime_config, selection)
        model_times_all, physical_times_all, _ = dataset_times(dataset)
        t_start = float(model_times_all[0]) if settings["t_start"] is None else float(settings["t_start"])
        t_end = float(model_times_all[-1]) if settings["t_end"] is None else float(settings["t_end"])
        if t_start >= t_end:
            raise ValueError(f"Invalid E1.2 integration interval [{t_start}, {t_end}]")

        marginal_times, marginal_physical, marginal_indices = _resolve_marginals(
            dataset, settings, t_start, t_end
        )
        x0_sampler = InitialStateSampler(dataset, settings["initial_split"])
        n_effective = (
            x0_sampler.n_available
            if settings["n_samples"] == 0
            else min(settings["n_samples"], x0_sampler.n_available)
        )
        coord_transform, vel_scale = coordinate_transforms(dataset, settings["coordinate_space"])

        method = config["teacher"]["name"]
        pair_name = pair_display_name(method)
        audit = [
            {
                "experiment": "e1_2",
                "method": method,
                "pair": pair_name,
                "dataset": config["dataset"],
                "state_dim": int(dataset.dim),
                "coordinate_space": settings["coordinate_space"],
                "initial_split": x0_sampler.resolved_split,
                "n_available": x0_sampler.n_available,
                "n_requested": settings["n_samples"],
                "n_effective": n_effective,
                "rk4_steps": settings["rk4_steps"],
                "t_start": t_start,
                "t_end": t_end,
                "physical_t_start": physical_times_all[0],
                "physical_t_end": physical_times_all[-1],
                "endpoint_mode": settings["endpoint_mode"],
                "teacher_checkpoint": config["teacher"]["checkpoint"],
                "student_checkpoint": selection["checkpoint"],
            }
        ]
        write_csv(output / "dataset_audit.csv", audit)
        if hasattr(dataset, "contract"):
            atomic_json(output / "dataset_contract.json", dataset.contract())

        logger = LocalLogger(output, config, append=(output / "metrics.jsonl").is_file())
        teacher_adapter = TeacherVelocityAdapter(
            teacher, device=exec_device, batch_size=settings["batch_size"]
        )
        student_adapter = StudentVelocityAdapter(
            student, device=exec_device, batch_size=settings["batch_size"]
        )
        pair = VelocityPair(name=pair_name, teacher=teacher_adapter, student=student_adapter)

        print(
            f"E1.2 {method}/{config['dataset']}: evaluating {pair_name} "
            f"(N={n_effective}, RK4 K={settings['rk4_steps']}, "
            f"t=[{t_start}, {t_end}], {len(settings['seeds'])} seeds, space={settings['coordinate_space']})",
            flush=True,
        )
        evaluation = evaluate_pairs(
            [pair],
            x0_sampler,
            seeds=settings["seeds"],
            n_samples=settings["n_samples"],
            rk4_steps=settings["rk4_steps"],
            t_start=t_start,
            t_end=t_end,
            marginal_times=marginal_times,
            marginal_physical_times=marginal_physical,
            marginal_time_indices=marginal_indices,
            endpoint_mode=settings["endpoint_mode"],
            batch_size=settings["batch_size"],
            std_ddof=settings["std_ddof"],
            coordinate_transform=coord_transform,
            velocity_scale=vel_scale,
            metadata={
                "experiment": "e1_2",
                "dataset": config["dataset"],
                "coordinate_space": settings["coordinate_space"],
            },
        )

        write_csv(output / "per_seed.csv", evaluation["per_seed"])
        if evaluation["by_time"]:
            write_csv(output / "by_time.csv", evaluation["by_time"])
        write_csv(output / "summary.csv", evaluation["summary"])
        write_csv(output / "table.csv", evaluation["table"])

        rendered_table = format_summary_table(evaluation["table"])
        print(rendered_table, flush=True)

        for row in evaluation["summary"]:
            logger.log(
                {
                    f"e1_2/summary/{row['pair']}/{k}": v
                    for k, v in row.items()
                    if isinstance(v, (int, float))
                }
            )

        result = {
            "schema_version": 1,
            "experiment": "e1_2",
            "method": method,
            "pair": pair_name,
            "dataset": config["dataset"],
            "output_dir": str(output),
            "coordinate_space": settings["coordinate_space"],
            "n_samples": settings["n_samples"],
            "n_effective": n_effective,
            "rk4_steps": settings["rk4_steps"],
            "seeds": settings["seeds"],
            "t_start": t_start,
            "t_end": t_end,
            "marginal_times": marginal_times,
            "endpoint_mode": settings["endpoint_mode"],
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
