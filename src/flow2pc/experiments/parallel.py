"""One shared GPU-1 queue for evaluation-only experiment configurations."""

import argparse
import copy
import csv
import fcntl
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

from flow2pc.experiments import EXPERIMENTS
from flow2pc.experiments.io import write_csv, write_json
from flow2pc.experiments.selection import digest, identity, implementation_identity, read_json, select_student
from flow2pc.utils.config import load_config
from flow2pc.utils.gpu_queue import gpu_inventory, selected_devices
from flow2pc.utils.parallel_sweep import BudgetedSweep
from flow2pc.utils.paths import REPO_ROOT


@dataclass
class Task:
    dataset: str
    name: str
    config: dict
    output: Path
    action: str = "experiment"
    status: str = "pending"
    error: str = ""
    selection: dict = field(default_factory=dict)
    retries: int = 0
    not_before: float = 0.0


def scientific_config(config):
    return {key: value for key, value in config.items() if key not in ("device", "logging", "output")}


def inspect(task, retry_incomplete=False):
    try:
        if task.config["evaluation"].get("query_mode") == "feature_queries":
            from flow2pc.experiments.selection import teacher_contract

            teacher, _ = teacher_contract(task.config["teacher"])
            dimension = teacher["dataset"].get("dim")
            features = task.config["evaluation"]["query_features"]
            if type(dimension) is not int or any(i >= dimension for i in features):
                raise ValueError("Feature query exceeds the selected full model dimension")
            if task.config["experiment"] == "e3_2" and any(
                    set(features) & set(mask) for mask in task.config["evaluation"]["observed_masks"]):
                raise ValueError("A conditional query feature is also declared observed")
        task.selection = select_student(task.config)
        if task.config["experiment"] == "e3_2":
            from flow2pc.experiments.e3_2.config import validate_dimension
            from flow2pc.experiments.selection import teacher_contract

            teacher, _ = teacher_contract(task.config["teacher"])
            dimension = teacher["dataset"].get("dim")
            if dimension is None and task.config["teacher"].get("legacy_metadata"):
                # Historical tracking metadata predates the dimension field.
                # Selection already checks teacher identity; use the saved,
                # teacher-bound dataset contract, never infer a dimension.
                student_manifest = read_json(Path(task.selection["run_dir"]) / "manifest.json")
                dataset = student_manifest.get("dataset", {})
                if (student_manifest.get("teacher_sha256") != task.selection["teacher_sha256"]
                        or dataset.get("name") != task.config["dataset"]):
                    raise ValueError("Legacy dimension metadata differs from the selected teacher/dataset")
                dimension = dataset.get("dim")
            validate_dimension(task.config["evaluation"]["observed_masks"], dimension)
        task.error = ""
        state = read_json(task.output / "status.json")
        binding = read_json(task.output / "binding.json")
        if binding:
            if (binding.get("config") != scientific_config(task.config)
                    or binding.get("teacher_sha256") != task.selection["teacher_sha256"]
                    or binding.get("student_sha256") != digest(task.selection["checkpoint"])):
                raise ValueError("Saved experiment uses different settings/checkpoints; use a new --output-root")
            implementation = implementation_identity()
            if binding.get("implementation") != implementation:
                raise ValueError("Experiment code changed; select a new --output-root")
        if state.get("status") == "complete":
            media = read_json(task.output / "media.json")
            result = read_json(task.output / "results.json")
            if (not binding or state.get("binding_sha256") != identity(binding)
                    or not (task.output / "summary.csv").is_file()
                    or result.get("selection", {}).get("student_sha256") != binding.get("student_sha256")
                    or not media or any(not Path(p).is_file() for p in media.values())):
                raise ValueError("Completed experiment artifacts are incomplete")
            task.status = "complete"
        else:
            task.status = "pending"
            task.error = state.get("error", "")
    except (ValueError, OSError, KeyError, TypeError) as error:
        task.status, task.error = "blocked", str(error)


class ExperimentQueue(BudgetedSweep):
    def launch(self, task, device, inventory, lock):
        # Experiment configs dispatch evaluation themselves. Never append the
        # pretraining queue's teacher-evaluation flag, even on a retry.
        task.action = "experiment"
        super().launch(task, device, inventory, lock)


def report(args, tasks, active, state):
    summary, audits, comparisons, fidelity = [], [], [], []
    for task in tasks:
        result = read_json(task.output / "results.json")
        if result.get("comparison"):
            comparisons.append({"experiment": task.config["experiment"], **result["comparison"]})
        for row in result.get("fidelity_summary", []):
            fidelity.append({"experiment": task.config["experiment"], "method": task.config["teacher"]["name"], "dataset": task.dataset,
                             "status": task.status, **row, "output_dir": str(task.output)})
        for row in result.get("summary", []):
            summary.append({"experiment": task.config["experiment"], "method": task.config["teacher"]["name"], "dataset": task.dataset,
                            "status": task.status, **row,
                            "representation_sha256": result.get("representation_sha256"),
                            "selected_student": task.selection.get("checkpoint"),
                            "selection_metric": task.selection.get("metric"),
                            "selection_score": task.selection.get("score"),
                            "selection_emd": (task.selection.get("score") if task.selection.get("metric", "").startswith("student_ode_emd") else None),
                            "output_dir": str(task.output)})
        path = task.output / "dataset_audit.csv"
        if path.is_file():
            with path.open() as stream:
                audits.extend({"experiment": task.config["experiment"], **row} for row in csv.DictReader(stream))
    # Publish liveness/final state first: a CSV reporting error must not leave
    # exited workers permanently reported as running during queue cleanup.
    write_json(args.output_root / "_launcher/status.json", {
        "status": state, "experiment": args.experiment, "total": len(tasks),
        "counts": {name: sum(task.status == name for task in tasks)
                   for name in ("pending", "running", "complete", "blocked", "failed", "interrupted")},
        "runs": [{"name": task.name, "status": task.status, "error": task.error,
                  "output": str(task.output)} for task in tasks],
        "active": [{"run": worker["task"].name, "gpu": worker["device"], "pid": worker["process"].pid}
                   for worker in active],
    })
    write_csv(args.output_root / "summary.csv", summary)
    write_csv(args.output_root / "comparisons.csv", comparisons)
    write_csv(args.output_root / "fidelity_summary.csv", fidelity)
    write_csv(args.output_root / "dataset_audit.csv", audits)


def parser():
    from flow2pc.utils.gpu_budget import PHYSICAL_GPU

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--experiment", choices=[*sorted(EXPERIMENTS), "e3_all"], default="e3_1",
                     help="e3_all queues E3.1 and E3.2 together under one VRAM budget")
    cli.add_argument("--methods", nargs="+", choices=("alicfm", "otpfm"), default=["alicfm", "otpfm"])
    cli.add_argument("--datasets", nargs="+", default=["beijing", "gom"],
                     help="Dataset profiles from the experiment's YAMLs, or all")
    cli.add_argument("--preset-subdir", default="", help="Optional named config subgroup under each teacher folder")
    cli.add_argument("--output-root", type=Path)
    cli.add_argument("--gpus", default=str(PHYSICAL_GPU), choices=(str(PHYSICAL_GPU),))
    cli.add_argument("--gpu-memory-budget-gb", type=float, default=16)
    cli.add_argument("--workers-per-gpu", type=int, default=4)
    cli.add_argument("--max-parallel", type=int, default=4)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--min-free-gb", type=float, default=4)
    cli.add_argument("--min-disk-free-gb", type=float, default=20)
    cli.add_argument("--worker-retries", type=int, default=1)
    cli.add_argument("--mode", choices=("online", "offline", "disabled"), default="online")
    cli.add_argument("--dry-run", action="store_true", help="Metadata only; no files, GPUs, W&B or workers")
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    from flow2pc.utils.gpu_budget import worker_allocation_bytes

    try:
        worker_limit = worker_allocation_bytes(args.gpu_memory_budget_gb, args.workers_per_gpu)
    except ValueError as error:
        cli.error(str(error))
    if args.max_parallel > args.workers_per_gpu:
        cli.error(f"--max-parallel cannot exceed --workers-per-gpu on GPU {args.gpus}")
    if (min(args.workers_per_gpu, args.max_parallel, args.threads) < 1 or args.worker_retries < 0
            or any(not math.isfinite(v) or v <= 0 for v in (args.min_free_gb, args.min_disk_free_gb))
            or len(set(args.methods)) != len(args.methods)
            or len(set(args.datasets)) != len(args.datasets)
            or ("all" in args.datasets and args.datasets != ["all"])):
        cli.error("Invalid/duplicate experiment datasets or resource settings")
    if args.preset_subdir and (Path(args.preset_subdir).name != args.preset_subdir
                              or args.preset_subdir in (".", "..")):
        cli.error("--preset-subdir must name one config subfolder")
    default_batch = "teacher-relative-v1" if args.experiment == "e4" else "direct-pc-v1"
    args.output_root = (args.output_root or Path("/data/lthung/flow2pc/experiments") / args.experiment / default_batch).expanduser().resolve()
    tasks = []
    try:
        phases = ["e3_1", "e3_2"] if args.experiment == "e3_all" else [args.experiment]
        presets = {}
        for phase in phases:
            for method in args.methods:
                folder = REPO_ROOT / "configs/experiments" / phase / method
                if args.preset_subdir:
                    folder = folder / args.preset_subdir
                for path in sorted(folder.glob("*.yaml")):
                    config = load_config(path)
                    key = (phase, method, config["dataset"])
                    if key in presets:
                        raise ValueError(f"Duplicate experiment preset for {key}")
                    if config["experiment"] != phase or config["teacher"]["name"] != method:
                        raise ValueError(f"Experiment preset disagrees with its folder: {path}")
                    presets[key] = config
        phase_datasets = {
            phase: (sorted({dataset for p, _, dataset in presets if p == phase})
                    if args.datasets == ["all"] else args.datasets)
            for phase in phases
        }
        if any(not datasets for datasets in phase_datasets.values()):
            raise ValueError("No experiment presets found")
        for phase in phases:
            # "all" means the available presets in each phase. A 1D Beijing
            # marginal is valid for E3.1 but has no E3.2 coordinate split.
            # Explicit dataset lists still require every requested preset.
            for dataset in phase_datasets[phase]:
                for method in args.methods:
                    if (phase, method, dataset) not in presets:
                        raise ValueError(f"No {phase} preset for {method}/{dataset}")
                    config = copy.deepcopy(presets[phase, method, dataset])
                    config["device"] = "cuda:0"
                    config["logging"].update(project="flow2pc", mode=args.mode)
                    base = args.output_root / phase if len(phases) > 1 else args.output_root
                    output = base / method / dataset
                    config["output"]["dir"] = str(output)
                    task = Task(dataset, f"{phase}-{method}-{dataset}-hclt", config, output)
                    inspect(task)
                    if task.selection:
                        task.config["selection"]["pinned_checkpoint"] = task.selection["checkpoint"]
                        inspect(task)
                    tasks.append(task)
        print(json.dumps({"dry_run": args.dry_run, "experiment": args.experiment,
            "training": False, "controller_loaded_torch": "torch" in sys.modules,
            "wandb_project": "flow2pc", "gpus": args.gpus, "max_parallel": args.max_parallel,
            "gpu_memory_budget_gb": args.gpu_memory_budget_gb,
            "worker_allocator_limit_bytes": worker_limit,
            "counts": {name: sum(t.status == name for t in tasks) for name in ("pending", "complete", "blocked")},
            "runs": [{"name": t.name, "status": t.status, "error": t.error,
                      "source_split": t.config["evaluation"]["source_split"],
                      "reference_split": t.config["evaluation"]["reference_split"],
                      "max_test_samples": t.config["evaluation"]["max_test_samples"],
                      "student": t.selection.get("checkpoint"),
                      "selection_metric": t.selection.get("metric"),
                      "selection_score": t.selection.get("score"),
                      "selection_emd": (t.selection.get("score") if t.selection.get("metric", "").startswith("student_ode_emd") else None),
                      "candidate_count": t.selection.get("candidate_count"),
                      "selection_final": t.selection.get("selection_final"),
                      "output": str(t.output)} for t in tasks]}, indent=2), flush=True)
        if args.dry_run:
            return int(any(t.status == "blocked" for t in tasks))
        args.output_root.mkdir(parents=True, exist_ok=True)
        with (args.output_root / ".experiment-queue.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                cli.error("Another experiment queue or its workers owns this output root")
            for task in tasks:
                inspect(task)
            write_json(args.output_root / "experiment_plan.json", {
                "experiment": args.experiment, "training": False,
                "runs": [{"name": t.name, "config": t.config, "selection": t.selection} for t in tasks]})
            if not any(t.status == "pending" for t in tasks):
                failed = any(t.status == "blocked" for t in tasks)
                report(args, tasks, [], "blocked" if failed else "complete")
                return int(failed)
            devices = selected_devices(args.gpus, gpu_inventory(), minimum=1)
            args.max_parallel = min(args.max_parallel, len(devices) * args.workers_per_gpu)
            return ExperimentQueue(args, tasks, repo=REPO_ROOT, inventory=gpu_inventory,
                                   inspect=inspect, report=report,
                                   archive=lambda task: None).run(devices, lock)
    except (ValueError, OSError, KeyError, TypeError) as error:
        cli.error(str(error))
