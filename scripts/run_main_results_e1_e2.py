#!/usr/bin/env python3
"""Prepare, launch on physical GPU 1 (<=16 GB budget), and summarize E1.1, E1.2, E2.1
for promoted Flow2PC students in `main_results` and their bound frozen teachers.

Modes:
  1. Prepare & validate configs only (default, Torch-free, no GPU work):
       python scripts/run_main_results_e1_e2.py --prepare
  2. Launch evaluation batch on physical GPU 1 within <= 16 GB combined VRAM budget:
       python scripts/run_main_results_e1_e2.py --launch
     (or resume an existing prepared batch):
       python scripts/run_main_results_e1_e2.py --launch --resume-batch <BATCH_DIR>
     (add --share-gpu-budget when another budgeted Flow2PC queue is active on GPU 1)
  3. Summarize completed/partial batch into Markdown & CSV tables:
       python scripts/run_main_results_e1_e2.py --summarize --resume-batch <BATCH_DIR>
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from typing import Sequence

import yaml

sys.dont_write_bytecode = True
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from flow2pc.experiments.io import write_csv  # noqa: E402
from flow2pc.experiments.selection import digest, read_json, select_student  # noqa: E402
from flow2pc.utils.config import load_config  # noqa: E402
from flow2pc.utils.gpu_budget import (  # noqa: E402
    PHYSICAL_GPU,
    process_memory_bytes,
    worker_allocation_bytes,
)
from flow2pc.utils.gpu_queue import gpu_inventory  # noqa: E402

DEFAULT_MAIN_RESULTS = (
    REPO_ROOT / "outputs/distill/source-nll-direct/main_results"
)
DEFAULT_OUTPUT_PARENT = (
    REPO_ROOT / "outputs/experiments/main_results_e1_e2"
)
ALL_EXPERIMENTS = ("e1_1", "e1_2", "e2_1")
VALID_SOLVERS = ("dopri5", "rk4", "rk4_global", "euler_fixed")

DATASET_CANONICAL_GROUP = {
    "eb_pca5": "eb5",
}


def canonical_dataset_group(dataset: str) -> str:
    return DATASET_CANONICAL_GROUP.get(dataset, dataset)


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _format_markdown_table(headers: Sequence[str], rows: Sequence[dict]) -> str:
    if not rows:
        return "_No completed rows yet._"
    matrix = [[str(row.get(col, "—")) for col in headers] for row in rows]
    widths = [
        max(len(col), *(len(r[idx]) for r in matrix))
        for idx, col in enumerate(headers)
    ]
    header_line = "| " + " | ".join(col.ljust(widths[i]) for i, col in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    body_lines = [
        "| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(headers))) + " |"
        for r in matrix
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def _parse_teacher_overrides(items: Sequence[str]) -> dict[tuple[str, str], Path]:
    overrides: dict[tuple[str, str], Path] = {}
    for item in items:
        if "=" not in item or "/" not in item.split("=", 1)[0]:
            raise ValueError(
                f"Invalid --teacher-override {item!r}; expected METHOD/DATASET=/abs/path/to/teacher.pt"
            )
        lhs, rhs = item.split("=", 1)
        method, dataset = lhs.strip().split("/", 1)
        ckpt = Path(rhs.strip()).expanduser().resolve()
        if not ckpt.is_file():
            raise FileNotFoundError(f"Override teacher checkpoint not found: {ckpt}")
        overrides[(method.lower(), dataset)] = ckpt
    return overrides


def discover_promoted_runs(
    main_results_dir: Path,
    *,
    methods_filter: set[str] | None = None,
    datasets_filter: set[str] | None = None,
    teacher_overrides: dict[tuple[str, str], Path] | None = None,
) -> list[dict]:
    """Discover promoted student checkpoints and their bound frozen teachers."""
    main_results_dir = main_results_dir.expanduser().resolve()
    if not main_results_dir.is_dir():
        raise FileNotFoundError(f"main_results directory not found: {main_results_dir}")

    teacher_overrides = teacher_overrides or {}
    promotion_summary_path = main_results_dir / "promotion_summary.json"
    promo_note = None
    if promotion_summary_path.is_file():
        promo_data = read_json(promotion_summary_path)
        promo_note = promo_data.get("note")

    best_checkpoints = sorted(main_results_dir.rglob("checkpoints/best.pt"))
    if not best_checkpoints:
        raise ValueError(f"No checkpoints/best.pt found under {main_results_dir}")

    discovered: list[dict] = []
    for student_ckpt in best_checkpoints:
        run_dir = student_ckpt.parent.parent
        rel_parts = run_dir.relative_to(main_results_dir).parts
        if len(rel_parts) < 2:
            raise ValueError(
                f"Unexpected main_results layout for {run_dir}; expected <method>/<dataset>/..."
            )

        config_yaml_path = run_dir / "config.yaml"
        resolved_yaml_path = run_dir / "resolved_config.yaml"
        selection_json_path = run_dir / "selection.json"

        raw_cfg = {}
        if config_yaml_path.is_file():
            raw_cfg = yaml.safe_load(config_yaml_path.read_text()) or {}
        elif resolved_yaml_path.is_file():
            raw_cfg = yaml.safe_load(resolved_yaml_path.read_text()) or {}

        sel_meta = read_json(selection_json_path) if selection_json_path.is_file() else {}

        method = (
            sel_meta.get("method")
            or raw_cfg.get("teacher", {}).get("name")
            or rel_parts[0]
        ).lower()
        dataset = sel_meta.get("dataset") or rel_parts[1]
        subrun = sel_meta.get("subrun") or "/".join(rel_parts[2:]) or "default"

        if methods_filter and method not in methods_filter:
            continue
        if datasets_filter and (
            dataset not in datasets_filter
            and canonical_dataset_group(dataset) not in datasets_filter
        ):
            continue

        cfg_teacher_ckpt = raw_cfg.get("teacher", {}).get("checkpoint")
        sel_teacher_ckpt = sel_meta.get("teacher_checkpoint")
        if cfg_teacher_ckpt and sel_teacher_ckpt:
            if Path(cfg_teacher_ckpt).resolve() != Path(sel_teacher_ckpt).resolve():
                raise ValueError(
                    f"Teacher checkpoint disagreement in {run_dir}: "
                    f"config.yaml={cfg_teacher_ckpt} vs selection.json={sel_teacher_ckpt}"
                )

        override_ckpt = teacher_overrides.get((method, dataset))
        teacher_ckpt_str = (
            str(override_ckpt)
            if override_ckpt is not None
            else (cfg_teacher_ckpt or sel_teacher_ckpt)
        )
        if not teacher_ckpt_str:
            raise ValueError(
                f"Cannot determine frozen teacher checkpoint for {run_dir}; "
                f"pass --teacher-override {method}/{dataset}=/path/to/teacher"
            )
        teacher_ckpt = Path(teacher_ckpt_str).expanduser().resolve()
        if not teacher_ckpt.is_file():
            raise FileNotFoundError(
                f"Frozen teacher checkpoint missing for {method}/{dataset}: {teacher_ckpt}"
            )

        student_sha = digest(student_ckpt)
        expected_student_sha = sel_meta.get("checkpoint_sha256")
        if expected_student_sha and student_sha != expected_student_sha:
            raise ValueError(
                f"Student checkpoint SHA-256 mismatch in {run_dir}: "
                f"expected {expected_student_sha}, got {student_sha}"
            )

        saved_eval = raw_cfg.get("evaluation", {}) if isinstance(raw_cfg.get("evaluation"), dict) else {}
        saved_solver = saved_eval.get("solver")
        if saved_solver not in VALID_SOLVERS:
            saved_solver = "rk4" if method == "mmfm" else "euler_fixed" if method == "mfm" else "dopri5"
        default_substeps = 16 if (method == "mmfm" and saved_solver == "rk4") else 100
        saved_substeps = int(saved_eval.get("ode_substeps", default_substeps))
        saved_max_nfe = int(saved_eval.get("max_nfe", 50000))
        saved_tol = float(saved_eval.get("tolerance", 1e-5))
        saved_source_split = saved_eval.get("source_split", "all")
        if saved_source_split not in ("all", "train"):
            saved_source_split = "all"

        teacher_spec: dict[str, str] = {
            "name": method,
            "checkpoint": str(teacher_ckpt),
        }
        for opt_key in ("legacy_metadata", "generator_checkpoint", "data_root"):
            if raw_cfg.get("teacher", {}).get(opt_key):
                teacher_spec[opt_key] = str(
                    Path(raw_cfg["teacher"][opt_key]).expanduser().resolve()
                )

        discovered.append(
            {
                "method": method,
                "dataset": dataset,
                "dataset_group": canonical_dataset_group(dataset),
                "subrun": subrun,
                "student_run_dir": str(run_dir),
                "student_checkpoint": str(student_ckpt.resolve()),
                "student_sha256": student_sha,
                "checkpoint_step": sel_meta.get("checkpoint_step"),
                "source_nll_weight": sel_meta.get(
                    "source_nll_weight",
                    raw_cfg.get("distillation", {}).get("source_nll_weight"),
                ),
                "teacher": teacher_spec,
                "teacher_sha256": digest(teacher_ckpt),
                "teacher_ode": {
                    "solver": saved_solver,
                    "ode_substeps": saved_substeps,
                    "max_nfe": saved_max_nfe,
                    "tolerance": saved_tol,
                    "source_split": saved_source_split,
                },
                "promotion_metric_space": sel_meta.get("metric_space"),
                "promotion_caveats": sel_meta.get("caveats", []),
                "promotion_note": sel_meta.get("provenance_note") or promo_note,
            }
        )

    if not discovered:
        raise ValueError(
            "No runs matched the requested --methods / --datasets filters under "
            f"{main_results_dir}"
        )
    return discovered


def build_experiment_config(
    entry: dict,
    experiment: str,
    batch_dir: Path,
    args: argparse.Namespace,
) -> tuple[dict, Path, Path]:
    """Build one validated E1.1 / E1.2 / E2.1 YAML config for a (method, dataset) pair."""
    method = entry["method"]
    dataset = entry["dataset"]
    subrun_slug = entry["subrun"].replace("/", "__")
    out_dir = batch_dir / "runs" / experiment / method / dataset / entry["subrun"]
    cfg_path = batch_dir / "configs" / experiment / method / f"{dataset}__{subrun_slug}.yaml"

    ode = entry["teacher_ode"]
    solver = args.solver or ode["solver"]
    ode_substeps = args.ode_substeps or ode["ode_substeps"]
    source_split = args.source_split or ode["source_split"]

    if experiment == "e1_1":
        evaluation = {
            "seeds": sorted(set(args.seeds)),
            "n_samples": args.e1_1_n_samples,
            "student_inference": "direct_pc",
            "source_split": source_split,
            "reference_split": args.e1_1_reference_split,
            "batch_size": args.batch_size,
            "solver": solver,
            "tolerance": ode["tolerance"],
            "max_nfe": ode["max_nfe"],
            "ode_substeps": ode_substeps,
        }
        if args.e1_1_teacher_kde_bank_sizes:
            evaluation["teacher_kde_bank_sizes"] = sorted(set(args.e1_1_teacher_kde_bank_sizes))
            evaluation["teacher_kde_bandwidth_count"] = args.kde_bandwidth_count
    elif experiment == "e1_2":
        evaluation = {
            "seeds": sorted(set(args.seeds)),
            "n_samples": args.e1_2_n_samples,
            "rk4_steps": args.e1_2_rk4_steps,
            "endpoint_mode": args.e1_2_endpoint_mode,
            "coordinate_space": args.e1_2_coordinate_space,
            "initial_split": args.e1_2_initial_split,
            "batch_size": args.batch_size,
        }
    elif experiment == "e2_1":
        evaluation = {
            "seeds": sorted(set(args.seeds)),
            "kde_bank_sizes": sorted(set(args.e2_1_kde_bank_sizes)),
            "mask_ratios": [float(r) for r in args.e2_1_mask_ratios],
            "masks_per_ratio": args.e2_1_masks_per_ratio,
            "mask_mode": args.e2_1_mask_mode,
            "kde_bandwidth_count": args.kde_bandwidth_count,
            "query_batch_size": args.e2_1_query_batch_size,
            "warmup_iters": args.e2_1_warmup_iters,
            "n_samples": args.e2_1_n_samples,
            "dtype": args.e2_1_dtype,
            "source_split": source_split,
            "reference_split": args.e2_1_reference_split,
            "batch_size": args.batch_size,
            "solver": solver,
            "tolerance": ode["tolerance"],
            "max_nfe": ode["max_nfe"],
            "ode_substeps": ode_substeps,
        }
    else:
        raise ValueError(f"Unsupported experiment: {experiment!r}")

    raw = {
        "stage": "evaluate",
        "experiment": experiment,
        "dataset": dataset,
        "device": "cuda:0",
        "teacher": dict(entry["teacher"]),
        "selection": {
            "pinned_checkpoint": entry["student_checkpoint"],
            "pinned_checkpoint_sha256": entry["student_sha256"],
        },
        "evaluation": evaluation,
        "logging": {
            "mode": args.wandb_mode,
            "project": "flow2pc",
            "name": f"{dataset}-{method}-hclt-{experiment}",
        },
        "output": {
            "dir": str(out_dir),
        },
    }
    return raw, cfg_path, out_dir


def _resolve_pinned_selection_torch_free(config: dict) -> dict:
    """Torch-free metadata & SHA-256 check matching e1_1/e1_2/e2_1 _resolve_selection."""
    method = config["teacher"]["name"]
    if method in ("alicfm", "otpfm") and config["selection"].get("student_roots"):
        sel = select_student(config)
        sel["student_sha256"] = digest(sel["checkpoint"])
        return sel
    pinned = config["selection"].get("pinned_checkpoint")
    if not pinned:
        raise ValueError(f"For {method}, selection.pinned_checkpoint is required")
    student_path = Path(pinned)
    teacher_path = Path(config["teacher"]["checkpoint"])
    if not student_path.is_file():
        raise FileNotFoundError(f"Missing student checkpoint: {student_path}")
    if not teacher_path.is_file():
        raise FileNotFoundError(f"Missing teacher checkpoint: {teacher_path}")
    student_sha = digest(student_path)
    expected_sha = config["selection"].get("pinned_checkpoint_sha256")
    if expected_sha and student_sha != expected_sha:
        raise ValueError("Pinned student checkpoint SHA256 mismatch")
    return {
        "checkpoint": str(student_path.resolve()),
        "run_dir": str(student_path.resolve().parent.parent),
        "teacher_sha256": digest(teacher_path),
        "student_sha256": student_sha,
    }


def prepare_batch(args: argparse.Namespace) -> tuple[Path, list[dict]]:
    overrides = _parse_teacher_overrides(args.teacher_override)
    methods_filter = {m.lower() for m in args.methods} if args.methods else None
    datasets_filter = set(args.datasets) if args.datasets else None

    experiments = (
        list(ALL_EXPERIMENTS)
        if "all" in args.experiments
        else list(dict.fromkeys(args.experiments))
    )

    promoted = discover_promoted_runs(
        args.main_results,
        methods_filter=methods_filter,
        datasets_filter=datasets_filter,
        teacher_overrides=overrides,
    )

    if args.output_root is not None:
        batch_dir = args.output_root.expanduser().resolve()
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        fingerprint = hashlib.sha256(
            json.dumps([p["student_sha256"] for p in promoted] + experiments).encode()
        ).hexdigest()[:8]
        batch_dir = (DEFAULT_OUTPUT_PARENT / f"{stamp}-{fingerprint}").resolve()

    if batch_dir.exists() and any(batch_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing batch directory: {batch_dir}\n"
            f"Use --resume-batch {batch_dir} or choose a fresh --output-root."
        )

    jobs: list[dict] = []
    for experiment in experiments:
        for entry in promoted:
            raw_cfg, cfg_path, out_dir = build_experiment_config(
                entry, experiment, batch_dir, args
            )
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False))

            # Validate via framework loader & Torch-free selection resolver immediately.
            resolved_cfg = load_config(cfg_path)
            selection = _resolve_pinned_selection_torch_free(resolved_cfg)
            job_id = f"{experiment}/{entry['method']}/{entry['dataset']}/{entry['subrun']}"
            jobs.append(
                {
                    "id": job_id,
                    "experiment": experiment,
                    "method": entry["method"],
                    "dataset": entry["dataset"],
                    "dataset_group": entry["dataset_group"],
                    "subrun": entry["subrun"],
                    "config": str(cfg_path),
                    "output_dir": str(out_dir),
                    "teacher_checkpoint": entry["teacher"]["checkpoint"],
                    "teacher_sha256": selection["teacher_sha256"],
                    "student_checkpoint": entry["student_checkpoint"],
                    "student_sha256": selection["student_sha256"],
                    "checkpoint_step": entry["checkpoint_step"],
                    "source_nll_weight": entry["source_nll_weight"],
                    "teacher_ode": entry["teacher_ode"],
                }
            )

    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "main_results_root": str(args.main_results.expanduser().resolve()),
        "batch_dir": str(batch_dir),
        "experiments": experiments,
        "gpu_policy": {
            "physical_gpu": PHYSICAL_GPU,
            "gpu_memory_budget_gb": args.gpu_memory_budget_gb,
            "workers_per_gpu": args.workers_per_gpu,
            "e2_1_workers": args.e2_1_workers,
        },
        "scientific_note": (
            "Evaluates frozen promoted students from main_results against their bound frozen "
            "teachers. For fold-1 temporal holdouts (t_1), note that held-out direct_w1 was used "
            "during checkpoint/lambda selection in main_results (retrospective holdout evaluation, "
            "not an untouched test cohort). E1.1 and E2.1 operate in raw feature coordinates "
            "(including exact affine preprocessing Jacobians for NLL) so MFM and MMFM are "
            "directly comparable in identical units."
            + (
                f" E1.1 adds teacher density reference rows `{{Teacher}} + KDE (M)` for "
                f"M={sorted(set(args.e1_1_teacher_kde_bank_sizes))}: full-dimensional Gaussian KDE "
                "(per-dimension Scott bandwidth, shared with E2.1) on teacher ODE samples, scored on "
                "the same held-out rows as the Flow2PC NLL; it estimates, not computes exactly, the "
                "teacher likelihood."
                if "e1_1" in experiments and args.e1_1_teacher_kde_bank_sizes
                else ""
            )
            + (
                f" E2.1 uses mask_mode={args.e2_1_mask_mode} (auto = exhaustive through "
                "D=5, seeded random masks above D=5) and KDE Scott bandwidth count="
                f"{args.kde_bandwidth_count}; it reports warm latency (pre-generated teacher banks) "
                "and cold latency/speedup (including timed teacher ODE bank generation per "
                "evaluated t, amortized over all queries at t), plus the unamortized ODE bank time "
                "per time point and time-to-first-batch latency/speedup (ODE bank for a t with no "
                "cached bank + one query batch)."
                if "e2_1" in experiments
                else ""
            )
        ),
        "promoted_runs": promoted,
        "jobs": jobs,
    }
    _atomic_write_json(batch_dir / "manifest.json", manifest)

    launch_script = batch_dir / "launch.sh"
    cmd_parts = [
        shlex.quote(args.python),
        shlex.quote(str(Path(__file__).resolve())),
        "--launch",
        "--resume-batch",
        shlex.quote(str(batch_dir)),
        "--gpu",
        str(PHYSICAL_GPU),
        "--gpu-memory-budget-gb",
        str(args.gpu_memory_budget_gb),
        "--workers-per-gpu",
        str(args.workers_per_gpu),
        "--e2-1-workers",
        str(args.e2_1_workers),
        "--min-free-gb",
        str(args.min_free_gb),
        "--threads",
        str(args.threads),
    ]
    if args.share_gpu_budget:
        cmd_parts.append("--share-gpu-budget")
    launch_script.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n" + " ".join(cmd_parts) + ' "$@"\n'
    )
    launch_script.chmod(0o755)
    return batch_dir, jobs


COMBINED_HEADERS = (
    "Dataset",
    "Subrun",
    "Method",
    "W1 ↓",
    "W2 ↓",
    "NLL ↓",
    "Marginal NLL ↓",
    "Latency (ms/q) ↓",
    "Cold latency (ms/q) ↓",
    "Cold speedup ↑",
    "ODE bank per t (ms) ↓",
    "Time-to-first-batch (ms) ↓",
    "Time-to-first-batch speedup ↑",
    "Peak VRAM (GB) ↓",
)
COMBINED_NOTE = (
    "W1/W2/NLL from E1.1 (held-out t, raw coordinates; NLL = total nats over all D coordinates; "
    "teacher NLL only via `+ KDE` rows; Flow2PC NLL without `±` = every seed scores the same "
    "real rows, so its seed std is structurally zero). Marginal NLL/latency/VRAM from E2.1 (same held-out t; "
    "Marginal NLL = nats per observed coordinate, averaged over mask sizes). Cold latency adds "
    "teacher ODE sample-bank generation for each evaluated t, amortized over all queries at t; "
    "ODE bank per t (ms) is that generation time for one time point (not amortized), and "
    "Time-to-first-batch = time from a query at a t with no cached bank to the first answered "
    "batch (ODE bank per t + one query batch for KDE; one batch for Flow2PC). `—` = not defined for that method or not "
    "computed in this batch."
)
E1_1_NOTE = (
    "E1.1 notes: raw feature coordinates (not paper/whitened units). Teacher = ODE rollout from "
    "real t_0 states; Flow2PC = direct PC sampling/density at t; both vs real X_real(t). Under "
    "fold-1 there is one held-out t, so the macro-average over t is that single time. Teacher "
    "seed std reflects only t_0 initial-state subsampling (see dataset_audit.csv). Flow2PC NLL "
    "without `±` means every seed scores the identical real rows (deterministic exact NLL)."
)


def build_combined_e1_1_e2_1_rows(
    e1_1_rows: Sequence[dict],
    e2_1_rows: Sequence[dict],
) -> list[dict]:
    """Join E1.1 and E2.1 table rows on (Dataset, Subrun, Method) into one long table."""
    combined: dict[tuple[str, str, str], dict] = {}
    order: list[tuple[str, str, str]] = []

    def _slot(row: dict) -> dict:
        key = (str(row.get("Dataset")), str(row.get("Subrun")), str(row.get("Method")))
        if key not in combined:
            combined[key] = {h: "—" for h in COMBINED_HEADERS}
            combined[key].update({"Dataset": key[0], "Subrun": key[1], "Method": key[2]})
            order.append(key)
        return combined[key]

    for row in e1_1_rows:
        slot = _slot(row)
        for col in ("W1 ↓", "W2 ↓", "NLL ↓"):
            if row.get(col) not in (None, ""):
                slot[col] = row[col]
    for row in e2_1_rows:
        slot = _slot(row)
        for col in (
            "Marginal NLL ↓",
            "Latency (ms/q) ↓",
            "Cold latency (ms/q) ↓",
            "Cold speedup ↑",
            "ODE bank per t (ms) ↓",
            "Time-to-first-batch (ms) ↓",
            "Time-to-first-batch speedup ↑",
            "Peak VRAM (GB) ↓",
        ):
            if row.get(col) not in (None, ""):
                slot[col] = row[col]

    group_rank: dict[tuple[str, str], int] = {}
    for key in order:
        group_rank.setdefault((key[0], key[1]), len(group_rank))

    def _rank(key: tuple[str, str, str]) -> tuple:
        method = key[2]
        backbone = method.split(" + ")[0]
        kind = 2 if "+ Flow2PC" in method else (1 if "+ KDE" in method else 0)
        size = 0
        if "+ KDE (" in method:
            tag = method.rsplit("(", 1)[-1].rstrip(")")
            if tag.endswith("k") and tag[:-1].isdigit():
                size = int(tag[:-1]) * 1000
            elif tag.isdigit():
                size = int(tag)
        return (group_rank[(key[0], key[1])], backbone, kind, size)

    return [combined[k] for k in sorted(order, key=_rank)]


def _job_is_complete(job: dict) -> bool:
    out_dir = Path(job["output_dir"])
    status = read_json(out_dir / "status.json")
    return (
        status.get("status") == "complete"
        and (out_dir / "results.json").is_file()
        and (out_dir / "summary.csv").is_file()
        and (out_dir / "table.csv").is_file()
    )


def summarize_batch(batch_dir: Path, *, print_tables: bool = False) -> dict:
    """Aggregate per-job E1.1, E1.2, and E2.1 outputs into unified CSV/Markdown/JSON tables."""
    batch_dir = batch_dir.expanduser().resolve()
    manifest = read_json(batch_dir / "manifest.json")
    if not manifest:
        raise FileNotFoundError(f"Missing manifest.json in {batch_dir}")

    jobs = manifest.get("jobs", [])
    tables_dir = batch_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    e1_1_table_rows: list[dict] = []
    e1_1_summary_rows: list[dict] = []
    e1_2_table_rows: list[dict] = []
    e1_2_summary_rows: list[dict] = []
    e2_1_table_rows: list[dict] = []
    e2_1_summary_rows: list[dict] = []

    job_statuses: list[dict] = []

    # Sort by canonical dataset group, then method order (mfm, mmfm, otpfm, alicfm)
    method_rank = {"mfm": 0, "mmfm": 1, "otpfm": 2, "alicfm": 3}
    sorted_jobs = sorted(
        jobs,
        key=lambda j: (
            j["experiment"],
            j.get("dataset_group", j["dataset"]),
            method_rank.get(j["method"], 99),
            j["dataset"],
            j["subrun"],
        ),
    )

    for job in sorted_jobs:
        out_dir = Path(job["output_dir"])
        state_obj = read_json(out_dir / "status.json")
        complete = _job_is_complete(job)
        status_str = "complete" if complete else state_obj.get("status", "pending")
        job_statuses.append(
            {
                "id": job["id"],
                "experiment": job["experiment"],
                "method": job["method"],
                "dataset": job["dataset"],
                "status": status_str,
                "error": state_obj.get("error"),
                "output_dir": job["output_dir"],
            }
        )
        if not complete:
            continue

        res = read_json(out_dir / "results.json")
        ds_label = (
            job["dataset"]
            if job.get("dataset_group", job["dataset"]) == job["dataset"]
            else f"{job['dataset_group']} ({job['dataset']})"
        )

        if job["experiment"] == "e1_1":
            for trow in res.get("table", []):
                e1_1_table_rows.append(
                    {
                        "Dataset": ds_label,
                        "Subrun": job["subrun"],
                        **trow,
                    }
                )
            for srow in res.get("summary", []):
                e1_1_summary_rows.append(
                    {
                        "dataset_group": job.get("dataset_group", job["dataset"]),
                        "dataset": job["dataset"],
                        "subrun": job["subrun"],
                        "backbone": job["method"],
                        **srow,
                        "student_checkpoint": job["student_checkpoint"],
                        "teacher_checkpoint": job["teacher_checkpoint"],
                    }
                )
        elif job["experiment"] == "e1_2":
            for trow in res.get("table", []):
                e1_2_table_rows.append(
                    {
                        "Dataset": ds_label,
                        "Subrun": job["subrun"],
                        **trow,
                    }
                )
            for srow in res.get("summary", []):
                e1_2_summary_rows.append(
                    {
                        "dataset_group": job.get("dataset_group", job["dataset"]),
                        "dataset": job["dataset"],
                        "subrun": job["subrun"],
                        "backbone": job["method"],
                        **srow,
                        "student_checkpoint": job["student_checkpoint"],
                        "teacher_checkpoint": job["teacher_checkpoint"],
                    }
                )
        elif job["experiment"] == "e2_1":
            for trow in res.get("table", []):
                e2_1_table_rows.append(
                    {
                        "Dataset": ds_label,
                        "Subrun": job["subrun"],
                        **trow,
                    }
                )
            for srow in res.get("summary", []):
                e2_1_summary_rows.append(
                    {
                        "dataset_group": job.get("dataset_group", job["dataset"]),
                        "dataset": job["dataset"],
                        "subrun": job["subrun"],
                        "backbone": job["method"],
                        **srow,
                        "student_checkpoint": job["student_checkpoint"],
                        "teacher_checkpoint": job["teacher_checkpoint"],
                    }
                )

    md_sections: list[str] = [
        "# Flow2PC Main Results — E1.1, E1.2, E2.1 Evaluation Summary",
        "",
        f"- **Batch**: `{batch_dir}`",
        f"- **Source `main_results`**: `{manifest.get('main_results_root')}`",
        f"- **Note**: {manifest.get('scientific_note')}",
        "",
    ]

    if e1_1_table_rows or "e1_1" in manifest.get("experiments", []):
        e1_1_headers = ("Dataset", "Subrun", "Method", "W1 ↓", "W2 ↓", "NLL ↓")
        e1_1_md = _format_markdown_table(e1_1_headers, e1_1_table_rows)
        write_csv(tables_dir / "e1_1_table.csv", e1_1_table_rows)
        write_csv(tables_dir / "e1_1_summary.csv", e1_1_summary_rows)
        (tables_dir / "e1_1_table.md").write_text(e1_1_md + "\n")
        md_sections.extend(
            [
                "## Metric 1.1 (E1.1): Marginal Distribution Reconstruction (`to real`)",
                "",
                e1_1_md,
                "",
                E1_1_NOTE,
                "",
            ]
        )

    if e1_2_table_rows or "e1_2" in manifest.get("experiments", []):
        e1_2_headers = (
            "Dataset",
            "Subrun",
            "Source → Reconfiguration",
            "Rel-L2 Velocity ↓",
            "Trajectory RMSE ↓",
            "Endpoint RMSE ↓",
        )
        e1_2_md = _format_markdown_table(e1_2_headers, e1_2_table_rows)
        write_csv(tables_dir / "e1_2_table.csv", e1_2_table_rows)
        write_csv(tables_dir / "e1_2_summary.csv", e1_2_summary_rows)
        (tables_dir / "e1_2_table.md").write_text(e1_2_md + "\n")
        md_sections.extend(["## Metric 1.2 (E1.2): Continuous-Time & Dynamics Preservation", "", e1_2_md, ""])

    if e2_1_table_rows or "e2_1" in manifest.get("experiments", []):
        e2_1_headers = (
            "Dataset",
            "Subrun",
            "Method",
            "Marginal NLL ↓",
            "Latency (ms/q) ↓",
            "Speedup ↑",
            "Cold latency (ms/q) ↓",
            "Cold speedup ↑",
            "ODE bank per t (ms) ↓",
            "Time-to-first-batch (ms) ↓",
            "Time-to-first-batch speedup ↑",
            "Peak VRAM (GB) ↓",
        )
        e2_1_md = _format_markdown_table(e2_1_headers, e2_1_table_rows)
        write_csv(tables_dir / "e2_1_table.csv", e2_1_table_rows)
        write_csv(tables_dir / "e2_1_summary.csv", e2_1_summary_rows)
        (tables_dir / "e2_1_table.md").write_text(e2_1_md + "\n")
        md_sections.extend(["## Metric 2.1 (E2.1): Marginal Query Efficiency", "", e2_1_md, ""])

    combined_rows = build_combined_e1_1_e2_1_rows(e1_1_table_rows, e2_1_table_rows)
    if combined_rows:
        combined_md_table = _format_markdown_table(COMBINED_HEADERS, combined_rows)
        write_csv(tables_dir / "combined_e1_1_e2_1.csv", combined_rows)
        (tables_dir / "combined_e1_1_e2_1.md").write_text(combined_md_table + "\n")
        md_sections.extend(
            [
                "## Combined E1.1 + E2.1 (one row per method)",
                "",
                COMBINED_NOTE,
                "",
                combined_md_table,
                "",
            ]
        )

    combined_md = "\n".join(md_sections)
    (tables_dir / "README.md").write_text(combined_md)

    counts = {
        state: sum(1 for j in job_statuses if j["status"] == state)
        for state in ("complete", "running", "pending", "failed")
    }
    summary_payload = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "batch_dir": str(batch_dir),
        "total_jobs": len(jobs),
        "counts": counts,
        "jobs": job_statuses,
        "e1_1_table": e1_1_table_rows,
        "e1_2_table": e1_2_table_rows,
        "e2_1_table": e2_1_table_rows,
        "combined_e1_1_e2_1_table": combined_rows,
    }
    _atomic_write_json(batch_dir / "all_metrics_summary.json", summary_payload)

    if print_tables:
        print(combined_md, flush=True)
        print(
            f"Job status counts: {counts} (total={len(jobs)}). "
            f"Saved tables under {tables_dir}",
            flush=True,
        )
    return summary_payload


def _validate_gpu1_args(args: argparse.Namespace) -> None:
    if args.gpu != PHYSICAL_GPU:
        raise ValueError(
            f"AGENTS.md restricts execution to physical GPU {PHYSICAL_GPU}; got --gpu {args.gpu}"
        )
    if not (4.0 < args.gpu_memory_budget_gb <= 16.0):
        raise ValueError("--gpu-memory-budget-gb must be in (4.0, 16.0]")
    if not (1 <= args.workers_per_gpu <= 8):
        raise ValueError("--workers-per-gpu must be between 1 and 8")
    if not (1 <= args.e2_1_workers <= args.workers_per_gpu):
        raise ValueError("--e2-1-workers must be between 1 and --workers-per-gpu")
    if args.min_free_gb <= 0 or not math.isfinite(args.min_free_gb):
        raise ValueError("--min-free-gb must be finite and positive")
    # Validate per-worker allocator ceiling (>= 1 GB Torch headroom per worker).
    worker_allocation_bytes(args.gpu_memory_budget_gb, args.workers_per_gpu)


def launch_batch_on_gpu1(batch_dir: Path, args: argparse.Namespace) -> int:
    """Schedule pending E1.1, E1.2, E2.1 jobs on physical GPU 1 within <= 16 GB VRAM."""
    _validate_gpu1_args(args)
    batch_dir = batch_dir.expanduser().resolve()
    manifest = read_json(batch_dir / "manifest.json")
    if not manifest:
        raise FileNotFoundError(f"Missing manifest.json in {batch_dir}")
    jobs = manifest["jobs"]

    batch_lock_path = batch_dir / ".launcher.lock"
    batch_lock = batch_lock_path.open("a+")
    try:
        fcntl.flock(batch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        batch_lock.close()
        raise RuntimeError(
            f"Another launcher already holds lock for {batch_dir}: {batch_lock_path}"
        ) from error
    batch_lock.seek(0)
    batch_lock.truncate()
    batch_lock.write(f"pid={os.getpid()}\n")
    batch_lock.flush()

    inv = gpu_inventory()
    gpu_key = str(PHYSICAL_GPU)
    if gpu_key not in inv:
        batch_lock.close()
        raise RuntimeError(f"Physical GPU {PHYSICAL_GPU} is not visible in nvidia-smi")
    gpu_uuid = inv[gpu_key]["uuid"]

    budget_bytes = int(args.gpu_memory_budget_gb * 10**9)
    e1_alloc_bytes = worker_allocation_bytes(args.gpu_memory_budget_gb, args.workers_per_gpu)
    e2_alloc_bytes = worker_allocation_bytes(args.gpu_memory_budget_gb, args.e2_1_workers)
    e1_reserve_bytes = max(10**9, budget_bytes // args.workers_per_gpu)
    e2_reserve_bytes = max(2 * 10**9, budget_bytes // max(1, args.e2_1_workers) // 2)
    min_free_bytes = int(args.min_free_gb * 2**30)

    gpu_lock_path = REPO_ROOT / "outputs/.gpu_locks/gpu1_budget.lock"
    gpu_lock_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir = batch_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    pending: deque[dict] = deque()
    skipped = 0
    for job in jobs:
        if _job_is_complete(job):
            skipped += 1
            continue
        out_dir = Path(job["output_dir"])
        prev_status = read_json(out_dir / "status.json")
        if prev_status.get("status") in ("failed", "running") and not args.retry_incomplete:
            print(
                f"[SKIP incomplete/failed without --retry-incomplete] {job['id']}",
                flush=True,
            )
            continue
        pending.append(job)

    print(
        f"GPU {PHYSICAL_GPU} ({gpu_uuid}) scheduler: {len(pending)} pending, "
        f"{skipped} complete, budget={args.gpu_memory_budget_gb} GB, "
        f"workers={args.workers_per_gpu} (E2.1 workers={args.e2_1_workers}), "
        f"share_gpu_budget={args.share_gpu_budget}",
        flush=True,
    )
    if not pending:
        summarize_batch(batch_dir, print_tables=True)
        batch_lock.close()
        return 0

    active: list[dict] = []
    failed: list[tuple[str, int]] = []

    def _handle_sigterm(signum, _frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        while pending or active:
            still_active = []
            for worker in active:
                code = worker["process"].poll()
                if code is None:
                    still_active.append(worker)
                    continue
                worker["log"].close()
                jid = worker["job"]["id"]
                if code != 0 or not _job_is_complete(worker["job"]):
                    failed.append((jid, code))
                    print(f"[FAILED exit={code}] {jid} -> {worker['log_path']}", flush=True)
                else:
                    print(f"[DONE] {jid}", flush=True)
                summarize_batch(batch_dir, print_tables=False)
            active = still_active

            while pending:
                next_job = pending[0]
                is_e2_1 = next_job["experiment"] == "e2_1"
                any_e2_1_active = any(w["job"]["experiment"] == "e2_1" for w in active)
                max_slots = args.e2_1_workers if (is_e2_1 or any_e2_1_active) else args.workers_per_gpu
                if len(active) >= max_slots:
                    break
                # Keep E2.1 isolated from E1.1/E1.2 workers when e2_1_workers == 1 for clean latency timing.
                if is_e2_1 and args.e2_1_workers == 1 and active:
                    break

                with gpu_lock_path.open("a") as glock:
                    fcntl.flock(glock, fcntl.LOCK_EX)
                    try:
                        fresh = gpu_inventory().get(gpu_key)
                        if not fresh or fresh["uuid"] != gpu_uuid:
                            break
                        tracked = (
                            None
                            if args.share_gpu_budget
                            else {w["process"].pid for w in active}
                        )
                        used_budgeted = process_memory_bytes(
                            gpu_uuid, tracked, repo_root=REPO_ROOT
                        )
                    except RuntimeError as error:
                        print(f"Transient GPU query error: {error}", flush=True)
                        break

                    alloc_cap = e2_alloc_bytes if is_e2_1 else e1_alloc_bytes
                    reserve_bytes = (
                        min(alloc_cap, e2_reserve_bytes) if is_e2_1 else min(alloc_cap, e1_reserve_bytes)
                    )
                    now = time.monotonic()
                    warming = [w for w in active if now - w["started"] < 25.0]
                    warming_reserve = sum(w["reserve_bytes"] for w in warming)
                    effective_free = fresh["free"] - len(warming) * min_free_bytes
                    if (
                        effective_free < min_free_bytes
                        or used_budgeted + warming_reserve + reserve_bytes > budget_bytes
                    ):
                        break

                    job = pending.popleft()
                    if _job_is_complete(job):
                        continue
                    cmd = [
                        args.python,
                        str(REPO_ROOT / "main.py"),
                        "--config",
                        job["config"],
                    ]
                    env = {
                        **os.environ,
                        "CUDA_VISIBLE_DEVICES": gpu_uuid,
                        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                        "FLOW2PC_BUDGET_GPU_UUID": gpu_uuid,
                        "FLOW2PC_BUDGET_REPO_ROOT": str(REPO_ROOT.resolve()),
                        "FLOW2PC_CUDA_TOTAL_BUDGET_BYTES": str(budget_bytes),
                        "FLOW2PC_CUDA_MEMORY_LIMIT_BYTES": str(alloc_cap),
                        "PYTHONPATH": str(REPO_ROOT / "src"),
                        "OMP_NUM_THREADS": str(args.threads),
                        "MKL_NUM_THREADS": str(args.threads),
                        "OPENBLAS_NUM_THREADS": str(args.threads),
                        "NUMEXPR_NUM_THREADS": str(args.threads),
                        "MPLBACKEND": "Agg",
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "PYTHONUNBUFFERED": "1",
                    }
                    log_path = log_dir / f"{job['id'].replace('/', '__')}.log"
                    log_handle = log_path.open("a")
                    try:
                        proc = subprocess.Popen(
                            cmd,
                            cwd=REPO_ROOT,
                            env=env,
                            stdout=log_handle,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                    except BaseException:
                        log_handle.close()
                        raise
                    active.append(
                        {
                            "job": job,
                            "process": proc,
                            "log": log_handle,
                            "log_path": log_path,
                            "started": now,
                            "reserve_bytes": reserve_bytes,
                        }
                    )
                    print(
                        f"[STARTED pid={proc.pid} gpu={PHYSICAL_GPU} cap={alloc_cap / 1e9:.2f}GB] "
                        f"{job['id']} -> {log_path}",
                        flush=True,
                    )

            if pending or active:
                time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        print("Interrupted — terminating active evaluation workers...", flush=True)
        for worker in active:
            try:
                os.killpg(worker["process"].pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            worker["log"].close()
        return 130
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        batch_lock.close()

    summarize_batch(batch_dir, print_tables=True)
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute E1.1, E1.2, and E2.1 metrics from main_results students and frozen teachers."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--prepare",
        action="store_true",
        help="Generate & validate experiment configs without launching GPU workers (default mode)",
    )
    mode.add_argument(
        "--launch",
        action="store_true",
        help="Launch pending E1.1, E1.2, E2.1 evaluations on physical GPU 1 within <= 16 GB budget",
    )
    mode.add_argument(
        "--summarize",
        action="store_true",
        help="Aggregate completed outputs in --resume-batch into CSV/Markdown/JSON tables",
    )

    parser.add_argument(
        "--main-results",
        type=Path,
        default=DEFAULT_MAIN_RESULTS,
        help=f"Path to promoted main_results root (default: {DEFAULT_MAIN_RESULTS})",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Explicit output batch directory for --prepare / --launch (must be fresh)",
    )
    parser.add_argument(
        "--resume-batch",
        type=Path,
        default=None,
        help="Existing prepared batch directory to --launch or --summarize",
    )
    parser.add_argument(
        "--retry-incomplete",
        action="store_true",
        help="Retry previously failed/interrupted jobs when resuming a batch",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=(*ALL_EXPERIMENTS, "all"),
        default=list(ALL_EXPERIMENTS),
        help="Experiments to evaluate (default: e1_1 e1_2 e2_1)",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("mfm", "mmfm", "otpfm", "alicfm"),
        default=None,
        help="Optional teacher method filter (default: all methods in --main-results)",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Optional dataset filter, e.g. eb5 eb_pca5 multi5 cite5 st (default: all in --main-results)",
    )
    parser.add_argument(
        "--teacher-override",
        action="append",
        default=[],
        metavar="METHOD/DATASET=PATH",
        help="Optional explicit teacher checkpoint override (default: bound path in run's config.yaml)",
    )

    # Shared evaluation parameters
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="Evaluation random seeds (default: 0 1 2 3 4)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Model forward/ODE batch size (default: 256)",
    )
    parser.add_argument(
        "--solver",
        choices=VALID_SOLVERS,
        default=None,
        help="Optional teacher ODE solver override for E1.1/E2.1 (default: preserve each run's saved solver)",
    )
    parser.add_argument(
        "--ode-substeps",
        type=int,
        default=None,
        help="Optional teacher ODE substeps override for E1.1/E2.1 (default: preserve each run's saved substeps)",
    )
    parser.add_argument(
        "--source-split",
        choices=("all", "train"),
        default=None,
        help="Optional teacher source split override at t_0 for E1.1/E2.1 (default: saved source_split, 'all')",
    )

    # E1.1 specific
    parser.add_argument(
        "--e1-1-n-samples",
        type=int,
        default=0,
        help="E1.1 sample count per time & seed (0 = all real observations at t; default: 0)",
    )
    parser.add_argument(
        "--e1-1-reference-split",
        choices=("protocol", "test", "val", "all"),
        default="protocol",
        help="E1.1 real target marginal split (default: protocol)",
    )
    parser.add_argument(
        "--e1-1-teacher-kde-bank-sizes",
        type=int,
        nargs="+",
        default=[],
        help=(
            "Optional E1.1 teacher density reference: full-dimensional Gaussian KDE on M teacher "
            "samples, adding `{Teacher} + KDE (M)` NLL rows on the same held-out rows as the "
            "Flow2PC NLL (default: disabled; e.g. 1000 10000)"
        ),
    )

    # E1.2 specific
    parser.add_argument(
        "--e1-2-n-samples",
        type=int,
        default=1000,
        help="E1.2 held-out initial condition count N at t_0 (0 = all available; default: 1000)",
    )
    parser.add_argument(
        "--e1-2-rk4-steps",
        type=int,
        default=100,
        help="E1.2 shared fixed RK4 integration steps K (default: 100)",
    )
    parser.add_argument(
        "--e1-2-initial-split",
        choices=("protocol", "test", "val", "all", "train"),
        default="protocol",
        help="E1.2 initial state split at t_0 (default: protocol -> held-out validation rows at t_0)",
    )
    parser.add_argument(
        "--e1-2-coordinate-space",
        choices=("raw", "model"),
        default="raw",
        help="E1.2 velocity & trajectory coordinate space (default: raw)",
    )
    parser.add_argument(
        "--e1-2-endpoint-mode",
        choices=("final", "marginals"),
        default="final",
        help="E1.2 Endpoint RMSE mode (default: final)",
    )

    # E2.1 specific
    parser.add_argument(
        "--e2-1-n-samples",
        type=int,
        default=0,
        help="E2.1 held-out real query sample count per time & seed (0 = all real observations; default: 0)",
    )
    parser.add_argument(
        "--e2-1-kde-bank-sizes",
        type=int,
        nargs="+",
        default=[1000, 10000],
        help="E2.1 KDE offline sample bank sizes M (default: 1000 10000)",
    )
    parser.add_argument(
        "--e2-1-mask-ratios",
        type=float,
        nargs="+",
        default=[0.25, 0.50, 0.75],
        help="E2.1 observed coordinate ratios |O|/D (default: 0.25 0.50 0.75)",
    )
    parser.add_argument(
        "--e2-1-masks-per-ratio",
        type=int,
        default=5,
        help="E2.1 random masks K per ratio (default: 5; ignored by --e2-1-mask-mode exhaustive)",
    )
    parser.add_argument(
        "--e2-1-mask-mode",
        choices=("auto", "exhaustive", "random"),
        default="auto",
        help=(
            "E2.1 observation masks: auto uses exhaustive through D=5 and random above D=5 "
            "(default); exhaustive enumerates all C(D,|O|) subsets and drops ratios with a "
            "repeated |O|; random uses the historical K seeded masks"
        ),
    )
    parser.add_argument(
        "--kde-bandwidth-count",
        choices=("unique", "nominal"),
        default="unique",
        help=(
            "Count used in Scott's factor for teacher KDE baselines (E2.1 and optional E1.1 rows): "
            "unique = distinct teacher bank rows (default), nominal = M (historical E2.1)"
        ),
    )
    parser.add_argument(
        "--e2-1-query-batch-size",
        type=int,
        default=256,
        help="E2.1 marginal query batch size for latency/VRAM benchmark (default: 256)",
    )
    parser.add_argument(
        "--e2-1-warmup-iters",
        type=int,
        default=20,
        help="E2.1 untimed warm-up iterations (default: 20)",
    )
    parser.add_argument(
        "--e2-1-dtype",
        choices=("float32", "float64"),
        default="float32",
        help="E2.1 benchmark tensor dtype (default: float32)",
    )
    parser.add_argument(
        "--e2-1-reference-split",
        choices=("protocol", "test", "val", "all"),
        default="protocol",
        help="E2.1 real query population split (default: protocol)",
    )

    # Physical GPU 1 & resource budget options
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter for worker processes (default: current interpreter)",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=PHYSICAL_GPU,
        choices=(PHYSICAL_GPU,),
        help=f"Physical GPU index (restricted to GPU {PHYSICAL_GPU} by AGENTS.md)",
    )
    parser.add_argument(
        "--gpu-memory-budget-gb",
        type=float,
        default=16.0,
        help="Combined worker VRAM ceiling on GPU 1 in GB (<= 16.0; default: 16.0)",
    )
    parser.add_argument(
        "--workers-per-gpu",
        type=int,
        default=2,
        help="Max concurrent workers on GPU 1 for E1.1 / E1.2 (1..8; default: 2)",
    )
    parser.add_argument(
        "--e2-1-workers",
        type=int,
        default=1,
        help="Max concurrent workers during E2.1 latency/VRAM benchmarking (default: 1)",
    )
    parser.add_argument(
        "--share-gpu-budget",
        action="store_true",
        help="Count all active budgeted Flow2PC workers in this repo toward the 16 GB GPU 1 budget",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=4.0,
        help="Minimum free GPU 1 memory in GiB required to admit a new worker (default: 4.0)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="CPU threads per worker process (default: 4)",
    )
    parser.add_argument(
        "--poll-seconds",
        type=float,
        default=5.0,
        help="Scheduler polling interval in seconds (default: 5.0)",
    )
    parser.add_argument(
        "--wandb-mode",
        choices=("disabled", "offline", "online"),
        default="disabled",
        help="Experiment logging mode in generated configs (default: disabled)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_gpu1_args(args)

    if args.summarize:
        if args.resume_batch is None:
            parser.error("--summarize requires --resume-batch <BATCH_DIR>")
        summarize_batch(args.resume_batch, print_tables=True)
        return 0

    if args.launch:
        if args.resume_batch is not None:
            batch_dir = args.resume_batch.expanduser().resolve()
        else:
            batch_dir, jobs = prepare_batch(args)
            print(f"Prepared {len(jobs)} evaluation configs in {batch_dir}", flush=True)
        return launch_batch_on_gpu1(batch_dir, args)

    # Default mode: --prepare (Torch-free config generation & validation)
    if args.resume_batch is not None:
        parser.error("--prepare creates a fresh batch; omit --resume-batch or use --launch / --summarize")
    batch_dir, jobs = prepare_batch(args)
    by_exp: dict[str, int] = {}
    for j in jobs:
        by_exp[j["experiment"]] = by_exp.get(j["experiment"], 0) + 1
    print(
        json.dumps(
            {
                "mode": "prepare",
                "torch_imported": "torch" in sys.modules,
                "batch_dir": str(batch_dir),
                "total_jobs": len(jobs),
                "jobs_by_experiment": by_exp,
                "launch_command": str(batch_dir / "launch.sh"),
                "jobs": [
                    {
                        "id": j["id"],
                        "teacher_ode": j["teacher_ode"] if j["experiment"] != "e1_2" else "shared_rk4",
                        "student_checkpoint": j["student_checkpoint"],
                        "teacher_checkpoint": j["teacher_checkpoint"],
                        "config": j["config"],
                    }
                    for j in jobs
                ],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
