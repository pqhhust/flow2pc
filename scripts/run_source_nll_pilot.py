#!/usr/bin/env python3
"""Initial-time NLL runs using existing recipes and the student queue.

Metadata-only --dry-run does not import Torch or launch GPU/model work.
Direct-only sweeps also rank completed best.pt files by direct-PC distance.
"""

import argparse
import copy
import csv
import hashlib
import io
import itertools
import json
import math
import random
from collections import defaultdict, deque
from pathlib import Path

import run_otpfm_distill_sweep as sweep

batch, ROOT = sweep.batch, sweep.ROOT
DATASETS = ("st", "cite5", "cite50", "cite100", "knot", "gom", "beijing")


def parser():
    from flow2pc.utils.gpu_budget import PHYSICAL_GPU

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--method", choices=("both", "alicfm", "otpfm"), default="both")
    cli.add_argument("--datasets", nargs="+", choices=DATASETS, default=["st"])
    cli.add_argument("--nll-scope", choices=("initial",), default="initial")
    cli.add_argument("--weights", nargs="+", type=float,
                     help="Override NLL weights; explicit presets retain their own weight by default")
    cli.add_argument("--lr-factors", nargs="+", type=float, default=[1.],
                     help="Multiply each method's selected learning rate; default preserves the original pilot")
    cli.add_argument("--steps", type=int)
    cli.add_argument("--step-budgets", nargs="+", type=int)
    cli.add_argument("--latents", nargs="+", type=int)
    cli.add_argument("--time-features", nargs="+", type=int)
    cli.add_argument("--learning-rates", nargs="+", type=float)
    cli.add_argument("--training-seeds", nargs="+", type=int)
    cli.add_argument("--preset-subdir", default="", help="Optional subgroup within source_anchor")
    cli.add_argument("--recipe-configs", nargs="+", type=Path,
                     help="Explicit standard METHOD_DATASET_hclt.yaml presets; preserve each recipe's NLL weight unless --weights is given")
    cli.add_argument("--checkpoint-selection", choices=("velocity_mse", "validation_objective"))
    cli.add_argument("--configs-per-dataset", type=int,
                     help="Deterministic balanced subset per teacher/dataset; interleave pairs")
    cli.add_argument("--grid-seed", type=int, default=20261205)
    cli.add_argument("--knot-time-features", nargs="+", type=int,
                     help="Optional knot-only time-feature axis; other datasets keep their preset")
    cli.add_argument("--output-root", type=Path, default=Path("/data/lthung/flow2pc/distill/source-nll-pilot-v1"))
    cli.add_argument("--gpus", default=str(PHYSICAL_GPU), help=f"Physical GPU {PHYSICAL_GPU} only")
    cli.add_argument("--gpu-memory-budget-gb", type=float, default=16., help="Combined decimal GB, maximum 16")
    cli.add_argument("--share-gpu-budget", action="store_true",
                     help="Allow one companion queue (up to four workers); monitor all this user's budgeted GPU workers against the same 16 GB total")
    cli.add_argument("--workers-per-gpu", type=int, default=2)
    cli.add_argument("--max-parallel", type=int, default=2)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--min-free-gb", type=float, default=8.)
    cli.add_argument("--min-disk-free-gb", type=float, default=20.)
    cli.add_argument("--worker-retries", type=int, default=0)
    cli.add_argument("--mode", choices=("online", "offline", "disabled"), default="online")
    cli.add_argument("--retry-incomplete", action="store_true")
    cli.add_argument("--summarize-only", action="store_true")
    cli.add_argument("--dry-run", action="store_true")
    cli.add_argument("--direct-pc-only", action="store_true",
                     help="Skip both final ODE passes; retain direct-PC distances and plots. Resume paths and best.pt selection are unchanged.")
    return cli


def balanced_subset(runs, limit, seed, preferred_names=()):
    """Cover LR/weight/budget/seed strata before adding more capacities."""
    groups = defaultdict(list)
    for run in runs:
        groups[run.config["teacher"]["name"], run.dataset].append(run)
    selected = []
    for pair_number, candidates in enumerate(groups.values()):
        rng = random.Random(seed + pair_number)
        strata = defaultdict(list)
        preferred = next((r for r in candidates if r.name in preferred_names), None)
        preferred_key = None
        for run in candidates:
            cfg = run.config["distillation"]
            weight = cfg["source_nll_weight"]
            key = weight, cfg["lr"], cfg["steps"], run.config["seed"]
            if run is preferred:
                preferred_key = key
            else:
                strata[key].append(run)
        keys = list(strata)
        rng.shuffle(keys)
        # Start with the declared recipe; finish the other LR/weight strata
        # before returning to another capacity from that same starting recipe.
        keys.sort(key=lambda key: key == preferred_key)
        buckets = [strata[key] for key in keys]
        for bucket in buckets:
            rng.shuffle(bucket)
        queue, chosen = deque(map(deque, buckets)), [preferred] if preferred is not None else []
        while queue and len(chosen) < limit:
            bucket = queue.popleft()
            chosen.append(bucket.popleft())
            if bucket:
                queue.append(bucket)
        selected.append(chosen)
    # Alternate datasets/methods so the day-long window covers both early.
    return [group[index] for index in range(max(map(len, selected)))
            for group in selected if index < len(group)]


def build_runs(args):
    datasets = getattr(args, "datasets", ["st"])
    scope = getattr(args, "nll_scope", "initial")
    if scope != "initial":
        raise ValueError("Only initial-time density anchoring is supported")
    weights = args.weights if args.weights is not None else (
        [None] if getattr(args, "recipe_configs", None) else [0., .01, .1, 1.])
    if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - set(DATASETS):
        raise ValueError("Use distinct supported datasets: " + ", ".join(DATASETS))
    if (not weights or len(set(weights)) != len(weights)
            or any(w is not None and (not math.isfinite(w) or w < 0) for w in weights)
            or not args.lr_factors or len(set(args.lr_factors)) != len(args.lr_factors)
            or any(not math.isfinite(f) or f <= 0 for f in args.lr_factors)
            or (args.steps is not None and args.steps < 1)):
        raise ValueError("Use distinct finite nonnegative NLL weights, positive LR factors and positive steps")
    knot_features = getattr(args, "knot_time_features", None)
    if knot_features is not None and (
            "knot" not in datasets or not knot_features or len(set(knot_features)) != len(knot_features)
            or any(v < 2 or v % 2 for v in knot_features)):
        raise ValueError("--knot-time-features requires knot and distinct positive even sizes >=2")
    for name in ("latents", "time_features", "learning_rates", "training_seeds", "step_budgets"):
        values = getattr(args, name, None)
        if values is not None and (not values or len(values) != len(set(values))):
            raise ValueError(f"{name} must contain distinct nonempty values")
    if (any(v < 2 for v in (getattr(args, "latents", None) or []))
            or any(v < 2 or v % 2 for v in (getattr(args, "time_features", None) or []))
            or any(not math.isfinite(v) or v <= 0 for v in (getattr(args, "learning_rates", None) or []))
            or any(v < 0 or v >= 2**31 for v in (getattr(args, "training_seeds", None) or []))
            or any(v < 1 for v in (getattr(args, "step_budgets", None) or []))):
        raise ValueError("Invalid capacity, Fourier size, learning rate, seed or step budget")
    if getattr(args, "step_budgets", None) is not None and args.steps is not None:
        raise ValueError("Choose --steps or --step-budgets, not both")
    if getattr(args, "learning_rates", None) is not None and args.lr_factors != [1.]:
        raise ValueError("Choose absolute --learning-rates or --lr-factors, not both")
    if knot_features and getattr(args, "time_features", None):
        raise ValueError("Choose --time-features or --knot-time-features, not both")
    subgroup = getattr(args, "preset_subdir", "")
    if Path(subgroup).is_absolute() or ".." in Path(subgroup).parts:
        raise ValueError("Preset subgroup must stay inside its method folder")
    limit = getattr(args, "configs_per_dataset", None)
    if limit is not None and limit < 1:
        raise ValueError("configs-per-dataset must be positive")
    methods = ("alicfm", "otpfm") if args.method == "both" else (args.method,)
    folder = "source_anchor"
    recipes = []
    explicit = getattr(args, "recipe_configs", None)
    if explicit:
        if subgroup:
            raise ValueError("Choose --recipe-configs or --preset-subdir, not both")
        if len({path.expanduser().resolve() for path in explicit}) != len(explicit):
            raise ValueError("Recipe config paths must be distinct")
        for path in explicit:
            pairs = [(dataset, method) for dataset in datasets for method in methods
                     if path.name == f"{method}_{dataset}_hclt.yaml"]
            if len(pairs) != 1:
                raise ValueError(f"Recipe filename must identify a requested METHOD_DATASET_hclt.yaml: {path}")
            dataset, method = pairs[0]
            preset = sweep.load_config(path)
            weight_key = "source_nll_weight"
            if preset["teacher"]["name"] != method or weight_key not in preset["distillation"]:
                raise ValueError(f"Recipe teacher or density scope does not match the request: {path}")
            recipes.append((dataset, method, preset))
        if {(d, m) for d, m, _ in recipes} != {(d, m) for d in datasets for m in methods}:
            raise ValueError("Explicit recipes must cover every requested method/dataset pair")
    else:
        for dataset in datasets:
            for method in methods:
                preset = sweep.load_config(ROOT / f"configs/distill/{method}/{folder}" / subgroup / f"{method}_{dataset}_hclt.yaml")
                recipes.append((dataset, method, preset))
    runs, preferred_names = [], set()
    for configured_weight in weights:
        for factor in args.lr_factors:
            for dataset, method, preset in recipes:
                feature_axis = (getattr(args, "time_features", None) or
                                (knot_features if dataset == "knot" and knot_features else [None]))
                axes = itertools.product(getattr(args, "latents", None) or [None], feature_axis,
                                         getattr(args, "learning_rates", None) or [None],
                                         getattr(args, "training_seeds", None) or [None],
                                         getattr(args, "step_budgets", None) or [None])
                for latents, features, absolute_lr, seed, steps in axes:
                    config = copy.deepcopy(preset)
                    if latents is not None:
                        config["student"]["params"]["num_latents"] = latents
                    if features is not None:
                        config["student"]["params"]["time_embedding_dim"] = features
                    if seed is not None:
                        config["seed"] = seed
                    cfg = config["distillation"]
                    weight_key = "source_nll_weight"
                    weight = cfg[weight_key] if configured_weight is None else configured_weight
                    lr = cfg["lr"] * factor if absolute_lr is None else absolute_lr
                    if not math.isfinite(lr) or lr <= 0:
                        raise ValueError("Scaled learning rate must be finite and positive")
                    cfg.update({weight_key: weight, "lr": lr, "resume": True, "device": "cuda:0"})
                    if args.steps is not None:
                        cfg["steps"] = args.steps
                    if steps is not None:
                        cfg["steps"] = steps
                    if getattr(args, "checkpoint_selection", None) is not None:
                        cfg["checkpoint_selection"] = args.checkpoint_selection
                    signature = hashlib.sha256(json.dumps(batch.scientific_config(config), sort_keys=True,
                                                         allow_nan=False).encode()).hexdigest()[:12]
                    # Preserve the original pilot identities with default arguments.
                    lr_tag = "" if args.lr_factors == [1.] and absolute_lr is None else f"-lr{lr:g}"
                    feature_tag = "" if features is None else f"-f{features}"
                    capacity_tag = "" if latents is None else f"-h{latents}"
                    step_tag = "" if steps is None else f"-n{steps}"
                    if explicit:
                        lr_tag = f"-lr{lr:g}"
                        capacity_tag = f"-h{config['student']['params']['num_latents']}"
                        feature_tag = f"-f{config['student']['params']['time_embedding_dim']}"
                    objective_tag = "source"
                    name = f"{dataset}-{method}-hclt-{objective_tag}-nll{weight:g}{lr_tag}{capacity_tag}{feature_tag}{step_tag}-s{config['seed']}-{signature}"
                    output = args.output_root / method / dataset / name
                    config["output"]["dir"] = str(output)
                    config["logging"].update(project="flow2pc", mode=args.mode, name=name)
                    runs.append(batch.Run(dataset, name, config, output))
                    if (config["student"] == preset["student"] and config["seed"] == preset["seed"]
                            and cfg["steps"] == preset["distillation"]["steps"]
                            and lr == preset["distillation"]["lr"]
                            and weight == preset["distillation"][weight_key]):
                        preferred_names.add(name)
    if len({run.output for run in runs}) != len(runs):
        raise ValueError("Sweep settings produced duplicate output paths")
    runs = balanced_subset(runs, limit, getattr(args, "grid_seed", 20261205), preferred_names) if limit is not None else runs
    if getattr(args, "direct_pc_only", False):
        for run in runs:
            run.config["evaluation"]["direct_pc_only"] = True
    return runs


def summary(args, runs, active, state):
    rows = []
    for run in runs:
        row = sweep.result_row(run)
        row.update(method=run.config["teacher"]["name"],
                   population_evaluation_mode=(run.metrics.get("evaluation_mode", "ode_and_direct_pc")
                                               if run.metrics else ""),
                   source_nll_weight=run.config["distillation"].get("source_nll_weight"),
                   source_nll_validation_enabled=(run.config["distillation"].get("source_nll_validation", True)
                                                  if "source_nll_weight" in run.config["distillation"] else None),
                   source_validation_nll_at_velocity_best=(run.state.get("best_source_nll_per_dimension")
                       if run.config["distillation"].get("checkpoint_selection", "velocity_mse") == "velocity_mse" else None),
                   source_validation_nll_at_selected_checkpoint=run.state.get("best_source_nll_per_dimension"),
                   initial_source_validation_nll=batch.read_json(run.output / "source_density_initial.json").get("source_nll_per_dimension"))
        row.update(nll_scope="initial")
        protocol = run.metrics.get("protocol", {})
        row.update(benchmark_metric=protocol.get("primary_distance"),
                   benchmark_coordinate_space=run.metrics.get("space"),
                   benchmark_rollout_origin=protocol.get("rollout_origin"),
                   benchmark_report=str(run.output / "eval/population/evaluation.json"))
        for key in ("direct_pc_emd_mean", "direct_pc_emd_heldout"):
            row[key] = run.metrics.get(key)
        teacher_distance = run.metrics.get("teacher_ode_emd_heldout")
        direct_distance = run.metrics.get("direct_pc_emd_heldout")
        row["direct_pc_emd_heldout_improvement_vs_teacher_pct"] = (
            100 * (teacher_distance - direct_distance) / teacher_distance
            if (isinstance(teacher_distance, (int, float)) and teacher_distance > 0
                and isinstance(direct_distance, (int, float))) else None)
        for key in ("teacher_ode_w2_mean", "teacher_ode_w2_heldout", "student_ode_w2_mean",
                    "student_ode_w2_heldout", "direct_pc_w2_mean", "direct_pc_w2_heldout"):
            row[key] = run.metrics.get(key)
        heldout = [v for v in run.metrics.get("by_time", {}).values() if v.get("heldout")]
        teacher_distances = [v["direct_pc_teacher_emd"] for v in heldout
                             if v.get("direct_pc_teacher_emd") is not None]
        row["direct_pc_teacher_emd_heldout"] = (sum(teacher_distances) / len(teacher_distances)
                                               if teacher_distances else None)
        initial = run.metrics.get("by_time", {}).get("0", {})
        row.update(initial_direct_pc_emd=initial.get("direct_pc_emd"),
                   initial_direct_pc_teacher_emd=initial.get("direct_pc_teacher_emd"))
        rows.append(row)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    path = args.output_root / "summary.csv"
    temporary = path.with_suffix(".csv.tmp")
    try:
        temporary.write_text(stream.getvalue())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    batch.atomic_json(args.output_root / "_launcher/status.json", {
        "status": state, "total": len(runs),
        "counts": {name: sum(run.status == name for run in runs)
                   for name in ("pending", "running", "complete", "failed", "blocked", "interrupted")},
        "active": [{"run": worker["task"].name, "gpu": worker["device"],
                    "pid": worker["process"].pid} for worker in active],
        "selection_note": (f"best.pt uses validation MSE + lambda * {getattr(args, 'nll_scope', 'initial')} validation NLL within each run; "
                           + ("across runs, lowest completed direct-PC dataset distance wins (retrospective)"
                              if getattr(args, "direct_pc_only", False) else
                              "weighted losses are not comparable across lambda; no automatic lambda winner")
                           if all(r.config["distillation"].get("checkpoint_selection") == "validation_objective" for r in runs)
                           else "best.pt uses the declared per-recipe criterion; lambda is not selected automatically"),
    })
    if getattr(args, "configs_per_dataset", None) is not None and getattr(args, "nll_scope", "initial") == "initial":
        for method, dataset in sorted({(r["method"], r["dataset"]) for r in rows}):
            complete = [r for r in rows if r["method"] == method and r["dataset"] == dataset
                        and r["status"] == "complete"
                        and all(isinstance(r.get(key), (int, float)) and math.isfinite(r[key])
                                for key in ("validation_velocity_mse", "source_validation_nll_at_selected_checkpoint"))]
            def dominates(a, b):
                keys = ("validation_velocity_mse", "source_validation_nll_at_selected_checkpoint")
                return all(a[k] <= b[k] for k in keys) and any(a[k] < b[k] for k in keys)
            frontier = [r for r in complete if not any(dominates(other, r) for other in complete)]
            batch.atomic_json(args.output_root / method / dataset / "validation_frontier.json", {
                "selection": "Pareto frontier of validation velocity MSE and initial validation NLL; no comparison of weighted losses across lambda",
                "heldout_W1_used_for_selection": False, "completed": len(complete),
                "candidates": sorted(frontier, key=lambda r: r["validation_velocity_mse"]),
            })
            if getattr(args, "direct_pc_only", False):
                distance = "w2" if dataset in ("gom", "beijing") else "emd"
                aggregate = "mean" if dataset == "knot" else "heldout"
                metric = f"direct_pc_{distance}_{aggregate}"
                ranked = [r for r in complete if type(r.get(metric)) in (int, float)
                          and math.isfinite(r[metric])]
                ranked.sort(key=lambda r: (r[metric], r["run"]))
                batch.atomic_json(args.output_root / method / dataset / "best_direct_pc.json", {
                    "selection_metric": metric,
                    "within_run_selection": "best.pt retains its recorded validation selection",
                    "across_runs_selection": "lowest direct-PC dataset distance among completed runs",
                    "retrospective": aggregate == "heldout",
                    "completed_candidates": len(ranked), "best": ranked[:10],
                })


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    args.output_root = args.output_root.expanduser().resolve()
    try:
        runs = build_runs(args)
        # Existing execute() owns inspection, locking, resources and workers.
        args.latents = sorted({r.config["student"]["params"]["num_latents"] for r in runs})
        args.time_features = sorted({r.config["student"]["params"]["time_embedding_dim"] for r in runs})
        args.learning_rates = sorted({r.config["distillation"]["lr"] for r in runs})
        weight_key = "source_nll_weight"
        return sweep.execute(args, runs, report=summary, details={
            "recipe_configs": [str(p.expanduser().resolve()) for p in (args.recipe_configs or [])],
            "grid": {weight_key: sorted({r.config["distillation"][weight_key] for r in runs}),
                     "lr_factors": args.lr_factors,
                     "learning_rates": args.learning_rates,
                     "training_seeds": sorted({r.config["seed"] for r in runs}),
                     "step_budgets": sorted({r.config["distillation"]["steps"] for r in runs}),
                     "configs_per_teacher_dataset": args.configs_per_dataset,
                     "deterministic_grid_seed": args.grid_seed,
                     "knot_time_features": sorted({r.config["student"]["params"]["time_embedding_dim"]
                                                   for r in runs if r.dataset == "knot"})},
            "teachers": {r.config["teacher"]["name"] + "/" + r.dataset:
                         r.config["teacher"]["checkpoint"] for r in runs},
            "objective": f"mean velocity MSE + lambda * {args.nll_scope}-time NLL per coordinate",
            "training_pc_sampling": False,
            "final_evaluation": "direct_pc_only" if args.direct_pc_only else "ode_and_direct_pc",
            "density_training_split": "initial-time train cells only",
            "density_validation_split": "reserved initial-time val cells only when enabled; never train/test fallback",
            "lambda_selection": ("across-run direct-PC distance ranking of validation-selected best.pt files; retrospective"
                                 if args.direct_pc_only else
                                 "validation velocity/density trade-off; weighted loss is not compared across lambda; no test-coverage selection"),
        })
    except (ValueError, OSError, RuntimeError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
