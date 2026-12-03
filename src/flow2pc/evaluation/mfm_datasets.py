"""MFM/MMFM dataset-specific evaluation protocols (Beijing, Cell Tracking, GoM)."""

import ast
import hashlib
import json
import subprocess
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml

from flow2pc.data.mfm_snapshots import load
from flow2pc.evaluation.ode import emd, rollout
from flow2pc.pretrain.models.mfm.snapshots import load_teacher
from flow2pc.utils.checkpoint import atomic_json

FRAMES = (0, 24, 49, 74, 99, 114)
FORMAT = "mfm_cell_tracking_full_mask_v1"
CELL_TRACKING_FRAMES = FRAMES
CELL_TRACKING_FORMAT = FORMAT


# ---------------------------------------------------------------------------
# Beijing rollout & empirical Wasserstein evaluation
# ---------------------------------------------------------------------------


def evaluate_population(teacher, data, times):
    settings = {"batch_size": 128, "max_nfe": 50000, "solver": "dopri5",
                "tolerance": 1e-5, "ode_steps": 100}
    source = data.marginals[0]
    if len(source) != 744 or data.heldout_indices != [2, 5, 8, 11]:
        raise ValueError("Expected the Beijing source population and temporal holdouts")
    times = torch.as_tensor(times, dtype=torch.float32).cpu()
    paths, nfe = rollout(teacher, source, times, settings)
    mean = torch.as_tensor(data.normalization["mean"], dtype=torch.float64)
    scale = torch.as_tensor(data.normalization["scale"], dtype=torch.float64)
    raw_source = source.double() * scale + mean
    rows = []
    for index, predicted in enumerate(paths):
        target = data.marginals[index].double() * scale + mean
        prediction = predicted.double() * scale + mean
        count = min(len(target), len(prediction))
        rows.append({"index": index, "label": data.source_info["labels"][index],
                     "model_time": float(times[index]), "held_out": index in data.heldout_indices,
                     "num_reference": len(target), "num_predicted": len(prediction),
                     "w1": emd(target, prediction, order=1),
                     "w2": emd(target[:count], prediction[:count], order=2),
                     "w2_num_samples": count,
                     "baseline_w2": emd(target[:count], raw_source[:count], order=2)})
    return paths, nfe, rows


evaluate_beijing_population = evaluate_population


def load_historical_teacher(config, pair, device):
    """Allow the documented three-seed source drift after checking all model files."""
    import flow2pc.pretrain.models.mfm.snapshots as snapshots

    expected = pair["binding"]["source"]
    actual = snapshots.source_identity(config["repo_path"])
    expected_adapters = expected["adapter_files"]
    actual_adapters = actual["adapter_files"]
    historical_hash = expected_adapters["snapshots.py"]
    if (expected["revision"] != "0bcb02154926819bb4f87dff10a6f7deba806cfa"
            or historical_hash not in ("175ad685683ce2a62f05a7b1f2460d4eeda7236c85fc7d0ff090b0ed92880b23",
                                       "e9504e6a7c1bbc6448273b505e4946cf6e5db663bd4e6e032d6b733fce7244f0")
            or expected_adapters["adapter.py"] != "252712005f82fc58c05341031066b0bc7b36eba5cdf407788f291f5d2f39a9c6"
            or actual_adapters["snapshots.py"] != "339f8a363bfc58871c10dc6200f87af6bc35d7d02d771e99af760210140b1acb"
            or actual_adapters["adapter.py"] != "a3a5c7fea63cc4158c123eb6902ff074901172e39df199eac405e2b5d0c81170"
            or expected["files"] != actual["files"]
            or any(expected_adapters[name] != actual_adapters[name]
                   for name in ("model.py", "snapshot_native.py"))):
        raise ValueError("MFM source drift differs from the inspected Beijing three-seed checkpoints")
    historical = subprocess.check_output([
        "git", "-C", str(Path(snapshots.__file__).parent), "show",
        expected["revision"] + ":src/flow2pc/pretrain/models/mfm/snapshots.py",
    ])
    limitation = ("Original snapshots.py was unavailable; historical loader equivalence cannot be verified. "
                  "The adapter change adds input device/dtype validation.")
    if hashlib.sha256(historical).hexdigest() == historical_hash:
        def functions(source):
            return {node.name: ast.dump(node, include_attributes=False)
                    for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
        old = functions(historical)
        current = functions(Path(snapshots.__file__).read_bytes())
        if any(old[name] != current[name] for name in ("load_teacher", "source_identity")):
            raise ValueError("Historical checkpoint loader differs from the current loader")
        limitation = ("Historical snapshot loader and source identity functions match; "
                      "the adapter change adds input device/dtype validation. "
                      "Git revision and adapter file hashes differ from the checkpoint.")
    drift = {"expected": expected, "actual": actual, "limitation": limitation}
    warnings.warn(drift["limitation"], RuntimeWarning)
    original = snapshots.source_identity
    try:
        snapshots.source_identity = lambda source: expected if original(source) == actual else original(source)
        teacher = snapshots.load_teacher(config, device)
    finally:
        snapshots.source_identity = original
    return teacher, drift


def evaluate_beijing_run(run_dir, *, device="cpu", force=False, allow_historical_source_drift=False):
    run_dir = Path(run_dir).expanduser().resolve()
    if json.loads((run_dir / "status.json").read_text()).get("status") != "complete":
        raise ValueError(f"MFM training is not complete: {run_dir}")
    pair = json.loads((run_dir / "teacher_pair.json").read_text())
    binding = pair["binding"]
    if binding["profile"] != "beijing":
        raise ValueError("Expected a Beijing snapshot teacher")
    config = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    teacher_config = {
        "checkpoint_path": str(run_dir / "checkpoints/flow.pt"),
        "geopath_checkpoint": str(run_dir / "checkpoints/geopath.pt"),
        "repo_path": config["model"]["params"]["source_root"],
    }
    drift = None
    if allow_historical_source_drift:
        teacher, drift = load_historical_teacher(teacher_config, pair, device)
    else:
        teacher = load_teacher(teacher_config, device)
    data = load({"data_dir": binding["prepared_path"]},
                {"teacher_metadata": {"snapshot_identity": binding["snapshot_identity"]}})
    destination = run_dir / "eval" / "beijing_initial_rollout.json"
    if destination.exists() and not force:
        cached = json.loads(destination.read_text())
        if (cached.get("snapshot_identity") == binding["snapshot_identity"]
                and cached.get("flow_sha256") == pair["files"]["flow"]["sha256"]
                and cached.get("format") == "mfm_beijing_initial_rollout_v1"
                and cached.get("source_drift") == drift):
            return cached
        raise ValueError(f"Existing evaluation has different provenance: {destination}")

    class Teacher(torch.nn.Module):
        def __init__(self, loaded):
            super().__init__()
            self.model = loaded.model

        def ode_velocity(self, time, values):
            return self.model(time, values)

    source = data.marginals[0]
    _, nfe, rows = evaluate_population(Teacher(teacher), data, binding["model_times"])
    scale = torch.as_tensor(data.normalization["scale"], dtype=torch.float64)
    holdouts = {str(row["index"]): {
        "source_index": 0, "source_count": len(source), "target_count": row["num_reference"],
        "test_EMD": row["w2"] / float(scale[0]), "test_EMD_raw": row["w2"],
        "test_W1_raw": row["w1"], "baseline_EMD_raw": row["baseline_w2"],
    } for row in rows if row["held_out"]}
    report = {
        "format": "mfm_beijing_initial_rollout_v1", "profile": "beijing",
        "snapshot_identity": binding["snapshot_identity"],
        "flow_sha256": pair["files"]["flow"]["sha256"], "seed": config["seed"],
        "source_drift": drift,
        "metric": "uniform_mass_euclidean_w2", "solver": "dopri5", "tolerance": 1e-5,
        "source_index": 0, "source_count": len(source), "rollout_batch_size": 128,
        "coordinate_space": "raw PM2.5 micrograms per cubic meter",
        "w2_population_policy": "first min(reference_count, prediction_count) rows",
        "nfe": nfe, "scores": rows, "holdouts": holdouts, "images": [],
        "mean_distance_from_sphere": None,
        "test_EMD": float(np.mean([v["test_EMD"] for v in holdouts.values()])),
        "test_EMD_raw": float(np.mean([v["test_EMD_raw"] for v in holdouts.values()])),
        "heldout_w1_raw": float(np.mean([v["test_W1_raw"] for v in holdouts.values()])),
    }
    atomic_json(destination, report)
    return report


# ---------------------------------------------------------------------------
# Cell tracking full-mask six-frame evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_populations(teacher, data, times, *, device, batch_size, steps):
    """Roll out all initial particles and score complete masks in pixel units."""
    if len(times) != 115 or len(data.marginals) != 115 or data.heldout_indices:
        raise ValueError("Cell tracking requires 115 observed frames and no temporal holdouts")
    if batch_size < 1 or steps < 1:
        raise ValueError("batch_size and steps must be positive")
    source = data.marginals[0].flatten(1)
    if not len(source) or source.shape[1] != 2:
        raise ValueError("Cell tracking needs a nonempty 2D initial mask")
    predictions = [[] for _ in FRAMES]
    for chunk in source.split(batch_size):
        state = chunk.to(device)
        predictions[0].append(state.cpu())
        for position, (start, end) in enumerate(zip(FRAMES[:-1], FRAMES[1:], strict=True), 1):
            left, right = float(times[start]), float(times[end])
            dt = (right - left) / steps
            for step in range(steps):
                state = state + dt * teacher.velocity(state, left + step * dt)
                if not torch.isfinite(state).all():
                    raise FloatingPointError(f"Nonfinite cell tracking rollout at frame {end}")
            predictions[position].append(state.cpu())
    mean = torch.as_tensor(data.normalization["mean"], dtype=torch.float64)
    scale = torch.as_tensor(data.normalization["scale"], dtype=torch.float64)
    paths = [torch.cat(chunks).double() * scale + mean for chunks in predictions]
    references = [data.marginals[index].flatten(1).double() * scale + mean for index in FRAMES]
    if any(not len(reference) or reference.shape[1] != 2 for reference in references):
        raise ValueError("Cell tracking references must be nonempty 2D masks")
    rows = [{"index": index, "frame_number": index + 1, "model_time": float(times[index]),
             "source_count": len(source), "prediction_count": len(prediction),
             "reference_count": len(reference), "w1": emd(reference, prediction)}
            for index, reference, prediction in zip(FRAMES, references, paths, strict=True)]
    return rows, paths, references


evaluate_cell_tracking_populations = evaluate_populations


def render(data, run_dir, paths, references):
    import matplotlib.pyplot as plt
    from PIL import Image

    masks = [Path(item["path"]) for item in data.source_info["source_files"]
             if Path(item["path"]).name == "mask_cell4_stack.npy"]
    if len(masks) != 1:
        raise ValueError("Cell tracking manifest must identify the source mask stack")
    image_dir = masks[0].parent.parent / "PhC-C2DH-U373" / "01"
    image_paths = [image_dir / f"t{index:03d}.tif" for index in FRAMES]
    missing = [str(path) for path in image_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Cell tracking microscopy images missing: {missing}")
    figure, axes = plt.subplots(2, 3, figsize=(12, 8), squeeze=False)
    try:
        for axis, index, path, reference, image_path in zip(
                axes.flat, FRAMES, paths, references, image_paths, strict=True):
            with Image.open(image_path) as handle:
                background = np.asarray(handle).copy()
            axis.imshow(background, cmap="gray", origin="upper")
            axis.scatter(reference[:, 0], reference[:, 1], s=1, alpha=.12, color="cyan")
            axis.scatter(path[:, 0], path[:, 1], s=2, alpha=.35, color="red")
            axis.set(xlim=(0, background.shape[1]), ylim=(background.shape[0], 0),
                     title=f"teacher | frame {index + 1}")
            axis.axis("off")
        figure.suptitle("Full masks | cyan: observed, red: teacher rollout")
        figure.savefig(run_dir / "teacher_overlay_six_frames.png", dpi=150, bbox_inches="tight")
    finally:
        plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    try:
        observed = torch.stack([values.mean(0) for values in references]).numpy()
        predicted = torch.stack([values.mean(0) for values in paths]).numpy()
        for dimension, axis in enumerate(axes):
            axis.plot(FRAMES, observed[:, dimension], marker="o", label="observed")
            axis.plot(FRAMES, predicted[:, dimension], marker="o", label="teacher")
            axis.set(xlabel="frame index", ylabel=f"{'x' if dimension == 0 else 'y'} centroid (pixels)")
            axis.legend()
        figure.tight_layout()
        figure.savefig(run_dir / "teacher_centroids_six_frames.png", dpi=150)
    finally:
        plt.close(figure)
    return ["teacher_overlay_six_frames.png", "teacher_centroids_six_frames.png"]


render_cell_tracking = render


def evaluate_cell_tracking_run(run_dir, *, device="cpu", batch_size=512, steps=100, force=False, render_plots=True):
    run_dir = Path(run_dir).expanduser().resolve()
    if json.loads((run_dir / "status.json").read_text()).get("status") != "complete":
        raise ValueError(f"MFM run is not complete: {run_dir}")
    pair = json.loads((run_dir / "teacher_pair.json").read_text())
    binding = pair["binding"]
    if binding["profile"] != "cell_tracking":
        raise ValueError("Expected a cell tracking snapshot teacher")
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    config = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
    teacher = load_teacher({"checkpoint_path": str(run_dir / "checkpoints/flow.pt"),
                            "geopath_checkpoint": str(run_dir / "checkpoints/geopath.pt"),
                            "repo_path": config["model"]["params"]["source_root"]}, device)
    data = load({"data_dir": binding["prepared_path"]},
                {"teacher_metadata": {"snapshot_identity": binding["snapshot_identity"]}})
    destination = run_dir / "eval" / "cell_tracking_full_mask.json"
    if destination.exists() and not force:
        cached = json.loads(destination.read_text())
        if (cached.get("format") == FORMAT and cached.get("snapshot_identity") == binding["snapshot_identity"]
                and cached.get("flow_sha256") == pair["files"]["flow"]["sha256"]
                and cached.get("steps_per_interval") == steps
                and cached.get("rollout_batch_size") == batch_size
                and cached.get("frame_indices") == list(FRAMES)
                and (not render_plots or (cached.get("images") and all(
                    (run_dir / name).is_file() for name in cached["images"])))):
            return cached
        raise ValueError(f"Existing evaluation has different settings or provenance: {destination}; use force to replace it")
    rows, paths, references = evaluate_populations(teacher, data, binding["model_times"],
                                                    device=device, batch_size=batch_size, steps=steps)
    images = render(data, run_dir, paths, references) if render_plots else []
    report = {"format": FORMAT, "profile": "cell_tracking", "snapshot_identity": binding["snapshot_identity"],
              "flow_sha256": pair["files"]["flow"]["sha256"], "metric": "uniform_mass_euclidean_w1",
              "coordinate_space": "original pixel coordinates", "solver": "euler",
              "steps_per_interval": steps, "rollout_batch_size": batch_size,
              "source_index": 0, "source_count": len(paths[0]), "frame_indices": list(FRAMES),
              "scored_indices": list(FRAMES[1:]), "per_frame": rows,
              "mean_w1": float(np.mean([row["w1"] for row in rows[1:]])),
              "scope": "full-mask diagnostic at observed times; not a temporal test",
              "images": images, "holdouts": {}, "test_EMD": None, "test_EMD_raw": None,
              "mean_distance_from_sphere": None}
    atomic_json(destination, report)
    atomic_json(run_dir / "eval/status.json", {"status": "complete", "report": str(destination)})
    return report


evaluate_run = evaluate_cell_tracking_run


# ---------------------------------------------------------------------------
# Gulf of Mexico trajectory figure
# ---------------------------------------------------------------------------


def plot_gom_trajectories(teacher, data, times, run_dir, device, steps):
    """Overlay unpaired observations and simulated paths in original coordinates."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    state = data.marginals[0].to(device)
    path = [state.cpu()]
    with torch.no_grad():
        for left, right in zip(times[:-1], times[1:], strict=True):
            dt = (right - left) / steps
            for step in range(steps):
                state = state + dt * teacher.velocity(state, left + step * dt)
                if not torch.isfinite(state).all():
                    raise FloatingPointError("Nonfinite GoM trajectory")
                if (step + 1) % max(1, steps // 20) == 0 or step == steps - 1:
                    path.append(state.cpu())
    mean = torch.as_tensor(data.normalization["mean"], dtype=torch.float64)
    scale = torch.as_tensor(data.normalization["scale"], dtype=torch.float64)
    trajectories = (torch.stack(path).double() * scale + mean).numpy()
    observations = (torch.cat(data.marginals).double() * scale + mean).numpy()
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(observations[:, 0], observations[:, 1], s=9, color="tab:blue",
               alpha=0.45, label="Ground truth (observations)", zorder=2)
    for index in range(trajectories.shape[1]):
        ax.plot(trajectories[:, index, 0], trajectories[:, index, 1],
                color="tab:orange", linewidth=0.7, alpha=0.45,
                label="Simulated trajectories (MFM)" if index == 0 else None)
    ax.set(title="GoM: ground truth and simulated trajectories", xlabel="Coordinate 1", ylabel="Coordinate 2")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(run_dir / "gom_ground_truth_simulated_trajectories.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
