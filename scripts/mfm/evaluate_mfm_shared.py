#!/usr/bin/env python3
"""Evaluate a snapshot MFM teacher with the shared ALI-CFM output format."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    import torch
    import yaml
    from flow2pc.data.mfm_snapshots import load
    import flow2pc.evaluation.runner as runner
    from flow2pc.evaluation.ode import raw_coordinates
    from flow2pc.pretrain.models.mfm.snapshots import load_teacher

    if args.device == "auto":
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    run = args.run_dir.expanduser().resolve()
    if json.loads((run / "status.json").read_text()).get("status") != "complete":
        raise ValueError("MFM teacher training must be complete before evaluation")
    pair = json.loads((run / "teacher_pair.json").read_text())
    binding = pair["binding"]
    profile = binding["profile"]
    if profile != "st" and not profile.startswith("gaussian_"):
        raise ValueError(f"Shared MFM evaluation does not support {profile}")
    config = yaml.safe_load((run / "resolved_config.yaml").read_text())
    data = load({"data_dir": binding["prepared_path"]},
                {"teacher_metadata": {"snapshot_identity": binding["snapshot_identity"]}})
    teacher = load_teacher({
        "checkpoint_path": str(run / "checkpoints/flow.pt"),
        "geopath_checkpoint": str(run / "checkpoints/geopath.pt"),
        "repo_path": config["model"]["params"]["source_root"],
    }, args.device)

    class Teacher(torch.nn.Module):
        def __init__(self, loaded):
            super().__init__()
            self.model = loaded.model
            self.manifest = {"method": "mfm", "binding_identity": pair["binding_identity"],
                             "flow_sha256": pair["files"]["flow"]["sha256"]}

        def ode_velocity(self, time, values):
            return self.model(time, values)

    class Dataset:
        def __init__(self):
            info = data.source_info
            self.clouds = data.marginals
            self.dim = data.dim
            self.heldout_indices = data.heldout_indices
            self.heldout = self.heldout_indices[0] if len(self.heldout_indices) == 1 else None
            self.labels = [str(label) for label in info["labels"]]
            self.preprocessing = {"shift": data.normalization["mean"],
                                  "scale": data.normalization["scale"], "whiten": False}
            self.metadata = SimpleNamespace(name=profile, model_times=info["model_times"],
                                            physical_times=info["physical_times"])
            self.root = (Path(info["source_files"][0]["path"]).parents[3]
                         if profile == "st" else ROOT / "data")

        def contract(self):
            return {"profile": profile, "snapshot_identity": binding["snapshot_identity"],
                    "normalization": data.normalization, "heldout_indices": self.heldout_indices}

    settings = {"enabled": True, "source_split": "all", "reference_split": "all",
                "num_samples": 0, "metric_samples": 512, "batch_size": 64,
                "seed": 2026, "solver": "rk4", "tolerance": 1e-5, "ode_steps": 100,
                "max_nfe": 50000, "metric_space": "raw"}
    if profile.startswith("gaussian_"):
        # The shared plotter expects at least two coordinates. Gaussian inputs
        # are one-dimensional, so provide the same marginal figure as densities.
        def gaussian_figures(dataset, teacher_path, student_path, output, figure_settings):
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, len(dataset.clouds), figsize=(4 * len(dataset.clouds), 4),
                                     squeeze=False)
            for index, axis in enumerate(axes[0]):
                real = raw_coordinates(dataset.clouds[index], dataset.preprocessing)[:, 0].numpy()
                predicted = raw_coordinates(teacher_path[index], dataset.preprocessing)[:, 0].numpy()
                axis.hist(real, bins=40, density=True, histtype="step", label="Observed")
                axis.hist(predicted, bins=40, density=True, histtype="step", label="Teacher")
                axis.set(title=f"t={dataset.metadata.model_times[index]:g}", xlabel="Coordinate", ylabel="Density")
            axes[0, -1].legend()
            fig.tight_layout()
            path = Path(output) / "teacher_ode_marginals.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            return {"teacher_marginals": path}

        runner.save_figures = gaussian_figures
    runner.evaluate(Teacher(teacher), Dataset(), settings, run / "eval")


if __name__ == "__main__":
    main()
