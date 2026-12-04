"""Teacher-only Phase-1 evaluation without changing checkpoint selection."""

import json
import os
from pathlib import Path
import subprocess
import hashlib

from flow2pc.utils.checkpoint import atomic_json, sha256, verify_source_provenance


def settings_for(method, profile, saved):
    if method not in ("mfm", "mmfm"):
        raise ValueError(f"Unsupported Phase-1 method: {method}")
    settings = dict(saved)
    settings.update(enabled=True, samples=0, source_split="all",
                    reference_split="all")
    settings.pop("time_indices", None)
    if method == "mmfm" and profile in ("gom", "beijing"):
        settings["transport_w2_population_policy"] = "full"
    if method == "mmfm" and profile == "gom":
        settings.update(solver="euler_fixed", ode_substeps=100,
                        rollout_origin="earliest", batch_size=128)
    if method == "mmfm" and profile == "st":
        settings.update(metric_space="raw", solver="rk4_global", ode_substeps=100,
                        rollout_origin="earliest", batch_size=128)
    if method == "mfm" and profile == "arch":
        settings.update(metric_space="raw", solver="euler_fixed", ode_substeps=100,
                        rollout_origin="earliest", batch_size=128)
    if method == "mmfm" and profile == "cell_tracking":
        settings.update(solver="euler_fixed", ode_substeps=100,
                        rollout_origin="earliest")
    if profile == "cell_tracking":
        settings["time_indices"] = [24, 49, 74, 99, 114]
    return settings


def pretrain_settings_for(method, profile, saved, *, native=False):
    """Apply the established Phase-1 student recipe to a teacher-only run."""
    settings = dict(saved)
    if method == "mfm":
        settings.update(seed=2026, batch_size=128, metric_space="raw",
                        solver="euler_fixed", ode_substeps=100,
                        rollout_origin="earliest")
        if profile == "st":
            settings["solver"] = "rk4_global"
        if profile == "gom":
            settings.update(transport_w2_population_policy="full",
                            raw_coordinates_float64=True)
        if native and profile.startswith(("cite", "multi", "eb")):
            settings.update(metric_space="teacher", rollout_origin="preceding_observed")
    elif method == "mmfm":
        settings.update(seed=2026, batch_size=128, metric_space="dataset")
        if profile == "beijing":
            settings.update(solver="dopri5", tolerance=1e-5, max_nfe=50000,
                            rollout_origin="earliest")
        elif profile == "st":
            settings.update(metric_space="raw", solver="rk4_global",
                            ode_substeps=100, rollout_origin="earliest")
        elif profile in ("cell_tracking", "knot", "lidar", "arch", "sphere"):
            settings.update(solver="euler_fixed", ode_substeps=100,
                            rollout_origin="earliest")
    return settings_for(method, profile, settings)


def _validate_single_cuda(device):
    if not str(device).startswith("cuda"):
        return
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        text=True, timeout=15)
    rows = [[part.strip() for part in line.split(",")] for line in output.splitlines()]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        if "," in visible or str(device) not in ("cuda", "cuda:0"):
            raise ValueError("Teacher evaluation requires exactly one visible physical GPU")
        matches = [row for row in rows if len(row) == 2 and visible in row]
        if len(matches) != 1:
            raise RuntimeError("Selected physical GPU or its UUID is unavailable")
    else:
        index = "0" if str(device) == "cuda" else str(device).removeprefix("cuda:")
        matches = [row for row in rows if len(row) == 2 and row[0] == index]
        if len(matches) != 1:
            raise RuntimeError("Selected physical GPU or its UUID is unavailable")


def evaluate_teacher(method, checkpoint, output_dir, *, device="cpu", saved_settings=None,
                     geopath_checkpoint=None, data_root=None, source_root=None,
                     expected_data_sha256=None, expected_source_identity=None):
    """Evaluate a checkpoint-bound teacher with the student Phase-1 metric path."""
    from flow2pc.evaluation.metric_flow import evaluate
    import torch

    checkpoint = Path(checkpoint).resolve()
    destination = Path(output_dir).resolve()
    if (destination / "evaluation.json").exists() or (destination / "trajectories.npz").exists():
        raise FileExistsError(f"Refusing to overwrite teacher evaluation: {destination}")
    if str(device) == "auto":
        device = "cuda:0" if torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    _validate_single_cuda(device)
    if method == "mmfm":
        from flow2pc.pretrain.models.mmfm.adapter import load_teacher, load_teacher_data

        teacher = load_teacher({"checkpoint_path": str(checkpoint)}, device)
        data = load_teacher_data(teacher)
        profile = teacher.metadata.get("dataset_profile", {}).get("profile") or data.source_info.get("profile") or data.source_info.get("dataset")
        saved = saved_settings if saved_settings is not None else json.loads(
            (checkpoint.parent.parent / "resolved_config.json").read_text())["evaluation"]
        data_identity = teacher.metadata["dataset_identity"]
    elif method == "mfm":
        from flow2pc.data.metric_registry import load_dataset
        from flow2pc.pretrain.models.mfm.checkpoint_adapter import load as load_mfm
        from flow2pc.utils.mfm_source import fingerprint

        if geopath_checkpoint is None:
            if checkpoint.name == "flow.pt":
                geopath_checkpoint = checkpoint.with_name("geopath.pt")
            elif checkpoint.parent.name == "flow_model":
                candidates = list((checkpoint.parent.parent / "geopath_model").glob("*.ckpt"))
                if len(candidates) != 1:
                    raise ValueError("Native MFM requires exactly one paired geopath checkpoint")
                geopath_checkpoint = candidates[0]
            else:
                raise ValueError("Cannot locate the selected MFM geopath checkpoint")
        geopath_checkpoint = Path(geopath_checkpoint).resolve()
        is_snapshot = checkpoint.name == "flow.pt"
        if is_snapshot:
            import yaml
            from flow2pc.pretrain.models.mfm import snapshots

            run = checkpoint.parent.parent
            pair = json.loads((run / "teacher_pair.json").read_text())
            binding = pair["binding"]
            if (fingerprint(checkpoint) != pair["files"]["flow"]["sha256"]
                    or fingerprint(geopath_checkpoint) != pair["files"]["geopath"]["sha256"]):
                raise ValueError("MFM checkpoint pair hashes differ from the saved binding")
            config = yaml.safe_load((run / "resolved_config.yaml").read_text())
            source_root = source_root or config["model"]["params"]["source_root"]
            profile = binding["profile"]
            actual_source = snapshots.source_identity(source_root)
            expected_source = binding["source"]
            compatible_source = actual_source["files"] == expected_source["files"]
            actual_adapters = actual_source["adapter_files"]
            expected_adapters = expected_source["adapter_files"]
            approved_adapter_drift = False
            if compatible_source and actual_adapters != expected_adapters:
                revision = expected_source["revision"]
                old_adapter = subprocess.run(
                    ["git", "-C", str(Path(__file__).resolve().parents[3]), "show",
                     f"{revision}:src/flow2pc/pretrain/models/mfm/adapter.py"],
                    capture_output=True, check=False)
                old_snapshot = subprocess.run(
                    ["git", "-C", str(Path(__file__).resolve().parents[3]), "show",
                     f"{revision}:src/flow2pc/pretrain/models/mfm/snapshots.py"],
                    capture_output=True, check=False)
                # These exact revisions changed only MetricVelocity's input
                # device/dtype guard; loader and source_identity stayed intact.
                approved_adapter_drift = (
                    revision in ("0bcb02154926819bb4f87dff10a6f7deba806cfa",
                                 "5539fdf037619ed9221788107581803fed4b425b")
                    and old_adapter.returncode == old_snapshot.returncode == 0
                    and hashlib.sha256(old_adapter.stdout).hexdigest() == expected_adapters["adapter.py"]
                    and expected_adapters["adapter.py"] == "252712005f82fc58c05341031066b0bc7d36eba5cdf407788f291f5d2f39a9c6"
                    and actual_adapters["adapter.py"] == "a3a5c7fea63cc4158c123eb6902ff074901172e39df199eac405e2b5d0c81170"
                    and all(actual_adapters[key] == expected_adapters[key]
                            for key in actual_adapters if key not in ("adapter.py", "snapshots.py"))
                    and expected_adapters["snapshots.py"] in (
                        actual_adapters["snapshots.py"], hashlib.sha256(old_snapshot.stdout).hexdigest())
                )
            revision_only_drift = actual_source != expected_source and compatible_source and (
                actual_adapters == expected_adapters or approved_adapter_drift)
            if actual_source != expected_source and not revision_only_drift:
                verify_source_provenance(
                    expected_source, actual_source, "MFM source or adapter files",
                )
            original_identity = snapshots.source_identity
            if revision_only_drift:
                # Source bytes match; adapter drift is admitted only by the
                # exact historical-hash check above. Record that decision.
                def bound_identity(path):
                    current = original_identity(path)
                    if current["files"] != expected_source["files"] or (
                            current["adapter_files"] != actual_adapters):
                        return current
                    return expected_source

                snapshots.source_identity = bound_identity
            try:
                teacher = load_mfm({"name": "mfm", "dataset": "mfm_snapshots",
                                    "checkpoint_path": str(checkpoint),
                                    "geopath_checkpoint": str(geopath_checkpoint),
                                    "repo_path": str(source_root)}, device)
            finally:
                snapshots.source_identity = original_identity
            data = load_dataset({"name": "mfm_snapshots", "data_dir": binding["prepared_path"]},
                                {"teacher_metadata": teacher.metadata})
            saved = saved_settings if saved_settings is not None else config.get("evaluation", {})
            data_identity = binding["snapshot_identity"]
        else:
            import yaml

            if (data_root is None or source_root is None or expected_data_sha256 is None
                    or expected_source_identity is None):
                raise ValueError("Native MFM evaluation requires pinned data and source provenance")
            from flow2pc.pretrain.models.mfm.snapshots import source_identity
            verify_source_provenance(
                expected_source_identity, source_identity(source_root), "Native MFM source",
            )
            teacher = load_mfm({"name": "mfm", "checkpoint_path": str(checkpoint),
                                "geopath_checkpoint": str(geopath_checkpoint),
                                "repo_path": str(source_root)}, device)
            args = teacher.metadata["args"]
            family = args["data_name"] if args["data_type"] == "scrna" else args["data_type"]
            profile = f"{family}{args['dim']}" if family in ("cite", "multi") else family
            config_path = next(iter(checkpoint.parents[4].glob("entry_config.yaml")), None)
            saved = saved_settings if saved_settings is not None else (
                (yaml.safe_load(config_path.read_text()) or {}).get("evaluation", {}) if config_path else {})
            data = load_dataset({"name": family, "data_dir": str(data_root),
                                 "seed": int(args["seed_current"])},
                                {"teacher_metadata": teacher.metadata})
            files = data.source_info.get("files", [])
            if family in ("arch", "sphere"):
                generator = Path(source_root) / "mfm/dataloaders/trajectory_data.py"
                if expected_data_sha256 != "generated:" + fingerprint(generator):
                    raise ValueError("Native MFM generator differs from the pretraining binding")
            elif len(files) != 1 or files[0]["sha256"] != expected_data_sha256:
                raise ValueError("Native MFM data differs from the pinned input hash")
            data_identity = data.source_info["snapshots_sha256"]
    else:
        raise ValueError(f"Unsupported teacher method: {method}")
    settings = pretrain_settings_for(method, profile, saved, native=method == "mfm" and not is_snapshot)
    # The batch reports population metrics. Optional figures are generated
    # separately so a plotting failure cannot invalidate completed scores.
    report = evaluate(None, teacher, data, settings, device, destination,
                      save_comparison=False)
    report["protocol"]["student_selection"] = "not_applicable_teacher_only"
    report.update(checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                  data_identity=data_identity, evaluation_role="teacher",
                  evaluation_protocol="phase1_full_population_v1",
                  preprocessing=getattr(data, "normalization", {}),
                  source_files=data.source_info.get("files", data.source_info.get("source_files", [])))
    if method == "mfm":
        report["geopath_checkpoint"] = str(geopath_checkpoint)
        report["geopath_sha256"] = sha256(geopath_checkpoint)
        if is_snapshot and revision_only_drift:
            report["source_revision_compatibility"] = {
                "checkpoint_revision": expected_source["revision"],
                "current_revision": actual_source["revision"],
                "source_files_match": True,
                "adapter_hashes_match": actual_adapters == expected_adapters,
                "approved_historical_adapter": approved_adapter_drift,
            }
    atomic_json(destination / "evaluation.json", report)
    return report
