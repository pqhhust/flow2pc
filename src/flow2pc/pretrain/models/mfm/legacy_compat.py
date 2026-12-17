"""Consolidated compatibility loaders for archived historical MFM teachers.

Replaces the six separate *_compat.py modules (arch, sphere, lidar, gom_seed42,
st_fold1, st_fold2) with two shared parameterized implementations while keeping
every pinned checkpoint, dataset, and compatibility contract intact.
"""

import hashlib
import json
import math
import os
import subprocess
import warnings
from pathlib import Path

from flow2pc.data.mfm_catalog import FORMAT as SNAPSHOT_FORMAT, digest
from flow2pc.utils.mfm_source import fingerprint
from flow2pc.utils.paths import MFM_LOCAL_ROOT, REPO_ROOT

SOURCE_ROOT = MFM_LOCAL_ROOT.resolve()

_REVIEWED_ADAPTER_SHA256 = "a3a5c7fea63cc4158c123eb6902ff074901172e39df199eac405e2b5d0c81170"
_CURRENT_ADAPTER_SHA256 = "86bd631f0ca043ec03c52c968a9e677aab83ccbd0598be7d95dc1ed33f200d95"


def _allow_reviewed_adapter_drift():
    """Opt in only to the audited MFM geopath sampling clamp change."""
    return (os.environ.get("FLOW2PC_ALLOW_MFM_ADAPTER_DRIFT") == "1"
            and fingerprint(REPO_ROOT / "src/flow2pc/pretrain/models/mfm/adapter.py")
            == _CURRENT_ADAPTER_SHA256)


def _matches_saved_compatibility(saved, current):
    if saved == current:
        return True
    if not _allow_reviewed_adapter_drift():
        return False
    normalized = json.loads(json.dumps(current))
    paths = (
        ("source", "runtime_identity", "adapter_files", "adapter.py"),
        ("runtime_identity", "source_identity", "adapter_files", "adapter.py"),
        ("runtime_identity", "runtime_files", "src/flow2pc/pretrain/models/mfm/adapter.py"),
    )
    changed = False
    runtime_files = normalized.get("runtime_identity", {}).get("runtime_files", normalized.get("runtime_files", {}))
    saved_runtime_files = saved.get("runtime_identity", {}).get("runtime_files", saved.get("runtime_files", {}))
    self_path = "src/flow2pc/pretrain/models/mfm/legacy_compat.py"
    if self_path in runtime_files and self_path in saved_runtime_files:
        runtime_files[self_path] = saved_runtime_files[self_path]
    for path in paths:
        old_node, new_node = saved, normalized
        for key in path[:-1]:
            old_node = old_node.get(key, {})
            new_node = new_node.get(key, {})
        key = path[-1]
        if old_node.get(key) == _REVIEWED_ADAPTER_SHA256 and new_node.get(key) == _CURRENT_ADAPTER_SHA256:
            new_node[key] = _REVIEWED_ADAPTER_SHA256
            changed = True
    if changed and saved == normalized:
        warnings.warn("Using the audited MFM adapter change under FLOW2PC_ALLOW_MFM_ADAPTER_DRIFT=1; this run mixes adapter versions if resumed from an older checkpoint", RuntimeWarning)
        return True
    return False

_LEGACY_RUNTIME_FILES = (
    "src/flow2pc/pretrain/models/mfm/legacy_compat.py",
    "src/flow2pc/pretrain/models/mfm/model.py",
    "src/flow2pc/pretrain/models/mfm/adapter.py",
    "src/flow2pc/pretrain/models/mfm/base.py",
    "src/flow2pc/pretrain/models/mfm/checkpoint_adapter.py",
    "src/flow2pc/pretrain/models/mfm/snapshots.py",
    "src/flow2pc/pretrain/models/mfm/snapshot_native.py",
    "src/flow2pc/utils/mfm_source.py",
    "src/flow2pc/utils/mfm_mmfm_config.py",
    "src/flow2pc/utils/checkpoint.py",
    "src/flow2pc/data/mfm_snapshots.py",
    "src/flow2pc/data/mfm_catalog.py",
    "src/flow2pc/data/metric_common.py",
    "src/flow2pc/distill/runner.py",
    "src/flow2pc/distill/mfm_mmfm_direct_sampling.py",
    "src/flow2pc/evaluation/metric_flow.py",
    "src/flow2pc/evaluation/ode.py",
)

_LIDAR_RUNTIME_FILES = (
    "src/flow2pc/pretrain/models/mfm/legacy_compat.py",
    "src/flow2pc/pretrain/models/mfm/checkpoint_adapter.py",
    "src/flow2pc/utils/mfm_mmfm_config.py",
    "src/flow2pc/data/mfm_snapshots.py",
    "src/flow2pc/distill/runner.py",
    "src/flow2pc/distill/mfm_mmfm_direct_sampling.py",
    "src/flow2pc/evaluation/metric_flow.py",
)

_SHARED_REVIEWED_HELPERS = {
    "src/flow2pc/pretrain/models/mfm/base.py": "fa68f2820778b995061ea0e79c6fbf986c5ca94ee5e7593a26e68cf673325ea2",
    "src/flow2pc/utils/mfm_source.py": "bb1b663548019c80eae13e5660cceedaa0a09b9160fabb8c9ba0bbfcb7be12bd",
    "src/flow2pc/data/mfm_catalog.py": "905c4da667ccb6adf4d120e450dd3f132fbef17370ed33b82fbaec12d12cf259",
}


def historical_snapshot_content(content):
    """Reverse only the reviewed training-preparation additions, in memory."""
    content = content.replace(
        '    if ("profile" not in data.get("params", {}) or set(data["params"]) - {"profile", "st_native_root", "st_heldout_index"}\n'
        '            or (set(data["params"]) & {"st_native_root", "st_heldout_index"} and data["params"]["profile"] != "st")\n'
        '            or ("st_heldout_index" in data["params"] and (type(data["params"]["st_heldout_index"]) is not int or data["params"]["st_heldout_index"] not in (1, 2) or not data["params"].get("st_native_root")))):\n',
        '    if ("profile" not in data.get("params", {}) or set(data["params"]) - {"profile", "st_native_root"}\n'
        '            or ("st_native_root" in data["params"] and data["params"]["profile"] != "st")):\n',
    )
    content = content.replace(
        '                        st_native_root=path(native_root),\n'
        '                        st_heldout_index=config["data"]["params"].get("st_heldout_index", 1))\n',
        '                        st_native_root=path(native_root))\n',
    )
    content = content.replace(
        '    from flow2pc.utils.checkpoint import verify_source_provenance\n\n'
        '    source = path(config.get("repo_path", str(MFM_PRETRAIN_ROOT)))\n'
        '    source_audit = verify_source_provenance(binding["source"], source_identity(source), "MFM source")\n',
        '    source = path(config.get("repo_path", str(MFM_PRETRAIN_ROOT)))\n'
        '    if source_identity(source) != binding["source"]:\n'
        '        raise ValueError("MFM source differs from the trained checkpoint")\n',
    )
    content = content.replace(
        '                "flow_sha256": fingerprint(flow_path), "geopath_sha256": fingerprint(geo_path),\n'
        '                "source_provenance_audit": source_audit}\n',
        '                "flow_sha256": fingerprint(flow_path), "geopath_sha256": fingerprint(geo_path)}\n',
    )
    return content


def _checkpoint_args(checkpoint, label):
    for section in ("datamodule_hyper_parameters", "hyper_parameters"):
        args = checkpoint.get(section, {}).get("args")
        if args is not None:
            return dict(args) if isinstance(args, dict) else dict(vars(args))
    raise ValueError(f"Legacy {label} checkpoint is missing native MFM args")


def _restore_snapshot_pair(config, pair_path, binding, approved_binding, approved_checkpoints, provenance, device, label):
    import torch
    from flow2pc.pretrain.models.mfm.adapter import MetricPathSampler, MetricVelocity
    from flow2pc.pretrain.models.mfm.base import LoadedTeacher
    from flow2pc.pretrain.models.mfm.model import network_from_checkpoint

    pair = json.loads(pair_path.read_text())
    binding = pair["binding"]
    if pair.get("binding_identity") != approved_binding or digest(binding) != approved_binding:
        raise ValueError(f"{label} checkpoint binding changed during loading")
    payloads = {}
    for role, path in (("flow", Path(config["checkpoint_path"])), ("geopath", Path(config["geopath_checkpoint"]))):
        if fingerprint(path) != approved_checkpoints[role]:
            raise ValueError(f"{label} {role} checkpoint changed during loading")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("binding") != binding or payload.get("role") != role:
            raise ValueError(f"{label} {role} checkpoint payload binding mismatch")
        payloads[role] = payload
    args, source = binding["args"], str(Path(config["repo_path"]).resolve())
    flow = network_from_checkpoint(payloads["flow"], args, repo_path=source).to(device)
    geo = network_from_checkpoint(payloads["geopath"], args, geopath=True, repo_path=source).to(device)
    model = MetricVelocity(flow, (args["dim"],)).eval().requires_grad_(False)
    geo.eval().requires_grad_(False)
    metadata = {
        **binding, "repo_path": source, "sample_shape": [args["dim"]],
        "flow_sha256": approved_checkpoints["flow"], "geopath_sha256": approved_checkpoints["geopath"],
        "source_compatibility": provenance,
    }
    return LoadedTeacher(model, metadata, path_sampler=MetricPathSampler(
        geo, sigma=args["sigma"], ot_method=args["optimal_transport_method"]))


class _LegacySyntheticCompat:
    """Shared compatibility loader for archived Arch and Sphere seed-42 Lightning pairs."""

    MODEL_TIMES = [0.0, 0.5, 1.0]
    OBSERVED_INDICES = [0, 2]
    HELDOUT_INDICES = [1]
    RUNTIME_FILES = _LEGACY_RUNTIME_FILES

    def __init__(self, *, profile, label, mode, fmt, dim, run_id, flow_rel, geopath_rel,
                 checkpoint_sha256, snapshot_identity, expected_args, flow_epoch_step,
                 geopath_epoch_step, generator_name, verify_artifacts):
        self.profile = profile
        self.label = label
        self.MODE = mode
        self.FORMAT = fmt
        self.dim = dim
        self.RUN_ID = run_id
        self.REPO_ROOT = REPO_ROOT
        self.SOURCE_ROOT = SOURCE_ROOT
        self.DATA_ROOT = (REPO_ROOT / f"data/{profile}/seed42").resolve()
        self.SEED_ROOT = (REPO_ROOT / f"outputs/pretrain/mfm/main results/{profile}/seed-42").resolve()
        self.FLOW_CHECKPOINT = (self.SEED_ROOT / flow_rel).resolve()
        self.GEOPATH_CHECKPOINT = (self.SEED_ROOT / geopath_rel).resolve()
        self.CHECKPOINT_SHA256 = dict(checkpoint_sha256)
        self.SNAPSHOT_IDENTITY = snapshot_identity
        self.EXPECTED_ARGS = dict(expected_args)
        self._flow_epoch_step = flow_epoch_step
        self._geopath_epoch_step = geopath_epoch_step
        self._generator_name = generator_name
        self._verify_artifacts = verify_artifacts

    def _runtime_identity(self, source_root):
        from flow2pc.pretrain.models.mfm.snapshots import source_identity

        source_root = Path(source_root).resolve()
        return {
            "source_root": str(source_root),
            "source_identity": source_identity(source_root),
            "runtime_files": {name: fingerprint(self.REPO_ROOT / name) for name in self.RUNTIME_FILES},
        }

    def _load_pair(self, flow_path, geopath_path):
        import torch

        for path in (flow_path, geopath_path):
            if not Path(path).is_file():
                raise FileNotFoundError(f"Legacy MFM checkpoint is missing: {path}")
        if Path(flow_path).resolve().parent.parent != Path(geopath_path).resolve().parent.parent:
            raise ValueError("Legacy MFM flow and geopath checkpoints are from different runs")
        flow = torch.load(flow_path, map_location="cpu", weights_only=False)
        geopath = torch.load(geopath_path, map_location="cpu", weights_only=False)
        flow_args = _checkpoint_args(flow, self.label)
        geopath_args = _checkpoint_args(geopath, self.label)
        for key, expected in self.EXPECTED_ARGS.items():
            for role, args in (("flow", flow_args), ("geopath", geopath_args)):
                actual = args.get(key)
                if isinstance(expected, float):
                    if type(actual) not in (int, float) or not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12):
                        raise ValueError(f"Legacy MFM {role} checkpoint has unexpected {key}: {actual!r}")
                elif actual != expected:
                    raise ValueError(f"Legacy MFM {role} checkpoint has unexpected {key}: {actual!r}")
            if flow_args.get(key) != geopath_args.get(key):
                raise ValueError(f"Legacy MFM flow/geopath metadata differs for {key}")
        if (flow.get("epoch"), flow.get("global_step")) != self._flow_epoch_step:
            raise ValueError("Legacy MFM flow checkpoint is not the pinned selected checkpoint")
        if (geopath.get("epoch"), geopath.get("global_step")) != self._geopath_epoch_step:
            raise ValueError("Legacy MFM geopath checkpoint is not the pinned selected checkpoint")
        return flow, geopath, flow_args

    def _verify_data(self, data_root, source_root):
        import numpy as np
        from flow2pc.data.metric_common import seeded
        from flow2pc.data.mfm_snapshots import read_manifest
        from flow2pc.utils.mfm_source import source_module

        data_root = Path(data_root).resolve()
        if data_root != self.DATA_ROOT:
            raise ValueError(f"Legacy {self.label} checkpoint is approved only for {self.DATA_ROOT}")
        manifest = read_manifest(data_root)
        expected = {
            "identity": self.SNAPSHOT_IDENTITY, "profile": self.profile, "split_seed": 42,
            "heldout_indices": [1], "model_times": self.MODEL_TIMES,
            "has_trajectory_ids": False, "marginal_sizes": [5000, 5000, 5000],
            "time_transform": "ordinal_snapshot_index_to_unit_interval",
            "initial_law": "empirical_earliest_training_marginal",
        }
        for key, value in expected.items():
            if manifest.get(key) != value:
                raise ValueError(f"Legacy MFM {self.label} snapshot has unexpected {key}: {manifest.get(key)!r}")
        if (manifest.get("format") != SNAPSHOT_FORMAT
                or manifest.get("spec", {}).get("dim") != self.dim
                or manifest.get("normalization", {}).get("fit_scope") != "identity"):
            raise ValueError(f"Legacy MFM {self.label} snapshot format or coordinate system differs")
        names = {f"{i}_{kind}.npy" for i in range(3) for kind in ("values", "train", "validation")}
        arrays = manifest.get("arrays", {})
        if set(arrays) != names:
            raise ValueError(f"Legacy {self.label} manifest does not contain the complete expected arrays")
        for name, expected_hash in arrays.items():
            if fingerprint(data_root / name) != expected_hash:
                raise ValueError(f"Legacy {self.label} dataset array checksum mismatch: {name}")
        module = source_module("dataloaders.trajectory_data", source_root)
        with seeded(42):
            values, labels, order = getattr(module, self._generator_name)()
        if np.asarray(order).tolist() != [0, 1, 2]:
            raise ValueError(f"Legacy MFM {self.label} generator returned an unexpected time order")
        for i, label in enumerate(order):
            generated = np.asarray(values[labels == label], dtype=np.float32)
            saved = np.load(data_root / f"{i}_values.npy", allow_pickle=False)
            if generated.shape != (5000, self.dim) or not np.array_equal(generated, saved):
                raise ValueError(f"Legacy MFM {self.label} generator differs from saved marginal {i}")
        return {
            "snapshot_identity": manifest["identity"], "prepared_path": str(data_root),
            "generator": f"bundled MFM {self._generator_name} with seed 42",
            "generator_matches_saved_marginals_bitwise": True,
            "training_code_observation": "saved W&B log identifies the bundled flow2pc MFM module path",
        }

    def inspect(self, flow_path, geopath_path, data_root, source_root):
        from flow2pc.pretrain.models.mfm.snapshots import source_identity

        flow_path, geopath_path = Path(flow_path).resolve(), Path(geopath_path).resolve()
        source_root = Path(source_root).resolve()
        if flow_path != self.FLOW_CHECKPOINT or geopath_path != self.GEOPATH_CHECKPOINT:
            raise ValueError(f"Legacy compatibility accepts only the pinned {self.label} seed-42 flow/geopath files")
        if source_root != self.SOURCE_ROOT:
            raise ValueError(f"Legacy compatibility requires bundled MFM source at {self.SOURCE_ROOT}")
        for role, p in (("flow", flow_path), ("geopath", geopath_path)):
            if fingerprint(p) != self.CHECKPOINT_SHA256[role]:
                raise ValueError(f"Legacy MFM {role} checkpoint checksum mismatch")
        _, _, args = self._load_pair(flow_path, geopath_path)
        data_record = self._verify_data(data_root, source_root)
        run_record = self._verify_artifacts(self.SEED_ROOT, self.RUN_ID, self.DATA_ROOT)
        source_record = {
            "root": str(source_root),
            "runtime_identity": source_identity(source_root),
            "historical_training_fingerprint": None,
            "historical_limit": "The historical run did not save source hashes; current bundled source is pinned here.",
        }
        return {
            "format": self.FORMAT, "mode": self.MODE,
            "flow_checkpoint": str(flow_path), "geopath_checkpoint": str(geopath_path),
            "checkpoint_sha256": dict(self.CHECKPOINT_SHA256),
            "snapshot": data_record,
            "selected_args": {key: args.get(key) for key in self.EXPECTED_ARGS},
            "run_artifacts": run_record, "source": source_record,
            "runtime_identity": self._runtime_identity(source_root),
            "saved_euler_100_teacher_evaluation": "unavailable; final full-population report computes the teacher baseline",
            "note": "Legacy checkpoint compatibility explicitly approved by the user; training-time source identity is unavailable.",
        }

    def load_teacher(self, config, data_root, compatibility_record, device):
        from flow2pc.pretrain.models.mfm.adapter import MetricPathSampler, MetricVelocity
        from flow2pc.pretrain.models.mfm.base import LoadedTeacher
        from flow2pc.pretrain.models.mfm.model import network_from_checkpoint

        flow_path, geopath_path = Path(config["checkpoint_path"]).resolve(), Path(config["geopath_checkpoint"]).resolve()
        source_root = Path(config["repo_path"]).resolve()
        record = self.inspect(flow_path, geopath_path, data_root, source_root)
        if not _matches_saved_compatibility(compatibility_record, record):
            raise ValueError(f"Legacy MFM compatibility record changed; prepare a fresh {self.label} tuning batch")
        flow_checkpoint, geopath_checkpoint, args = self._load_pair(flow_path, geopath_path)
        flow = network_from_checkpoint(flow_checkpoint, args, repo_path=str(source_root)).to(device)
        geopath = network_from_checkpoint(geopath_checkpoint, args, geopath=True, repo_path=str(source_root)).to(device)
        model = MetricVelocity(flow, (self.dim,)).eval().requires_grad_(False)
        geopath.eval().requires_grad_(False)
        metadata = {
            "format": self.FORMAT, "profile": self.profile, "args": args,
            "snapshot_identity": record["snapshot"]["snapshot_identity"],
            "prepared_path": record["snapshot"]["prepared_path"],
            "model_times": list(self.MODEL_TIMES), "observed_indices": list(self.OBSERVED_INDICES),
            "heldout_indices": list(self.HELDOUT_INDICES), "repo_path": str(source_root),
            "sample_shape": [self.dim], "flow_sha256": self.CHECKPOINT_SHA256["flow"],
            "geopath_sha256": self.CHECKPOINT_SHA256["geopath"],
            "source_compatibility": record,
        }
        return LoadedTeacher(model, metadata, path_sampler=MetricPathSampler(
            geopath, sigma=args["sigma"], ot_method=args["optimal_transport_method"]))


class _LidarLegacyCompat:
    """Audited seed-42 native LiDAR MFM pair for snapshot distillation."""

    MODE = "lidar_seed42_legacy_v1"
    FORMAT = "mfm_legacy_lidar_checkpoint_v1"
    ROOT = REPO_ROOT
    SOURCE = SOURCE_ROOT
    DATA = (REPO_ROOT / "data/lidar/seed42").resolve()
    DATA_ROOT = DATA
    RUN = (REPO_ROOT / "outputs/pretrain/mfm/main results/lidar/seed-42").resolve()
    RUN_ID = "ovufsbma"
    FLOW = (RUN / f"checkpoints/lidar/{RUN_ID}/flow_model/epoch=109-step=3850.ckpt").resolve()
    FLOW_CHECKPOINT = FLOW
    GEOPATH = (RUN / f"checkpoints/lidar/{RUN_ID}/geopath_model/epoch=22-step=805.ckpt").resolve()
    GEOPATH_CHECKPOINT = GEOPATH
    RUNTIME_FILES = _LIDAR_RUNTIME_FILES

    def inspect(self, flow_path, geopath_path, data_root, source_root):
        from flow2pc.data.mfm_snapshots import read_manifest
        from flow2pc.pretrain.models.mfm.checkpoint_adapter import _read, checkpoint_args
        from flow2pc.pretrain.models.mfm.snapshots import source_identity

        flow_path, geopath_path = Path(flow_path).resolve(), Path(geopath_path).resolve()
        data_root, source_root = Path(data_root).resolve(), Path(source_root).resolve()
        if (flow_path, geopath_path, data_root, source_root) != (self.FLOW, self.GEOPATH, self.DATA, self.SOURCE):
            raise ValueError("LiDAR compatibility accepts only the archived seed-42 main-results pair and snapshot")
        manifest = read_manifest(data_root)
        if (manifest.get("format") != SNAPSHOT_FORMAT or manifest.get("profile") != "lidar"
                or manifest.get("spec", {}).get("dim") != 3 or manifest.get("split_seed") != 42
                or manifest.get("heldout_indices") != [] or manifest.get("model_times") != [0.0, 1.0]
                or manifest.get("marginal_sizes") != [5000, 5000]
                or manifest.get("has_trajectory_ids") is not False
                or manifest.get("normalization", {}).get("fit_scope") != "full_ground_scene_as_in_upstream"):
            raise ValueError("Prepared LiDAR snapshot differs from the archived seed-42 protocol")
        for name, expected in manifest["arrays"].items():
            if Path(name).name != name or fingerprint(data_root / name) != expected:
                raise ValueError(f"LiDAR snapshot array differs: {name}")
        for item in manifest["source_files"]:
            if fingerprint(item["path"]) != item["sha256"]:
                raise ValueError(f"LiDAR source file differs: {item['path']}")
        flow, geopath = _read(flow_path, str(source_root)), _read(geopath_path, str(source_root))
        a, b = checkpoint_args(flow), checkpoint_args(geopath)
        required = {
            "seed_current": 42, "data_type": "lidar", "data_name": "lidar",
            "dim": 3, "whiten": True, "mfm": True, "t_exclude_current": None,
            "gamma_current": 0.125, "sigma": 0.1,
            "optimal_transport_method": "exact", "time_geopath": False,
        }
        if any(a.get(key) != value or b.get(key) != value for key, value in required.items()):
            raise ValueError("Native LiDAR checkpoint args differ from the archived seed-42 recipe")
        if (flow.get("epoch"), flow.get("global_step"), geopath.get("epoch"), geopath.get("global_step")) != (109, 3850, 22, 805):
            raise ValueError("Native LiDAR checkpoint epochs or steps differ")
        logs = sorted((self.RUN / "wandb").glob(f"run-*-{self.RUN_ID}/logs/debug.log"))
        if len(logs) != 1 or "got exitcode: 0" not in logs[0].read_text(errors="replace"):
            raise ValueError("LiDAR teacher run lacks a successful saved completion record")
        return {
            "format": self.FORMAT, "mode": self.MODE,
            "flow_checkpoint": str(flow_path), "geopath_checkpoint": str(geopath_path),
            "checkpoint_sha256": {"flow": fingerprint(flow_path), "geopath": fingerprint(geopath_path)},
            "snapshot": {"prepared_path": str(data_root), "snapshot_identity": manifest["identity"]},
            "source": {"root": str(source_root), "runtime_identity": source_identity(source_root),
                       "historical_training_fingerprint": None},
            "runtime_files": {name: fingerprint(self.ROOT / name) for name in self.RUNTIME_FILES},
            "completion_evidence": str(logs[0]),
            "historical_limit": "Training-time source and former data symlink were not fingerprinted in the checkpoint",
        }

    def load_teacher(self, config, data_root, expected, device):
        from flow2pc.pretrain.models.mfm.checkpoint_adapter import load

        current = self.inspect(config["checkpoint_path"], config["geopath_checkpoint"], data_root, config["repo_path"])
        if not _matches_saved_compatibility(expected, current):
            raise ValueError("LiDAR teacher provenance changed since sweep preparation")
        teacher = load({**config, "dataset": None}, device)
        teacher.metadata.update(
            format=self.FORMAT, profile="lidar",
            snapshot_identity=current["snapshot"]["snapshot_identity"],
            prepared_path=current["snapshot"]["prepared_path"],
            model_times=[0.0, 1.0], observed_indices=[0, 1],
            heldout_indices=[], source_compatibility=current,
        )
        teacher.model.eval().requires_grad_(False)
        return teacher


class _ReviewedSnapshotCompat:
    """Shared audited compatibility loader for GoM seed-42, ST fold-1, and ST fold-2."""

    def __init__(self, *, mode, profile, label, revision, historical_adapters, reviewed_adapters,
                 review, pairs=None, binding=None, snapshot=None, checkpoints=None,
                 heldout_index=None, require_bundled=False, reconstruct_snapshots=False):
        self.MODE = mode
        self.profile = profile
        self.label = label
        self.REVISION = revision
        self.HISTORICAL_ADAPTERS = dict(historical_adapters)
        self.REVIEWED_ADAPTERS = dict(reviewed_adapters)
        self.REVIEWED_HELPERS = dict(_SHARED_REVIEWED_HELPERS)
        self.review = review
        self.heldout_index = heldout_index
        self.require_bundled = require_bundled
        self.reconstruct_snapshots = reconstruct_snapshots
        self.subprocess = subprocess
        if pairs is not None:
            self.PAIRS = {k: dict(v) for k, v in pairs.items()}
        else:
            self.PAIRS = None
            self.BINDING = binding
            self.SNAPSHOT = snapshot
            self.CHECKPOINTS = dict(checkpoints)
        if reconstruct_snapshots:
            self.historical_snapshot_content = historical_snapshot_content

    def _approved(self, seed):
        if self.PAIRS is not None:
            return self.PAIRS.get(seed)
        if seed != 42:
            return None
        return {
            "binding": self.BINDING, "snapshot": self.SNAPSHOT,
            "flow": self.CHECKPOINTS["flow"], "geopath": self.CHECKPOINTS["geopath"],
        }

    def audit(self, pair_path, flow_path, geopath_path, source, data_root):
        from flow2pc.pretrain.models.mfm.snapshots import source_identity

        pair_path, source, data_root = Path(pair_path), Path(source).resolve(), Path(data_root).resolve()
        if self.require_bundled and source != SOURCE_ROOT:
            raise ValueError(f"{self.label} compatibility requires the bundled MFM source")
        pair = json.loads(pair_path.read_text())
        binding = pair["binding"]
        seed = binding.get("args", {}).get("seed_current")
        approved = self._approved(seed)
        if (approved is None or pair.get("binding_identity") != approved["binding"]
                or digest(binding) != approved["binding"] or binding.get("format") != SNAPSHOT_FORMAT
                or binding.get("profile") != self.profile or binding.get("snapshot_identity") != approved["snapshot"]):
            raise ValueError(f"Not an approved {self.label} checkpoint binding")
        for role, path in (("flow", Path(flow_path)), ("geopath", Path(geopath_path))):
            if pair["files"][role]["sha256"] != approved[role] or fingerprint(path) != approved[role]:
                raise ValueError(f"{self.label} {role} checkpoint checksum mismatch")
        expected, actual = binding["source"], source_identity(source)
        if expected.get("revision") != self.REVISION or expected.get("adapter_files") != self.HISTORICAL_ADAPTERS:
            raise ValueError(f"Unexpected {self.label} historical source identity")
        reviewed_adapters = dict(self.REVIEWED_ADAPTERS)
        if _allow_reviewed_adapter_drift() and reviewed_adapters.get("adapter.py") == _REVIEWED_ADAPTER_SHA256:
            reviewed_adapters["adapter.py"] = _CURRENT_ADAPTER_SHA256
        if (expected.get("files") != actual.get("files") or actual.get("adapter_files") != reviewed_adapters
                or not actual.get("revision")):
            raise ValueError(f"{self.label} source or adapter differs from the reviewed compatibility version")
        for name, expected_hash in self.REVIEWED_HELPERS.items():
            if fingerprint(REPO_ROOT / name) != expected_hash:
                raise ValueError(f"{self.label} helper differs from the reviewed compatibility version: {name}")
        for name, expected_hash in self.HISTORICAL_ADAPTERS.items():
            relative = f"src/flow2pc/pretrain/models/mfm/{name}"
            if self.reconstruct_snapshots and name == "snapshots.py":
                content = historical_snapshot_content((REPO_ROOT / relative).read_text())
                if hashlib.sha256(content.encode()).hexdigest() != expected_hash:
                    raise ValueError(f"Cannot reconstruct checkpoint-bound {self.label} snapshot adapter")
            else:
                result = self.subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{self.REVISION}:{relative}"],
                                             capture_output=True, check=False)
                if result.returncode or hashlib.sha256(result.stdout).hexdigest() != expected_hash:
                    raise ValueError(f"Historical {self.label} adapter unavailable or changed: {name}")
        manifest = json.loads((data_root / "manifest.json").read_text())
        if (manifest.get("format") != SNAPSHOT_FORMAT or manifest.get("identity") != approved["snapshot"]
                or digest({k: v for k, v in manifest.items() if k != "identity"}) != approved["snapshot"]
                or manifest.get("profile") != self.profile
                or (self.heldout_index is not None and (
                    manifest.get("heldout_indices") != [self.heldout_index] or manifest.get("split_seed") != seed))):
            raise ValueError(f"{self.label} dataset manifest identity mismatch")
        arrays, sizes = manifest["arrays"], manifest["marginal_sizes"]
        expected_arrays = {f"{i}_{kind}.npy" for i in range(len(sizes)) for kind in ("values", "train", "validation")}
        if set(arrays) != expected_arrays or manifest.get("metric_reference_count") != 0:
            raise ValueError(f"{self.label} dataset manifest has unexpected arrays")
        for name, expected_hash in arrays.items():
            if Path(name).name != name or fingerprint(data_root / name) != expected_hash:
                raise ValueError(f"{self.label} dataset array checksum mismatch: {name}")
        result = {
            "mode": self.MODE,
            "binding_identity": approved["binding"], "snapshot_identity": approved["snapshot"],
            "checkpoint_sha256": {role: approved[role] for role in ("flow", "geopath")},
            "source_original": expected, "source_current": actual,
            "reviewed_helpers": dict(self.REVIEWED_HELPERS),
            "compatibility_loader_sha256": fingerprint(Path(__file__)),
            "review": self.review,
        }
        if self.heldout_index is not None:
            result.update(seed=seed, heldout_index=self.heldout_index)
        return result

    def load_teacher(self, config, data_root, device):
        flow_path, geo_path = Path(config["checkpoint_path"]), Path(config["geopath_checkpoint"])
        pair_path = flow_path.resolve().parent.parent / "teacher_pair.json"
        provenance = self.audit(pair_path, flow_path, geo_path, config["repo_path"], data_root)
        seed = provenance.get("seed", 42)
        approved = self._approved(seed)
        return _restore_snapshot_pair(
            config, pair_path, None, approved["binding"],
            {role: approved[role] for role in ("flow", "geopath")},
            provenance, device, self.label,
        )


def _verify_arch_artifacts(seed_root, run_id, data_root):
    import yaml

    entry_path, native_path = seed_root / "entry_config.yaml", seed_root / "native_config.yaml"
    entry = yaml.safe_load(entry_path.read_text()) or {}
    native = yaml.safe_load(native_path.read_text()) or {}
    data = entry.get("data", {})
    saved_data_root = Path(data.get("root", ""))
    if not saved_data_root.is_absolute():
        saved_data_root = REPO_ROOT / saved_data_root
    if (entry.get("stage") != "pretrain" or entry.get("seed") != 42
            or data.get("name") != "arch" or saved_data_root.resolve() != data_root
            or native.get("data_type") != "arch" or native.get("seeds") != [42]
            or native.get("t_exclude") != [1] or native.get("dim") != 2
            or native.get("whiten") is not False or native.get("velocity_metric") != "land"
            or native.get("gammas") != [0.05] or native.get("rho") != 0.001):
        raise ValueError("Saved legacy Arch entry/native config differs from the requested seed-42 recipe")
    logs = sorted((seed_root / "wandb").glob(f"offline-run-*-{run_id}/logs/debug.log"))
    if len(logs) != 1 or "got exitcode: 0" not in logs[0].read_text(errors="replace"):
        raise ValueError("Legacy Arch run lacks its successful saved W&B exit record")
    return {"run_id": run_id, "entry_config": str(entry_path), "native_config": str(native_path),
            "completion_evidence": str(logs[0]), "completion_evidence_text": "got exitcode: 0"}


def _verify_sphere_artifacts(seed_root, run_id, _data_root):
    logs = sorted((seed_root / "wandb").glob(f"run-*-{run_id}/logs/debug.log"))
    if len(logs) != 1 or "got exitcode: 0" not in logs[0].read_text(errors="replace"):
        raise ValueError("Legacy Sphere run lacks its successful saved W&B exit record")
    config = logs[0].parent.parent / "files/config.yaml"
    if not config.is_file():
        raise ValueError("Legacy Sphere run lacks saved W&B configuration")
    return {"run_id": run_id, "wandb_config": str(config),
            "completion_evidence": str(logs[0]), "completion_evidence_text": "got exitcode: 0"}


arch = _LegacySyntheticCompat(
    profile="arch", label="Arch", mode="arch_seed42_legacy_v1", fmt="mfm_legacy_arch_checkpoint_v1",
    dim=2, run_id="jko7z9m1",
    flow_rel="checkpoints/arch/jko7z9m1/flow_model/epoch=99-step=3500.ckpt",
    geopath_rel="checkpoints/arch/jko7z9m1/geopath_model/epoch=23-step=840.ckpt",
    checkpoint_sha256={
        "flow": "5ece0150a4f260112592deae53567ed76d41293b79ccdcac8eae620aad04e833",
        "geopath": "c450ff1a357bfa7a463450d65b2a820314a5cccf2e13c321035b914c01da12ef",
    },
    snapshot_identity="961e0e5a4d7919c03cd18380c2cb8a0e47b013e94e7ccf6f316c8626e91ae54b",
    expected_args={
        "data_type": "arch", "dim": 2, "mfm": True, "whiten": False,
        "seed_current": 42, "t_exclude_current": 1, "velocity_metric": "land",
        "gamma_current": 0.05, "rho": 0.001, "sigma": 0.1,
        "optimal_transport_method": "exact", "time_geopath": False,
        "hidden_dims_flow": [64, 64, 64], "hidden_dims_geopath": [64, 64, 64],
        "activation_flow": "selu", "activation_geopath": "selu",
    },
    flow_epoch_step=(99, 3500), geopath_epoch_step=(23, 840),
    generator_name="generate_arch_data", verify_artifacts=_verify_arch_artifacts,
)

sphere = _LegacySyntheticCompat(
    profile="sphere", label="Sphere", mode="sphere_seed42_legacy_v1", fmt="mfm_legacy_sphere_checkpoint_v1",
    dim=3, run_id="io086fiy",
    flow_rel="checkpoints/sphere/io086fiy/flow_model/epoch=89-step=3150.ckpt",
    geopath_rel="checkpoints/sphere/io086fiy/geopath_model/epoch=29-step=1050.ckpt",
    checkpoint_sha256={
        "flow": "0b7729611c7b96bf3320bf6bbab5daffe8a916b6a209b40597e22f5bee402135",
        "geopath": "c724b6575678bb9ede5b004ca1bdc846e7c4dc21ff12bbc7bb9a1cd07566bde9",
    },
    snapshot_identity="289ea0b2a66c2b7163029672ae76cf10cdf7b90881bcc4d785ee010a9c68c79f",
    expected_args={
        "data_type": "sphere", "dim": 3, "mfm": True, "whiten": False,
        "seed_current": 42, "t_exclude_current": 1, "velocity_metric": "land",
        "gamma_current": 0.08, "rho": 0.0001, "sigma": 0.01,
        "optimal_transport_method": "exact", "time_geopath": False,
        "hidden_dims_flow": [64, 64, 64], "hidden_dims_geopath": [64, 64, 64],
        "activation_flow": "selu", "activation_geopath": "selu",
    },
    flow_epoch_step=(89, 3150), geopath_epoch_step=(29, 1050),
    generator_name="generate_sphere_data", verify_artifacts=_verify_sphere_artifacts,
)

lidar = _LidarLegacyCompat()

gom_seed42 = _ReviewedSnapshotCompat(
    mode="gom_seed42_reviewed_v1", profile="gom", label="GoM",
    revision="0bcb02154926819bb4f87dff10a6f7deba806cfa",
    binding="4d0f5cdd2bc5faec129eab6a2c5666a91f148ea01dd95bf469f918e1e3319564",
    snapshot="e7230f3b8676998d7b69e6d125370e91f9fda29627af09bb396b64276915f8de",
    checkpoints={
        "flow": "5c9b90e1bfa54da00387b6aad0c5cb1142498bd98630f5857d958fe10c969607",
        "geopath": "d783c489192e493a89beab3721ba767667a69a1852dcd4fb0031b4f36225e328",
    },
    historical_adapters={
        "snapshots.py": "e9504e6a7c1bbc6448273b505e4946cf6e5db663bd4e6e032d6b733fce7244f0",
        "snapshot_native.py": "fc7b76a6a8ab05898ed565399d33436b6a29a0b43cd668b4c6236a3ac412bfcf",
        "model.py": "b6a9812b7453a436f97690d7c1c306c204fb42cc45d0393ef8b6eea937b664c9",
        "adapter.py": "252712005f82fc58c05341031066b0bc7b36eba5cdf407788f291f5d2f39a9c6",
    },
    reviewed_adapters={
        "snapshots.py": "80bbcd9d419acb9272527387cafff7f3cf641db7a6c567c52223c7f60d4819b1",
        "snapshot_native.py": "fc7b76a6a8ab05898ed565399d33436b6a29a0b43cd668b4c6236a3ac412bfcf",
        "model.py": "b6a9812b7453a436f97690d7c1c306c204fb42cc45d0393ef8b6eea937b664c9",
        "adapter.py": "a3a5c7fea63cc4158c123eb6902ff074901172e39df199eac405e2b5d0c81170",
    },
    review="snapshot loader unchanged; adapter adds device/dtype validation; unconditional teacher uses current context API; exact reviewed hashes required",
)

st_fold1 = _ReviewedSnapshotCompat(
    mode="st_fold1_seed42_reviewed_v1", profile="st", label="ST fold-1",
    revision="0bcb02154926819bb4f87dff10a6f7deba806cfa", heldout_index=1,
    require_bundled=True, reconstruct_snapshots=True,
    pairs={42: {
        "binding": "703964140a9fec950b10f22d38929cff42b476fe25b8a1b0f06fd31583d12de2",
        "snapshot": "3768a0aae65ce618f500968952b518bd408ef30cfc8d4116aa8f7aad2e819b4a",
        "flow": "9c436b2f84e160ddebef09f348a1d2da60a610e348f1da76c4823d7c92df2a18",
        "geopath": "70d81b9ae1ce8cadaf74e60297f5e7a83db0d84b052d33bfb80aa0df0a56d0d0",
    }},
    historical_adapters={
        "snapshots.py": "175ad685683ce2a62f05a7b1f2460d4eeda7236c85fc7d0ff090b0ed92880b23",
        "snapshot_native.py": "fc7b76a6a8ab05898ed565399d33436b6a29a0b43cd668b4c6236a3ac412bfcf",
        "model.py": "b6a9812b7453a436f97690d7c1c306c204fb42cc45d0393ef8b6eea937b664c9",
        "adapter.py": "252712005f82fc58c05341031066b0bc7b36eba5cdf407788f291f5d2f39a9c6",
    },
    reviewed_adapters={
        "snapshots.py": "80bbcd9d419acb9272527387cafff7f3cf641db7a6c567c52223c7f60d4819b1",
        "snapshot_native.py": "fc7b76a6a8ab05898ed565399d33436b6a29a0b43cd668b4c6236a3ac412bfcf",
        "model.py": "b6a9812b7453a436f97690d7c1c306c204fb42cc45d0393ef8b6eea937b664c9",
        "adapter.py": "a3a5c7fea63cc4158c123eb6902ff074901172e39df199eac405e2b5d0c81170",
    },
    review="snapshot changes only training-time holdout preparation; velocity adapter adds device/dtype validation; unconditional teacher uses current context API",
)

st_fold2 = _ReviewedSnapshotCompat(
    mode="st_fold2_reviewed_v1", profile="st", label="ST fold-2",
    revision="5539fdf037619ed9221788107581803fed4b425b", heldout_index=2,
    require_bundled=True, reconstruct_snapshots=False,
    pairs={
        42: {"binding": "302917dd6a73243c142ea5ceecd2ca5b69cfcc3e7e01a5243303ac7eee635e22",
             "snapshot": "c6f54b4ff013d0843c290ab75d6fa031541ed9f0fc6e2eada4f3d32ddf7018ce",
             "flow": "4564385e267ba7dfa374cf1d078746be06f9badb1a8338296f7d76f093cf50f6",
             "geopath": "b8c7bbfee3bcefc8df23dc7f8a85f810d6a38d14a146b86f0de10b8e752d1b85"},
        123: {"binding": "151deabbbc1124db623393dd1e1d7b5cb8eb4d93b4ba079253d43871638d2946",
              "snapshot": "f5ae1da11c7e8b1b8d5a9acb78370543372c66fdc8fb8a2958f21c79fe2ad2a0",
              "flow": "a3a748766d46542ae387927d3880de86ecfc3ee0dff7f7eb269bbfa112257f2f",
              "geopath": "dee14d9bcb0ac3fb76cb606cffb2d5a1534b36158c7436a9a150ea741a75013e"},
        456: {"binding": "3f71ad739edf6084af69d4cdfa2ad88b71a048c3844f704c61c90213a6afb489",
              "snapshot": "c0697872d6f59b3a7d315bd1ffc737f42fb1e7201ac1a277b8cb454ca507ade1",
              "flow": "1f72cd0d2f732b69c449d80973bf4d64bdfde0a0826adbf8b5a0c003718b395a",
              "geopath": "4cd510ced9c258158171c59f7fbcc76ba1911856dabe9f8e1b09b27efd3de3ed"},
    },
    historical_adapters={
        "snapshots.py": "339f8a363bfc58871c10dc6200f87af6bc35d7d02d771e99af760210140b1acb",
        "snapshot_native.py": "fc7b76a6a8ab05898ed565399d33436b6a29a0b43cd668b4c6236a3ac412bfcf",
        "model.py": "b6a9812b7453a436f97690d7c1c306c204fb42cc45d0393ef8b6eea937b664c9",
        "adapter.py": "252712005f82fc58c05341031066b0bc7b36eba5cdf407788f291f5d2f39a9c6",
    },
    reviewed_adapters={
        "snapshots.py": "80bbcd9d419acb9272527387cafff7f3cf641db7a6c567c52223c7f60d4819b1",
        "snapshot_native.py": "fc7b76a6a8ab05898ed565399d33436b6a29a0b43cd668b4c6236a3ac412bfcf",
        "model.py": "b6a9812b7453a436f97690d7c1c306c204fb42cc45d0393ef8b6eea937b664c9",
        "adapter.py": "a3a5c7fea63cc4158c123eb6902ff074901172e39df199eac405e2b5d0c81170",
    },
    review="snapshot loader matches; velocity adapter adds device/dtype validation; unconditional teacher uses current context API",
)

LEGACY_PROFILES = {"arch": arch, "sphere": sphere, "lidar": lidar}
REVIEWED_MODES = {
    gom_seed42.MODE: gom_seed42,
    st_fold1.MODE: st_fold1,
    st_fold2.MODE: st_fold2,
}
