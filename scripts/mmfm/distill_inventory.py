#!/usr/bin/env python3
"""Read-only inventory of saved Flow2PC MMFM teacher checkpoints.

This does not prepare or launch distillation. Teacher availability alone does
not establish that a teacher-matched student selection protocol is available.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from flow2pc.data.mfm_catalog import digest
from flow2pc.utils.checkpoint import strict_source_provenance
from flow2pc.utils.mfm_source import mmfm_provenance
from flow2pc.utils.paths import MMFM_ROOT


def file_hash(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def inspect_checkpoint(path, *, verify_arrays=False):
    path = Path(path).resolve()
    run = path.parent.parent
    record = {"checkpoint": str(path), "run": str(run), "teacher_status": "blocked", "reasons": [],
              "student_protocol_status": "not_reviewed"}
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("model_type") != "mmfm_teacher_v1":
            raise ValueError("not an unconditional Flow2PC MMFM teacher checkpoint")
        metadata = checkpoint["metadata"]
        config, identity = metadata["dataset_config"], metadata["dataset_identity"]
        info = identity["source_info"]
        record.update(profile=metadata["dataset_profile"].get("profile"),
                      dataset=config.get("name"), seed=checkpoint.get("binding", {}).get("seed"),
                      heldout_indices=identity.get("heldout_indices"),
                      time_transform=info.get("time_transform"), physical_times=info.get("physical_times"),
                      physical_time_units=info.get("physical_time_units"),
                      model_times=identity.get("times"), normalization=identity.get("normalization"),
                      source_root=metadata["source_root"], data_root=config.get("data_dir"),
                      snapshot_identity=info.get("snapshots_sha256"), epoch=checkpoint.get("epoch"),
                      teacher_selection_loss=checkpoint.get("best_validation_loss"),
                      checkpoint_sha256=file_hash(path),
                      data_hashes_verified=verify_arrays)
        status_path = run / "status.json"
        if not status_path.is_file() or json.loads(status_path.read_text()).get("status") != "complete":
            record["reasons"].append("teacher run not recorded complete")
        if mmfm_provenance(MMFM_ROOT)["sha256"] != metadata["source_provenance"]["sha256"]:
            record["source_provenance_drifted"] = True
            if strict_source_provenance():
                record["reasons"].append("MMFM source differs from teacher checkpoint provenance")
        if config.get("name") != "mfm_snapshots":
            record["reasons"].append("non-snapshot dataset requires a separate metadata audit")
        else:
            root = Path(config["data_dir"])
            manifest = json.loads((root / "manifest.json").read_text())
            if (manifest.get("identity") != info.get("snapshots_sha256")
                    or digest({k: v for k, v in manifest.items() if k != "identity"}) != manifest.get("identity")
                    or manifest.get("heldout_indices") != identity.get("heldout_indices")):
                record["reasons"].append("snapshot manifest identity or holdout differs from checkpoint")
            for name, expected in manifest.get("arrays", {}).items():
                file = root / name
                if Path(name).name != name or not file.is_file():
                    record["reasons"].append(f"snapshot array missing or invalid: {name}")
                elif verify_arrays and file_hash(file) != expected:
                    record["reasons"].append(f"snapshot array hash mismatch: {name}")
        if not record["reasons"]:
            record["teacher_status"] = "metadata_verified" if not verify_arrays else "files_verified"
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        record["reasons"].append(f"incomplete or invalid checkpoint metadata: {error}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "outputs/pretrain/mmfm/main results",
                        help="Search root; defaults to the curated main results")
    parser.add_argument("--verify-arrays", action="store_true",
                        help="Also hash every prepared snapshot array (may be slow)")
    args = parser.parse_args()
    root = args.input.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Checkpoint root not found: {root}")
    records = [inspect_checkpoint(path, verify_arrays=args.verify_arrays)
               for path in sorted(root.rglob("checkpoints/best.pt"))]
    print(json.dumps(records, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
