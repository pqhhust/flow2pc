"""GoM historical compatibility and metric contracts; run only on request."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from flow2pc.data.mfm_catalog import FORMAT, digest
from flow2pc.distill.runner import _identity
from flow2pc.evaluation import metric_flow
from flow2pc.pretrain.models.mfm.legacy_compat import gom_seed42 as compat
from flow2pc.pretrain.models.mfm import snapshots


@pytest.fixture
def checked_pair(tmp_path, monkeypatch):
    def sha(content):
        return hashlib.sha256(content).hexdigest()

    historical = {name: f"historical {name}".encode() for name in compat.HISTORICAL_ADAPTERS}
    expected_adapters = {name: sha(content) for name, content in historical.items()}
    reviewed = {**expected_adapters, "snapshots.py": "new-snapshot", "adapter.py": "new-adapter"}
    original = {"revision": "historical", "adapter_files": expected_adapters, "files": {"mfm/a.py": "source"}}
    current = {"revision": "current", "adapter_files": reviewed, "files": original["files"]}
    monkeypatch.setattr(compat, "REVISION", "historical")
    monkeypatch.setattr(compat, "HISTORICAL_ADAPTERS", expected_adapters)
    monkeypatch.setattr(compat, "REVIEWED_ADAPTERS", reviewed)
    monkeypatch.setattr(compat, "REVIEWED_HELPERS", {})
    monkeypatch.setattr(snapshots, "source_identity", lambda source: current)
    monkeypatch.setattr(compat.subprocess, "run", lambda args, **kwargs: SimpleNamespace(
        returncode=0, stdout=historical[args[-1].rsplit("/", 1)[-1]]))

    data = tmp_path / "data"
    data.mkdir()
    arrays = {}
    for i in range(2):
        for kind in ("values", "train", "validation"):
            name = f"{i}_{kind}.npy"
            content = name.encode()
            (data / name).write_bytes(content)
            arrays[name] = sha(content)
    manifest = {"format": FORMAT, "profile": "gom", "marginal_sizes": [2, 2],
                "metric_reference_count": 0, "arrays": arrays}
    snapshot_id = digest(manifest)
    manifest["identity"] = snapshot_id
    (data / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(compat, "SNAPSHOT", snapshot_id)

    binding = {"format": FORMAT, "profile": "gom", "args": {"seed_current": 42},
               "snapshot_identity": snapshot_id, "source": original}
    binding_id = digest(binding)
    monkeypatch.setattr(compat, "BINDING", binding_id)
    folder = tmp_path / "run/checkpoints"
    folder.mkdir(parents=True)
    hashes = {}
    for role in ("flow", "geopath"):
        content = role.encode()
        (folder / f"{role}.pt").write_bytes(content)
        hashes[role] = sha(content)
    monkeypatch.setattr(compat, "CHECKPOINTS", hashes)
    pair = {"binding": binding, "binding_identity": binding_id,
            "files": {role: {"sha256": value} for role, value in hashes.items()}}
    pair_path = folder.parent / "teacher_pair.json"
    pair_path.write_text(json.dumps(pair))
    return SimpleNamespace(pair=pair_path, flow=folder / "flow.pt", geo=folder / "geopath.pt",
                           data=data, source=tmp_path, current=current)


def test_audit_accepts_only_reviewed_provenance_and_records_it(checked_pair):
    p = checked_pair
    result = compat.audit(p.pair, p.flow, p.geo, p.source, p.data)
    assert result["mode"] == compat.MODE
    assert result["source_current"] == p.current
    assert result["checkpoint_sha256"] == compat.CHECKPOINTS


@pytest.mark.parametrize("changed", ["source", "adapter", "flow", "data", "split", "pair"])
def test_audit_rejects_changed_inputs(checked_pair, monkeypatch, changed):
    p = checked_pair
    if changed == "source":
        monkeypatch.setattr(snapshots, "source_identity", lambda _: {**p.current, "files": {}})
    elif changed == "adapter":
        monkeypatch.setattr(snapshots, "source_identity", lambda _: {**p.current, "adapter_files": {}})
    elif changed == "flow":
        p.flow.write_bytes(b"foreign checkpoint")
    elif changed == "data":
        (p.data / "0_values.npy").write_bytes(b"changed")
    elif changed == "split":
        (p.data / "0_train.npy").write_bytes(b"changed")
    else:
        pair = json.loads(p.pair.read_text())
        pair["binding"]["args"]["seed_current"] = 456
        p.pair.write_text(json.dumps(pair))
    with pytest.raises(ValueError):
        compat.audit(p.pair, p.flow, p.geo, p.source, p.data)


def test_full_w2_preserves_unequal_populations(monkeypatch):
    calls = []
    monkeypatch.setattr(metric_flow, "emd", lambda a, b, order=1:
                        calls.append((len(a), len(b), order)) or 0.)
    metric_flow._distances(torch.zeros(3, 1), torch.zeros(2, 1), True, "full")
    assert calls == [(3, 2, 1), (3, 2, 2)]
    calls.clear()
    metric_flow._distances(torch.zeros(3, 1), torch.zeros(2, 1), True)
    assert calls == [(3, 2, 1), (2, 2, 2)]


def test_full_w2_uses_uniform_mass_for_unequal_populations():
    actual = torch.tensor([[0.], [1.], [2.]])
    predicted = torch.tensor([[0.], [2.]])
    assert metric_flow._distances(actual, predicted, True, "full")["w2"] == pytest.approx((1 / 3) ** .5)
    assert metric_flow._distances(actual, predicted, True)["w2"] == pytest.approx(.5 ** .5)


def test_compatibility_rejects_checkpoint_with_wrong_payload_binding(checked_pair, monkeypatch):
    p = checked_pair
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: {"binding": {}, "role": "flow"})
    config = {"checkpoint_path": str(p.flow), "geopath_checkpoint": str(p.geo), "repo_path": str(p.source)}
    with pytest.raises(ValueError, match="payload binding mismatch"):
        compat.load_teacher(config, p.data, "cpu")


def test_resume_identity_includes_compatibility_provenance():
    data = SimpleNamespace(source_info={"snapshots_sha256": "data"}, split_indices={},
                           normalization={}, heldout_indices=[])
    teacher = SimpleNamespace(metadata={"flow_sha256": "flow", "geopath_sha256": "geo",
                                       "source_compatibility": {"mode": compat.MODE, "current": "one"}})
    before = _identity(teacher, data)
    teacher.metadata["source_compatibility"] = {"mode": compat.MODE, "current": "two"}
    assert before != _identity(teacher, data)
