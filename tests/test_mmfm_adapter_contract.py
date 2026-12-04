"""MMFM teacher query validation."""

import pytest
import torch
from torch import nn

from flow2pc.pretrain.models.mmfm.adapter import LoadedMMFM, model_velocity


def teacher(model=None):
    return LoadedMMFM(model or nn.Linear(3, 2), {"model_config": {"data_dim": 2}}, "")


def test_valid_velocity_matches_native():
    loaded = teacher()
    x, t = torch.randn(4, 2), torch.linspace(0, 1, 4)
    torch.testing.assert_close(loaded.velocity(x, t), model_velocity(loaded.model, x, t), rtol=0, atol=0)


@pytest.mark.parametrize("x,t", [
    (torch.empty(0, 2), 0.5), (torch.ones(2, 3), 0.5),
    (torch.ones(2, 2, dtype=torch.float64), 0.5),
    (torch.empty(2, 2, device="meta"), 0.5),
    (torch.tensor([[float('nan'), 0.]]), 0.5),
    (torch.ones(2, 2), float('inf')), (torch.ones(2, 2), torch.ones(2, 1)),
])
def test_invalid_queries_fail(x, t):
    with pytest.raises(ValueError):
        teacher().velocity(x, t)


def test_context_and_invalid_outputs_fail():
    with pytest.raises(ValueError, match="context"):
        teacher().velocity(torch.ones(2, 2), 0.5, context={})
    with pytest.raises(ValueError, match="invalid velocity"):
        teacher(nn.Linear(3, 1)).velocity(torch.ones(2, 2), 0.5)
    model = nn.Linear(3, 2)
    with torch.no_grad():
        model.weight.fill_(float('nan'))
    with pytest.raises(ValueError, match="invalid velocity"):
        teacher(model).velocity(torch.ones(2, 2), 0.5)


def test_bundled_mmfm_source_is_default_and_loads_portable_checkpoint(tmp_path, monkeypatch):
    from flow2pc.pretrain.models.mmfm import adapter
    from flow2pc.utils.mfm_source import mmfm_provenance
    from flow2pc.utils.paths import MMFM_LOCAL_ROOT, MMFM_ROOT

    assert MMFM_LOCAL_ROOT.is_dir()
    assert MMFM_ROOT.resolve() == MMFM_LOCAL_ROOT.resolve()
    expected = mmfm_provenance(MMFM_LOCAL_ROOT)
    assert set(expected["sha256"]) == {
        "src/mmfm/models.py", "src/mmfm/multi_marginal_fm.py", "src/mmfm/utils.py",
    }

    dummy = nn.Linear(3, 2)
    checkpoint_path = tmp_path / "best.pt"
    metadata = {
        "method": "mmfm",
        "source_root": str(tmp_path / "nonexistent-external-mmfm"),
        "source_provenance": expected,
        "model_config": {"data_dim": 2, "conditional_model": False},
        "dataset_config": {"name": "arch"},
    }
    torch.save({
        "model_type": "mmfm_teacher_v1",
        "metadata": metadata,
        "state_dict": dummy.state_dict(),
    }, checkpoint_path)

    monkeypatch.setattr(adapter, "build_model", lambda config, root: nn.Linear(3, 2))
    loaded = adapter.load_teacher({"checkpoint_path": str(checkpoint_path), "dataset": "arch"})
    assert loaded.source_root == str(MMFM_ROOT.resolve())
    assert loaded.velocity(torch.ones(2, 2), 0.5).shape == (2, 2)

    bad_path = tmp_path / "bad.pt"
    bad_metadata = {
        **metadata,
        "source_provenance": {"revision": None, "sha256": {**expected["sha256"], "src/mmfm/models.py": "0" * 64}},
    }
    torch.save({
        "model_type": "mmfm_teacher_v1",
        "metadata": bad_metadata,
        "state_dict": dummy.state_dict(),
    }, bad_path)
    monkeypatch.delenv("FLOW2PC_STRICT_PROVENANCE", raising=False)
    with pytest.warns(RuntimeWarning, match="provenance"):
        drifted = adapter.load_teacher({"checkpoint_path": str(bad_path), "dataset": "arch"})
    assert drifted.metadata["source_provenance_audit"]["status"] == "drifted"

    monkeypatch.setenv("FLOW2PC_STRICT_PROVENANCE", "1")
    with pytest.raises(ValueError, match="provenance"):
        adapter.load_teacher({"checkpoint_path": str(bad_path), "dataset": "arch"})


def test_student_identity_keeps_scientific_checks_strict_and_warns_on_code_drift(monkeypatch):
    from flow2pc.distill.runner import verify_student_identity

    saved = {
        "method": "mmfm",
        "flow": "teacher-sha",
        "data": "data-sha",
        "split": [[0, 1], [2, 3]],
        "normalization": {"kind": "standard"},
        "heldout": [1],
        "times": [0.0, 0.5, 1.0],
        "matcher": {"coupling": "minibatch_ot"},
        "query_protocol": "minibatch_ot_chain_v1",
        "checkout_runtime_sha256": {"src/flow2pc/distill/runner.py": "a" * 64},
    }
    drifted_code = {**saved, "checkout_runtime_sha256": {"src/flow2pc/distill/runner.py": "b" * 64}}
    different_data = {**saved, "data": "other-data-sha"}

    monkeypatch.delenv("FLOW2PC_STRICT_PROVENANCE", raising=False)
    with pytest.warns(RuntimeWarning, match="provenance"):
        audit = verify_student_identity(saved, drifted_code)
    assert audit["status"] == "drifted"

    with pytest.raises(ValueError, match="teacher, data, normalization, or split"):
        verify_student_identity(saved, different_data)

    monkeypatch.setenv("FLOW2PC_STRICT_PROVENANCE", "1")
    with pytest.raises(ValueError, match="provenance"):
        verify_student_identity(saved, drifted_code)
