"""Knot snapshot and tuning contracts; run only on explicit request."""

import json

import pytest

from flow2pc.data.mfm_snapshots import load, prepare_dataset


def test_knot_ten_point_snapshot_and_existing_size_guard(tmp_path):
    prepared = prepare_dataset('knot', tmp_path, 42, tmp_path, knot_samples_per_time=10)
    manifest = json.loads((prepared / 'manifest.json').read_text())
    assert manifest['marginal_sizes'] == [10] * 120
    data = load({'data_dir': str(prepared)}, {})
    assert not data.heldout_indices
    assert all(len(m) == 9 for m in data.train_marginals)
    assert all(len(m) == 1 for m in data.validation_marginals)
    assert prepare_dataset('knot', tmp_path, 42, tmp_path, knot_samples_per_time=10) == prepared
    with pytest.raises(ValueError, match='sample count differs'):
        prepare_dataset('knot', tmp_path, 42, tmp_path, knot_samples_per_time=240)
