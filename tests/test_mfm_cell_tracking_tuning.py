"""Scheduler and report contracts for the MFM cell-tracking sweep."""

import importlib
import json
from types import SimpleNamespace

import pytest


@pytest.fixture
def runner(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts/mfm'))
    return importlib.import_module('tune_mfm_snapshots')


def test_busy_gpu_detection_rejects_malformed_rows(runner, monkeypatch):
    monkeypatch.setattr(runner.subprocess, 'run', lambda *args, **kwargs:
                        SimpleNamespace(stdout='GPU-a, 123\nGPU-a, 456\nGPU-b, 789\n'))
    assert runner.busy_gpu_uuids() == {'GPU-a', 'GPU-b'}
    monkeypatch.setattr(runner.subprocess, 'run', lambda *args, **kwargs:
                        SimpleNamespace(stdout='GPU-a, unavailable\n'))
    with pytest.raises(ValueError, match='compute process'):
        runner.busy_gpu_uuids()


def test_tracking_report_requires_six_frames_and_current_checkpoint(runner, tmp_path):
    eval_dir = tmp_path / 'eval'
    eval_dir.mkdir()
    (eval_dir / 'status.json').write_text(json.dumps({'status': 'complete'}))
    (tmp_path / 'teacher_pair.json').write_text(json.dumps({
        'binding': {'snapshot_identity': 'snapshot'}, 'files': {'flow': {'sha256': 'flow'}}}))
    frames = [0, 24, 49, 74, 99, 114]
    report = {'format': 'mfm_cell_tracking_full_mask_v1', 'snapshot_identity': 'snapshot',
              'flow_sha256': 'flow', 'frame_indices': frames, 'scored_indices': frames[1:],
              'source_count': 10,
              'per_frame': [{'index': i, 'w1': float(i), 'prediction_count': 10,
                             'reference_count': 11} for i in frames], 'mean_w1': 72.0}
    path = eval_dir / 'cell_tracking_full_mask.json'
    path.write_text(json.dumps(report))
    assert runner.check_tracking_full_mask(tmp_path) == report
    report['flow_sha256'] = 'different'
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='incompatible'):
        runner.check_tracking_full_mask(tmp_path)
