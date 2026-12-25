"""The MFM GPU launcher can plan one run per Multi dimension."""

import importlib
from pathlib import Path
import sys


def test_one_seed_plans_three_multi_jobs_without_accessing_gpus(monkeypatch, capsys):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'scripts/mfm'))
    launcher = importlib.import_module('train_mfm_three_seeds')
    monkeypatch.setattr(launcher, 'gpu_inventory', lambda: (_ for _ in ()).throw(
        AssertionError('dry run must not query GPUs')))
    monkeypatch.setattr(sys, 'argv', ['launcher', '--profiles', 'multi5', 'multi50', 'multi100',
                                      '--seeds', '42', '--gpu', 'auto', '--require-idle', '--dry-run'])
    launcher.main()
    output = capsys.readouterr().out
    assert output.count('seed=42:') == 3
    assert all(f'{name} seed=42:' in output for name in ('multi5', 'multi50', 'multi100'))


def test_gpu_candidates_allow_sharing_and_apply_limits(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'scripts/mfm'))
    launcher = importlib.import_module('train_mfm_three_seeds')
    inventory = {'0': {'uuid': 'GPU-a', 'free_mib': 24 * 1024},
                 '1': {'uuid': 'GPU-b', 'free_mib': 11 * 1024}}
    running = {123: {'index': '0'}}
    selected = ['0', '1']
    assert launcher.gpu_candidates(selected, inventory, running, workers_per_gpu=2,
                                   min_free_gb=12, busy=set()) == ['0']
    assert launcher.gpu_candidates(selected, inventory, running, workers_per_gpu=1,
                                   min_free_gb=12, busy=set()) == []
    assert launcher.gpu_candidates(selected, inventory, running, workers_per_gpu=0,
                                   min_free_gb=12, busy={'GPU-a'}) == []


def test_cuda_context_detection_includes_child_process_group(monkeypatch):
    from types import SimpleNamespace

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'scripts/mfm'))
    launcher = importlib.import_module('train_mfm_three_seeds')
    monkeypatch.setattr(launcher.subprocess, 'run', lambda *args, **kwargs:
                        SimpleNamespace(stdout='GPU-a, 456\n'))
    monkeypatch.setattr(launcher.os, 'getpgid', lambda pid: 123 if pid == 456 else None)
    assert launcher.gpu_process_groups() == {('GPU-a', 123)}
