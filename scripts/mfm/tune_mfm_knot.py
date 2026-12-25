#!/usr/bin/env python3
"""Tune MFM Knot on a fixed ten-sample snapshot and rank validation rollouts.

Six runs: baseline, two sigma values, two LAND bandwidths and longer patience.
Evaluation uses validation rows, not temporal holdouts or an independent test set.
"""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

# Change only one group of settings at a time relative to the baseline.
TRIALS = (
    ('baseline', 0.1, 0.125, 5),
    ('sigma_001', 0.01, 0.125, 5),
    ('sigma_003', 0.03, 0.125, 5),
    ('gamma_005', 0.1, 0.05, 5),
    ('gamma_025', 0.1, 0.25, 5),
    ('patience_20', 0.1, 0.125, 20),
)


def evaluate(run_dir, device, steps):
    import numpy as np
    import torch
    from flow2pc.data.mfm_snapshots import load
    from flow2pc.evaluation.ode import emd
    from flow2pc.pretrain.models.mfm.snapshots import load_teacher

    pair = json.loads((run_dir / 'teacher_pair.json').read_text())
    binding = pair['binding']
    config = yaml.safe_load((run_dir / 'resolved_config.yaml').read_text())
    teacher = load_teacher({
        'checkpoint_path': str(run_dir / 'checkpoints/flow.pt'),
        'geopath_checkpoint': str(run_dir / 'checkpoints/geopath.pt'),
        'repo_path': config['model']['params']['source_root'],
    }, device)
    data = load({'data_dir': binding['prepared_path']},
                {'teacher_metadata': {'snapshot_identity': binding['snapshot_identity']}})
    state = data.validation_marginals[0].to(device)
    mean = torch.as_tensor(data.normalization['mean'], dtype=torch.float64)
    scale = torch.as_tensor(data.normalization['scale'], dtype=torch.float64)
    times = binding['model_times']
    points = []
    with torch.no_grad():
        for index, (left, right) in enumerate(zip(times[:-1], times[1:]), start=1):
            dt = (right - left) / steps
            for step in range(steps):
                state = state + dt * teacher.velocity(state, left + step * dt)
                if not torch.isfinite(state).all():
                    raise FloatingPointError(f'Nonfinite rollout at time index {index}')
            predicted = state.cpu().double() * scale + mean
            target = data.validation_marginals[index].double() * scale + mean
            points.append({'index': index, 'model_time': right,
                           'w1': emd(target, predicted, order=1)})
    return {
        'metric': 'uniform_mass_euclidean_w1',
        'scope': 'validation rows at observed times; not independent test or temporal holdout',
        'source_count': len(data.validation_marginals[0]),
        'steps_per_interval': steps,
        'snapshot_identity': binding['snapshot_identity'],
        'effective_batch_size': binding['effective_batch_size'],
        'mean_w1': float(np.mean([p['w1'] for p in points])),
        'final_w1': points[-1]['w1'],
        'per_time': points,
    }


def write_summary(sweep, results):
    results.sort(key=lambda x: x['mean_w1'])
    (sweep / 'summary.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    fields = ['trial', 'sigma', 'gamma_current', 'patience', 'mean_w1', 'final_w1',
              'effective_batch_size', 'run_dir']
    with (sweep / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/knot/seed42')
    parser.add_argument('--gpus', default='auto', help='auto or comma-separated physical GPU indices/UUIDs')
    parser.add_argument('--min-free-gb', type=float, default=2.0)
    parser.add_argument('--workers-per-gpu', type=int, default=0, help='0 means no fixed limit')
    parser.add_argument('--require-idle', action='store_true')
    parser.add_argument('--poll-seconds', type=int, default=20)
    parser.add_argument('--steps', type=int, default=100, help='Euler steps per observed interval')
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--wandb', choices=('online', 'offline', 'disabled'), default='online')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'outputs/pretrain/mfm/knot_tuning')
    parser.add_argument('--trial', nargs='+', choices=[x[0] for x in TRIALS],
                        help='Run a subset of named trials')
    parser.add_argument('--dry-run', action='store_true', help='Print the plan without writing or training')
    parser.add_argument('--job-config', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.steps < 1 or args.epochs < 1 or args.poll_seconds < 1 or args.workers_per_gpu < 0
            or not 0 < args.min_free_gb < float('inf')):
        parser.error('Steps, epochs, polling and free memory must be positive; workers must be nonnegative')
    if args.job_config:
        config = yaml.safe_load(args.job_config.read_text())
        run_dir = Path(config['output']['dir'])
        subprocess.run([sys.executable, str(ROOT / 'main.py'), '--config', str(args.job_config)],
                       cwd=ROOT, check=True)
        report = evaluate(run_dir, 'cuda:0', args.steps)
        (run_dir / 'validation_rollout_w1.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        return
    data_dir = args.data.expanduser().resolve()
    manifest_path = data_dir / 'manifest.json'
    if not manifest_path.is_file():
        parser.error(f'Missing prepared snapshot manifest: {manifest_path}')
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get('profile') != 'knot' or manifest.get('split_seed') != 42
            or manifest.get('marginal_sizes') != [10] * 120):
        parser.error('Expected the prepared Knot snapshot with seed 42 and 120 x 10 samples')
    chosen = [trial for trial in TRIALS if not args.trial or trial[0] in args.trial]
    for name, sigma, gamma, patience in chosen:
        print(f'{name}: sigma={sigma}, gamma={gamma}, patience={patience}', flush=True)
    if args.dry_run:
        return

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    sweep = args.output_root.expanduser().resolve() / f'{stamp}-{uuid.uuid4().hex[:8]}'
    sweep.mkdir(parents=True, exist_ok=False)
    config_dir = sweep / 'configs'
    config_dir.mkdir()
    template = yaml.safe_load((ROOT / 'configs/pretrain/mfm/mfm_knot.yaml').read_text())
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(ROOT / 'src'), env.get('PYTHONPATH'))))
    results, jobs = [], []
    print(f'Sweep output: {sweep}', flush=True)
    for name, sigma, gamma, patience in chosen:
        config = yaml.safe_load(yaml.safe_dump(template))
        run_dir = sweep / name
        config['seed'] = 42
        config['data']['root'] = str(data_dir)
        native = config['model']['params']['native']
        native['sigma'], native['gamma_current'] = sigma, gamma
        config['model']['params']['source_root'] = str(ROOT / 'src/flow2pc/pretrain/models/mfm/_source')
        config['training'].update(device='cuda:0', epochs=args.epochs,
                                  patience_geopath=patience, patience_flow=patience)
        config['output']['dir'] = str(run_dir)
        config['wandb'].update(mode=args.wandb, group='knot-mfm',
                               run_name=f'knot-tune-{name}-{stamp}')
        config_path = config_dir / f'{name}.yaml'
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))
        jobs.append(dict(name=name, sigma=sigma, gamma=gamma, patience=patience,
                         run_dir=run_dir, config_path=config_path))

    # Share the same GPU inventory, launch locks and CUDA warm-up policy as
    # the existing multi-seed launcher; a worker owns training and evaluation.
    from run_mfm_data import eligible_gpus, gpu_inventory
    from train_mfm_three_seeds import gpu_candidates, gpu_process_groups
    from tune_mfm_snapshots import busy_gpu_uuids

    lock_dir = ROOT / 'outputs/.gpu_locks/mfm'
    lock_dir.mkdir(parents=True, exist_ok=True)
    running, failed = {}, []
    last_wait_notice = 0.0
    try:
        while jobs or running:
            groups = gpu_process_groups() if any(task['lock'] is not None for task in running.values()) else set()
            for pid, task in list(running.items()):
                process, lock, job = task['process'], task['lock'], task['job']
                code = process.poll()
                if code is not None:
                    if lock is not None:
                        lock.close()
                    del running[pid]
                    if code:
                        failed.append((job['name'], code))
                        print(f'Failed {job["name"]}: exit {code}', flush=True)
                        continue
                    report = json.loads((job['run_dir'] / 'validation_rollout_w1.json').read_text())
                    results.append({'trial': job['name'], 'sigma': job['sigma'],
                                    'gamma_current': job['gamma'], 'patience': job['patience'],
                                    'mean_w1': report['mean_w1'], 'final_w1': report['final_w1'],
                                    'effective_batch_size': report['effective_batch_size'],
                                    'run_dir': str(job['run_dir'])})
                    write_summary(sweep, results)
                    print(f'{job["name"]}: mean W1={report["mean_w1"]:.6f}, final W1={report["final_w1"]:.6f}', flush=True)
                elif lock is not None and (task['uuid'], pid) in groups:
                    if task['context_seen'] is None:
                        task['context_seen'] = time.monotonic()
                    if time.monotonic() - task['context_seen'] >= 30:
                        lock.close()
                        task['lock'] = None
            if failed and not running:
                break
            if jobs and not failed:
                inventory = gpu_inventory()
                selected = eligible_gpus(args.gpus, inventory)
                busy = busy_gpu_uuids() if args.require_idle else set()
                candidates = gpu_candidates(selected, inventory, running,
                                            workers_per_gpu=args.workers_per_gpu,
                                            min_free_gb=args.min_free_gb, busy=busy)
                for index in candidates:
                    if not jobs:
                        break
                    gpu_uuid = inventory[index]['uuid']
                    lock = (lock_dir / (re.sub(r'[^A-Za-z0-9_-]', '_', gpu_uuid) + '.launch.lock')).open('a')
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        lock.close()
                        continue
                    fresh = gpu_inventory().get(index, {})
                    if (fresh.get('uuid') != gpu_uuid or fresh.get('free_mib', 0) < args.min_free_gb * 1024
                            or (args.require_idle and gpu_uuid in busy_gpu_uuids())):
                        lock.close()
                        continue
                    job = jobs.pop(0)
                    job_env = dict(env, CUDA_VISIBLE_DEVICES=gpu_uuid, MFM_SELECTED_GPU=gpu_uuid)
                    command = [sys.executable, str(Path(__file__).resolve()), '--job-config',
                               str(job['config_path']), '--steps', str(args.steps)]
                    try:
                        process = subprocess.Popen(command, cwd=ROOT, env=job_env, start_new_session=True)
                    except BaseException:
                        lock.close()
                        raise
                    running[process.pid] = dict(process=process, lock=lock, job=job, index=index,
                                                uuid=gpu_uuid, context_seen=None)
                    print(f'Started {job["name"]} on GPU {index} ({gpu_uuid})', flush=True)
            if jobs or running:
                if jobs and time.monotonic() - last_wait_notice >= 60:
                    print(f'Waiting for GPU memory; {len(jobs)} trials pending', flush=True)
                    last_wait_notice = time.monotonic()
                time.sleep(args.poll_seconds)
    finally:
        for task in running.values():
            if task['process'].poll() is None:
                os.killpg(task['process'].pid, signal.SIGTERM)
                task['process'].wait()
            if task['lock'] is not None:
                task['lock'].close()
    if failed:
        raise SystemExit(f'Failed trials: {failed}; {len(jobs)} not started')
    print(f'Ranked summary: {sweep / "summary.csv"}', flush=True)


if __name__ == '__main__':
    main()
