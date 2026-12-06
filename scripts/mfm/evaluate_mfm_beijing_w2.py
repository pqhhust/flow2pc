#!/usr/bin/env python3
"""Evaluate a trained Beijing MFM snapshot teacher on train, validation and holdouts."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))


def evaluate(run_dir, device='cuda:0', steps=100):
    import numpy as np
    import torch
    import yaml
    from flow2pc.data.mfm_snapshots import load
    from flow2pc.evaluation.ode import emd
    from flow2pc.pretrain.models.mfm.snapshots import load_teacher
    from flow2pc.evaluation.mfm_test_emd import evaluate_run
    from flow2pc.utils.checkpoint import atomic_json

    run_dir = Path(run_dir).resolve()
    pair = json.loads((run_dir / 'teacher_pair.json').read_text())
    binding = pair['binding']
    if binding['profile'] != 'beijing' or steps < 1:
        raise ValueError('Expected a Beijing teacher and positive steps')
    config = yaml.safe_load((run_dir / 'resolved_config.yaml').read_text())
    teacher = load_teacher({'checkpoint_path': str(run_dir / 'checkpoints/flow.pt'),
                            'geopath_checkpoint': str(run_dir / 'checkpoints/geopath.pt'),
                            'repo_path': config['model']['params']['source_root']}, device)
    data = load({'data_dir': binding['prepared_path']},
                {'teacher_metadata': {'snapshot_identity': binding['snapshot_identity']}})
    mean = torch.as_tensor(data.normalization['mean'], dtype=torch.float64)
    scale = torch.as_tensor(data.normalization['scale'], dtype=torch.float64)
    times = binding['model_times']
    reports = {}
    for split, clouds in (('train', data.train_marginals), ('validation', data.validation_marginals)):
        state = clouds[0].to(device)
        points = []
        with torch.no_grad():
            for index, (left, right) in enumerate(zip(times[:-1], times[1:], strict=True), 1):
                dt = (right - left) / steps
                for step in range(steps):
                    state = state + dt * teacher.velocity(state, left + step * dt)
                    if not torch.isfinite(state).all():
                        raise FloatingPointError(f'Nonfinite {split} rollout at {index}')
                if index in data.heldout_indices:
                    continue
                target = clouds[index].double() * scale + mean
                prediction = state.cpu().double() * scale + mean
                points.append({'index': index, 'label': data.source_info['labels'][index],
                               'model_time': right, 'target_count': len(target),
                               'w2': emd(target, prediction, order=2)})
        if not points:
            raise ValueError('No observed times to evaluate')
        report = {'metric': 'uniform_mass_euclidean_w2',
                  'scope': f'{split} rows at observed times; rollout from earliest {split} marginal; excludes initial time and temporal holdouts',
                  'coordinate_space': 'original units, micrograms per cubic meter',
                  'source_count': len(clouds[0]), 'steps_per_interval': steps,
                  'snapshot_identity': binding['snapshot_identity'],
                  'flow_sha256': pair['files']['flow']['sha256'],
                  'mean_w2': float(np.mean([p['w2'] for p in points])),
                  'final_w2': points[-1]['w2'], 'per_time': points}
        atomic_json(run_dir / f'{split}_rollout_w2_initial_protocol.json', report)
        reports[split] = report
    holdout = evaluate_run(run_dir, device=device, steps=steps)
    if holdout['metric'] != 'uniform_mass_euclidean_w2':
        raise ValueError('Expected W2 holdout report')
    summary = {'seed': config['seed'], 'metric': 'uniform_mass_euclidean_w2',
               'coordinate_space': 'original units, micrograms per cubic meter',
               'rest_train_mean_w2': reports['train']['mean_w2'],
               'train_mean_w2': reports['train']['mean_w2'],
               'rest_validation_mean_w2': reports['validation']['mean_w2'],
               'holdout_mean_w2': holdout['test_EMD_raw'],
               'holdout_w2': {i: x['test_EMD_raw'] for i, x in holdout['holdouts'].items()},
               'holdout_baseline_w2': {i: x['baseline_EMD_raw'] for i, x in holdout['holdouts'].items()},
               'protocol': {'train': reports['train']['scope'], 'validation': reports['validation']['scope'],
                            'holdout': 'full earliest marginal, Dopri5 to exact observation times',
                            'w2_population_policy': holdout['w2_population_policy'],
                            'train_validation_steps_per_interval': steps},
               'run_dir': str(run_dir)}
    atomic_json(run_dir / 'summary_w2_initial_protocol.json', summary)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--steps', type=int, default=100)
    args = parser.parse_args()
    evaluate(args.run_dir, args.device, args.steps)


if __name__ == '__main__':
    main()
