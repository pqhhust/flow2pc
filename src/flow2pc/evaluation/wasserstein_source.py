"""Wasserstein-to-teacher evaluation for MFM/MMFM student checkpoints."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from flow2pc.evaluation.metric_flow import _direct_samples, _metric_transform, _rollout, evaluation_seed
from flow2pc.evaluation.wasserstein import dataset_order, distance
from flow2pc.utils.experiment_protocols import benchmark, dataset_tag


def evaluate(teacher, student, data, settings, device, metadata):
    """Compare direct PC samples with teacher ODE samples, without real targets."""
    count = int(settings['samples'])
    seed = int(settings['seed'])
    batch = int(settings['batch_size'])
    if min(count, batch) < 1:
        raise ValueError('samples and batch_size must be positive')
    times = torch.as_tensor(data.times, dtype=torch.float32, device=device)
    indices = settings.get('time_indices')
    indices = list(range(len(times))) if indices is None else indices
    if not indices or indices != sorted(set(indices)) or any(i < 0 or i >= len(times) for i in indices):
        raise ValueError('Invalid time indices')
    transform, units = _metric_transform(data, {'metric_space': 'raw'})
    order = dataset_order(data)
    rows = []
    student.eval()
    for index in indices:
        # Use only the training population for the teacher's empirical initial law.
        origin = 0
        if settings.get('teacher_sampling') != 'native_otpfm' and benchmark(data)['rollout_origin'] == 'preceding_observed' and index in data.heldout_indices:
            origin = max(i for i in data.observed_indices if i < index)
        pool = data.train_marginals[origin]
        if len(pool) < count:
            raise ValueError(f'Initial training population at {origin} has fewer than {count} samples')
        generator = torch.Generator().manual_seed(seed + index)
        initial = pool[torch.randperm(len(pool), generator=generator)[:count]].flatten(1).to(device)
        with evaluation_seed(seed + index, device), torch.no_grad():
            if index == origin:
                generated = initial.cpu()
            elif settings.get('teacher_sampling') == 'native_otpfm':
                batches = []
                for source in initial.split(batch):
                    path, grid = teacher.sample(source, settings.get('native_steps', 16))
                    matches = torch.nonzero(torch.isclose(grid.cpu(), times[index].cpu(), atol=1e-6, rtol=0)).flatten()
                    if len(matches) != 1:
                        raise ValueError('Requested time is not on the native OTP-FM sampling grid; adjust --native-steps')
                    batches.append(path[int(matches[0])].detach().cpu())
                generated = torch.cat(batches)
            else:
                generated = _rollout(teacher.velocity, initial, times[[origin, index]],
                                     {**settings, 'solver': 'rk4'})[-1]
        with evaluation_seed(seed + 100000 + index, device), torch.no_grad():
            predicted = _direct_samples(student, count, times[index], settings)
        result = distance(transform(generated), transform(predicted), order=order,
                          solver=settings['solver'], regularization=settings['regularization'],
                          tolerance=settings['tolerance'], max_iterations=settings['max_iterations'],
                          max_memory_bytes=settings['max_memory_bytes'])
        rows.append({**metadata, 'dataset': dataset_tag(data), 'dimension': int(data.dim),
                     'time_index': index, 'model_time': float(times[index]),
                     'physical_time': (float(data.metadata.physical_times[index]) if hasattr(data, 'metadata') else None),
                     'source_index': origin, 'source_split': 'train', 'coordinate_space': units,
                     'samples': count, 'seed': seed, **result})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--student-checkpoint', required=True)
    parser.add_argument('--distill-config', help='ALI-CFM/OTP-FM distillation config')
    parser.add_argument('--native-steps', type=int, default=16)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--samples', type=int, default=512)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--time-indices', type=int, nargs='+')
    parser.add_argument('--solver', choices=['exact', 'sinkhorn'], default='exact')
    parser.add_argument('--regularization', type=float, default=0.1)
    parser.add_argument('--tolerance', type=float, default=1e-9)
    parser.add_argument('--max-iterations', type=int, default=10000)
    parser.add_argument('--max-memory-bytes', type=int, default=536870912)
    args = parser.parse_args()
    out = Path(args.output_dir)
    if out.exists():
        raise FileExistsError(f'Choose a new output directory: {out}')
    from flow2pc.distill.runner import _identity, load_resources, verify_student_identity
    from flow2pc.distill.student import build_student_from_config
    from flow2pc.utils.experiment import ExperimentConfig
    from flow2pc.utils.mfm_mmfm_config import checkpoint_training_config, validate_config
    from flow2pc.utils.checkpoint import sha256
    path = Path(args.student_checkpoint)
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if args.distill_config:
        from flow2pc.utils.config import load_config
        from flow2pc.distill.runner import prepare
        from flow2pc.distill.student import build_student
        from flow2pc.data.base import heldout_indices
        config = load_config(args.distill_config)
        if config['stage'] != 'distill':
            raise ValueError('Expected ALI-CFM/OTP-FM distillation config')
        config['distillation']['device'] = args.device
        teacher, dataset, _ = prepare(config)
        binding = checkpoint['binding']
        if binding['teacher_sha256'] != sha256(config['teacher']['checkpoint']) or binding['dataset'] != dataset.contract():
            raise ValueError('Teacher checkpoint or dataset differs from student binding')
        for field, key in [('legacy_metadata', 'legacy_metadata_sha256'),
                           ('generator_checkpoint', 'generator_sha256')]:
            saved = config['teacher'].get(field)
            if binding.get(key) != (sha256(saved) if saved else None):
                raise ValueError(f'{field} differs from student checkpoint binding')
        if binding['student'] != config['student']:
            raise ValueError('Student settings differ from checkpoint binding')
        model_config = checkpoint['model_config']
        student = build_student(model_config['parents'], config['student']['params'],
                                clamp_derivative=model_config.get('clamp_scale_derivative', False)).to(args.device)
        data = SimpleNamespace(metadata=dataset.metadata, dim=dataset.dim,
                               times=torch.tensor(dataset.metadata.model_times),
                               preprocessing=dataset.preprocessing,
                               observed_indices=list(dataset.observed),
                               heldout_indices=heldout_indices(dataset),
                               train_marginals=[dataset.get_marginal(i, 'train').materialize()
                                                for i in range(len(dataset.metadata.model_times))])
        method = teacher.manifest['method']
        if method not in ('alicfm', 'otpfm'):
            raise ValueError('Expected ALI-CFM or OTP-FM teacher')
        teacher_path = config['teacher']['checkpoint']
    else:
        if checkpoint.get('model_type') not in {'metric_pc_distill', 'mmfm_pc_distill'}:
            raise ValueError('ALI-CFM/OTP-FM checkpoints require --distill-config')
        config = ExperimentConfig(**checkpoint_training_config(checkpoint))
        validate_config(config)
        teacher, data = load_resources(config, torch.device(args.device))
        verify_student_identity(checkpoint.get('identity'), _identity(teacher, data), label='Student checkpoint')
        student = build_student_from_config(checkpoint['model_config']).to(args.device)
        method = config.teacher['name']
        teacher_path = config.teacher['checkpoint_path']
    student.load_state_dict(checkpoint['state_dict'], strict=True)
    settings = vars(args).copy()
    settings['ode_substeps'] = 16
    settings['solver'] = args.solver
    # ODE integration and OT have separate solver settings.
    settings['ot_solver'] = settings['solver']
    settings['teacher_sampling'] = 'native_otpfm' if method == 'otpfm' else 'ode'
    metadata = {'teacher': method, 'student': checkpoint['model_config']['name'],
                'teacher_checkpoint': str(teacher_path),
                'student_checkpoint': str(path.resolve()), 'student_sha256': sha256(path)}
    rows = evaluate(teacher, student, data, settings, args.device, metadata)
    out.mkdir(parents=True, exist_ok=False)
    report = {'rows': rows, 'mean': float(np.mean([r['value'] for r in rows])),
              'mean_policy': 'equal weight per selected time point', 'settings': settings}
    (out / 'wasserstein_source.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    with (out / 'wasserstein_source.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib.pyplot as plt
    plt.plot([r['model_time'] for r in rows], [r['value'] for r in rows], marker='o')
    plt.xlabel('Model time')
    plt.ylabel(f"W{rows[0]['order']} to teacher ({rows[0]['interpretation']})")
    plt.tight_layout()
    plt.savefig(out / 'wasserstein_source.png')
    plt.close()


if __name__ == '__main__':
    main()
