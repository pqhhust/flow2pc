"""CITE teacher evaluation follows the native MFM population convention."""
from types import SimpleNamespace
from pathlib import Path

import pytest
import torch
import yaml

from flow2pc.evaluation import metric_flow


@pytest.mark.parametrize('profile,dim,holdout', [('cite5', 5, 1), ('cite50', 50, 1), ('cite100', 100, 1),
                                                ('eb_pca5', 5, 1), ('eb_pca5', 5, 2), ('eb_pca5', 5, 3),
                                                ('cite5', 5, 2), ('cite50', 50, 2), ('cite100', 100, 2),
                                                ('multi5', 5, 1), ('multi50', 50, 1), ('multi100', 100, 1),
                                                ('multi5', 5, 2), ('multi50', 50, 2), ('multi100', 100, 2)])
def test_cite_uses_full_populations_and_mfm_coordinates(monkeypatch, profile, dim, holdout):
    frames = [torch.zeros(3, dim), torch.ones(4, dim), torch.full((2, dim), 2.),
              torch.full((2, dim), 3.), torch.full((2, dim), 4.)]
    data = SimpleNamespace(marginals=frames, heldout_indices=[holdout],
                           times=torch.linspace(0., 1., len(frames)),
                           normalization={}, source_info={'snapshots_sha256': 'snapshot'})
    teacher = SimpleNamespace(metadata={'dataset_profile': {'profile': profile}},
                              velocity=lambda x, t: torch.zeros_like(x))
    seen = {}

    def rollout(velocity, initial, times, options):
        assert torch.equal(initial, frames[holdout - 1])
        assert torch.allclose(times, data.times[[holdout - 1, holdout]])
        assert options['solver'] == 'euler_fixed' and options['ode_substeps'] == 100
        return torch.stack([initial, initial])

    def distance(target, predicted, *, order):
        seen['target'] = target
        assert order == 1 and len(target) == len(frames[holdout]) and len(predicted) == len(frames[holdout - 1])
        return 0.25

    monkeypatch.setattr(metric_flow, '_rollout', rollout)
    monkeypatch.setattr(metric_flow, 'emd', distance)
    report = metric_flow._evaluate_mmfm_cite(teacher, data, {'samples': 1}, 'cpu')
    if dim == 5:
        all_data = torch.cat(frames).double()
        assert torch.allclose(seen['target'], (frames[holdout].double() - all_data.mean(0)) / all_data.std(0, unbiased=False))
        assert report['protocol']['normalization_scope'] == 'all_marginals_including_holdout'
    else:
        assert torch.equal(seen['target'], frames[holdout].double())
    assert report['test_EMD'] == report['teacher_ode_emd_heldout'] == 0.25
    assert report['by_time'][str(holdout)]['source_index'] == holdout - 1


@pytest.mark.parametrize('profile', [
    'cite5', 'cite50', 'multi5', 'multi100', 'eb_pca5', 'eb_pca50', 'eb_phate2',
])
def test_teacher_dispatch_uses_shared_snapshot_evaluation(monkeypatch, tmp_path, profile):
    from flow2pc.pretrain.models.mmfm import adapter

    teacher = SimpleNamespace(metadata={'dataset_profile': {'profile': profile},
                                        'dataset_config': {'name': 'mfm_snapshots'}, 'flow_sha256': 'abc'})
    data = object()
    monkeypatch.setattr(adapter, 'load_teacher', lambda *args: teacher)
    monkeypatch.setattr(adapter, 'load_teacher_data', lambda *_: data)
    monkeypatch.setattr(metric_flow, 'dataset_tag', lambda *_: profile)
    monkeypatch.setattr(metric_flow, 'atomic_json', lambda *_: None)
    monkeypatch.setattr(metric_flow, '_evaluate_mmfm_cite',
                        lambda *args: {'path': 'full'})
    seen = {}
    def shared(student, loaded, loaded_data, settings, device, destination, **kwargs):
        seen.update(settings)
        return {'path': 'shared'}
    monkeypatch.setattr(metric_flow, 'evaluate', shared)
    settings = {'samples': 128, 'ode_substeps': 16}
    report = metric_flow.evaluate_teacher_checkpoint(tmp_path / 'best.pt', settings=settings)
    assert report['path'] == 'shared'
    assert seen == settings


@pytest.mark.parametrize('family', ['cite', 'multi'])
@pytest.mark.parametrize('dim', [5, 50, 100])
@pytest.mark.parametrize('suffix', ['', '_holdout2'])
def test_single_cell_presets_use_snapshot_and_matching_checkpoint(family, dim, suffix):
    root = Path(__file__).resolve().parents[1]
    name = f'{family}{dim}{suffix}'
    pretrain = yaml.safe_load((root / f'configs/pretrain/mmfm/mmfm_{name}.yaml').read_text())
    evaluation = yaml.safe_load((root / f'configs/evaluate/mmfm/mmfm_{name}_teacher.yaml').read_text())
    assert pretrain['data']['name'] == 'mfm_snapshots'
    assert evaluation['evaluation']['checkpoint'] == pretrain['output']['dir'] + '/checkpoints/best.pt'
