"""Multi snapshots keep held-out rows out of training and normalization."""
import numpy as np

from flow2pc.data.mfm_snapshots import split_and_normalize


def test_holdout_two_excluded_from_split_and_normalization():
    clouds = [np.full((10, 2), float(i)) for i in range(4)]
    spec = {'holdouts': [2], 'standardize': True, 'dim': 2}
    _, splits, normalization = split_and_normalize(clouds, spec, seed=42)
    assert not len(splits[2]['train']) and not len(splits[2]['validation'])
    assert normalization['fit_time_indices'] == [0, 1, 3]
    assert normalization['mean'] == [4 / 3, 4 / 3]
