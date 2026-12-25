"""Native MFM EB data loading contracts; run only on explicit request."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from flow2pc.data.metric_common import load_temporal


def test_explicit_eb_h5ad_uses_pca_and_sample_labels(tmp_path, monkeypatch):
    source = tmp_path / "ebdata_v3.h5ad"
    source.touch()
    closed = []
    values = np.asarray([[1., 2., 8.], [3., 4., 9.], [5., 6., 10.]], dtype=np.float32)
    archive = SimpleNamespace(
        obsm={"X_pca": values},
        obs=pd.DataFrame({"sample_labels": pd.Categorical(["t0", "t1", "t0"], categories=["t0", "t1"])}),
        file=SimpleNamespace(close=lambda: closed.append(True)),
    )
    monkeypatch.setitem(sys.modules, "anndata", SimpleNamespace(read_h5ad=lambda *args, **kwargs: archive))
    frames, labels, normalization, files = load_temporal(
        "eb", {"data_dir": str(source)}, {"args": {"dim": 2, "whiten": False}})
    assert labels == ["t0", "t1"]
    np.testing.assert_array_equal(frames[0].numpy(), values[[0, 2], :2])
    np.testing.assert_array_equal(frames[1].numpy(), values[[1], :2])
    assert normalization == {} and files == [source] and closed == [True]
