"""Metadata contracts only; do not execute without test authorization."""

import importlib
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_shortlist_preserves_recipes_without_crossing_their_hyperparameters(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    pilot = importlib.import_module("run_source_nll_pilot")
    paths = [ROOT / "configs/distill/alicfm/source_anchor/short_budget" / f"rank{rank:02d}"
             / f"alicfm_{dataset}_hclt.yaml"
             for rank in range(1, 6) for dataset in ("st", "cite100")]
    args = pilot.parser().parse_args([
        "--method", "alicfm", "--datasets", "st", "cite100",
        "--recipe-configs", *map(str, paths), "--training-seeds", "0", "1", "2", "3",
        "--step-budgets", "10000", "15000", "--configs-per-dataset", "40",
        "--direct-pc-only", "--output-root", str(tmp_path),
    ])
    runs = pilot.build_runs(args)
    assert len(runs) == len({r.output for r in runs}) == 80
    assert [r.dataset for r in runs] == ["st", "cite100"] * 40
    assert [r.name for r in runs] == [r.name for r in pilot.build_runs(args)]
    counts = Counter()
    for run in runs:
        cfg = run.config
        d = cfg["distillation"]
        assert d["checkpoint_selection"] == "validation_objective"
        assert "init_checkpoint" not in d and "observed_nll_weight" not in d
        assert cfg["evaluation"]["direct_pc_only"] is True
        assert cfg["logging"]["project"] == "flow2pc"
        matches = [p for p in paths if p.name == f"alicfm_{run.dataset}_hclt.yaml"
                   and pilot.sweep.load_config(p)["student"] == cfg["student"]
                   and all(pilot.sweep.load_config(p)["distillation"][k] == d[k]
                           for k in ("source_nll_weight", "lr", "sampler", "validation_scope"))]
        assert len(matches) == 1
        preset = pilot.sweep.load_config(matches[0])
        assert cfg["teacher"] == preset["teacher"]
        assert cfg["evaluation"] == preset["evaluation"]
        counts[str(matches[0]), cfg["seed"], d["steps"]] += 1
    assert len(counts) == 80 and set(counts.values()) == {1}
    assert not list(tmp_path.iterdir())


def test_explicit_recipes_must_cover_the_requested_datasets(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    pilot = importlib.import_module("run_source_nll_pilot")
    path = ROOT / "configs/distill/alicfm/source_anchor/short_budget/rank01/alicfm_st_hclt.yaml"
    args = pilot.parser().parse_args([
        "--method", "alicfm", "--datasets", "st", "cite100", "--recipe-configs", str(path),
    ])
    with pytest.raises(ValueError, match="cover every"):
        pilot.build_runs(args)
