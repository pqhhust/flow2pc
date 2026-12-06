"""Result-writer regressions; execute only with test authorization."""

import csv

import pytest

from flow2pc.experiments.io import write_csv


def test_mixed_experiment_rows_keep_union_of_columns(tmp_path):
    path = tmp_path / "dataset_audit.csv"
    rows = [
        {"experiment": "e3_1", "dataset": "beijing", "n_evaluated": 128},
        {"experiment": "e3_1", "dataset": "cite50", "n_evaluated": 128,
         "state_dimension": 50, "training_rows_used_for_scoring_fit": 512},
    ]
    write_csv(path, rows)
    with path.open() as stream:
        reader = csv.DictReader(stream)
        saved = list(reader)
        assert reader.fieldnames == ["experiment", "dataset", "n_evaluated",
                                     "state_dimension", "training_rows_used_for_scoring_fit"]
    assert saved[0]["state_dimension"] == ""
    assert saved[1]["state_dimension"] == "50"
    assert saved[1]["training_rows_used_for_scoring_fit"] == "512"


def test_report_publishes_final_state_even_when_csv_write_fails(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from flow2pc.experiments import parallel

    def broken(*args, **kwargs):
        raise ValueError("CSV failure")

    monkeypatch.setattr(parallel, "write_csv", broken)
    args = SimpleNamespace(output_root=tmp_path, experiment="e3_all")
    with pytest.raises(ValueError, match="CSV failure"):
        parallel.report(args, [], [], "aborted")
    status = json.loads((tmp_path / "_launcher/status.json").read_text())
    assert status["status"] == "aborted"
    assert status["active"] == []
