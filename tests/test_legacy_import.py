import json
from pathlib import Path

import pytest

from fraudshift.experiments.legacy_import import import_legacy, legacy_records
from fraudshift.experiments.registry import ExperimentRegistry

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS = {"average_precision": 0.2, "roc_auc": 0.7, "precision": 0.3, "recall": 0.4, "f1": 0.34,
           "brier_score": 0.1, "alert_budgets": {}, "calibration_deciles": []}


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def splits(fraud=False):
    out = {n: {"rows": 10 + i, "time_min": i, "time_max": i + 1} for i, n in enumerate(("train", "validation", "test"))}
    if fraud:
        for v in out.values():
            v["fraud"] = 1
    return out


@pytest.fixture
def fake_project(tmp_path):
    base = {"seed": 42, "splits": splits(), "decision_threshold": 0.5,
            "validation_metrics": METRICS, "test_metrics": METRICS}
    write(tmp_path / "artifacts/baseline/baseline_evaluation.json",
          {**base, "sampling": {"modulus": 5}, "feature_columns": ["TransactionDT", "a"], "configuration": {"alpha": 1}})
    (tmp_path / "artifacts/baseline/baseline_model.joblib").write_bytes(b"x")
    write(tmp_path / "artifacts/mlp/mlp_evaluation.json",
          {**base, "sample": {"modulus": 5}, "features": ["a", "b"], "configuration": {"hidden_size": 8}})
    (tmp_path / "artifacts/mlp/mlp_model.pt").write_bytes(b"y")
    write(tmp_path / "artifacts/gnn/gnn_evaluation.json",
          {"seed": 42, "eligible_labeled_rows": 33, "splits": splits(True), "architecture": {"layers": 2},
           "graph": {"edge_count": 1}, "epoch_losses": [0.9], "decision_threshold": 0.4,
           "validation_metrics": METRICS, "test_metrics": METRICS, "runtime_seconds": 12.5, "device": "cpu"})
    write(tmp_path / "artifacts/gnn/gnn_preprocessing.json", {"feature_columns": ["TransactionDT", "a"]})
    (tmp_path / "artifacts/gnn/gnn_model.pt").write_bytes(b"z")
    write(tmp_path / "artifacts/analysis/common_holdout_comparison.json",
          {"dataset": "d", "holdout": {"rows": 5, "fraud_rows": 1, "time_min": 1, "time_max": 2},
           "thresholds": {"SGD": {"value": 0.9}}, "metrics": {"SGD": METRICS},
           "interpretation_limitations": ["different training regimes"]})
    return tmp_path


def test_legacy_runs_are_registered_unchanged_and_never_called_fair(fake_project):
    registry = ExperimentRegistry(fake_project / "experiments/runs")
    written = import_legacy(fake_project, registry)
    assert len(written) == 4
    for run in registry.list():
        assert run["kind"] == "legacy_import"
        assert run["comparable_under_fair_protocol"] is False
        assert all(len(a["sha256"]) == 64 for a in run["artifacts"])
    gnn = registry.get("legacy-v0-1-graphsage")
    assert gnn["resources"]["total_run_seconds_reported_by_run"] == 12.5
    assert gnn["resources"]["peak_rss_mb"] is None  # not measured originally, so not invented
    assert gnn["features"]["includes_TransactionDT"] is True
    assert registry.get("legacy-v0-1-mlp")["features"]["includes_TransactionDT"] is False


def test_import_is_idempotent_and_does_not_touch_source_artifacts(fake_project):
    registry = ExperimentRegistry(fake_project / "experiments/runs")
    before = (fake_project / "artifacts/gnn/gnn_evaluation.json").read_bytes()
    import_legacy(fake_project, registry)
    assert import_legacy(fake_project, registry) == []
    assert (fake_project / "artifacts/gnn/gnn_evaluation.json").read_bytes() == before


@pytest.mark.skipif(
    not (PROJECT_ROOT / "artifacts/gnn/gnn_evaluation.json").is_file(),
    reason="real v0.1 artifacts are git-ignored and absent from this checkout",
)
def test_real_legacy_runs_reproduce_published_readme_numbers():
    by_id = {r.run_id: r for r in legacy_records(PROJECT_ROOT)}
    common = by_id["legacy-v0-1-common-holdout-comparison"].metrics["holdout_by_model"]
    assert round(common["GraphSAGE"]["average_precision"], 4) == 0.1713
    assert round(common["MLP"]["average_precision"], 4) == 0.1784
    assert round(common["SGD"]["average_precision"], 4) == 0.1546
    assert by_id["legacy-v0-1-graphsage"].split["train_rows"] == 414_446


def test_baseline_report_is_generated_only_from_registered_runs(fake_project):
    from fraudshift.experiments.baseline_report import render

    registry = ExperimentRegistry(fake_project / "experiments/runs")
    import_legacy(fake_project, registry)
    text = render(registry)
    assert "Nothing here was re-run" in text
    assert "not a controlled experiment" in text
    assert "| graphsage | 10 | 11 | 12 |" in text  # row counts come from the registered run
