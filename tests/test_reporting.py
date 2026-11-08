import json

import pytest

from fraudshift.reporting import load_evaluation_reports


def test_load_evaluation_reports_keeps_common_and_original_results_separate(tmp_path):
    common_path = tmp_path / "common.json"
    original_path = tmp_path / "baseline.json"
    common = {
        "report_type": "common_holdout_comparison",
        "holdout": {"rows": 12, "time_min": 100, "time_max": 200},
        "thresholds": {"sgd": 0.7},
        "metrics": {"sgd": {"average_precision": 0.3}},
        "interpretation_limitations": ["Does not establish GNN superiority."],
    }
    original = {"test_rows": 5, "test_metrics": {"average_precision": 0.9}}
    common_path.write_text(json.dumps(common), encoding="utf-8")
    original_path.write_text(json.dumps(original), encoding="utf-8")

    reports = load_evaluation_reports(common_path, {"baseline": original_path})

    assert reports["common_holdout"] == common
    assert reports["common_holdout"]["holdout"]["rows"] == 12
    assert reports["original_evaluations"]["baseline"] == original
    assert reports["original_evaluations"]["baseline"]["test_rows"] == 5
    assert reports["common_holdout"]["metrics"]["sgd"]["average_precision"] == 0.3
    assert reports["original_evaluations"]["baseline"]["test_metrics"]["average_precision"] == 0.9


def test_load_evaluation_reports_rejects_wrong_common_report_type(tmp_path):
    report = tmp_path / "wrong.json"
    report.write_text(json.dumps({"test_metrics": {}}), encoding="utf-8")

    with pytest.raises(ValueError, match="Not a common-holdout"):
        load_evaluation_reports(report, {})
