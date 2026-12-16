import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from fraudshift.experiments.registry import ExperimentRegistry, ResourceMonitor, RunRecord, new_run_id


def make_run(run_id="exp-000001-demo", fair=False, split=None, holdout_ap=0.5):
    return RunRecord(
        run_id=run_id, kind="experiment", model="demo", label="demo", provenance="unit test",
        split=split if split is not None else {"train_rows": 10},
        metrics={"holdout": {"average_precision": holdout_ap, "roc_auc": 0.7}},
        comparable_under_fair_protocol=fair,
    )


def test_record_get_list_roundtrip(tmp_path):
    registry = ExperimentRegistry(tmp_path)
    registry.record(make_run())
    assert registry.get("exp-000001-demo")["metrics"]["holdout"]["average_precision"] == 0.5
    assert [r["run_id"] for r in registry.list()] == ["exp-000001-demo"]


def test_runs_are_immutable(tmp_path):
    registry = ExperimentRegistry(tmp_path)
    registry.record(make_run())
    with pytest.raises(FileExistsError):
        registry.record(make_run(holdout_ap=0.9))
    assert registry.get("exp-000001-demo")["metrics"]["holdout"]["average_precision"] == 0.5


def test_validation_rejects_bad_runs_and_path_tricks(tmp_path):
    registry = ExperimentRegistry(tmp_path)
    with pytest.raises(ValueError, match="split_id"):
        registry.record(make_run(fair=True))
    with pytest.raises(ValueError):
        registry.get("../escape")
    bad = make_run()
    bad.kind = "mystery"
    with pytest.raises(ValueError, match="Unknown run kind"):
        registry.record(bad)


def test_compare_flags_runs_that_are_not_fair_protocol(tmp_path):
    registry = ExperimentRegistry(tmp_path)
    registry.record(make_run("exp-000001-a", fair=True, split={"split_id": "abc", "train_rows": 5}))
    registry.record(make_run("exp-000002-b"))
    table = registry.compare(["exp-000001-a", "exp-000002-b"])
    assert "| yes |" in table and "| NO |" in table
    assert "do not read differences" in table
    assert "—" in table  # unknown metrics are shown as missing, never invented


def test_new_run_ids_are_valid_and_unique():
    ids = {new_run_id("exp", "Hello World!") for _ in range(20)}
    assert len(ids) == 20
    for run_id in ids:
        make_run(run_id).validate()


def test_new_run_ids_are_unique_for_concurrent_callers():
    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(lambda _: new_run_id("exp", "concurrent"), range(200)))
    assert len(ids) == len(set(ids)) == 200


def test_resource_monitor_reports_time_and_never_imports_torch():
    had_torch = "torch" in sys.modules
    with ResourceMonitor() as monitor:
        sum(range(1000))
    assert monitor.result["wall_seconds"] >= 0
    assert monitor.result["peak_gpu_mb"] is None or had_torch
    assert ("torch" in sys.modules) == had_torch
