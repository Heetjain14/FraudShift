import json
from pathlib import Path

import pytest

from fraudshift.experiments import orchestrator
from fraudshift.experiments.adapter_validation import synthetic_plan
from fraudshift.experiments.disk_adapter import prepare_dataset


def test_real_orchestration_is_fail_closed(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(orchestrator, "verify_bundle", lambda _: called.append("verify"))
    with pytest.raises(PermissionError, match="not activated"):
        orchestrator.run_frozen_comparison(tmp_path, tmp_path, comparison_id="real-blocked")
    assert called == []


def test_frozen_contract_requires_all_models_and_seeds():
    with pytest.raises(orchestrator.OrchestrationError, match="both seeds"):
        orchestrator._required((13,), orchestrator.MODELS)
    assert len(orchestrator._required(orchestrator.POLICY["seeds"], orchestrator.MODELS)) == 8


def test_failure_state_is_published_without_success_report(tmp_path, monkeypatch):
    bundle = tmp_path / "experiments" / "comparisons" / "synthetic-unique"
    bundle.mkdir(parents=True)
    monkeypatch.setattr(orchestrator, "verify_bundle", lambda _: {"synthetic": True})
    monkeypatch.setattr(orchestrator, "require_resources", lambda *args, **kwargs: None)
    def fail(*args, **kwargs):
        raise KeyboardInterrupt("synthetic cancellation")
    monkeypatch.setattr(orchestrator, "run_synthetic_workers", fail)
    with pytest.raises(KeyboardInterrupt):
        orchestrator.run_frozen_comparison(bundle, tmp_path,
                                            comparison_id="synthetic-unique", synthetic=True)
    state = json.loads((bundle / "comparison_state.json").read_text())
    assert state["state"] == "INTERRUPTED"
    assert not (bundle / "comparison_report.json").exists()


def test_success_publishes_only_after_worker_return(tmp_path, monkeypatch):
    bundle = tmp_path / "experiments" / "comparisons" / "synthetic-unique"
    bundle.mkdir(parents=True)
    monkeypatch.setattr(orchestrator, "verify_bundle", lambda _: {"synthetic": True})
    monkeypatch.setattr(orchestrator, "require_resources", lambda *args, **kwargs: None)
    monkeypatch.setattr(orchestrator, "run_synthetic_workers", lambda *args, **kwargs: [bundle])
    report = bundle / "comparison_report.json"
    monkeypatch.setattr(orchestrator, "publish_comparison", lambda *args, **kwargs: report)
    result = orchestrator.run_frozen_comparison(bundle, tmp_path,
                                                 comparison_id="synthetic-unique", synthetic=True)
    assert result == report
    state = json.loads((bundle / "comparison_state.json").read_text())
    assert state["state"] == "COMPLETE"


def test_synthetic_end_to_end_publishes_machine_report(tmp_path):
    def probe(_):
        return {"free_disk": 20 * 2**30, "available_ram": 8 * 2**30, "rss": 200 * 2**20}

    plan = synthetic_plan(tmp_path, "orchestrator-data", rows=160)
    bundle = prepare_dataset(plan, tmp_path, "orchestrator-bundle", synthetic=True,
                             probe=probe, import_check=lambda: {"import_ok": True}, chunk_size=19)
    report = orchestrator.run_frozen_comparison(bundle, tmp_path,
                                                comparison_id="orchestrator-comparison",
                                                synthetic=True, timeout=180)
    payload = json.loads(report.read_text())
    assert payload["state"] == "COMPLETE"
    assert payload["synthetic"] is True
    assert len(payload["runs"]) == 8
    assert all(item["execution"]["policy"] == orchestrator.POLICY for item in payload["runs"])
