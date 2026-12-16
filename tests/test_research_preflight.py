import json

from fraudshift.experiments import research_preflight


def test_preflight_is_read_only_and_reports_blockers(tmp_path, monkeypatch):
    monkeypatch.setattr(research_preflight, "resources", lambda _: {
        "available_ram": 3 * 2**30, "free_disk": 10 * 2**30, "rss": 100 * 2**20})
    monkeypatch.setattr(research_preflight, "torch_probe", lambda: {
        "import_ok": True, "version": "test", "cuda_build": None})
    result = research_preflight.run(tmp_path, torch_attempts=2)
    assert result["ready"] is False
    assert any("missing required path" in item for item in result["failures"])
    assert any("available RAM" in item for item in result["failures"])
    assert result["training_started"] is False
    assert result["artifacts_modified"] is False


def test_preflight_torch_failure_is_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr(research_preflight, "resources", lambda _: {
        "available_ram": 8 * 2**30, "free_disk": 10 * 2**30, "rss": 100 * 2**20})
    monkeypatch.setattr(research_preflight, "torch_probe", lambda: {
        "import_ok": False, "error": "WinError 4551"})
    result = research_preflight.run(tmp_path, torch_attempts=2)
    assert result["ready"] is False
    assert "PyTorch import reliability check failed" in result["failures"]
    assert len(result["torch_attempts"]) == 2
