import builtins
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraudshift.api import (
    PYTORCH_APPLICATION_CONTROL_MESSAGE,
    InferenceService,
    create_app,
)


class StubInferenceService:
    def health(self):
        return {"status": "ok", "models": {"sgd": {"available": True}}}

    def metadata(self):
        return {"sgd": {"available": True, "threshold": 0.5}}

    def reports(self):
        return {
            "common_holdout": {"report_type": "common_holdout_comparison", "holdout": {"rows": 20}},
            "original_evaluations": {"sgd": {"splits": {"test": {"rows": 10}}}},
        }

    def score(self, model, frame):
        if "amount" not in frame:
            raise ValueError("Input is missing model features: amount")
        result = frame.copy()
        result["fraud_score"] = 0.75
        result["alert"] = True
        return result, 0.5


def make_client(tmp_path, **kwargs):
    return TestClient(create_app(tmp_path, StubInferenceService(), **kwargs))


def test_api_health_reports_and_comparison_separation(tmp_path):
    client = make_client(tmp_path)

    assert client.get("/api/health").json()["status"] == "ok"
    reports = client.get("/api/reports").json()
    assert reports["common_holdout"]["holdout"]["rows"] == 20
    assert reports["original_evaluations"]["sgd"]["splits"]["test"]["rows"] == 10


def test_metadata_does_not_claim_neural_runtime_loaded(tmp_path):
    class MetadataOnlyService(InferenceService):
        def _load_sgd(self, directory):
            return {'artifact': {'decision_threshold': .5, 'feature_columns': ['amount']}}
        def _load_mlp_metadata(self, directory):
            return {'threshold': .5, 'required_columns': ['amount']}
        def _load_gnn_metadata(self, directory):
            return {'threshold': .5, 'required_columns': ['amount']}
        def _load_mlp(self, directory):
            raise AssertionError('Metadata must never probe a neural runtime.')
        _load_gnn = _load_mlp
    service = MetadataOnlyService(tmp_path)
    health, models = service.health(), service.metadata()
    assert health['models']['sgd']['runtime_state'] == models['sgd']['runtime_state'] == 'loaded'
    for key in ('mlp', 'graphsage'):
        assert models[key]['available'] is True  # Preserved metadata-availability contract.
        assert models[key]['runtime_state'] == health['models'][key]['runtime_state'] == 'unverified'
        assert 'not verified' in health['models'][key]['message']
    assert service._attempted == {'sgd'}


def test_failed_runtime_is_reported_unavailable(tmp_path):
    service = InferenceService(tmp_path)
    def unavailable():
        raise RuntimeError('Synthetic failure; no actual runtime import.')
    service._try_load('mlp', unavailable)
    assert service._status['mlp']['runtime_state'] == 'unavailable'
    assert service._status['mlp']['available'] is False


def test_api_scores_csv_and_returns_threshold_alerts(tmp_path):
    client = make_client(tmp_path)

    response = client.post(
        "/api/score",
        data={"model": "sgd"},
        files={"file": ("transactions.csv", b"amount,TransactionDT\n12.5,100\n", "text/csv")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["row_count"] == payload["alert_count"] == 1
    assert payload["threshold"] == 0.5
    assert payload["rows"][0]["fraud_score"] == 0.75
    assert payload["rows"][0]["alert"] is True


def test_api_rejects_bad_model_missing_features_bad_csv_and_large_file(tmp_path):
    client = make_client(tmp_path, max_upload_bytes=40)

    bad_model = client.post(
        "/api/score", data={"model": "unknown"},
        files={"file": ("transactions.csv", b"amount\n1\n", "text/csv")},
    )
    missing = client.post(
        "/api/score", data={"model": "sgd"},
        files={"file": ("transactions.csv", b"wrong\n1\n", "text/csv")},
    )
    malformed = client.post(
        "/api/score", data={"model": "sgd"},
        files={"file": ("transactions.csv", b'a,b\n"bad,1', "text/csv")},
    )
    oversized = client.post(
        "/api/score", data={"model": "sgd"},
        files={"file": ("transactions.csv", b"amount\n" + b"1" * 80, "text/csv")},
    )

    assert bad_model.status_code == 422
    assert missing.status_code == 422 and "amount" in missing.json()["detail"]
    assert malformed.status_code == 422
    assert oversized.status_code == 413


def test_api_rejects_non_csv_and_excessive_row_count(tmp_path):
    client = make_client(tmp_path, max_upload_rows=1)
    wrong_extension = client.post(
        "/api/score", data={"model": "sgd"},
        files={"file": ("transactions.txt", b"amount\n1", "text/plain")},
    )
    too_many_rows = client.post(
        "/api/score", data={"model": "sgd"},
        files={"file": ("transactions.csv", b"amount\n1\n2\n", "text/csv")},
    )
    assert wrong_extension.status_code == 422
    assert too_many_rows.status_code == 413


def build_synthetic_artifact_root(root: Path) -> Path:
    """Tiny stand-in for the git-ignored artifacts/ tree so the test needs no real model files."""
    import json

    import numpy as np

    from fraudshift.baseline import train_evaluate_baseline

    frame = pd.DataFrame({
        "TransactionID": range(1, 241), "TransactionDT": [i // 2 for i in range(240)],
        "isFraud": [i % 2 for i in range(240)], "amount": [float(i) for i in range(240)],
    })
    train_evaluate_baseline(frame, root / "artifacts" / "baseline", seed=17, max_iter=20)
    mlp = root / "artifacts" / "mlp"
    mlp.mkdir(parents=True)
    (mlp / "mlp_evaluation.json").write_text(json.dumps(
        {"features": ["amount"], "decision_threshold": 0.5, "configuration": {"hidden_size": 8}}))
    (mlp / "mlp_model.pt").write_bytes(b"placeholder")
    gnn = root / "artifacts" / "gnn"
    gnn.mkdir(parents=True)
    (gnn / "gnn_evaluation.json").write_text(json.dumps(
        {"decision_threshold": 0.5, "graph": {"node_count": 3, "edge_count": 2}}))
    (gnn / "gnn_preprocessing.json").write_text(json.dumps({"feature_columns": ["amount"]}))
    (gnn / "gnn_model.pt").write_bytes(b"placeholder")
    np.save(gnn / "gnn_node_features.npy", np.zeros((3, 1), dtype=np.float32))
    np.save(gnn / "gnn_neighbor_indices.npy", np.zeros(2, dtype=np.uint32))
    return root


def test_api_starts_and_scores_baseline_when_pytorch_import_is_blocked(tmp_path):
    """Runs against synthetic artifacts, so it works on a fresh clone."""
    _run_blocked_torch_check(build_synthetic_artifact_root(tmp_path))


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "artifacts" / "gnn" / "gnn_node_features.npy").is_file(),
    reason="real v0.1 artifacts are git-ignored and absent from this checkout",
)
def test_api_pytorch_blocked_check_with_real_v01_artifacts():
    _run_blocked_torch_check(Path(__file__).resolve().parents[1])


def _run_blocked_torch_check(project_root: Path) -> None:
    script = textwrap.dedent(
        """
        import builtins
        import io
        import json
        import sys
        from pathlib import Path

        from fastapi.testclient import TestClient

        original_import = builtins.__import__
        def block_torch(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise OSError(4551, "An Application Control policy has blocked this file.")
            return original_import(name, *args, **kwargs)
        builtins.__import__ = block_torch

        from fraudshift.api import create_app

        assert "torch" not in sys.modules
        with TestClient(create_app(Path(sys.argv[1]))) as client:
            health = client.get("/api/health")
            assert health.status_code == 200, health.text
            assert health.json()["status"] == "ok", health.json()

            metadata = client.get("/api/models")
            assert metadata.status_code == 200, metadata.text
            models = metadata.json()["models"]
            assert models["sgd"]["available"] is True, models
            assert models["graphsage"]["available"] is True, models
            assert "torch" not in sys.modules

            import pandas as pd
            frame = pd.DataFrame([{column: 0 for column in models["sgd"]["required_columns"]}])
            content = io.StringIO()
            frame.to_csv(content, index=False)
            scored = client.post(
                "/api/score",
                data={"model": "sgd"},
                files={"file": ("transactions.csv", content.getvalue().encode(), "text/csv")},
            )
            assert scored.status_code == 200, scored.text
            assert scored.json()["row_count"] == 1
            assert "torch" not in sys.modules
        """
    )
    environment = os.environ.copy()
    source_path = str(Path(__file__).resolve().parents[1] / "src")
    environment["PYTHONPATH"] = os.pathsep.join(
        part for part in (source_path, environment.get("PYTHONPATH", "")) if part
    )

    result = subprocess.run(
        [sys.executable, "-c", script, str(project_root)],
        cwd=Path(__file__).resolve().parents[1],
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_graphsage_blocked_by_application_control_returns_503(tmp_path, monkeypatch):
    original_import = builtins.__import__

    def block_torch(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise OSError(4551, "An Application Control policy has blocked this file.")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_torch)
    service = InferenceService(tmp_path)
    monkeypatch.setattr(
        service,
        "_load_gnn_metadata",
        lambda _: {
            "threshold": 0.5,
            "feature_count": 1,
            "required_columns": ["amount", "card1", "TransactionDT"],
            "graph": {},
            "graph_context_available": True,
        },
    )
    client = TestClient(create_app(tmp_path, service))

    response = client.post(
        "/api/score",
        data={"model": "graphsage"},
        files={"file": ("transactions.csv", b"amount\n12.5\n", "text/csv")},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == PYTORCH_APPLICATION_CONTROL_MESSAGE
    status = client.get("/api/models").json()["models"]["graphsage"]
    assert status == {"available": False, "runtime_state": "unavailable",
                      "message": PYTORCH_APPLICATION_CONTROL_MESSAGE}
