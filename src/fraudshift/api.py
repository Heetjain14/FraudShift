"""Local FastAPI service for saved FraudShift model inference."""

from __future__ import annotations

import io
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fraudshift.reporting import load_evaluation_reports
from fraudshift.scoring import score_frame, score_mlp_frame
from fraudshift.observability import configure_logging

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_UPLOAD_ROWS = 10_000
PYTORCH_APPLICATION_CONTROL_MESSAGE = (
    "PyTorch is unavailable because Windows Application Control blocked torch_python.dll "
    "(WinError 4551)."
)


def _is_pytorch_application_control_error(error: Exception) -> bool:
    return isinstance(error, OSError) and (
        getattr(error, "winerror", None) == 4551
        or error.errno == 4551
        or "WinError 4551" in str(error)
    )


class InferenceService:
    """Load each trusted local checkpoint once and reuse it for requests."""

    def __init__(self, project_root: Path):
        self.root = project_root
        self._lock = threading.RLock()
        self._loaded = False
        self._attempted: set[str] = set()
        self._models: dict[str, dict[str, Any]] = {}
        self._model_metadata: dict[str, dict[str, Any]] = {}
        self._status: dict[str, dict[str, Any]] = {}

    def initialize(self) -> None:
        with self._lock:
            if self._loaded:
                return
            self._loaded = True
            artifact_root = self.root / "artifacts"
            self._attempted.add("sgd")
            self._try_load("sgd", lambda: self._load_sgd(artifact_root / "baseline"))
            self._try_prepare_metadata("mlp", lambda: self._load_mlp_metadata(artifact_root / "mlp"))
            self._try_prepare_metadata(
                "graphsage", lambda: self._load_gnn_metadata(artifact_root / "gnn")
            )

    def _try_prepare_metadata(self, name: str, loader: Any) -> None:
        try:
            self._model_metadata[name] = loader()
            self._status[name] = {"available": True, "runtime_state": "unverified",
                                  "message": "Checkpoint metadata available; runtime not verified."}
        except Exception as error:  # Status is safe; details stay in server logs.
            print(f"FraudShift could not read {name} metadata: {type(error).__name__}", file=sys.stderr)
            self._status[name] = {
                "available": False,
                "runtime_state": "unavailable",
                "message": "Saved model could not be loaded. Check local artifacts and dependency versions.",
            }

    def _try_load(self, name: str, loader: Any) -> None:
        try:
            self._models[name] = loader()
            self._status[name] = {"available": True, "runtime_state": "loaded", "message": "Loaded"}
        except Exception as error:  # Status is safe; details stay in server logs.
            print(f"FraudShift could not load {name}: {type(error).__name__}", file=sys.stderr)
            self._status[name] = {
                "available": False,
                "runtime_state": "unavailable",
                "message": (
                    PYTORCH_APPLICATION_CONTROL_MESSAGE
                    if name in {"mlp", "graphsage"}
                    and _is_pytorch_application_control_error(error)
                    else "Saved model could not be loaded. Check local artifacts and dependency versions."
                ),
            }

    def _load_sgd(self, directory: Path) -> dict[str, Any]:
        report = json.loads((directory / "baseline_evaluation.json").read_text(encoding="utf-8"))
        artifact = joblib.load(directory / "baseline_model.joblib")
        return {"artifact": artifact, "report": report}

    def _load_mlp(self, directory: Path) -> dict[str, Any]:
        import torch

        from fraudshift.mlp import FraudMLP

        report = json.loads((directory / "mlp_evaluation.json").read_text(encoding="utf-8"))
        artifact = torch.load(directory / "mlp_model.pt", map_location="cpu", weights_only=False)
        model = FraudMLP(artifact["input_size"], int(report["configuration"]["hidden_size"]))
        model.load_state_dict(artifact["state_dict"])
        model.eval()
        return {"artifact": artifact, "report": report, "model": model}

    def _load_mlp_metadata(self, directory: Path) -> dict[str, Any]:
        report = json.loads((directory / "mlp_evaluation.json").read_text(encoding="utf-8"))
        if not (directory / "mlp_model.pt").is_file():
            raise FileNotFoundError("Saved MLP checkpoint is missing.")
        columns = report["features"]
        return {
            "threshold": float(report["decision_threshold"]),
            "feature_count": len(columns),
            "required_columns": columns,
        }

    def _load_gnn(self, directory: Path) -> dict[str, Any]:
        import torch

        from fraudshift.gnn import GraphSAGE

        report = json.loads((directory / "gnn_evaluation.json").read_text(encoding="utf-8"))
        preprocessing = json.loads((directory / "gnn_preprocessing.json").read_text(encoding="utf-8"))
        artifact = torch.load(directory / "gnn_model.pt", map_location="cpu", weights_only=True)
        model = GraphSAGE(artifact["input_size"], artifact["hidden_size"])
        model.load_state_dict(artifact["state_dict"])
        model.eval()
        # Open array headers in mmap mode; never copy the large node-feature file into RAM.
        features = np.load(directory / "gnn_node_features.npy", mmap_mode="r")
        neighbors = np.load(directory / "gnn_neighbor_indices.npy", mmap_mode="r")
        return {
            "artifact": artifact,
            "preprocessing": preprocessing,
            "report": report,
            "model": model,
            "graph_context_available": features.shape[0] == report["graph"]["node_count"]
            and len(neighbors) == report["graph"]["edge_count"],
        }

    def _load_gnn_metadata(self, directory: Path) -> dict[str, Any]:
        report = json.loads((directory / "gnn_evaluation.json").read_text(encoding="utf-8"))
        preprocessing = json.loads((directory / "gnn_preprocessing.json").read_text(encoding="utf-8"))
        if not (directory / "gnn_model.pt").is_file():
            raise FileNotFoundError("Saved GraphSAGE checkpoint is missing.")
        features = np.load(directory / "gnn_node_features.npy", mmap_mode="r")
        neighbors = np.load(directory / "gnn_neighbor_indices.npy", mmap_mode="r")
        columns = preprocessing["feature_columns"]
        return {
            "threshold": float(report["decision_threshold"]),
            "feature_count": len(columns),
            "required_columns": list(dict.fromkeys(columns + ["card1", "TransactionDT"])),
            "graph": report["graph"],
            "graph_context_available": features.shape[0] == report["graph"]["node_count"]
            and len(neighbors) == report["graph"]["edge_count"],
        }

    def _ensure_model_loaded(self, model_name: str) -> None:
        self.initialize()
        if model_name not in {"mlp", "graphsage"} or model_name in self._models:
            return
        with self._lock:
            if model_name in self._models or model_name in self._attempted:
                return
            if not self._status[model_name]["available"]:
                return
            self._attempted.add(model_name)
            directory = self.root / "artifacts" / ("mlp" if model_name == "mlp" else "gnn")
            loader = self._load_mlp if model_name == "mlp" else self._load_gnn
            self._try_load(model_name, lambda: loader(directory))

    def health(self) -> dict[str, Any]:
        self.initialize()
        return {
            "status": "ok" if any(s["available"] for s in self._status.values()) else "degraded",
            "models": self._status,
        }

    def readiness(self) -> dict[str, Any]:
        health = self.health()
        root_ok = self.root.is_dir()
        ready = root_ok and health['status'] == 'ok'
        return {'status': 'ready' if ready else 'degraded', 'checks': {
            'project_root': root_ok, 'model_service': health['status'] == 'ok'},
            'models': health['models']}

    def metadata(self) -> dict[str, Any]:
        self.initialize()
        results = {}
        loaded = self._models.get("sgd")
        if loaded is not None and self._status["sgd"]["available"]:
            artifact = loaded["artifact"]
            results["sgd"] = {
                "available": True,
                "runtime_state": self._status['sgd']['runtime_state'],
                "threshold": float(artifact.get("threshold", artifact.get("decision_threshold"))),
                "feature_count": len(artifact.get("feature_columns", [])),
                "required_columns": artifact.get("feature_columns", []),
            }
        for name in ("mlp", "graphsage"):
            if self._status[name]["available"]:
                results[name] = {**self._status[name], **self._model_metadata[name]}
        for name, state in self._status.items():
            if name not in results:
                results[name] = dict(state)
        return results

    def score(self, model_name: str, frame: pd.DataFrame) -> tuple[pd.DataFrame, float]:
        self.initialize()
        self._ensure_model_loaded(model_name)
        if model_name not in self._models:
            if model_name in self._status:
                raise RuntimeError(self._status[model_name]["message"])
            raise RuntimeError("Selected model is unavailable. Check model artifacts and setup.")
        loaded = self._models[model_name]
        if model_name == "sgd":
            artifact = loaded["artifact"]
            output = score_frame(
                frame, artifact["pipeline"], artifact["feature_columns"],
                float(artifact["decision_threshold"]),
            )
            return output, float(artifact["decision_threshold"])
        if model_name == "mlp":
            artifact = loaded["artifact"]
            return score_mlp_frame(frame, artifact, loaded["model"]), float(artifact["threshold"])
        from fraudshift.gnn import score_future_rows

        artifact = loaded["artifact"]
        output = score_future_rows(
            frame, loaded["model"], self.root / "artifacts" / "gnn",
            loaded["preprocessing"], float(artifact["threshold"]),
        )
        return output, float(artifact["threshold"])

    def reports(self) -> dict[str, Any]:
        artifacts = self.root / "artifacts"
        try:
            return load_evaluation_reports(
                artifacts / "analysis" / "common_holdout_comparison.json",
                {
                    "sgd": artifacts / "baseline" / "baseline_evaluation.json",
                    "mlp": artifacts / "mlp" / "mlp_evaluation.json",
                    "graphsage": artifacts / "gnn" / "gnn_evaluation.json",
                },
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            raise RuntimeError("Saved evaluation reports are missing or invalid.") from error

    def explain_sgd(self, frame: pd.DataFrame):
        from fraudshift.scoring import linear_explanations
        self.initialize()
        if 'sgd' not in self._models:
            raise RuntimeError('Saved SGD model is unavailable.')
        artifact = self._models['sgd']['artifact']
        return linear_explanations(frame, artifact['pipeline'], artifact['feature_columns'])


def create_app(
    project_root: Path = PROJECT_ROOT,
    service: InferenceService | None = None,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
    max_upload_rows: int = MAX_UPLOAD_ROWS,
    credentials: dict | None = None,
    requests_per_minute: int = 120,
) -> FastAPI:
    log_config = configure_logging()
    inference = service or InferenceService(project_root)
    app = FastAPI(title="FraudShift API", version="0.1.0")
    app.state.log_config = log_config
    origins = [
        origin.strip()
        for origin in os.getenv(
            "FRAUDSHIFT_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        ).split(",")
        if origin.strip()
    ]
    def get_service() -> InferenceService:
        return inference

    @app.get("/api/health")
    def health(current: InferenceService = Depends(get_service)) -> dict[str, Any]:
        return current.health()

    @app.get("/api/readiness")
    def readiness(current: InferenceService = Depends(get_service)) -> dict[str, Any]:
        result = current.readiness() if hasattr(current, 'readiness') else {'status': 'ready'}
        store = getattr(app.state, 'investigation_store', None)
        if store is not None:
            result['database'] = store.health()
            if not result['database'].get('ok'): result['status'] = 'degraded'
        if result.get('status') != 'ready':
            raise HTTPException(status_code=503, detail='Service is not ready for requests.')
        return result

    @app.get("/api/models")
    def models(current: InferenceService = Depends(get_service)) -> dict[str, Any]:
        return {"models": current.metadata()}

    @app.get("/api/reports")
    def reports(current: InferenceService = Depends(get_service)) -> dict[str, Any]:
        try:
            return current.reports()
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.post("/api/score")
    async def score(
        model: str = Form(...),
        file: UploadFile = File(...),
        current: InferenceService = Depends(get_service),
    ) -> dict[str, Any]:
        if model not in {"sgd", "mlp", "graphsage"}:
            raise HTTPException(status_code=422, detail="Choose SGD, MLP, or GraphSAGE.")
        if not file.filename or Path(file.filename).suffix.lower() != ".csv":
            raise HTTPException(status_code=422, detail="Upload a CSV file.")
        content = await file.read(max_upload_bytes + 1)
        if len(content) > max_upload_bytes:
            raise HTTPException(status_code=413, detail="CSV exceeds the 10 MiB upload limit.")
        try:
            frame = pd.read_csv(io.BytesIO(content))
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
            raise HTTPException(status_code=422, detail="CSV could not be parsed. Check its encoding and columns.") from error
        if frame.empty:
            raise HTTPException(status_code=422, detail="CSV must contain at least one transaction row.")
        if len(frame) > max_upload_rows:
            raise HTTPException(status_code=413, detail=f"CSV exceeds the {max_upload_rows:,}-row limit.")
        try:
            scored, threshold = current.score(model, frame)
        except (TypeError, ValueError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        rows = [
            {key: None if pd.isna(value) else value.item() if isinstance(value, np.generic) else value
             for key, value in row.items()}
            for row in scored.to_dict(orient="records")
        ]
        return {
            "model": model,
            "rows": rows,
            "row_count": len(rows),
            "alert_count": int(scored["alert"].sum()),
            "threshold": threshold,
            "note": "Scores are offline research outputs and require investigator review.",
        }

    from fraudshift.access import install_access_controls
    from fraudshift.platform_api import attach_platform

    install_access_controls(app, credentials=credentials, requests_per_minute=requests_per_minute)
    attach_platform(app, project_root, inference, max_upload_bytes, max_upload_rows)
    # Wrap the access guard too, so allowed frontend origins can read its early
    # 401/429 responses. Authentication and the origin allowlist are unchanged.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Authorization"],
    )
    return app


app = create_app()
