"""Post-hoc evaluation of saved FraudShift checkpoints; performs no training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from fraudshift.baseline import _metrics, _select_f1_threshold, _temporal_holdout_metrics, chronological_split
from fraudshift.mlp import FraudMLP


def _read_sample(path: Path, id_column: str, chunk_size: int, modulus: int) -> pd.DataFrame:
    chunks = []
    for chunk in pd.read_csv(path, low_memory=False, chunksize=chunk_size):
        mask = (pd.util.hash_pandas_object(chunk[id_column], index=False) % modulus) == 0
        if mask.any():
            chunks.append(chunk.loc[mask])
    if not chunks:
        raise ValueError("Deterministic evaluation sample is empty.")
    return pd.concat(chunks, ignore_index=True, copy=False)


def _entity_metrics(
    frame: pd.DataFrame, probabilities: np.ndarray, threshold: float, key: str, train_keys: set
) -> dict[str, Any]:
    values = frame[key]
    missing = values.isna().to_numpy()
    unseen = (~missing) & (~values.isin(train_keys).to_numpy())
    result: dict[str, Any] = {
        "entity_key": key,
        "definition": "exact non-missing key values absent from the chronological training period",
        "unseen_rows": int(unseen.sum()),
        "seen_rows": int((~missing & ~unseen).sum()),
        "missing_key_rows": int(missing.sum()),
        "unseen_unique_keys": int(values[unseen].nunique()),
        "seen_unique_keys": int(values[~missing & ~unseen].nunique()),
        "unseen_metrics": None,
        "seen_metrics": None,
    }
    labels = frame["isFraud"].to_numpy()
    for name, mask in (("unseen", unseen), ("seen", ~missing & ~unseen)):
        if mask.sum() and np.unique(labels[mask]).size == 2:
            result[f"{name}_metrics"] = _metrics(pd.Series(labels[mask]), probabilities[mask], threshold)
    return result


def evaluate_saved_models(
    data_path: str | Path,
    baseline_dir: str | Path,
    mlp_dir: str | Path,
    output_path: str | Path,
    *,
    chunk_size: int = 10_000,
    sample_modulus: int = 5,
) -> dict[str, Any]:
    """Score existing checkpoints on the exact deterministic temporal sample."""
    frame = _read_sample(Path(data_path), "TransactionID", chunk_size, sample_modulus)
    splits = chronological_split(frame)
    baseline_dir, mlp_dir = Path(baseline_dir), Path(mlp_dir)
    baseline_report = json.loads((baseline_dir / "baseline_evaluation.json").read_text(encoding="utf-8"))
    baseline_artifact = joblib.load(baseline_dir / "baseline_model.joblib")
    mlp_report = json.loads((mlp_dir / "mlp_evaluation.json").read_text(encoding="utf-8"))
    mlp_artifact = torch.load(mlp_dir / "mlp_model.pt", map_location="cpu", weights_only=False)

    test = splits["test"]
    labels = test["isFraud"].astype(np.uint8)
    baseline_scores = baseline_artifact["pipeline"].predict_proba(test)[:, 1]
    baseline_threshold = float(baseline_artifact["decision_threshold"])

    features = mlp_artifact["feature_columns"]
    values = test[features].to_numpy(dtype=np.float32, copy=True)
    missing = ~np.isfinite(values)
    medians = np.asarray(mlp_artifact["medians"], dtype=np.float32)
    values[missing] = np.broadcast_to(medians, values.shape)[missing]
    values = np.asarray(
        (values - np.asarray(mlp_artifact["means"])) / np.asarray(mlp_artifact["scales"]),
        dtype=np.float32,
    )
    mlp = FraudMLP(len(features), int(mlp_report["configuration"]["hidden_size"]))
    mlp.load_state_dict(mlp_artifact["state_dict"])
    mlp.eval()
    with torch.no_grad():
        mlp_scores = torch.sigmoid(mlp(torch.from_numpy(values))).numpy()
    del values
    card1_train_keys = set(splits["train"]["card1"].dropna().unique()) if "card1" in frame else set()

    output: dict[str, Any] = {
        "analysis_type": "post-hoc scoring of saved checkpoints; no training or threshold selection",
        "dataset": "labelled IEEE-CIS training CSV only; competition test files not read",
        "sampling": {"method": "stable pandas hash of TransactionID modulo N equals zero", "modulus": sample_modulus, "selected_rows": len(frame), "chunk_size": chunk_size},
        "splits": {name: {"rows": len(part), "time_min": float(part.TransactionDT.min()), "time_max": float(part.TransactionDT.max())} for name, part in splits.items()},
        "models": {},
        "entity_unseen_analysis": "card1 is an exact-value proxy, not a validated customer or account identity",
    }
    for name, scores, old_report, threshold in (
        ("baseline", baseline_scores, baseline_report, baseline_threshold),
        ("mlp", mlp_scores, mlp_report, float(mlp_artifact["threshold"])),
    ):
        recomputed = _metrics(labels, scores, threshold)
        for metric in ("average_precision", "roc_auc", "precision", "recall", "f1"):
            if not np.isclose(recomputed[metric], old_report["test_metrics"][metric], rtol=1e-7, atol=1e-9):
                raise ValueError(
                    f"Saved {name} checkpoint does not reproduce its prior {metric} report."
                )
        model_result = {
            "checkpoint": str((baseline_dir if name == "baseline" else mlp_dir) / ("baseline_model.joblib" if name == "baseline" else "mlp_model.pt")),
            "threshold": threshold,
            "threshold_source": "reused saved validation-selected threshold",
            "previous_report_metrics": old_report["test_metrics"],
            "test_metrics": recomputed,
            "temporal_slices": _temporal_holdout_metrics(test, scores, "TransactionDT", "isFraud", threshold),
            "card1_seen_unseen": _entity_metrics(test, scores, threshold, "card1", card1_train_keys) if "card1" in frame else None,
        }
        output["models"][name] = model_result

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2, sort_keys=True), encoding="utf-8")
    return output
