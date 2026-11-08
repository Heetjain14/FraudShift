"""Shared inference helpers for CSV scoring and focused workflow tests."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def score_frame(frame: pd.DataFrame, pipeline: Any, feature_columns: list[str], threshold: float) -> pd.DataFrame:
    missing = sorted(set(feature_columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Input is missing model features: {', '.join(missing)}")
    scores = pipeline.predict_proba(frame[feature_columns])[:, 1]
    queue = frame.copy()
    queue["fraud_score"] = scores
    queue["alert"] = scores >= threshold
    return queue.sort_values("fraud_score", ascending=False, kind="stable")


def score_mlp_frame(frame: pd.DataFrame, artifact: dict[str, Any], model: Any) -> pd.DataFrame:
    import torch

    columns = artifact["feature_columns"]
    missing_columns = sorted(set(columns) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Input is missing model features: {', '.join(missing_columns)}")
    values = frame[columns].to_numpy(dtype=np.float32, copy=True)
    missing = ~np.isfinite(values)
    medians = np.asarray(artifact["medians"], dtype=np.float32)
    values[missing] = np.broadcast_to(medians, values.shape)[missing]
    values = np.asarray((values - artifact["means"]) / artifact["scales"], dtype=np.float32)
    model.eval()
    with torch.no_grad():
        scores = torch.sigmoid(model(torch.from_numpy(values))).numpy()
    result = frame.copy()
    result["fraud_score"] = scores
    result["alert"] = scores >= float(artifact["threshold"])
    return result.sort_values("fraud_score", ascending=False, kind="stable")
