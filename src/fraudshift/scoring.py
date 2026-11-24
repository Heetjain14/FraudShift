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


def linear_explanations(frame: pd.DataFrame, pipeline: Any, feature_columns: list[str], *, top=8):
    """Exact signed linear contributions in transformed feature space, not causality.

    Work in bounded batches and retain only top absolute contributions per row.
    No background/holdout data, labels, perturbation or model fitting is involved.
    """
    if not 1 <= top <= 20: raise ValueError('top must be 1..20.')
    transform = pipeline.named_steps['preprocessing']
    classifier = pipeline.named_steps['classifier']
    if classifier.coef_.shape[0] != 1:
        raise ValueError('Only binary linear classifiers support this explanation.')
    names = transform.get_feature_names_out()
    coef = classifier.coef_[0]
    intercept = float(classifier.intercept_[0])
    reports = []
    for start in range(0, len(frame), 128):
        transformed = transform.transform(frame.iloc[start:start + 128][feature_columns])
        for position in range(transformed.shape[0]):
            if hasattr(transformed, 'getrow'):
                row = transformed.getrow(position)
                indices, contributions = row.indices, row.data * coef[row.indices]
            else:
                indices = np.arange(len(coef)); contributions = np.asarray(transformed[position]).ravel() * coef
            order = np.argsort(-np.abs(contributions), kind='stable')[:top]
            reports.append({'method': 'exact linear logit contributions', 'intercept': intercept,
                'logit': float(intercept + contributions.sum()),
                'top_features': [{'feature': str(names[indices[i]]), 'logit_contribution': float(contributions[i])}
                                 for i in order],
                'note': 'Transformed-feature contributions describe this saved model, not causes or proof of fraud.'})
    return reports
