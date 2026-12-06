"""Reporting-only metrics and ID-aligned temporal diagnostics; never fits a model."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from fraudshift.baseline import _metrics


def _alignment_columns(frame, id_column, time_column):
    """Reject ambiguous keys before pandas indexing or implicit type coercion."""
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError("Input tables must be DataFrames with unique column names.")
    if not {id_column, time_column}.issubset(frame):
        raise ValueError("Transaction ID and timestamp columns are required.")
    ids = frame[id_column]
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("Transaction IDs must be present and unique.")
    # Boolean IDs compare equal to numeric 0/1 and can silently join the wrong row.
    if ids.map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError("Boolean transaction IDs are not supported.")
    times = frame[time_column]
    numeric = pd.api.types.is_numeric_dtype(times) and not pd.api.types.is_bool_dtype(times)
    datetime = pd.api.types.is_datetime64_any_dtype(times)
    if not (numeric or datetime):
        raise ValueError("Times must be numeric event times or normalized datetimes, not strings or booleans.")
    if times.isna().any() or (numeric and not np.isfinite(times).all()):
        raise ValueError("Times must be present and finite.")
    return ('numeric' if numeric else 'datetime', getattr(times.dtype, 'tz', None) is not None)


def evaluation_metrics(labels, scores, threshold):
    """Fixed-threshold reporting, including explicit undefined single-class metrics."""
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if labels.ndim != 1 or scores.ndim != 1 or len(labels) != len(scores):
        raise ValueError("Labels and scores must be aligned one-dimensional arrays.")
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Binary labels and finite scores are required.")
    if ((scores < 0) | (scores > 1)).any() or not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Scores and fixed threshold must be within [0, 1].")
    if not len(labels):
        return {"rows": 0, "average_precision": None, "roc_auc": None}
    tn, fp, fn, tp = confusion_matrix(labels, scores >= threshold, labels=[0, 1]).ravel()
    if len(np.unique(labels)) == 2:
        result = _metrics(pd.Series(labels), scores, threshold)
    else:
        result = {"average_precision": None, "roc_auc": None,
                  "precision": float(tp / max(1, tp + fp)),
                  "recall": float(tp / max(1, tp + fn)),
                  "f1": float(2 * tp / max(1, 2 * tp + fp + fn)), "single_class": True}
    result.update(rows=len(labels), confusion_matrix={k: int(v) for k, v in
                  zip(("tn", "fp", "fn", "tp"), (tn, fp, fn, tp))},
                  false_positive_rate=float(fp / max(1, fp + tn)),
                  alert_count=int(fp + tp), alert_fraction=float((fp + tp) / len(labels)))
    return result


def temporal_diagnostics(reference, evaluation, predictions, *, threshold=0.5,
                         id_column="TransactionID", time_column="TransactionDT",
                         entity_column="card1", label_column="isFraud", periods=4):
    """Join scores by exact ID; novelty is relative to reference, never future rows.

    Caller supplies a previously declared threshold. This function does no selection.
    Tied timestamps stay in one period. Input tables and labels are never mutated.
    """
    if not isinstance(periods, int) or isinstance(periods, bool) or not 1 <= periods <= 20:
        raise ValueError("periods must be 1..20.")
    if len({id_column, time_column, entity_column, label_column, 'fraud_score'}) != 5:
        raise ValueError("Diagnostic column roles must have distinct names.")
    domains = [_alignment_columns(frame, id_column, time_column)
               for frame in (reference, evaluation, predictions)]
    if len(set(domains)) != 1:
        raise ValueError("Timestamp domains must match; do not mix numeric/datetime or naive/aware times.")
    for frame in (reference, evaluation):
        if frame.empty or not {id_column, time_column, entity_column}.issubset(frame):
            raise ValueError("Nonempty reference/evaluation ID, time and entity columns required.")
    if reference[time_column].max() >= evaluation[time_column].min():
        raise ValueError("Reference must be strictly earlier than evaluation.")
    if reference[id_column].isin(evaluation[id_column]).any():
        raise ValueError("Reference and evaluation IDs overlap.")
    if label_column not in evaluation:
        raise ValueError("Evaluation labels are required for supervised reporting.")
    if not {id_column, time_column, "fraud_score"}.issubset(predictions):
        raise ValueError("Predictions require IDs, timestamps and fraud_score.")
    if predictions[id_column].isna().any() or predictions[id_column].duplicated().any():
        raise ValueError("Prediction IDs must be present and unique.")
    if len(predictions) != len(evaluation) or not predictions[id_column].isin(evaluation[id_column]).all():
        raise ValueError("Prediction ID set must exactly match evaluation.")
    table = evaluation.copy()
    aligned = predictions.set_index(id_column).loc[table[id_column]]
    if not np.array_equal(aligned[time_column], table[time_column]):
        raise ValueError("Prediction timestamps do not match IDs.")
    scores = aligned.fraud_score.to_numpy(dtype=float)
    labels = table[label_column].to_numpy()
    result = {"overall": evaluation_metrics(labels, scores, threshold),
              "threshold": threshold, "selection": "none; reporting only", "periods": [], "novelty": {},
              "entity_semantics": "Exact-value relationship proxy; not verified identity or evidence of fraud."}
    unique_times = np.sort(table[time_column].unique())
    for i, times in enumerate(np.array_split(unique_times, min(periods, len(unique_times)))):
        mask = table[time_column].isin(times).to_numpy()
        result["periods"].append({"period": i + 1, "time_min": str(times[0]), "time_max": str(times[-1]),
            "fraud_prevalence": float(labels[mask].mean()),
            "metrics": evaluation_metrics(labels[mask], scores[mask], threshold)})
    missing = table[entity_column].isna().to_numpy()
    seen = table[entity_column].isin(reference[entity_column].dropna()).to_numpy() & ~missing
    for name, mask in [("seen", seen), ("unseen", ~seen & ~missing), ("missing", missing)]:
        result["novelty"][name] = evaluation_metrics(labels[mask], scores[mask], threshold)
    return result
