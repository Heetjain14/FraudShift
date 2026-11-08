"""Chronological, CPU-friendly classical fraud baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

MISSING_CATEGORY = "__FRAUDSHIFT_MISSING__"


def _stringify_categories(values: Any) -> np.ndarray:
    """Normalize mixed categorical scalars and missing values for one-hot encoding."""
    values = np.asarray(values, dtype=object)
    normalized = np.empty(values.shape, dtype=object)
    for index, value in np.ndenumerate(values):
        normalized[index] = MISSING_CATEGORY if pd.isna(value) else str(value)
    return normalized


def _to_float32(values: Any) -> np.ndarray:
    """Reduce dense numeric preprocessing buffers without changing feature semantics."""
    return np.asarray(values, dtype=np.float32)


def chronological_split(
    frame: pd.DataFrame,
    time_column: str = "TransactionDT",
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> dict[str, pd.DataFrame]:
    """Split sorted transactions by distinct timestamps, keeping ties together."""
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Split fractions must be between 0 and 1.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must sum to less than 1.")
    if time_column not in frame:
        raise ValueError(f"Required time column '{time_column}' is missing.")

    time_values = frame[time_column]
    ordered = (
        frame
        if time_values.is_monotonic_increasing
        else frame.sort_values(time_column, kind="mergesort")
    )
    if ordered[time_column].isna().any():
        raise ValueError(f"Time column '{time_column}' contains missing values.")
    unique_times = ordered[time_column].drop_duplicates().to_numpy()
    if len(unique_times) < 3:
        raise ValueError("At least three distinct timestamps are required for chronological splits.")

    train_end = max(1, int(len(unique_times) * train_fraction))
    validation_end = max(train_end + 1, int(len(unique_times) * (train_fraction + validation_fraction)))
    validation_end = min(validation_end, len(unique_times) - 1)
    train_cutoff = unique_times[train_end - 1]
    validation_cutoff = unique_times[validation_end - 1]

    train_stop = int(ordered[time_column].searchsorted(train_cutoff, side="right"))
    validation_stop = int(ordered[time_column].searchsorted(validation_cutoff, side="right"))
    return {
        "train": ordered.iloc[:train_stop],
        "validation": ordered.iloc[train_stop:validation_stop],
        "test": ordered.iloc[validation_stop:],
    }


def _make_pipeline(
    training_features: pd.DataFrame,
    feature_columns: list[str],
    seed: int,
    categorical_max_unique: int,
    min_frequency: int,
    max_categories: int,
    max_iter: int,
    alpha: float,
) -> tuple[Pipeline, list[str], list[str]]:
    categorical_columns: list[str] = []
    string_categorical_columns: list[str] = []
    numeric_categorical_columns: list[str] = []
    numeric_columns: list[str] = []
    for column in feature_columns:
        series = training_features[column]
        is_numeric = pd.api.types.is_numeric_dtype(series.dtype)
        if not is_numeric or series.nunique(dropna=True) <= categorical_max_unique:
            categorical_columns.append(column)
            if is_numeric:
                numeric_categorical_columns.append(column)
            else:
                string_categorical_columns.append(column)
        else:
            numeric_columns.append(column)

    transformers: list[tuple[str, Any, list[str]]] = []
    if string_categorical_columns:
        string_categorical = Pipeline(
            steps=[
                ("stringify", FunctionTransformer(_stringify_categories, feature_names_out="one-to-one")),
                (
                    "one_hot",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        min_frequency=min_frequency,
                        max_categories=max_categories,
                        sparse_output=True,
                        dtype=np.float32,
                    ),
                ),
            ]
        )
        transformers.append(("categorical_string", string_categorical, string_categorical_columns))
    if numeric_categorical_columns:
        numeric_categorical = OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=min_frequency,
            max_categories=max_categories,
            sparse_output=True,
            dtype=np.float32,
        )
        transformers.append(("categorical_numeric", numeric_categorical, numeric_categorical_columns))
    if numeric_columns:
        numeric = Pipeline(
            steps=[
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("float32", FunctionTransformer(_to_float32, feature_names_out="one-to-one")),
                ("scale", StandardScaler(with_mean=False)),
            ]
        )
        transformers.append(("numeric", numeric, numeric_columns))
    if not transformers:
        raise ValueError("No usable predictor columns remain.")

    preprocessing = ColumnTransformer(transformers, sparse_threshold=1.0)
    classifier = SGDClassifier(
        loss="log_loss",
        class_weight="balanced",
        random_state=seed,
        max_iter=max_iter,
        tol=1e-3,
        alpha=alpha,
    )
    return Pipeline([("preprocessing", preprocessing), ("classifier", classifier)]), categorical_columns, numeric_columns


def _metrics(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype(np.uint8)
    metrics: dict[str, Any] = {
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "alert_budgets": {},
        "calibration_deciles": [],
    }
    observed_rate, mean_score = calibration_curve(y_true, probabilities, n_bins=10, strategy="quantile")
    metrics["calibration_deciles"] = [
        {"mean_score": float(score), "observed_fraud_rate": float(rate)}
        for score, rate in zip(mean_score, observed_rate)
    ]
    for budget in (0.001, 0.01, 0.05):
        count = max(1, int(np.ceil(len(probabilities) * budget)))
        cutoff = np.partition(probabilities, len(probabilities) - count)[len(probabilities) - count]
        above = probabilities > cutoff
        tied = probabilities == cutoff
        tied_slots = count - int(above.sum())
        labels = np.asarray(y_true)
        true_positives = int(labels[above].sum()) + (
            tied_slots * float(labels[tied].mean()) if tied.any() else 0.0
        )
        metrics["alert_budgets"][f"top_{budget:.1%}"] = {
            "alerts": count,
            "precision": float(true_positives / count),
            "recall": float(true_positives / max(1, int(labels.sum()))),
            "tie_handling": "expected positives for fractional selection within tied scores",
        }
    return metrics


def _temporal_holdout_metrics(
    part: pd.DataFrame, probabilities: np.ndarray, time_column: str, label_column: str, threshold: float
) -> dict[str, Any]:
    """Describe three time-ordered holdout slices, keeping equal times together."""
    times = part[time_column].to_numpy()
    unique_times = np.unique(times)
    if unique_times.size < 3:
        return {"period_1": {"rows": int(len(part)), "time_min": float(np.min(times)), "time_max": float(np.max(times)), "metrics": None}}
    cut1 = unique_times[max(0, unique_times.size // 3 - 1)]
    cut2 = unique_times[max(1, (2 * unique_times.size) // 3 - 1)]
    groups = [np.flatnonzero(times <= cut1), np.flatnonzero((times > cut1) & (times <= cut2)), np.flatnonzero(times > cut2)]
    result = {}
    for index, group in enumerate(groups, start=1):
        if not len(group):
            continue
        labels = part.iloc[group][label_column]
        result[f"period_{index}"] = {
            "rows": int(len(group)),
            "time_min": float(part.iloc[group][time_column].min()),
            "time_max": float(part.iloc[group][time_column].max()),
            "metrics": _metrics(labels, probabilities[group], threshold) if labels.nunique() == 2 else None,
        }
    return result


def _select_f1_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if thresholds.size == 0:
        raise ValueError("Validation data must contain both fraud and non-fraud examples.")
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )
    best_f1 = f1.max()
    # In a tie, prefer the higher threshold, which creates fewer alerts.
    return float(thresholds[np.flatnonzero(f1 == best_f1)[-1]])


def train_evaluate_baseline(
    frame: pd.DataFrame,
    output_dir: str | Path,
    *,
    label_column: str = "isFraud",
    time_column: str = "TransactionDT",
    transaction_id_column: str = "TransactionID",
    seed: int = 42,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    categorical_max_unique: int = 100,
    one_hot_min_frequency: int = 20,
    one_hot_max_categories: int = 256,
    max_iter: int = 50,
    alpha: float = 0.0001,
) -> dict[str, Any]:
    """Fit on the earliest period, select threshold on validation, evaluate once on test."""
    required = {label_column, time_column, transaction_id_column}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Training data is missing required columns: {', '.join(missing)}")
    if frame[label_column].isna().any() or not frame[label_column].isin([0, 1]).all():
        raise ValueError(f"'{label_column}' must contain only non-missing binary values 0 and 1.")

    splits = chronological_split(
        frame,
        time_column=time_column,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
    )
    feature_columns = [
        column for column in frame.columns
        if column not in {label_column, transaction_id_column}
    ]
    y_train = splits["train"][label_column].astype(np.uint8)
    y_validation = splits["validation"][label_column].astype(np.uint8)
    for name, labels in (("training", y_train), ("validation", y_validation)):
        if labels.nunique() != 2:
            raise ValueError(f"Chronological {name} partition must contain both label classes.")

    pipeline, categorical_columns, numeric_columns = _make_pipeline(
        splits["train"],
        feature_columns,
        seed,
        categorical_max_unique,
        one_hot_min_frequency,
        one_hot_max_categories,
        max_iter,
        alpha,
    )
    # Preprocessing is fit only inside Pipeline.fit(X_train, y_train).
    pipeline.fit(splits["train"], y_train)
    validation_probabilities = pipeline.predict_proba(splits["validation"])[:, 1]
    threshold = _select_f1_threshold(y_validation, validation_probabilities)
    # Only after model selection is fixed do we inspect labels from the final period.
    y_test = splits["test"][label_column].astype(np.uint8)
    if y_test.nunique() != 2:
        raise ValueError("Chronological test partition must contain both label classes.")
    test_probabilities = pipeline.predict_proba(splits["test"])[:, 1]

    def describe_split(part: pd.DataFrame) -> dict[str, Any]:
        return {
            "rows": int(len(part)),
            "time_min": float(part[time_column].min()),
            "time_max": float(part[time_column].max()),
        }

    result: dict[str, Any] = {
        "model": "class_weighted_sgd_logistic_regression",
        "seed": seed,
        "split_strategy": "chronological by distinct TransactionDT values",
        "threshold_selection": "validation F1; test period not used",
        "decision_threshold": threshold,
        "configuration": {
            "train_fraction": train_fraction,
            "validation_fraction": validation_fraction,
            "categorical_max_unique": categorical_max_unique,
            "one_hot_min_frequency": one_hot_min_frequency,
            "one_hot_max_categories": one_hot_max_categories,
            "max_iter": max_iter,
            "alpha": alpha,
            "class_weight": "balanced",
        },
        "splits": {name: describe_split(part) for name, part in splits.items()},
        "feature_columns": feature_columns,
        "categorical_columns": categorical_columns,
        "numeric_columns": numeric_columns,
        "validation_metrics": _metrics(y_validation, validation_probabilities, threshold),
        "test_metrics": _metrics(y_test, test_probabilities, threshold),
        "test_temporal_metrics": _temporal_holdout_metrics(
            splits["test"], test_probabilities, time_column, label_column, threshold
        ),
    }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": pipeline, "decision_threshold": threshold, "feature_columns": feature_columns},
        destination / "baseline_model.joblib",
    )
    (destination / "baseline_evaluation.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def run_baseline_from_csv(
    data_path: str | Path,
    output_dir: str | Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Read a deterministic fraction of the labelled CSV in bounded chunks."""
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"Training CSV not found: {path}")
    data = config.get("data", {})
    settings = config.get("baseline", {})
    # The full IEEE-CIS table plus pandas object columns and transformed feature
    # matrices previously pushed peak memory above 4 GiB. Select a stable 1-in-N
    # sample while parsing chunks so the full table is never resident in RAM.
    settings = dict(config.get("baseline", {}))
    chunk_size = int(settings.pop("csv_chunk_size", 10_000))
    sample_modulus = int(settings.pop("sample_modulus", 5))
    if chunk_size <= 0 or sample_modulus <= 0:
        raise ValueError("csv_chunk_size and sample_modulus must be positive.")
    id_column = data.get("transaction_id_column", "TransactionID")
    pieces: list[pd.DataFrame] = []
    selected_rows = 0
    for chunk in pd.read_csv(path, low_memory=False, chunksize=chunk_size):
        if id_column not in chunk:
            raise ValueError(f"Training data is missing required column: {id_column}")
        stable_hash = pd.util.hash_pandas_object(chunk[id_column], index=False)
        selected = chunk.loc[(stable_hash % sample_modulus) == 0]
        if not selected.empty:
            pieces.append(selected)
            selected_rows += len(selected)
    if not pieces:
        raise ValueError("Deterministic CSV sample is empty.")
    frame = pd.concat(pieces, ignore_index=True, copy=False)
    settings["sampling"] = {
        "method": "pandas stable hash of TransactionID modulo N equals zero",
        "modulus": sample_modulus,
        "csv_chunk_size": chunk_size,
        "selected_rows": selected_rows,
    }
    result = train_evaluate_baseline(
        frame,
        output_dir,
        label_column=data.get("label_column", "isFraud"),
        time_column=data.get("time_column", "TransactionDT"),
        transaction_id_column=data.get("transaction_id_column", "TransactionID"),
        seed=config.get("project", {}).get("seed", 42),
        **{key: value for key, value in settings.items() if key != "sampling"},
    )
    result["sampling"] = settings["sampling"]
    destination = Path(output_dir)
    (destination / "baseline_evaluation.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result
