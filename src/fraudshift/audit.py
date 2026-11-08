"""Dataset inventory and leakage-oriented audit for IEEE-CIS CSV files."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

EXPECTED_FILES = (
    "train_transaction.csv",
    "train_identity.csv",
    "test_transaction.csv",
    "test_identity.csv",
    "sample_submission.csv",
)
DEFAULT_SUSPICIOUS_PATTERNS = (
    "isfraud",
    "fraud_label",
    "target",
    "outcome",
    "chargeback",
    "investigation_result",
)


def _feature_inventory(frame: pd.DataFrame) -> dict[str, Any]:
    types: dict[str, int] = {}
    for dtype in frame.dtypes:
        key = str(dtype)
        types[key] = types.get(key, 0) + 1
    return {
        "count": int(frame.shape[1]),
        "columns": list(frame.columns),
        "dtype_counts": types,
    }


def _label_summary(frame: pd.DataFrame, label_column: str) -> dict[str, Any] | None:
    if label_column not in frame.columns:
        return None
    counts = frame[label_column].value_counts(dropna=False)
    positives = int((frame[label_column] == 1).sum())
    negatives = int((frame[label_column] == 0).sum())
    labeled = positives + negatives
    return {
        "column": label_column,
        "value_counts": {str(k): int(v) for k, v in counts.items()},
        "positive_count": positives,
        "negative_count": negatives,
        "non_binary_or_missing_count": int(len(frame) - labeled),
        "positive_rate": float(positives / labeled) if labeled else None,
        "negative_to_positive_ratio": float(negatives / positives) if positives else None,
    }


def _leakage_flags(
    columns: Iterable[str], label_column: str, suspicious_patterns: Iterable[str]
) -> list[dict[str, str]]:
    flags: list[dict[str, str]] = []
    label = label_column.casefold()
    patterns = tuple(p.casefold() for p in suspicious_patterns)
    for column in columns:
        normalized = str(column).casefold()
        if normalized == label:
            continue
        matched = next((pattern for pattern in patterns if re.search(pattern, normalized)), None)
        if matched:
            flags.append({"column": str(column), "reason": f"name matches suspicious pattern '{matched}'"})
    return flags


def audit_dataset(
    raw_dir: str | Path,
    label_column: str = "isFraud",
    time_column: str = "TransactionDT",
    transaction_id_column: str = "TransactionID",
    suspicious_patterns: Iterable[str] = DEFAULT_SUSPICIOUS_PATTERNS,
    top_missing_features: int = 30,
) -> dict[str, Any]:
    """Read available dataset files and return a JSON-serializable audit report.

    The audit is descriptive: feature-name matches are warnings for manual review,
    not proof of leakage. CSVs are loaded one at a time to limit peak memory.
    """
    root = Path(raw_dir)
    report: dict[str, Any] = {
        "dataset": "IEEE-CIS Fraud Detection",
        "raw_dir": str(root),
        "expected_files": list(EXPECTED_FILES),
        "missing_files": [],
        "files": {},
        "warnings": [],
        "leakage_review": [],
        "missing_required_columns": {},
    }
    successfully_read_files = 0
    for filename in EXPECTED_FILES:
        path = root / filename
        if not path.is_file():
            report["missing_files"].append(filename)
            continue
        try:
            frame = pd.read_csv(path, low_memory=False)
        except Exception as exc:  # preserve an actionable report for malformed/unreadable files
            report["files"][filename] = {"read_error": f"{type(exc).__name__}: {exc}"}
            report["warnings"].append(f"Could not read {filename}.")
            continue
        successfully_read_files += 1

        required_columns = {
            "train_transaction.csv": {transaction_id_column, time_column, label_column},
            "train_identity.csv": {transaction_id_column},
            "test_transaction.csv": {transaction_id_column, time_column},
            "test_identity.csv": {transaction_id_column},
            "sample_submission.csv": {transaction_id_column, label_column},
        }[filename]
        absent_columns = sorted(required_columns.difference(frame.columns))
        if absent_columns:
            report["missing_required_columns"][filename] = absent_columns
            report["warnings"].append(
                f"{filename} is missing required columns: {', '.join(absent_columns)}."
            )

        missing = frame.isna().sum()
        total_cells = int(frame.shape[0] * frame.shape[1])
        file_report: dict[str, Any] = {
            "rows": int(frame.shape[0]),
            "columns": int(frame.shape[1]),
            "duplicate_rows": int(frame.duplicated().sum()),
            "features": _feature_inventory(frame),
            "missing": {
                "total_cells": int(missing.sum()),
                "cell_rate": float(missing.sum() / total_cells) if total_cells else 0.0,
                "top_by_column": [
                    {"column": str(col), "count": int(missing[col]),
                     "rate": float(missing[col] / len(frame)) if len(frame) else 0.0}
                    for col in missing.sort_values(ascending=False).head(top_missing_features).index
                ],
            },
            "entity_identifiers": [
                str(col) for col in frame.columns
                if str(col).casefold() in {"transactionid", "card1", "card2", "card3", "card5", "addr1", "addr2", "deviceinfo", "device_type"}
                or str(col).casefold().startswith("id_")
            ],
        }
        if time_column in frame.columns:
            values = pd.to_numeric(frame[time_column], errors="coerce")
            file_report["time"] = {
                "column": time_column,
                "non_null": int(values.notna().sum()),
                "minimum": float(values.min()) if values.notna().any() else None,
                "maximum": float(values.max()) if values.notna().any() else None,
                "monotonic_non_decreasing_in_file_order": bool(values.dropna().is_monotonic_increasing),
            }
        if transaction_id_column in frame.columns:
            ids = frame[transaction_id_column]
            file_report["transaction_id"] = {
                "column": transaction_id_column,
                "null_count": int(ids.isna().sum()),
                "unique_count": int(ids.nunique(dropna=True)),
                "duplicate_count": int(ids.duplicated().sum()),
            }
        label_summary = _label_summary(frame, label_column)
        if label_summary is not None:
            file_report["labels"] = label_summary
            if label_summary["non_binary_or_missing_count"]:
                report["warnings"].append(
                    f"{filename} has missing or non-binary values in {label_column}."
                )
        report["leakage_review"].extend(
            {"file": filename, **flag}
            for flag in _leakage_flags(frame.columns, label_column, suspicious_patterns)
        )
        report["files"][filename] = file_report

    if report["missing_files"]:
        report["warnings"].append("One or more expected files are absent; audit is partial.")
    if report["leakage_review"]:
        report["warnings"].append("Potential label/outcome leakage names need manual review.")
    report["class_imbalance"] = report["files"].get("train_transaction.csv", {}).get("labels")
    report["status"] = (
        "complete"
        if not report["missing_files"] and successfully_read_files == len(EXPECTED_FILES)
        else "partial"
    )
    return report


def write_audit_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Write the machine-readable audit report, creating its parent directory."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return destination
