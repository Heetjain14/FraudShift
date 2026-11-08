"""Loading helpers for clearly separated saved-model evaluation reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_evaluation_reports(
    common_holdout_path: str | Path,
    original_report_paths: dict[str, str | Path],
) -> dict[str, Any]:
    """Load the common-holdout report separately from original model reports."""
    common_path = Path(common_holdout_path)
    common = None
    if common_path.is_file():
        common = json.loads(common_path.read_text(encoding="utf-8"))
        if common.get("report_type") != "common_holdout_comparison":
            raise ValueError(f"Not a common-holdout comparison report: {common_path}")
        if not {"holdout", "thresholds", "metrics", "interpretation_limitations"}.issubset(common):
            raise ValueError(f"Incomplete common-holdout comparison report: {common_path}")

    originals = {}
    for name, path_value in original_report_paths.items():
        path = Path(path_value)
        if path.is_file():
            originals[name] = json.loads(path.read_text(encoding="utf-8"))
    return {"common_holdout": common, "original_evaluations": originals}
