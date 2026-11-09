"""Register the original v0.1 experiments WITHOUT altering or re-running them.

Each legacy run keeps a pointer (path + SHA-256) to its untouched evaluation JSON.
All are marked as not comparable under the fair protocol.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from fraudshift.experiments.provenance import sha256_file
from fraudshift.experiments.registry import ExperimentRegistry, RunRecord

SCALAR_METRICS = ("average_precision", "roc_auc", "precision", "recall", "f1", "brier_score")


def _scalars(metrics: dict[str, Any] | None) -> dict[str, Any] | None:
    if not metrics:
        return None
    result = {k: metrics[k] for k in SCALAR_METRICS if k in metrics}
    if "alert_budgets" in metrics:
        result["alert_budgets"] = metrics["alert_budgets"]
    return result


def _columns_digest(columns: list[str]) -> str:
    return hashlib.sha256("\n".join(columns).encode()).hexdigest()


def _artifact(root: Path, relative: str) -> dict[str, Any]:
    path = root / relative
    return {"path": relative, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _load(root: Path, relative: str) -> dict[str, Any]:
    return json.loads((root / relative).read_text(encoding="utf-8"))


def legacy_records(project_root: str | Path) -> list[RunRecord]:
    root = Path(project_root)
    sampled_limit = (
        "Trained on a deterministic 1-in-5 TransactionID-hash sample; split boundaries were "
        "computed on the sampled rows, so they differ from the full-data split."
    )
    records: list[RunRecord] = []

    for model, report_path, model_path, feature_key in (
        ("sgd_logistic", "artifacts/baseline/baseline_evaluation.json", "artifacts/baseline/baseline_model.joblib", "feature_columns"),
        ("mlp", "artifacts/mlp/mlp_evaluation.json", "artifacts/mlp/mlp_model.pt", "features"),
    ):
        report = _load(root, report_path)
        columns = list(report[feature_key])
        records.append(RunRecord(
            run_id=f"legacy-v0-1-{model.replace('_', '-')}",
            kind="legacy_import", model=model, label="original v0.1 experiment",
            provenance=f"Imported unchanged from {report_path} (sha256 in artifacts).",
            seed=report.get("seed"),
            dataset={"name": "IEEE-CIS train_transaction.csv", "sample": report.get("sampling") or report.get("sample")},
            split={"train_rows": report["splits"]["train"]["rows"],
                   "validation_rows": report["splits"]["validation"]["rows"],
                   "holdout_rows": report["splits"]["test"]["rows"],
                   "time_range": {k: [v["time_min"], v["time_max"]] for k, v in report["splits"].items()},
                   "split_id": None},
            features={"count": len(columns), "columns_sha256": _columns_digest(columns),
                      "includes_TransactionDT": "TransactionDT" in columns},
            config=report.get("configuration", {}),
            threshold={"value": report["decision_threshold"], "selected_on": "validation F1 (sampled validation period)"},
            metrics={"validation": _scalars(report.get("validation_metrics")),
                     "holdout": _scalars(report.get("test_metrics"))},
            resources={"wall_seconds": None, "peak_rss_mb": None, "peak_gpu_mb": None},
            artifacts=[_artifact(root, report_path), _artifact(root, model_path)],
            limitations=[sampled_limit, "Resource usage was not recorded by the original run."],
        ))

    gnn = _load(root, "artifacts/gnn/gnn_evaluation.json")
    prep = _load(root, "artifacts/gnn/gnn_preprocessing.json")
    columns = list(prep["feature_columns"])
    records.append(RunRecord(
        run_id="legacy-v0-1-graphsage",
        kind="legacy_import", model="graphsage", label="original v0.1 experiment",
        provenance="Imported unchanged from artifacts/gnn/gnn_evaluation.json.",
        seed=gnn.get("seed"),
        dataset={"name": "IEEE-CIS train_transaction.csv", "eligible_rows": gnn["eligible_labeled_rows"]},
        split={"train_rows": gnn["splits"]["train"]["rows"],
               "validation_rows": gnn["splits"]["validation"]["rows"],
               "holdout_rows": gnn["splits"]["test"]["rows"],
               "time_range": {k: [v["time_min"], v["time_max"]] for k, v in gnn["splits"].items()},
               "fraud_rows": {k: v["fraud"] for k, v in gnn["splits"].items()},
               "split_id": None},
        features={"count": len(columns), "columns_sha256": _columns_digest(columns),
                  "includes_TransactionDT": "TransactionDT" in columns},
        config={**gnn["architecture"], "graph": gnn["graph"], "epoch_losses": gnn["epoch_losses"]},
        threshold={"value": gnn["decision_threshold"], "selected_on": "validation F1 (full-data validation period)"},
        metrics={"validation": _scalars(gnn.get("validation_metrics")), "holdout": _scalars(gnn["test_metrics"])},
        resources={"wall_seconds": None, "peak_rss_mb": None, "peak_gpu_mb": None,
                   "total_run_seconds_reported_by_run": gnn["runtime_seconds"], "device": gnn["device"]},
        artifacts=[_artifact(root, "artifacts/gnn/gnn_evaluation.json"), _artifact(root, "artifacts/gnn/gnn_model.pt")],
        limitations=["Single epoch, hidden size 16, batch 64, fanout 2, CPU only; initial baseline, not tuned.",
                     "Trained on all eligible rows (different from SGD/MLP regime).",
                     "Reported total runtime covers graph build, training and evaluation."],
    ))

    common = _load(root, "artifacts/analysis/common_holdout_comparison.json")
    records.append(RunRecord(
        run_id="legacy-v0-1-common-holdout-comparison",
        kind="legacy_import", model="sgd+mlp+graphsage (post-hoc)", label="original common-holdout rescoring",
        provenance=("Imported unchanged from artifacts/analysis/common_holdout_comparison.json. "
                    "The script that generated this report is not part of the repository."),
        dataset={"name": common["dataset"]},
        split={"holdout_rows": common["holdout"]["rows"],
               "time_range": {"holdout": [common["holdout"]["time_min"], common["holdout"]["time_max"]]},
               "fraud_rows": {"holdout": common["holdout"]["fraud_rows"]}, "split_id": None},
        threshold={n: v["value"] for n, v in common["thresholds"].items()},
        metrics={"holdout_by_model": {n: _scalars(m) for n, m in common["metrics"].items()}},
        artifacts=[_artifact(root, "artifacts/analysis/common_holdout_comparison.json")],
        limitations=common["interpretation_limitations"],
    ))
    return records


def import_legacy(project_root: str | Path, registry: ExperimentRegistry) -> list[str]:
    """Idempotent: runs that already exist are left untouched."""
    written = []
    for record in legacy_records(project_root):
        try:
            registry.record(record)
            written.append(record.run_id)
        except FileExistsError:
            continue
    return written
