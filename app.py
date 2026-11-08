"""Lightweight batch investigation UI for a saved FraudShift baseline."""

from pathlib import Path
import json
import sys

import joblib
import pandas as pd
import streamlit as st

PROJECT_SRC = Path(__file__).resolve().parent / "src"
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from fraudshift.scoring import score_frame, score_mlp_frame
from fraudshift.reporting import load_evaluation_reports

st.set_page_config(page_title="FraudShift", layout="wide")
st.title("FraudShift - payment review")
st.caption("Research prototype. Scores are not decisions and require investigator review.")

artifact_path = Path("artifacts/baseline/baseline_model.joblib")
metrics_path = Path("artifacts/baseline/baseline_evaluation.json")
if not artifact_path.is_file() or not metrics_path.is_file():
    st.error("Baseline artifacts are missing. Run the documented baseline command first.")
    st.stop()

artifact = joblib.load(artifact_path)
metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
pipeline = artifact["pipeline"]
threshold = float(artifact["decision_threshold"])
mlp_metrics_path = Path("artifacts/mlp/mlp_evaluation.json")
mlp_model_path = Path("artifacts/mlp/mlp_model.pt")
gnn_model_path = Path("artifacts/gnn/gnn_model.pt")
gnn_metrics_path = Path("artifacts/gnn/gnn_evaluation.json")
analysis_dir = Path("artifacts/analysis")
evaluation_reports = load_evaluation_reports(
    analysis_dir / "common_holdout_comparison.json",
    {
        "baseline": metrics_path,
        "mlp": mlp_metrics_path,
        "graphsage": gnn_metrics_path,
    },
)
common_report = evaluation_reports["common_holdout"]
if common_report:
    st.subheader("Common final chronological holdout")
    holdout = common_report["holdout"]
    st.caption(
        f"Same {holdout['rows']:,} labelled training rows for every model; "
        f"TransactionDT {holdout['time_min']:,}–{holdout['time_max']:,}. "
        "Saved checkpoints were rescored without fitting or holdout threshold tuning."
    )
    common_models = common_report["metrics"]
    threshold_values = common_report["thresholds"]
    regimes = common_report["training_regimes"]
    common_rows = []
    for name, model_metrics in common_models.items():
        common_rows.append({
            "model": name,
            "training_data": regimes[name],
            "threshold": threshold_values[name]["value"],
            **{key: model_metrics[key] for key in
               ("average_precision", "roc_auc", "precision", "recall", "f1")},
        })
    st.dataframe(pd.DataFrame(common_rows).set_index("model"), width="stretch")
    for note in common_report["interpretation_limitations"]:
        st.caption(note)
else:
    st.info("No saved common-holdout comparison is available yet.")

st.subheader("Original model evaluation reports")
st.caption(
    "These are each model's original saved evaluations. Their holdout row sets and "
    "training regimes differ, so read them as individual reports, not a direct comparison."
)
original_rows = []
for name, original in evaluation_reports["original_evaluations"].items():
    test_split = original.get("splits", {}).get("test", {})
    old_metrics = original.get("test_metrics", {})
    original_rows.append({
        "report": name,
        "test_rows": test_split.get("rows"),
        "time_min": test_split.get("time_min"),
        "time_max": test_split.get("time_max"),
        "average_precision": old_metrics.get("average_precision"),
        "roc_auc": old_metrics.get("roc_auc"),
        "precision": old_metrics.get("precision"),
        "recall": old_metrics.get("recall"),
        "f1": old_metrics.get("f1"),
    })
if original_rows:
    st.dataframe(pd.DataFrame(original_rows).set_index("report"), width="stretch")
st.metric("Classical baseline validation-selected threshold", f"{threshold:.5f}")

posthoc_path = analysis_dir / "posthoc_evaluation.json"
if posthoc_path.is_file():
    posthoc = json.loads(posthoc_path.read_text(encoding="utf-8"))
    st.caption("Calibration, temporal slices, alert budgets, and card1 unseen-group metrics are post-hoc checkpoint scores; no refitting was done.")
    diagnostic_model = st.selectbox("Diagnostics model", list(posthoc["models"]))
    diagnostics = posthoc["models"][diagnostic_model]
    st.write("Alert-budget metrics (tie scores handled by expected fractional selection)")
    st.dataframe(pd.DataFrame(diagnostics["test_metrics"]["alert_budgets"]).T, width="stretch")
    slices = diagnostics["temporal_slices"]
    temporal_rows = [
        {"period": key, "rows": value["rows"], "time_min": value["time_min"], "time_max": value["time_max"],
         "average_precision": value["metrics"]["average_precision"] if value["metrics"] else None}
        for key, value in slices.items()
    ]
    st.write("Chronological holdout slices")
    st.dataframe(pd.DataFrame(temporal_rows), width="stretch")
    st.write("Calibration deciles; compare predicted mean score with observed fraud rate")
    st.dataframe(pd.DataFrame(diagnostics["test_metrics"]["calibration_deciles"]), width="stretch")

uploaded = st.file_uploader("Upload one or more transaction rows as CSV", type="csv")
model_choices = ["Classical baseline"]
if mlp_model_path.is_file():
    model_choices.append("PyTorch MLP")
if gnn_model_path.is_file():
    model_choices.append("Causal GraphSAGE")
model_choice = st.selectbox("Scoring model", model_choices)
if uploaded is not None:
    rows = pd.read_csv(uploaded)
    try:
        if model_choice == "Causal GraphSAGE":
            import torch
            from fraudshift.gnn import GraphSAGE, score_future_rows

            gnn_weights = torch.load(gnn_model_path, map_location="cpu", weights_only=True)
            gnn_prep = json.loads(Path("artifacts/gnn/gnn_preprocessing.json").read_text(encoding="utf-8"))
            model = GraphSAGE(gnn_weights["input_size"], gnn_weights["hidden_size"])
            model.load_state_dict(gnn_weights["state_dict"])
            queue = score_future_rows(rows, model, gnn_model_path.parent, gnn_prep, gnn_weights["threshold"])
        elif model_choice == "PyTorch MLP":
            import torch
            from fraudshift.mlp import FraudMLP

            mlp_artifact = torch.load(mlp_model_path, map_location="cpu", weights_only=False)
            mlp_report = json.loads(mlp_metrics_path.read_text(encoding="utf-8"))
            model = FraudMLP(len(mlp_artifact["feature_columns"]), mlp_report["configuration"]["hidden_size"])
            model.load_state_dict(mlp_artifact["state_dict"])
            queue = score_mlp_frame(rows, mlp_artifact, model)
        else:
            queue = score_frame(rows, pipeline, artifact["feature_columns"], threshold)
        st.subheader("Investigation queue")
        st.dataframe(queue.head(100), width="stretch")
        st.download_button("Download scored rows", queue.to_csv(index=False), "fraudshift_scores.csv")
    except (ValueError, TypeError) as error:
        st.error(str(error))

st.subheader("Limitations")
st.write(
    "This research baseline was trained on a deterministic 1-in-5 sample. "
    "It does not use identity-table joins, novelty scoring, analyst feedback, "
    "calibration, or production controls. A high score is a review signal only."
)
