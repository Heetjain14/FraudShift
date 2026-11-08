import json

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import issparse
from fraudshift.scoring import score_frame

from fraudshift.baseline import (
    MISSING_CATEGORY,
    chronological_split,
    run_baseline_from_csv,
    train_evaluate_baseline,
)


@pytest.fixture
def synthetic_transactions():
    rows = []
    for row in range(240):
        rows.append(
            {
                "TransactionID": row + 1,
                "TransactionDT": row // 2,
                "isFraud": row % 2,
                "amount": float(row if row < 200 else row * 100),
                "device": "future-only" if row >= 200 else f"device-{row % 4}",
            }
        )
    return pd.DataFrame(rows)


def test_chronological_split_orders_periods_and_keeps_equal_times_together(synthetic_transactions):
    shuffled = synthetic_transactions.sample(frac=1, random_state=7)
    splits = chronological_split(shuffled)

    assert splits["train"]["TransactionDT"].max() < splits["validation"]["TransactionDT"].min()
    assert splits["validation"]["TransactionDT"].max() < splits["test"]["TransactionDT"].min()
    assert set(splits["train"]["TransactionDT"]).isdisjoint(splits["validation"]["TransactionDT"])
    assert sum(len(part) for part in splits.values()) == len(synthetic_transactions)

    ordered_splits = chronological_split(synthetic_transactions)
    assert np.shares_memory(
        synthetic_transactions["amount"].to_numpy(),
        ordered_splits["train"]["amount"].to_numpy(),
    )


def test_baseline_fits_on_training_and_saves_validation_selected_evaluation(
    synthetic_transactions, tmp_path
):
    result = train_evaluate_baseline(
        synthetic_transactions,
        tmp_path,
        seed=17,
        categorical_max_unique=20,
        one_hot_min_frequency=2,
        max_iter=50,
    )

    assert result["threshold_selection"] == "validation F1; test period not used"
    assert result["splits"]["train"]["time_max"] < result["splits"]["validation"]["time_min"]
    assert result["splits"]["validation"]["time_max"] < result["splits"]["test"]["time_min"]
    assert set(result["test_metrics"]) == {
        "average_precision", "roc_auc", "precision", "recall", "f1", "brier_score",
        "alert_budgets", "calibration_deciles"
    }
    assert set(result["test_metrics"]["alert_budgets"]) == {"top_0.1%", "top_1.0%", "top_5.0%"}
    assert set(result["test_temporal_metrics"]) == {"period_1", "period_2", "period_3"}
    assert (tmp_path / "baseline_model.joblib").is_file()
    saved = json.loads((tmp_path / "baseline_evaluation.json").read_text(encoding="utf-8"))
    assert saved["decision_threshold"] == result["decision_threshold"]
    assert saved["test_metrics"] == result["test_metrics"]

    # A category first appearing after the training window was not learned by the encoder.
    from joblib import load

    artifact = load(tmp_path / "baseline_model.joblib")
    assert artifact["decision_threshold"] == result["decision_threshold"]
    assert artifact["feature_columns"] == result["feature_columns"]
    preprocessor = artifact["pipeline"].named_steps["preprocessing"]
    encoder = preprocessor.named_transformers_["categorical_string"].named_steps["one_hot"]
    device_index = result["categorical_columns"].index("device")
    assert "future-only" not in encoder.categories_[device_index]
    transformed = preprocessor.transform(chronological_split(synthetic_transactions)["train"])
    assert issparse(transformed)
    assert transformed.dtype == np.float32

    changed_test_labels = synthetic_transactions.copy()
    test_rows = changed_test_labels["TransactionDT"] >= result["splits"]["validation"]["time_max"] + 1
    changed_test_labels.loc[test_rows, "isFraud"] = 1 - changed_test_labels.loc[test_rows, "isFraud"]
    changed_result = train_evaluate_baseline(
        changed_test_labels,
        tmp_path / "changed-test-labels",
        seed=17,
        categorical_max_unique=20,
        one_hot_min_frequency=2,
        max_iter=50,
    )
    assert changed_result["decision_threshold"] == result["decision_threshold"]


def test_baseline_rejects_nonbinary_or_missing_labels(synthetic_transactions, tmp_path):
    synthetic_transactions.loc[0, "isFraud"] = np.nan
    with pytest.raises(ValueError, match="non-missing binary values"):
        train_evaluate_baseline(synthetic_transactions, tmp_path, max_iter=2)


def test_csv_runner_uses_repeatable_chunked_hash_sample(synthetic_transactions, tmp_path):
    csv_path = tmp_path / "train_transaction.csv"
    synthetic_transactions.to_csv(csv_path, index=False)
    config = {
        "project": {"seed": 23},
        "data": {},
        "baseline": {
            "csv_chunk_size": 17,
            "sample_modulus": 2,
            "categorical_max_unique": 20,
            "one_hot_min_frequency": 2,
            "max_iter": 50,
        },
    }

    result = run_baseline_from_csv(csv_path, tmp_path / "run", config)

    expected_ids = synthetic_transactions.loc[
        (pd.util.hash_pandas_object(synthetic_transactions["TransactionID"], index=False) % 2)
        == 0,
        "TransactionID",
    ]
    assert result["sampling"]["selected_rows"] == len(expected_ids)
    assert result["splits"]["train"]["rows"] + result["splits"]["validation"]["rows"] + result["splits"]["test"]["rows"] == len(expected_ids)
    saved = json.loads((tmp_path / "run" / "baseline_evaluation.json").read_text())
    assert saved["sampling"]["method"].startswith("pandas stable hash")
    assert saved["sampling"]["selected_rows"] == len(expected_ids)


def test_mlp_synthetic_chronological_smoke(synthetic_transactions, tmp_path):
    pytest.importorskip("torch")
    from fraudshift.mlp import run_mlp_from_csv

    csv_path = tmp_path / "train_transaction.csv"
    synthetic_transactions.to_csv(csv_path, index=False)
    config = {
        "project": {"seed": 4}, "data": {},
        "mlp": {"sample_modulus": 1, "csv_chunk_size": 40, "epochs": 1, "batch_size": 64},
    }
    result = run_mlp_from_csv(csv_path, tmp_path / "mlp", config)
    assert result["threshold_selection"] == "validation F1; test period not used"
    assert result["splits"]["train"]["time_max"] < result["splits"]["validation"]["time_min"]
    assert result["splits"]["validation"]["time_max"] < result["splits"]["test"]["time_min"]
    assert (tmp_path / "mlp" / "mlp_model.pt").is_file()
    assert (tmp_path / "mlp" / "mlp_evaluation.json").is_file()


def test_csv_score_workflow_orders_alerts_and_rejects_missing_features():
    class ProbabilityModel:
        def predict_proba(self, values):
            scores = values["amount"].to_numpy(dtype=float) / 10
            return np.column_stack([1 - scores, scores])

    uploaded_rows = pd.read_csv(pd.io.common.StringIO("amount,reference\n2,a\n9,b\n"))
    scored = score_frame(uploaded_rows, ProbabilityModel(), ["amount"], 0.5)
    assert scored.iloc[0]["reference"] == "b"
    assert scored.iloc[0]["alert"]
    with pytest.raises(ValueError, match="missing model features"):
        score_frame(uploaded_rows[["reference"]], ProbabilityModel(), ["amount"], 0.5)


def test_metrics_include_tie_aware_budgets_and_calibration():
    from fraudshift.baseline import _metrics

    result = _metrics(pd.Series([0, 1, 1, 0]), np.array([0.5, 0.5, 0.5, 0.5]), 0.5)
    assert result["alert_budgets"]["top_0.1%"] == {
        "alerts": 1,
        "precision": 0.5,
        "recall": 0.25,
        "tie_handling": "expected positives for fractional selection within tied scores",
    }
    assert result["brier_score"] == 0.25
    assert result["calibration_deciles"]


def test_baseline_normalizes_mixed_categorical_values_and_missing_values(
    synthetic_transactions, tmp_path
):
    synthetic_transactions["device"] = pd.Series(
        ["phone", 2.5, None, np.nan] * 60, dtype=object
    )

    result = train_evaluate_baseline(
        synthetic_transactions,
        tmp_path,
        seed=17,
        categorical_max_unique=20,
        one_hot_min_frequency=2,
        max_iter=50,
    )

    assert "amount" in result["numeric_columns"]
    from joblib import load

    pipeline = load(tmp_path / "baseline_model.joblib")["pipeline"]
    encoder = pipeline.named_steps["preprocessing"].named_transformers_[
        "categorical_string"
    ].named_steps["one_hot"]
    device_index = result["categorical_columns"].index("device")
    categories = encoder.categories_[device_index]
    assert MISSING_CATEGORY in categories
    assert all(isinstance(category, str) for category in categories)
