import pandas as pd

from fraudshift.audit import EXPECTED_FILES, audit_dataset, write_audit_report


def test_audit_reports_schema_labels_time_missingness_and_leakage(ieee_cis_smoke_dir, tmp_path):
    report = audit_dataset(ieee_cis_smoke_dir)
    train = report["files"]["train_transaction.csv"]
    assert report["status"] == "complete"
    assert train["rows"] == 4
    assert train["labels"]["positive_count"] == 1
    assert train["time"]["minimum"] == 100
    assert train["transaction_id"]["unique_count"] == 4
    assert train["missing"]["total_cells"] == 1
    assert any(item["column"] == "post_outcome" for item in report["leakage_review"])
    destination = write_audit_report(report, tmp_path / "report.json")
    assert destination.is_file()


def test_audit_is_partial_when_data_is_absent(tmp_path):
    report = audit_dataset(tmp_path)
    assert report["status"] == "partial"
    assert len(report["missing_files"]) == 5


def test_audit_is_not_complete_when_all_csv_files_are_unreadable(tmp_path):
    for filename in EXPECTED_FILES:
        (tmp_path / filename).write_text('"unterminated', encoding="utf-8")

    report = audit_dataset(tmp_path)

    assert report["missing_files"] == []
    assert all("read_error" in report["files"][filename] for filename in EXPECTED_FILES)
    assert report["status"] != "complete"


def test_audit_reports_missing_required_transaction_columns(ieee_cis_smoke_dir):
    path = ieee_cis_smoke_dir / "train_transaction.csv"
    frame = pd.read_csv(path).drop(
        columns=["TransactionID", "TransactionDT", "isFraud"]
    )
    frame.to_csv(path, index=False)

    report = audit_dataset(ieee_cis_smoke_dir)

    assert report["missing_required_columns"]["train_transaction.csv"] == [
        "TransactionDT",
        "TransactionID",
        "isFraud",
    ]
    assert any(
        "train_transaction.csv is missing required columns" in warning
        for warning in report["warnings"]
    )


def test_audit_reports_missing_and_unexpected_fraud_labels(ieee_cis_smoke_dir):
    path = ieee_cis_smoke_dir / "train_transaction.csv"
    frame = pd.read_csv(path)
    frame["isFraud"] = [0, 1, float("nan"), 2]
    frame.to_csv(path, index=False)

    report = audit_dataset(ieee_cis_smoke_dir)
    labels = report["files"]["train_transaction.csv"]["labels"]

    assert labels["value_counts"]["nan"] == 1
    assert labels["value_counts"]["2.0"] == 1
    assert labels["non_binary_or_missing_count"] == 2
    assert any(
        "missing or non-binary values in isFraud" in warning
        for warning in report["warnings"]
    )
