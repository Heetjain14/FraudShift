"""Command-line entry points."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from fraudshift.audit import audit_dataset, write_audit_report
from fraudshift.baseline import run_baseline_from_csv


def main() -> None:
    parser = argparse.ArgumentParser(prog="fraudshift")
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit_parser = subparsers.add_parser("audit", help="audit local IEEE-CIS CSV files")
    audit_parser.add_argument("--data-dir", default="data/raw/ieee_cis")
    audit_parser.add_argument("--output", default="reports/generated/dataset_audit.json")
    baseline_parser = subparsers.add_parser("baseline", help="train/evaluate the classical reference")
    baseline_parser.add_argument("--data-dir", default="data/raw/ieee_cis")
    baseline_parser.add_argument("--output-dir", default="artifacts/baseline")
    baseline_parser.add_argument("--config", default="configs/default.yaml")
    mlp_parser = subparsers.add_parser("mlp", help="train/evaluate the compact CPU MLP")
    mlp_parser.add_argument("--data-dir", default="data/raw/ieee_cis")
    mlp_parser.add_argument("--output-dir", default="artifacts/mlp")
    mlp_parser.add_argument("--config", default="configs/default.yaml")
    analysis_parser = subparsers.add_parser("analyze", help="post-hoc evaluation of saved checkpoints")
    analysis_parser.add_argument("--data-dir", default="data/raw/ieee_cis")
    analysis_parser.add_argument("--output", default="artifacts/analysis/posthoc_evaluation.json")
    analysis_parser.add_argument("--config", default="configs/default.yaml")
    gnn_parser = subparsers.add_parser("gnn", help="train/evaluate full-data temporal GraphSAGE")
    gnn_parser.add_argument("--data-dir", default="data/raw/ieee_cis")
    gnn_parser.add_argument("--output-dir", default="artifacts/gnn")
    gnn_parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    if args.command == "audit":
        report = audit_dataset(Path(args.data_dir))
        output = write_audit_report(report, args.output)
        print(json.dumps({"status": report["status"], "missing_files": report["missing_files"], "report": str(output)}, indent=2))
    elif args.command == "baseline":
        with Path(args.config).open(encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file) or {}
        report = run_baseline_from_csv(
            Path(args.data_dir) / config.get("data", {}).get("transaction_file", "train_transaction.csv"),
            args.output_dir,
            config,
        )
        print(json.dumps({"test_metrics": report["test_metrics"], "output_dir": args.output_dir}, indent=2))
    elif args.command == "mlp":
        from fraudshift.mlp import run_mlp_from_csv

        with Path(args.config).open(encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file) or {}
        report = run_mlp_from_csv(
            Path(args.data_dir) / config.get("data", {}).get("transaction_file", "train_transaction.csv"),
            args.output_dir,
            config,
        )
        print(json.dumps({"test_metrics": report["test_metrics"], "output_dir": args.output_dir}, indent=2))
    elif args.command == "analyze":
        from fraudshift.posthoc import evaluate_saved_models

        with Path(args.config).open(encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file) or {}
        data = config.get("data", {})
        report = evaluate_saved_models(
            Path(args.data_dir) / data.get("transaction_file", "train_transaction.csv"),
            "artifacts/baseline", "artifacts/mlp", args.output,
            chunk_size=int(config.get("baseline", {}).get("csv_chunk_size", 10_000)),
            sample_modulus=int(config.get("baseline", {}).get("sample_modulus", 5)),
        )
        print(json.dumps({"output": args.output, "rows": report["sampling"]["selected_rows"]}, indent=2))
    elif args.command == "gnn":
        from fraudshift.gnn import train_gnn_from_csv

        with Path(args.config).open(encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file) or {}
        report = train_gnn_from_csv(
            Path(args.data_dir) / config.get("data", {}).get("transaction_file", "train_transaction.csv"),
            args.output_dir,
            config,
        )
        print(json.dumps({"test_metrics": report["test_metrics"], "splits": report["splits"],
                          "output_dir": args.output_dir}, indent=2))


if __name__ == "__main__":
    main()
