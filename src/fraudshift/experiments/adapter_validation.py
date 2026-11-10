"""Generate a bounded artificial frozen plan and validate the disk adapter/workers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fraudshift.experiments.disk_adapter import json_file, prepare_dataset, verify_bundle
from fraudshift.experiments.provenance import sha256_file
from fraudshift.experiments.registry import new_run_id
from fraudshift.experiments.splits import build_split_manifest, chronological_assignment


def synthetic_plan(root, name="fixture", rows=320, mutate=None):
    if not 120 <= rows <= 5000:
        raise ValueError("Bounded synthetic fixture required")
    root = Path(root).resolve()
    directory = root / "experiments/comparisons" / (name + "-input")
    directory.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(71)
    signal = rng.normal(size=rows)
    frame = pd.DataFrame({"TransactionID": np.arange(10000, 10000 + rows, dtype=np.int64),
              "TransactionDT": np.arange(rows, dtype=np.int64) // 2,
              "TransactionAmt": np.exp(rng.normal(2, .5, rows)), "signal": signal,
              "card1": (np.arange(rows) % 11).astype(float),
              "isFraud": (signal + rng.normal(0, .5, rows) > .3).astype(int)})
    frame.loc[::19, "TransactionAmt"] = np.nan
    frame.loc[::31, "card1"] = np.nan
    frame.loc[int(rows * .8):, "card1"] += 100
    if mutate:
        mutate(frame)
    membership = frame[["TransactionID", "TransactionDT"]].sort_values(
        ["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
    split, used = build_split_manifest(membership.TransactionID.to_numpy(),
                       membership.TransactionDT.to_numpy(), labels=None, train_subset_modulus=5)
    codes, _, _ = chronological_assignment(membership.TransactionDT.to_numpy())
    membership["split"] = np.asarray(["train", "validation", "holdout"])[codes]
    membership["selected_for_training"] = used
    member_path = directory / "transaction_ids.csv"
    membership.to_csv(member_path, index=False, mode="x")
    raw = directory / "transactions.csv"
    # Deliberately non-chronological source order tests the explicit ID map.
    frame.sample(frac=1, random_state=17).to_csv(raw, index=False, mode="x", float_format="%.17g")
    columns = ["TransactionAmt", "signal", "TransactionDT"]
    json_file(directory / "columns.json", columns)
    masks = {"train_full": codes == 0, "train": used, "validation": codes == 1, "holdout": codes == 2}
    id_files = {}
    for label, mask in masks.items():
        path = directory / (label + ".npy")
        np.save(path, membership.TransactionID.to_numpy()[mask], allow_pickle=False)
        id_files[label] = {"file": path.relative_to(root).as_posix(), "count": int(mask.sum()),
                           "sha256_npy_file": sha256_file(path)}
    plan = {"status": "PLANNED_NOT_EXECUTED", "synthetic": True,
            "dataset_path": raw.relative_to(root).as_posix(), "dataset_bytes": raw.stat().st_size,
            "dataset_sha256": sha256_file(raw), "metadata_rows": rows,
            "split": split.to_dict(), "id_files": id_files,
            "membership_csv": member_path.relative_to(root).as_posix(),
            "membership_csv_sha256": sha256_file(member_path),
            "feature_columns_path": (directory / "columns.json").relative_to(root).as_posix(),
            "feature_columns_sha256": sha256_file(directory / "columns.json"), "feature_count": 3,
            "selected_graph_nodes": int((used | (codes != 0)).sum())}
    path = directory / "synthetic_plan.json"
    json_file(path, plan)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--rows", type=int, default=320)
    args = parser.parse_args(argv)
    name = new_run_id("adapter", "synthetic")
    plan = synthetic_plan(args.root, name, args.rows)
    bundle = prepare_dataset(plan, args.root, name, synthetic=True, chunk_size=37)
    from fraudshift.experiments.disk_worker import run_synthetic_workers, verify_predictions
    outputs = run_synthetic_workers(bundle, args.root)
    result = {"synthetic": True, "bundle": str(bundle), "dataset": verify_bundle(bundle), "runs": []}
    for output in outputs:
        verify_predictions(bundle, output)
        result["runs"].append(json.loads((output / "execution.json").read_text()))
    json_file(bundle / "validation_summary.json", result)
    print(json.dumps({"synthetic": True, "bundle": str(bundle), "rows": result["dataset"]["rows"],
                      "runs": result["runs"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
