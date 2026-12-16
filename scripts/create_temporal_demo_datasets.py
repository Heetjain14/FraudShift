"""Create deterministic, chronologically separated local IEEE-CIS demo datasets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/ieee_cis/train_transaction.csv"
OUTPUT = ROOT / "local/temporal_drift_demo"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_blocks(membership: pd.DataFrame) -> tuple[tuple[int, int], tuple[int, int]]:
    ordered = membership.sort_values(["TransactionDT", "TransactionID"], kind="stable")
    groups = ordered.groupby("TransactionDT", sort=True).size()
    sizes = groups.to_numpy(dtype=np.int64)
    cumulative = np.r_[0, np.cumsum(sizes)]
    positions = {int(value): index for index, value in enumerate(cumulative)}
    historical = None
    for start, value in enumerate(cumulative[:-1]):
        end = positions.get(int(value + 1000))
        if end is not None:
            historical = (start, end - 1)
            break
    if historical is None:
        raise RuntimeError("No exact 1,000-row historical block exists without splitting timestamps.")
    historical_end = int(groups.index[historical[1]])
    current = None
    for start in range(historical[1] + 1, len(groups)):
        end = positions.get(int(cumulative[start] + 1000))
        if end is not None and int(groups.index[start]) > historical_end:
            current = (start, end - 1)
            break
    if current is None:
        raise RuntimeError("No later exact 1,000-row current block exists without splitting timestamps.")
    return historical, current


def timestamp_range(membership: pd.DataFrame, block: tuple[int, int]) -> tuple[int, int]:
    groups = membership.groupby("TransactionDT", sort=True).size()
    return int(groups.index[block[0]]), int(groups.index[block[1]])


def main() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    membership = pd.read_csv(SOURCE, usecols=["TransactionID", "TransactionDT"],
                             dtype={"TransactionID": "int64", "TransactionDT": "int64"})
    historical_block, current_block = find_blocks(membership)
    historical_range = timestamp_range(membership, historical_block)
    current_range = timestamp_range(membership, current_block)
    if historical_range[1] >= current_range[0]:
        raise RuntimeError("Selected timestamp ranges are not strictly chronological.")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    paths = {
        "historical": OUTPUT / "FRAUDSHIFT_TEST_HISTORICAL.csv",
        "current": OUTPUT / "FRAUDSHIFT_TEST_CURRENT.csv",
    }
    # Read only the two deterministic intervals. The source remains untouched.
    frames = {"historical": [], "current": []}
    for chunk in pd.read_csv(SOURCE, chunksize=100_000):
        for name, bounds in (("historical", historical_range), ("current", current_range)):
            selected = chunk[chunk.TransactionDT.between(*bounds)]
            if not selected.empty:
                frames[name].append(selected)
    metadata = {
        "source": "data/raw/ieee_cis/train_transaction.csv",
        "identity_source": None,
        "identity_merge": "Not applied; existing demo convention uses train_transaction columns without train_identity merge.",
        "selection_method": "Stable TransactionDT, TransactionID chronological ordering; first exact 1,000-row timestamp-group block and first later exact 1,000-row block.",
        "label_handling": "isFraud excluded to match existing demo ingestion convention.",
        "datasets": {},
    }
    for name, frame_parts in frames.items():
        frame = pd.concat(frame_parts, ignore_index=True).sort_values(["TransactionDT", "TransactionID"], kind="stable")
        frame = frame.drop(columns=["isFraud"], errors="ignore")
        if len(frame) != 1000 or frame.TransactionID.duplicated().any():
            raise RuntimeError(f"{name} output failed exact row/ID validation.")
        frame.to_csv(paths[name], index=False)
        try:
            display_path = str(paths[name].relative_to(ROOT)).replace("\\", "/")
        except ValueError:
            display_path = str(paths[name])
        metadata["datasets"][name] = {
            "path": display_path,
            "rows": int(len(frame)),
            "columns": int(len(frame.columns)),
            "timestamp_min": int(frame.TransactionDT.min()),
            "timestamp_max": int(frame.TransactionDT.max()),
            "sha256": sha256(paths[name]),
            "schema_sha256": hashlib.sha256("\n".join(frame.columns).encode()).hexdigest(),
        }
    historical = metadata["datasets"]["historical"]
    current = metadata["datasets"]["current"]
    metadata["schema_compatible"] = historical["schema_sha256"] == current["schema_sha256"]
    metadata["chronological_separation"] = historical["timestamp_max"] < current["timestamp_min"]
    metadata["source_sha256"] = sha256(SOURCE)
    (OUTPUT / "FRAUDSHIFT_TEST_METADATA.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
