"""One shared chronological split definition for every model.

The rule is identical to ``baseline.chronological_split`` and ``gnn.chronological_indices``
(distinct timestamps, equal timestamps stay together); tests assert that equivalence. The
split is always defined on the FULL labelled table. Training may optionally be thinned to a
common deterministic subset, but validation and holdout rows are never thinned.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

PROTOCOL = "chronological-distinct-timestamps-v1"
SPLIT_NAMES = ("train", "validation", "holdout")


@dataclass(frozen=True)
class SplitManifest:
    split_id: str
    protocol: str
    train_fraction: float
    validation_fraction: float
    train_end_time: float
    validation_end_time: float
    train_subset_modulus: int | None
    rows: dict[str, int]
    fraud_rows: dict[str, int] | None
    time_range: dict[str, list[float]]
    id_sha256: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def chronological_assignment(
    times: np.ndarray, train_fraction: float = 0.70, validation_fraction: float = 0.15
) -> tuple[np.ndarray, float, float]:
    """Return per-row split labels (0=train, 1=validation, 2=holdout) and the two cutoffs."""
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1):
        raise ValueError("Split fractions must be between 0 and 1.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must sum to less than 1.")
    times = np.asarray(times)
    if times.size == 0 or pd.isna(times).any():
        raise ValueError("Times must be non-empty and contain no missing values.")
    unique = np.unique(times)
    if len(unique) < 3:
        raise ValueError("At least three distinct timestamps are required.")
    train_end = max(1, int(len(unique) * train_fraction))
    validation_end = max(train_end + 1, int(len(unique) * (train_fraction + validation_fraction)))
    validation_end = min(validation_end, len(unique) - 1)
    train_cut, validation_cut = unique[train_end - 1], unique[validation_end - 1]
    assignment = np.full(len(times), 2, dtype=np.int8)
    assignment[times <= validation_cut] = 1
    assignment[times <= train_cut] = 0
    return assignment, float(train_cut), float(validation_cut)


def common_training_mask(
    transaction_ids: np.ndarray, assignment: np.ndarray, modulus: int
) -> np.ndarray:
    """Training rows kept by the same stable hash the legacy 1-in-N sampler used."""
    if modulus < 1:
        raise ValueError("modulus must be positive.")
    hashed = pd.util.hash_pandas_object(pd.Series(transaction_ids), index=False).to_numpy()
    return (assignment == 0) & ((hashed % np.uint64(modulus)) == 0)


def _ids_digest(ids: np.ndarray) -> str:
    return hashlib.sha256(np.sort(np.asarray(ids, dtype=np.int64)).tobytes()).hexdigest()


def build_split_manifest(
    transaction_ids: np.ndarray,
    times: np.ndarray,
    labels: np.ndarray | None = None,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    train_subset_modulus: int | None = None,
) -> tuple[SplitManifest, np.ndarray]:
    """Build the manifest and a boolean 'row is used for training' mask aligned to the inputs."""
    ids = np.asarray(transaction_ids)
    times = np.asarray(times)
    if len(ids) != len(times) or (labels is not None and len(labels) != len(ids)):
        raise ValueError("transaction_ids, times and labels must have equal length.")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("transaction_ids must be unique.")
    assignment, train_cut, validation_cut = chronological_assignment(
        times, train_fraction, validation_fraction
    )
    if train_subset_modulus is None:
        used_train = assignment == 0
    else:
        used_train = common_training_mask(ids, assignment, train_subset_modulus)
    membership = {
        "train": used_train,
        "validation": assignment == 1,
        "holdout": assignment == 2,
    }
    fraud_rows = None
    if labels is not None:
        labels = np.asarray(labels)
        fraud_rows = {n: int(labels[m].sum()) for n, m in membership.items()}
        for name, mask in membership.items():
            if np.unique(labels[mask]).size != 2:
                raise ValueError(f"The {name} split must contain both label classes.")
    rows = {n: int(m.sum()) for n, m in membership.items()}
    id_sha = {n: _ids_digest(ids[m]) for n, m in membership.items()}
    identity = {
        "protocol": PROTOCOL,
        "fractions": [train_fraction, validation_fraction],
        "cutoffs": [train_cut, validation_cut],
        "subset_modulus": train_subset_modulus,
        "id_sha256": id_sha,
    }
    split_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    manifest = SplitManifest(
        split_id=split_id,
        protocol=PROTOCOL,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        train_end_time=train_cut,
        validation_end_time=validation_cut,
        train_subset_modulus=train_subset_modulus,
        rows=rows,
        fraud_rows=fraud_rows,
        time_range={n: [float(times[m].min()), float(times[m].max())] for n, m in membership.items()},
        id_sha256=id_sha,
    )
    return manifest, used_train
