"""Small CPU PyTorch MLP using train-only numeric preprocessing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from fraudshift.baseline import _metrics, _select_f1_threshold, _temporal_holdout_metrics, chronological_split


class FraudMLP(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(hidden_size, hidden_size // 2), nn.ReLU(), nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.layers(values).squeeze(1)


def run_mlp_from_csv(
    data_path: str | Path, output_dir: str | Path, config: dict[str, Any]
) -> dict[str, Any]:
    """Train/evaluate one CPU MLP on the same deterministic sampled periods."""
    data = config.get("data", {})
    settings = config.get("mlp", {})
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"Training CSV not found: {path}")
    chunk_size = int(settings.get("csv_chunk_size", 10_000))
    modulus = int(settings.get("sample_modulus", 5))
    id_column = data.get("transaction_id_column", "TransactionID")
    pieces = []
    for chunk in pd.read_csv(path, low_memory=False, chunksize=chunk_size):
        if id_column not in chunk:
            raise ValueError(f"Training data is missing required column: {id_column}")
        mask = (pd.util.hash_pandas_object(chunk[id_column], index=False) % modulus) == 0
        if mask.any():
            pieces.append(chunk.loc[mask])
    if not pieces:
        raise ValueError("Deterministic CSV sample is empty.")
    frame = pd.concat(pieces, ignore_index=True, copy=False)
    label = data.get("label_column", "isFraud")
    time = data.get("time_column", "TransactionDT")
    splits = chronological_split(frame, time, settings.get("train_fraction", 0.70), settings.get("validation_fraction", 0.15))
    feature_columns = [
        c for c in splits["train"].columns
        if c not in {label, id_column} and pd.api.types.is_numeric_dtype(splits["train"][c])
    ]
    if not feature_columns:
        raise ValueError("No numeric input features remain for the MLP.")
    train = splits["train"][feature_columns].to_numpy(dtype=np.float32, copy=True)
    medians = np.nanmedian(np.where(np.isfinite(train), train, np.nan), axis=0)
    medians = np.nan_to_num(medians, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    means = np.zeros(len(feature_columns), dtype=np.float64)
    scales = np.ones(len(feature_columns), dtype=np.float64)

    def transform(part: pd.DataFrame) -> np.ndarray:
        values = part[feature_columns].to_numpy(dtype=np.float32, copy=True)
        values[~np.isfinite(values)] = np.take(medians, np.where(~np.isfinite(values))[1])
        return np.asarray((values - means) / scales, dtype=np.float32)

    train[~np.isfinite(train)] = np.take(medians, np.where(~np.isfinite(train))[1])
    means = train.mean(axis=0, dtype=np.float64)
    scales = train.std(axis=0, dtype=np.float64)
    scales[scales == 0] = 1.0
    train = np.asarray((train - means) / scales, dtype=np.float32)
    validation = transform(splits["validation"])
    test = transform(splits["test"])
    labels = [splits[name][label].to_numpy(dtype=np.float32) for name in ("train", "validation", "test")]
    if any(np.unique(y).size != 2 for y in labels):
        raise ValueError("Every chronological partition must contain both label classes.")

    seed = int(config.get("project", {}).get("seed", 42))
    torch.manual_seed(seed)
    model = FraudMLP(train.shape[1], int(settings.get("hidden_size", 64)))
    device = torch.device("cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(settings.get("learning_rate", 0.001)))
    pos_weight = float((labels[0] == 0).sum() / max(1, (labels[0] == 1).sum()))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
    batch_size = int(settings.get("batch_size", 2048))
    epochs = int(settings.get("epochs", 8))
    x_tensor = torch.from_numpy(train)
    y_tensor = torch.from_numpy(labels[0])
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(x_tensor))
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_tensor[indices]), y_tensor[indices])
            loss.backward()
            optimizer.step()

    def probabilities(values: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            return torch.sigmoid(model(torch.from_numpy(values))).numpy()

    threshold = _select_f1_threshold(pd.Series(labels[1]), probabilities(validation))
    result = {
        "model": "cpu_numeric_mlp",
        "seed": seed,
        "sample": {"method": "stable pandas TransactionID hash modulo N", "modulus": modulus, "rows": len(frame), "csv_chunk_size": chunk_size},
        "split_strategy": "chronological by distinct TransactionDT values",
        "threshold_selection": "validation F1; test period not used",
        "decision_threshold": threshold,
        "features": feature_columns,
        "splits": {name: {"rows": len(part), "time_min": float(part[time].min()), "time_max": float(part[time].max())} for name, part in splits.items()},
        "validation_metrics": _metrics(pd.Series(labels[1]), probabilities(validation), threshold),
        "test_metrics": _metrics(pd.Series(labels[2]), probabilities(test), threshold),
        "test_temporal_metrics": _temporal_holdout_metrics(
            splits["test"], probabilities(test), time, label, threshold
        ),
        "configuration": {"epochs": epochs, "batch_size": batch_size, "hidden_size": int(settings.get("hidden_size", 64)), "positive_weight": pos_weight},
    }
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "input_size": train.shape[1], "feature_columns": feature_columns, "medians": medians, "means": means, "scales": scales, "threshold": threshold}, destination / "mlp_model.pt")
    (destination / "mlp_evaluation.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return result
