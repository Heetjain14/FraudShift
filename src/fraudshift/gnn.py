"""Memory-bounded, causal GraphSAGE for IEEE-CIS transaction events.

The graph uses exact non-missing card1 values as a candidate payment-card
relationship. Each node has at most ``max_neighbors`` edges to prior events.
Only numeric transaction features are used; graph edges contain no labels.
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch import nn

from fraudshift.baseline import _metrics, _select_f1_threshold


class GraphSAGE(nn.Module):
    """Two-layer mean-aggregating GraphSAGE with explicit sampled neighborhoods."""

    def __init__(self, input_size: int, hidden_size: int = 32, dropout: float = 0.15):
        super().__init__()
        self.self1 = nn.Linear(input_size, hidden_size)
        self.neighbor1 = nn.Linear(input_size, hidden_size, bias=False)
        self.self2 = nn.Linear(hidden_size, hidden_size // 2)
        self.neighbor2 = nn.Linear(hidden_size, hidden_size // 2, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size // 2, 1)

    def first_layer(self, self_features: torch.Tensor, neighbor_features: torch.Tensor,
                    neighbor_parent: torch.Tensor) -> torch.Tensor:
        pooled = _segment_mean(neighbor_features, neighbor_parent, len(self_features))
        return torch.relu(self.self1(self_features) + self.neighbor1(pooled))

    def forward(self, root_features: torch.Tensor, root_neighbor_features: torch.Tensor,
                root_neighbor_parent: torch.Tensor, second_features: torch.Tensor,
                second_parent: torch.Tensor) -> torch.Tensor:
        root_h1 = self.first_layer(root_features, root_neighbor_features, root_neighbor_parent)
        neighbor_h1 = self.first_layer(root_neighbor_features, second_features, second_parent)
        pooled_h1 = _segment_mean(neighbor_h1, root_neighbor_parent, len(root_features))
        h2 = torch.relu(self.self2(self.dropout(root_h1)) + self.neighbor2(self.dropout(pooled_h1)))
        return self.output(h2).squeeze(1)


def _segment_mean(values: torch.Tensor, parents: torch.Tensor, size: int) -> torch.Tensor:
    pooled = values.new_zeros((size, values.shape[1]))
    if len(parents):
        pooled.index_add_(0, parents, values)
        counts = values.new_zeros((size, 1))
        counts.index_add_(0, parents, values.new_ones((len(parents), 1)))
        pooled = pooled / counts.clamp_min_(1)
    return pooled


def chronological_indices(times: np.ndarray, train_fraction: float = .70,
                          validation_fraction: float = .15) -> dict[str, np.ndarray]:
    if train_fraction <= 0 or validation_fraction <= 0 or train_fraction + validation_fraction >= 1:
        raise ValueError("Invalid chronological split fractions.")
    unique = np.unique(times)
    if len(unique) < 3:
        raise ValueError("At least three distinct timestamps are required.")
    train_end = max(1, int(len(unique) * train_fraction))
    val_end = max(train_end + 1, int(len(unique) * (train_fraction + validation_fraction)))
    val_end = min(val_end, len(unique) - 1)
    train_cut, val_cut = unique[train_end - 1], unique[val_end - 1]
    order = np.argsort(times, kind="stable")
    sorted_times = times[order]
    train_stop = int(np.searchsorted(sorted_times, train_cut, side="right"))
    val_stop = int(np.searchsorted(sorted_times, val_cut, side="right"))
    return {"train": order[:train_stop], "validation": order[train_stop:val_stop], "test": order[val_stop:]}


def build_causal_csr(card_keys: np.ndarray, times: np.ndarray,
                     max_neighbors: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Build directed prior-to-current CSR edges; missing keys make no edges."""
    if max_neighbors < 1:
        raise ValueError("max_neighbors must be positive.")
    if max_neighbors > np.iinfo(np.uint16).max:
        raise ValueError("max_neighbors is too large.")
    order = np.argsort(times, kind="stable")
    sorted_times = times[order]
    selected_neighbors = np.zeros((len(times), max_neighbors), dtype=np.uint32)
    neighbor_counts = np.zeros(len(times), dtype=np.uint16)
    history: dict[int, deque[int]] = {}
    pos = 0
    while pos < len(order):
        end = int(np.searchsorted(sorted_times, sorted_times[pos], side="right"))
        same_time = order[pos:end]
        pending: list[tuple[int, int]] = []
        for node in same_time:
            key = int(card_keys[node])
            if key:
                prior = history.get(key)
                if prior:
                    selected = list(prior)[-max_neighbors:]
                    selected_neighbors[node, :len(selected)] = selected
                    neighbor_counts[node] = len(selected)
            if key:
                pending.append((key, int(node)))
        for key, node in pending:
            queue = history.get(key)
            if queue is None:
                queue = deque(maxlen=max_neighbors)
                history[key] = queue
            queue.append(node)
        pos = end
    indptr = np.empty(len(times) + 1, dtype=np.uint64)
    indptr[0] = 0
    np.cumsum(neighbor_counts, dtype=np.uint64, out=indptr[1:])
    edges = np.empty(int(indptr[-1]), dtype=np.uint32)
    offset = 0
    for node, count in enumerate(neighbor_counts):
        count = int(count)
        edges[offset:offset + count] = selected_neighbors[node, :count]
        offset += count
    return indptr, edges


def sample_csr(indptr: np.ndarray, indices: np.ndarray, nodes: np.ndarray,
               fanout: int) -> tuple[np.ndarray, np.ndarray]:
    parents: list[int] = []
    neighbors: list[int] = []
    for parent, node in enumerate(nodes):
        start, end = int(indptr[node]), int(indptr[node + 1])
        start = max(start, end - fanout)
        if end > start:
            parents.extend([parent] * (end - start))
            neighbors.extend(indices[start:end].tolist())
    return np.asarray(parents, dtype=np.int64), np.asarray(neighbors, dtype=np.int64)


def _batch_arrays(node_ids: np.ndarray, features: np.ndarray, indptr: np.ndarray,
                  edges: np.ndarray, fanout: int) -> tuple[np.ndarray, ...]:
    root_parent, root_neighbors = sample_csr(indptr, edges, node_ids, fanout)
    second_parent, second_neighbors = sample_csr(indptr, edges, root_neighbors, fanout)
    roots = np.asarray(features[node_ids], dtype=np.float32)
    first = np.asarray(features[root_neighbors], dtype=np.float32).reshape(-1, features.shape[1])
    second = np.asarray(features[second_neighbors], dtype=np.float32).reshape(-1, features.shape[1])
    return roots, first, root_parent, second, second_parent


def _predict(model: GraphSAGE, node_ids: np.ndarray, features: np.ndarray,
             indptr: np.ndarray, edges: np.ndarray, fanout: int,
             batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    results = []
    with torch.no_grad():
        for start in range(0, len(node_ids), batch_size):
            arrays = _batch_arrays(node_ids[start:start + batch_size], features, indptr, edges, fanout)
            tensors = [torch.as_tensor(x, dtype=torch.float32 if i in (0, 1, 3) else torch.long, device=device)
                      for i, x in enumerate(arrays)]
            results.append(torch.sigmoid(model(*tensors)).cpu().numpy())
    return np.concatenate(results) if results else np.empty(0, dtype=np.float32)


def score_future_rows(frame: pd.DataFrame, model: GraphSAGE, artifact_dir: str | Path,
                      preprocessing: dict[str, Any], threshold: float) -> pd.DataFrame:
    """Score future CSV rows against saved causal context and update it in-batch."""
    required = preprocessing["feature_columns"]
    missing = sorted(set(required + ["card1", "TransactionDT"]) - set(frame.columns))
    if missing:
        raise ValueError(f"Input is missing GNN fields: {', '.join(missing)}")
    root = Path(artifact_dir)
    features = np.load(root / "gnn_node_features.npy", mmap_mode="r")
    indptr = np.load(root / "gnn_neighbor_indptr.npy", mmap_mode="r")
    edges = np.load(root / "gnn_neighbor_indices.npy", mmap_mode="r")
    keys = np.load(root / "gnn_card1_keys.npy", mmap_mode="r")
    times = np.load(root / "gnn_times.npy", mmap_mode="r")
    if frame["TransactionDT"].isna().any():
        raise ValueError("GNN scoring requires finite TransactionDT values; relative elapsed timestamps must retain their numeric values.")
    incoming_min = float(pd.to_numeric(frame["TransactionDT"], errors="raise").min())
    context_max = float(times.max())
    if (frame["TransactionDT"] <= context_max).any():
        raise ValueError(
            "GNN scoring accepts only timestamped rows strictly after saved graph context "
            f"(incoming minimum {incoming_min:g}; saved context maximum {context_max:g}). "
            "Use a later chronological window or a model artifact trained for this timestamp domain."
        )
    absent = [key for key in required if key not in frame]
    if absent:
        raise ValueError(f"Input is missing GNN features: {', '.join(absent)}")
    values = frame[required].to_numpy(dtype=np.float32, copy=True)
    medians = np.asarray(preprocessing["medians"], dtype=np.float32)
    means = np.asarray(preprocessing["means"], dtype=np.float32)
    scales = np.asarray(preprocessing["scales"], dtype=np.float32)
    mask = ~np.isfinite(values)
    values[mask] = np.broadcast_to(medians, values.shape)[mask]
    values = np.asarray((values - means) / scales, dtype=np.float32)
    row_keys = pd.util.hash_pandas_object(frame["card1"], index=False).to_numpy(dtype=np.uint64)
    row_keys[frame["card1"].isna().to_numpy()] = 0

    fanout = int(preprocessing["fanout"])
    max_neighbors = int(preprocessing["max_neighbors"])
    needed = set(int(value) for value in row_keys if value)
    history: dict[int, deque[int]] = {key: deque(maxlen=max_neighbors) for key in needed}
    matching = np.flatnonzero(np.isin(keys, np.fromiter(needed, dtype=np.uint64))) if needed else np.empty(0, dtype=int)
    for node in matching[np.argsort(times[matching], kind="stable")]:
        history[int(keys[node])].append(int(node))

    new_features: list[np.ndarray] = []
    new_neighbors: list[list[int]] = []
    output_scores = np.empty(len(frame), dtype=np.float32)
    order = np.argsort(frame["TransactionDT"].to_numpy(), kind="stable")

    def get_features(node: int) -> np.ndarray:
        return np.asarray(features[node], dtype=np.float32) if node < len(features) else new_features[node - len(features)]

    def get_neighbors(node: int) -> list[int]:
        if node >= len(features):
            return new_neighbors[node - len(features)]
        start, end = int(indptr[node]), int(indptr[node + 1])
        return edges[start:end].tolist()

    model.eval()
    pos = 0
    while pos < len(order):
        stop = pos + 1
        current_time = frame.iloc[order[pos]]["TransactionDT"]
        while stop < len(order) and frame.iloc[order[stop]]["TransactionDT"] == current_time:
            stop += 1
        group = order[pos:stop]
        first_ids: list[int] = []
        first_parents: list[int] = []
        row_context: list[list[int]] = []
        for local, row_id in enumerate(group):
            key = int(row_keys[row_id])
            context = list(history.get(key, ())) [-fanout:] if key else []
            row_context.append(context)
            first_ids.extend(context)
            first_parents.extend([local] * len(context))
        second_ids: list[int] = []
        second_parents: list[int] = []
        for parent, node in enumerate(first_ids):
            context = get_neighbors(node)[-fanout:]
            second_ids.extend(context)
            second_parents.extend([parent] * len(context))
        roots = torch.as_tensor(values[group], dtype=torch.float32)
        first = torch.as_tensor(np.asarray([get_features(node) for node in first_ids], dtype=np.float32).reshape(-1, len(required)), dtype=torch.float32)
        root_parent = torch.as_tensor(first_parents, dtype=torch.long)
        second = torch.as_tensor(np.asarray([get_features(node) for node in second_ids], dtype=np.float32).reshape(-1, len(required)), dtype=torch.float32)
        second_parent = torch.as_tensor(second_parents, dtype=torch.long)
        with torch.no_grad():
            probabilities = torch.sigmoid(model(roots, first, root_parent, second, second_parent)).numpy()
            output_scores[group] = probabilities
        # Hold same-time rows back until the complete timestamp group was scored.
        for local, row_id in enumerate(group):
            node_id = len(features) + len(new_features)
            new_features.append(values[row_id].copy())
            new_neighbors.append(row_context[local])
            key = int(row_keys[row_id])
            if key:
                history.setdefault(key, deque(maxlen=max_neighbors)).append(node_id)
        pos = stop
    result = frame.copy()
    result["fraud_score"] = output_scores
    result["alert"] = output_scores >= threshold
    return result.sort_values("fraud_score", ascending=False, kind="stable")


def train_gnn_from_csv(data_path: str | Path, output_dir: str | Path,
                       config: dict[str, Any]) -> dict[str, Any]:
    """Train a full-row temporal GraphSAGE with disk-backed feature storage."""
    start_time = time.monotonic()
    settings = config.get("gnn", {})
    chunk_size = int(settings.get("csv_chunk_size", 10_000))
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"Training CSV not found: {path}")
    label_col = config.get("data", {}).get("label_column", "isFraud")
    time_col = config.get("data", {}).get("time_column", "TransactionDT")
    id_col = config.get("data", {}).get("transaction_id_column", "TransactionID")
    # Small census pass stores only labels and event times; every valid row is retained.
    census_labels, census_times = [], []
    for chunk in pd.read_csv(path, usecols=[id_col, time_col, label_col], chunksize=chunk_size,
                             low_memory=False):
        census_labels.append(chunk[label_col].to_numpy(dtype=np.int8, copy=True))
        census_times.append(chunk[time_col].to_numpy(dtype=np.int64, copy=True))
    labels = np.concatenate(census_labels)
    times = np.concatenate(census_times)
    if not np.isin(labels, (0, 1)).all() or pd.isna(times).any():
        raise ValueError("GNN requires non-missing binary labels and timestamps on all rows.")
    splits = chronological_indices(times, float(settings.get("train_fraction", .70)),
                                   float(settings.get("validation_fraction", .15)))
    if any(np.unique(labels[splits[name]]).size != 2 for name in splits):
        raise ValueError("Each chronological partition must include both label classes.")

    sample = pd.read_csv(path, nrows=10_000, low_memory=False)
    feature_columns = [c for c in sample.select_dtypes(include=[np.number]).columns if c not in {id_col, label_col}]
    del sample
    if not feature_columns:
        raise ValueError("No numeric transaction features found.")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    n, width = len(labels), len(feature_columns)
    features = np.lib.format.open_memmap(destination / "gnn_node_features.npy", mode="w+",
                                        dtype=np.float32, shape=(n, width))
    keys = np.lib.format.open_memmap(destination / "gnn_card1_keys.npy", mode="w+",
                                    dtype=np.uint64, shape=(n,))
    row = 0
    for chunk in pd.read_csv(path, usecols=list(dict.fromkeys(feature_columns + ["card1"])), chunksize=chunk_size,
                             low_memory=False):
        end = row + len(chunk)
        features[row:end] = chunk[feature_columns].to_numpy(dtype=np.float32, copy=False)
        card = chunk["card1"]
        hashed = pd.util.hash_pandas_object(card, index=False).to_numpy(dtype=np.uint64, copy=True)
        hashed[card.isna().to_numpy()] = 0
        keys[row:end] = hashed
        row = end
    features.flush(); keys.flush()

    train_ids = splits["train"]
    medians = np.zeros(width, dtype=np.float32)
    means = np.zeros(width, dtype=np.float64)
    scales = np.ones(width, dtype=np.float64)
    for column in range(width):
        values = np.asarray(features[train_ids, column], dtype=np.float32)
        finite = np.isfinite(values)
        medians[column] = np.median(values[finite]) if finite.any() else 0.0
        values[~finite] = medians[column]
        means[column] = values.mean(dtype=np.float64)
        scales[column] = values.std(dtype=np.float64) or 1.0
        if not math.isfinite(scales[column]) or scales[column] == 0:
            scales[column] = 1.0
    for start in range(0, n, chunk_size):
        block = features[start:min(n, start + chunk_size)]
        for column in range(width):
            values = block[:, column]
            values[~np.isfinite(values)] = medians[column]
        block -= means.astype(np.float32)
        block /= scales.astype(np.float32)
    features.flush()
    indptr, edge_ids = build_causal_csr(np.asarray(keys), times, int(settings.get("max_neighbors", 8)))
    np.save(destination / "gnn_neighbor_indptr.npy", indptr)
    np.save(destination / "gnn_neighbor_indices.npy", edge_ids)
    np.save(destination / "gnn_times.npy", times)
    prep = {"feature_columns": feature_columns, "medians": medians.tolist(), "means": means.tolist(),
            "scales": scales.tolist(), "graph_key": "card1", "hash": "pandas hash_pandas_object, missing excluded",
            "fanout": int(settings.get("fanout", 3)), "max_neighbors": int(settings.get("max_neighbors", 8)),
            "split": {name: {"rows": int(len(ids)), "time_min": int(times[ids].min()),
                              "time_max": int(times[ids].max())} for name, ids in splits.items()}}
    (destination / "gnn_preprocessing.json").write_text(json.dumps(prep, indent=2), encoding="utf-8")

    seed = int(config.get("project", {}).get("seed", 42))
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, int(settings.get("num_threads", 4))))
    rng = np.random.default_rng(seed)
    requested_device = settings.get("device", "auto")
    device = torch.device("cuda" if requested_device in ("auto", "cuda") and torch.cuda.is_available() else "cpu")
    model = GraphSAGE(width, int(settings.get("hidden_size", 32)), float(settings.get("dropout", .15))).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(settings.get("learning_rate", .001)))
    train_labels = labels[train_ids].astype(np.float32)
    pos_weight = float((train_labels == 0).sum() / max(1, (train_labels == 1).sum()))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    batch_size = int(settings.get("batch_size", 256))
    fanout = int(settings.get("fanout", 3))
    epochs = int(settings.get("epochs", 2))
    losses = []
    for _ in range(epochs):
        model.train()
        shuffled = rng.permutation(train_ids)
        running_loss = 0.0
        for start in range(0, len(shuffled), batch_size):
            batch_ids = shuffled[start:start + batch_size]
            arrays = _batch_arrays(batch_ids, features, indptr, edge_ids, fanout)
            tensors = [torch.as_tensor(x, dtype=torch.float32 if i in (0, 1, 3) else torch.long,
                                       device=device) for i, x in enumerate(arrays)]
            y = torch.as_tensor(labels[batch_ids], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(*tensors), y)
            loss.backward(); optimizer.step()
            running_loss += float(loss.detach().cpu()) * len(batch_ids)
        losses.append(running_loss / len(train_ids))

    val_ids = splits["validation"]
    val_probs = _predict(model, val_ids, features, indptr, edge_ids, fanout, batch_size, device)
    threshold = _select_f1_threshold(pd.Series(labels[val_ids]), val_probs)
    test_ids = splits["test"]
    test_probs = _predict(model, test_ids, features, indptr, edge_ids, fanout, batch_size, device)
    test_labels = labels[test_ids]
    metrics = _metrics(pd.Series(test_labels), test_probs, threshold)
    tn, fp, fn, tp = confusion_matrix(test_labels, test_probs >= threshold, labels=[0, 1]).ravel()
    result: dict[str, Any] = {
        "model": "two_layer_causal_mean_graphsage",
        "dataset_file": path.name,
        "eligible_labeled_rows": int(n),
        "all_eligible_rows_accounted_for": int(sum(len(v) for v in splits.values())) == n,
        "row_usage": "100% assigned across chronological train/validation/final holdout; only train partition contributes gradients",
        "split_strategy": "chronological by distinct TransactionDT; ties stay together",
        "threshold_selection": "validation F1; final holdout not used",
        "decision_threshold": float(threshold),
        "splits": {name: {"rows": int(len(ids)), "fraud": int(labels[ids].sum()),
                           "time_min": int(times[ids].min()), "time_max": int(times[ids].max())}
                   for name, ids in splits.items()},
        "features": {"columns": feature_columns, "count": width, "preprocessing_fit": "training period only; per-column median imputation and standardization"},
        "graph": {"node_count": n, "edge_count": int(len(edge_ids)), "edge_direction": "strictly earlier TransactionDT to current node",
                  "relation": "equal non-missing card1 values", "max_incoming_neighbors": int(settings.get("max_neighbors", 8)),
                  "same_timestamp_edges": False, "self_loops": False, "labels_in_graph": False,
                  "cross_period_edges": "validation/holdout nodes can receive messages from prior-period nodes only; no future-to-past edges"},
        "architecture": {"layers": 2, "aggregation": "mean GraphSAGE", "hidden_size": int(settings.get("hidden_size", 32)),
                          "fanout": fanout, "batch_size": batch_size, "epochs": epochs, "loss": "positive-weighted BCEWithLogitsLoss"},
        "seed": seed, "device": str(device), "epoch_losses": losses,
        "torch_version": torch.__version__, "cuda_available": torch.cuda.is_available(),
        "validation_metrics": _metrics(pd.Series(labels[val_ids]), val_probs, threshold),
        "test_metrics": metrics,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "runtime_seconds": round(time.monotonic() - start_time, 2),
    }
    torch.save({"state_dict": model.cpu().state_dict(), "input_size": width,
                "hidden_size": int(settings.get("hidden_size", 32)), "threshold": float(threshold),
                "seed": seed}, destination / "gnn_model.pt")
    prep = {"feature_columns": feature_columns, "medians": medians.tolist(), "means": means.tolist(),
            "scales": scales.tolist(), "graph_key": "card1", "hash": "pandas hash_pandas_object, missing excluded",
            "fanout": fanout, "max_neighbors": int(settings.get("max_neighbors", 8)),
            "split": {name: {"rows": int(len(ids)), "time_min": int(times[ids].min()),
                              "time_max": int(times[ids].max())} for name, ids in splits.items()}}
    (destination / "gnn_config.json").write_text(json.dumps(settings, indent=2, sort_keys=True), encoding="utf-8")
    (destination / "gnn_evaluation.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return result
