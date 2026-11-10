"""Small, synthetic-only fair comparison. No raw-data loader or real-data execution path."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import confusion_matrix

from fraudshift.baseline import _metrics
from fraudshift.gnn import GraphSAGE, _batch_arrays, _predict, build_causal_csr
from fraudshift.mlp import FraudMLP
from fraudshift.experiments.provenance import sha256_file
from fraudshift.experiments.registry import ExperimentRegistry, ResourceMonitor, RunRecord, new_run_id
from fraudshift.experiments.splits import build_split_manifest, chronological_assignment

MODELS = ("sgd", "mlp", "graphsage", "graphsage_no_neighbors")
FEATURES = ("TransactionAmt", "signal", "TransactionDT")
SOURCE_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class FairConfig:
    seeds: tuple[int, ...] = (13, 29)
    train_subset_modulus: int = 2
    epochs: int = 2
    hidden_size: int = 16
    batch_size: int = 64
    max_neighbors: int = 4
    fanout: int = 2
    learning_rate: float = 0.001
    sgd_max_iter: int = 100
    # Fixed BEFORE any labels are read. No outer validation/holdout selection.
    threshold: float = 0.5
    include_transaction_dt: bool = True

    def validate(self):
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Seeds must be nonempty and unique")
        if any(not isinstance(s, int) or not 0 <= s < 2**32 for s in self.seeds):
            raise ValueError("Invalid seed")
        if any(not isinstance(v, int) or v < 1 for v in (
            self.train_subset_modulus, self.epochs, self.batch_size,
            self.max_neighbors, self.fanout, self.sgd_max_iter,
        )) or self.hidden_size < 2:
            raise ValueError("Invalid positive model configuration")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Invalid learning rate")
        if not np.isfinite(self.threshold) or not 0 < self.threshold < 1:
            raise ValueError("Invalid fixed threshold")


def synthetic_transactions(rows=600, seed=71):
    """Known artificial fixture, with ties, missing values and unfamiliar key proxies."""
    if not 120 <= rows <= 5000:
        raise ValueError("Synthetic fixture must have 120..5000 rows")
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=rows)
    keys = (np.arange(rows) % 13).astype(float)
    keys[int(rows * .8):] += 100
    keys[::31] = np.nan
    frame = pd.DataFrame({
        "TransactionID": np.arange(10000, 10000 + rows, dtype=np.int64),
        "TransactionDT": np.arange(rows) // 2,
        "TransactionAmt": np.exp(rng.normal(2, .5, rows)),
        "signal": signal,
        "card1": keys,
        "isFraud": (signal + rng.normal(0, .6, rows) > .5).astype(np.uint8),
    })
    frame.loc[::19, "TransactionAmt"] = np.nan
    frame.attrs["synthetic"] = True
    frame.attrs["generator_seed"] = seed
    return frame


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)


def aligned_predictions(expected_ids, predictions):
    """Join by ID, never by incidental CSV order; reject missing/extra/duplicate IDs."""
    expected = np.asarray(expected_ids, dtype=np.int64)
    if len(np.unique(expected)) != len(expected):
        raise ValueError("Duplicate expected TransactionID")
    ids = predictions["TransactionID"]
    if ids.isna().any() or not pd.api.types.is_integer_dtype(ids):
        raise ValueError("Prediction TransactionID must be nonmissing integers")
    if ids.duplicated().any() or set(ids) != set(expected):
        raise ValueError("Prediction TransactionID alignment mismatch")
    values = predictions.set_index("TransactionID").loc[expected, "fraud_score"].to_numpy()
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Invalid prediction probability")
    return values


def fit_preprocessor(training, columns):
    """No evaluation frame or labels are accepted by this fit function."""
    values = training[list(columns)].to_numpy(dtype=np.float32, copy=True)
    medians = np.array([
        np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.
        for col in values.T
    ], dtype=np.float32)
    values = np.where(np.isfinite(values), values, medians)
    means = values.mean(axis=0, dtype=np.float64)
    scales = values.std(axis=0, dtype=np.float64)
    scales[scales == 0] = 1
    return {"columns": list(columns), "medians": medians.tolist(),
            "means": means.tolist(), "scales": scales.tolist(),
            "fit": "selected training IDs only", "output_dtype": "float32"}


def transform(frame, prep):
    values = frame[prep["columns"]].to_numpy(dtype=np.float32, copy=True)
    values = np.where(np.isfinite(values), values, np.asarray(prep["medians"]))
    return np.asarray((values - prep["means"]) / prep["scales"], dtype=np.float32)


def causal_graph(metadata, max_neighbors):
    """Accept only ID/time/key metadata, not labels or outcome-derived attributes."""
    if set(metadata.columns) != {"TransactionID", "TransactionDT", "card1"}:
        raise ValueError("Graph accepts only ID/time/key metadata")
    keys = pd.util.hash_pandas_object(metadata.card1, index=False).to_numpy(dtype=np.uint64)
    keys[metadata.card1.isna().to_numpy()] = 0
    times = metadata.TransactionDT.to_numpy()
    indptr, edges = build_causal_csr(keys, times, max_neighbors)
    for target in range(len(times)):
        neighbors = edges[indptr[target]:indptr[target + 1]]
        if (neighbors == target).any() or not (times[neighbors] < times[target]).all():
            raise ValueError("Noncausal graph edge")
        if len(neighbors) and (keys[target] == 0 or not (keys[neighbors] == keys[target]).all()):
            raise ValueError("Invalid graph key")
    return indptr, edges


def train_model(name, x, train_nodes, training_labels, graph, config, seed):
    """Training labels correspond ONLY to train_nodes. No evaluation labels accepted."""
    if len(train_nodes) != len(training_labels) or set(np.unique(training_labels)) != {0, 1}:
        raise ValueError("Training needs aligned binary labels with both classes")
    if name == "sgd":
        model = SGDClassifier(loss="log_loss", class_weight="balanced", random_state=seed,
                              max_iter=config.sgd_max_iter, tol=1e-3, shuffle=True)
        model.fit(x[train_nodes], training_labels)
        return model
    torch.manual_seed(seed)
    model = (FraudMLP(x.shape[1], config.hidden_size) if name == "mlp"
             else GraphSAGE(x.shape[1], config.hidden_size, dropout=.15))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    weight = float((training_labels == 0).sum() / (training_labels == 1).sum())
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight))
    rng = np.random.default_rng(seed)
    for _ in range(config.epochs):
        model.train()
        for offset in range(0, len(train_nodes), config.batch_size):
            # A single seed-specific permutation per epoch, shared between graph and control.
            if offset == 0:
                order = rng.permutation(len(train_nodes))
            positions = order[offset:offset + config.batch_size]
            nodes = train_nodes[positions]
            optimizer.zero_grad(set_to_none=True)
            if name == "mlp":
                logits = model(torch.from_numpy(x[nodes]))
            else:
                arrays = _batch_arrays(nodes, x, *graph, config.fanout)
                tensors = [torch.as_tensor(a, dtype=torch.float32 if i in (0, 1, 3)
                                           else torch.long) for i, a in enumerate(arrays)]
                logits = model(*tensors)
            loss = loss_fn(logits, torch.as_tensor(training_labels[positions], dtype=torch.float32))
            loss.backward()
            optimizer.step()
    return model


def predict_model(name, model, x, graph, config):
    if name == "sgd":
        return model.predict_proba(x)[:, 1]
    if name != "mlp":
        return _predict(model, np.arange(len(x)), x, *graph, config.fanout,
                        config.batch_size, torch.device("cpu"))
    model.eval()
    with torch.no_grad():
        return np.concatenate([
            torch.sigmoid(model(torch.from_numpy(x[i:i + config.batch_size]))).numpy()
            for i in range(0, len(x), config.batch_size)
        ])


def evaluation_metrics(labels, scores, threshold):
    """Reporting only; called after training, checkpointing and prediction persistence."""
    labels = np.asarray(labels)
    if not len(labels):
        return {"rows": 0, "average_precision": None, "roc_auc": None}
    tn, fp, fn, tp = confusion_matrix(labels, scores >= threshold, labels=[0, 1]).ravel()
    if len(np.unique(labels)) == 2:
        result = _metrics(pd.Series(labels), scores, threshold)
    else:
        result = {"average_precision": None, "roc_auc": None,
                  "precision": float(tp / max(1, tp + fp)),
                  "recall": float(tp / max(1, tp + fn)),
                  "f1": float(2 * tp / max(1, 2 * tp + fp + fn)),
                  "single_class": True}
    result.update(rows=len(labels), confusion_matrix={k: int(v) for k, v in
                  zip(("tn", "fp", "fn", "tp"), (tn, fp, fn, tp))},
                  false_positive_rate=float(fp / max(1, fp + tn)),
                  alert_count=int(fp + tp), alert_fraction=float((fp + tp) / len(labels)))
    return result


def source_snapshot(destination):
    """Capture actual source bytes as well as the commit, including uncommitted changes."""
    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "safe.directory=" + SOURCE_ROOT.as_posix(), "-C", str(SOURCE_ROOT),
             *args], stderr=subprocess.DEVNULL).decode().strip()
    try:
        commit, status = git("rev-parse", "HEAD"), git("status", "--porcelain", "--untracked-files=normal")
    except (OSError, subprocess.CalledProcessError):
        commit, status = None, "Git unavailable; source snapshot remains authoritative"
    hashes = {}
    for p in sorted((SOURCE_ROOT / "src").rglob("*.py")):
        rel = p.relative_to(SOURCE_ROOT)
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            f.write(p.read_bytes())
        hashes[rel.as_posix()] = sha256_file(target)
    return {"commit": commit, "worktree_status": status, "source_sha256": hashes,
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "torch": torch.__version__,
            "sklearn": __import__("sklearn").__version__}


def run_comparison(frame, project_root, config=None, comparison_id=None):
    """Run four adapters on a bounded synthetic frame. Outputs only under experiments/."""
    config = config or FairConfig()
    config.validate()
    if frame.attrs.get("synthetic") is not True or not 120 <= len(frame) <= 5000:
        raise ValueError("Only explicitly synthetic fixtures of 120..5000 rows are supported")
    required = {"TransactionID", "TransactionDT", "card1", "isFraud", "TransactionAmt", "signal"}
    if not required.issubset(frame.columns):
        raise ValueError("Missing synthetic fixture columns")
    if (not pd.api.types.is_integer_dtype(frame.TransactionID) or frame.TransactionID.isna().any()
            or frame.TransactionID.duplicated().any()):
        raise ValueError("TransactionID must be unique, nonmissing integers")
    if not np.isfinite(frame.TransactionDT.to_numpy()).all():
        raise ValueError("Finite timestamps required")
    # Strict schema: unexpected/post-outcome columns never become model inputs.
    frame = frame.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
    manifest, used_train = build_split_manifest(
        frame.TransactionID.to_numpy(), frame.TransactionDT.to_numpy(), labels=None,
        train_subset_modulus=config.train_subset_modulus)
    assignment, _, _ = chronological_assignment(frame.TransactionDT.to_numpy())
    keep = used_train | (assignment != 0)
    selected = frame.loc[keep].reset_index(drop=True)
    selected_assignment = assignment[keep]
    train_nodes = np.flatnonzero(selected_assignment == 0)
    # Only selected training labels are passed to model fitting.
    training_labels = selected.isFraud.to_numpy()[train_nodes].copy()
    if set(np.unique(training_labels)) != {0, 1}:
        raise ValueError("Selected training labels must contain both binary classes")
    columns = tuple(c for c in FEATURES if config.include_transaction_dt or c != "TransactionDT")
    features_only = selected[list(columns)]
    prep = fit_preprocessor(features_only.iloc[train_nodes], columns)
    x = transform(features_only, prep)
    metadata = selected[["TransactionID", "TransactionDT", "card1"]]
    graph = causal_graph(metadata, config.max_neighbors)
    empty_graph = (np.zeros(len(selected) + 1, dtype=np.uint64), np.empty(0, dtype=np.uint32))
    comparison_id = comparison_id or new_run_id("comparison", "synthetic")
    RunRecord(comparison_id, "experiment", "comparison", "synthetic", "synthetic").validate()
    root = Path(project_root).resolve()
    group = root / "experiments" / "comparisons" / comparison_id
    if not group.resolve().is_relative_to(root / "experiments"):
        raise ValueError("Unsafe experiment path")
    group.mkdir(parents=True, exist_ok=False)
    write_json(group / "config.json", asdict(config))
    write_json(group / "split.json", manifest.to_dict())
    write_json(group / "preprocessing.json", prep)
    source = source_snapshot(group / "source")
    write_json(group / "source.json", source)
    frame.to_csv(group / "synthetic_input.csv", index=False, mode="x")
    membership = frame[["TransactionID", "TransactionDT"]].copy()
    membership["split"] = np.asarray(("train", "validation", "holdout"))[assignment]
    membership["used_for_training"] = used_train
    membership.to_csv(group / "transaction_ids.csv", index=False, mode="x")
    np.savez(group / "graph.npz", transaction_ids=selected.TransactionID.to_numpy(),
             times=selected.TransactionDT.to_numpy(), indptr=graph[0], neighbors=graph[1])
    write_json(group / "graph_policy.json", {
        "label_inputs": False, "strictly_earlier_only": True,
        "context": "selected training + earlier evaluation features; never evaluation labels",
        "discarded_training_rows_in_context": False, "relation": "card1 exact-value dataset proxy",
        "edges": len(graph[1]), "control_edges": 0,
    })
    registry = ExperimentRegistry(root / "experiments" / "runs")
    results = []
    previous_threads = torch.get_num_threads()
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        for seed in config.seeds:
            for name in MODELS:
                run_id = f"{comparison_id}-{seed}-{name}"
                RunRecord(run_id, "experiment", name, "synthetic", "synthetic").validate()
                directory = registry.root / run_id
                if not directory.resolve().is_relative_to(root / "experiments"):
                    raise ValueError("Unsafe run output path")
                directory.mkdir(parents=True, exist_ok=False)
                active_graph = empty_graph if name == "graphsage_no_neighbors" else graph
                with ResourceMonitor() as resources, warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model = train_model(name, x, train_nodes, training_labels, active_graph, config, seed)
                    checkpoint = directory / ("model.joblib" if name == "sgd" else "model.pt")
                    if name == "sgd":
                        joblib.dump(model, checkpoint)
                    else:
                        torch.save({"state_dict": model.state_dict(), "input_size": x.shape[1],
                                    "hidden_size": config.hidden_size}, checkpoint)
                    scores = predict_model(name, model, x, active_graph, config)
                predictions = selected[["TransactionID", "TransactionDT"]].copy()
                predictions["split"] = np.asarray(("train", "validation", "holdout"))[selected_assignment]
                predictions["fraud_score"] = scores
                predictions["alert"] = scores >= config.threshold
                predictions.to_csv(directory / "predictions.csv", index=False, mode="x",
                                   float_format="%.17g")
                saved = pd.read_csv(directory / "predictions.csv", float_precision="round_trip")
                aligned = aligned_predictions(selected.TransactionID.to_numpy(), saved)
                saved_by_id = saved.set_index("TransactionID").loc[selected.TransactionID]
                if (not np.array_equal(saved_by_id.TransactionDT, selected.TransactionDT)
                        or not np.array_equal(saved_by_id["split"], predictions["split"])):
                    raise ValueError("Persisted prediction time/split alignment changed")
                if not np.allclose(aligned, scores, rtol=0, atol=1e-15):
                    raise ValueError("Persisted prediction scores changed")
                metrics = {}
                for code, split in enumerate(("train", "validation", "holdout")):
                    mask = selected_assignment == code
                    labels = selected.isFraud.to_numpy()[mask]
                    if not np.isin(labels, [0, 1]).all():
                        raise ValueError("Evaluation labels must be binary")
                    metrics[split] = evaluation_metrics(labels, aligned[mask], config.threshold)
                    if code:
                        temporal = {}
                        # Cut by timestamps, not labels. Do not split tied timestamps across slices.
                        unique_times = np.unique(selected.TransactionDT.to_numpy()[mask])
                        for i, times in enumerate(np.array_split(unique_times, 3)):
                            part = mask & selected.TransactionDT.isin(times).to_numpy()
                            temporal[str(i + 1)] = evaluation_metrics(
                                selected.isFraud.to_numpy()[part], aligned[part], config.threshold)
                        metrics[split]["temporal"] = temporal
                        train_keys = set(selected.card1.iloc[train_nodes].dropna())
                        for category, entity_mask in {
                            "unfamiliar": selected.card1.notna() & ~selected.card1.isin(train_keys),
                            "seen": selected.card1.notna() & selected.card1.isin(train_keys),
                            "missing_key": selected.card1.isna(),
                        }.items():
                            part = mask & entity_mask.to_numpy()
                            metrics[split][category] = evaluation_metrics(
                                selected.isFraud.to_numpy()[part], aligned[part], config.threshold)
                write_json(directory / "alignment.json", {
                    "verified": True, "rows": len(saved), "join_key": "TransactionID",
                    "id_sha256": manifest.id_sha256, "evaluation_order": "ID-joined",
                })
                artifacts = []
                for p in sorted([*directory.iterdir(), *group.glob("*.json"),
                                 *group.glob("*.csv"), group / "graph.npz"]):
                    artifacts.append({"path": p.relative_to(root).as_posix(),
                                      "sha256": sha256_file(p), "bytes": p.stat().st_size})
                record = RunRecord(
                    run_id, "experiment", name, "SYNTHETIC software verification",
                    "Generated synthetic fixture; no IEEE-CIS data read", seed=seed,
                    dataset={"synthetic": True, "generator_seed": frame.attrs.get("generator_seed"),
                             "input_rows": len(frame),
                             "input_sha256": sha256_file(group / "synthetic_input.csv")},
                    split={**manifest.to_dict(), "train_rows": len(train_nodes)},
                    features=prep,
                    config={**asdict(config), "model": name, "comparison_id": comparison_id,
                            "source": source, "device": "cpu", "threads": 1,
                            "graph_edges": len(active_graph[1]) if name.startswith("graphsage") else 0,
                            "warnings": [str(w.message) for w in caught]},
                    threshold={"value": config.threshold, "selection": "fixed before data; no label tuning"},
                    metrics=metrics, resources={**resources.result, "device": "cpu",
                                               "training_vram_mb": 0, "rss_scope": "process lifetime high-water"},
                    artifacts=artifacts, comparable_under_fair_protocol=True,
                    limitations=["Synthetic software checks are not fraud research evidence",
                                 "Evaluation features can provide strictly earlier graph context",
                                 "Numeric-only profile; categorical profile deferred"],
                )
                registry.record(record)
                results.append({"run_id": run_id, "model": name, "seed": seed,
                                "holdout": metrics["holdout"], "resources": record.resources})
        summary = {"synthetic": True, "comparison_id": comparison_id,
                   "split_id": manifest.split_id, "runs": results}
        write_json(group / "summary.json", summary)
        return summary
    finally:
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_determinism)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--rows", type=int, default=600)
    parser.add_argument("--seeds", nargs="+", type=int, default=[13, 29])
    parser.add_argument("--config", type=Path, help="Saved FairConfig JSON; overrides --seeds")
    args = parser.parse_args(argv)
    config = FairConfig(seeds=tuple(args.seeds))
    if args.config:
        values = json.loads(args.config.read_text(encoding="utf-8"))
        values["seeds"] = tuple(values.get("seeds", config.seeds))
        config = FairConfig(**values)
    summary = run_comparison(synthetic_transactions(args.rows), args.root,
                             config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
