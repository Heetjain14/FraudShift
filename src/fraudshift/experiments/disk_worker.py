"""Isolated streamed model workers. REAL-DATA TRAINING IS DISABLED in this revision."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from fraudshift.experiments.disk_adapter import (
    MODELS, POLICY, IntegrityError, ResourceError, close_maps, file_inventory, json_file,
    require_resources, verify_bundle,
)
from fraudshift.experiments.provenance import sha256_file


def verify_predictions(directory, model_output, *, _pending=False):
    verify_bundle(directory)
    bundle = Path(directory) / "bundle"; output = Path(model_output)
    state = json.loads((output / "state.json").read_text())
    if state["state"] not in (("VERIFYING",) if _pending else ("COMPLETE",)):
        raise IntegrityError("Model output is incomplete")
    seal = json.loads((output / "completion.json").read_text())
    if sha256_file(output / "completion.json") != state["manifest_sha256"]:
        raise IntegrityError("Model completion record changed")
    for name, item in seal["files"].items():
        path = output / name
        if path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
            raise IntegrityError("Model artifact hash mismatch")
    if seal["bundle_sha256"] != sha256_file(Path(directory) / "bundle_manifest.json"):
        raise IntegrityError("Model belongs to another dataset bundle")
    execution = json.loads((output / "execution.json").read_text())
    metadata = json.loads((bundle / "metadata.json").read_text())
    if (execution["policy"] != POLICY or execution["split_id"] != metadata["split_id"]
            or execution["feature_protocol_id"] != metadata["feature_protocol_id"]
            or execution["graph_protocol"] != metadata["graph_protocol"]):
        raise IntegrityError("Model split/feature/graph policy mismatch")
    ids = np.load(bundle / "ids.npy", allow_pickle=False)
    index = pd.Index(ids)
    seen = np.zeros(len(ids), dtype=bool)
    times = np.load(bundle / "times.npy", allow_pickle=False)
    codes = np.load(bundle / "split_codes.npy", allow_pickle=False)
    with pd.read_csv(output / "predictions.csv", float_precision="round_trip", chunksize=10000) as reader:
        for saved in reader:
            if not pd.api.types.is_integer_dtype(saved.TransactionID) or saved.TransactionID.duplicated().any():
                raise IntegrityError("Model prediction ID mismatch")
            positions = index.get_indexer(saved.TransactionID)
            if (positions < 0).any() or seen[positions].any():
                raise IntegrityError("Model prediction ID mismatch")
            seen[positions] = True
            if (not np.array_equal(saved.TransactionDT, times[positions])
                    or not np.array_equal(saved.split_code, codes[positions])
                    or not np.isfinite(saved.fraud_score).all()
                    or not saved.fraud_score.between(0, 1).all()
                    or not np.array_equal(saved.alert.to_numpy(), saved.fraud_score.to_numpy() >= .5)):
                raise IntegrityError("Model prediction metadata/score mismatch")
    if not seen.all():
        raise IntegrityError("Model prediction ID mismatch")
    return seal


def train_worker(directory, output, name, seed):
    # This guard precedes imports and model construction and cannot be disabled by a flag.
    seal = verify_bundle(directory)
    if not seal["synthetic"] or seal["rows"] > 5000:
        raise PermissionError("Real-data training is not approved; worker accepts synthetic bundles only")
    if name not in MODELS or seed not in POLICY["seeds"]:
        raise ValueError("Model/seed is outside the frozen policy")
    output = Path(output); bundle = Path(directory) / "bundle"
    if (not output.is_dir() or not (output / "state.json").is_file()
            or json.loads((output / "state.json").read_text())["state"] != "RESERVED"
            or not set(p.name for p in output.iterdir()).issubset({"state.json", "worker.log"})):
        raise IntegrityError("Worker output must be exclusively reserved and empty")
    started = time.monotonic()
    worker_maps = []
    def mapped(name):
        array = np.load(bundle / (name + ".npy"), mmap_mode="r", allow_pickle=False)
        worker_maps.append(array)
        return array
    try:
        json_file(output / "state.json", {"state": "TRAINING"}, replace=True)
        import joblib
        import torch
        from sklearn.linear_model import SGDClassifier
        from fraudshift.gnn import GraphSAGE, _batch_arrays
        from fraudshift.mlp import FraudMLP
        from fraudshift.experiments.registry import ResourceMonitor

        require_resources(output, True)
        torch.set_num_threads(1); torch.use_deterministic_algorithms(True); torch.manual_seed(seed)
        x = mapped("features")
        nodes = np.load(bundle / "train_nodes.npy", allow_pickle=False)
        labels = np.load(bundle / "training_labels.npy", allow_pickle=False)
        ids, times, codes = mapped("ids"), mapped("times"), mapped("split_codes")
        edges, indptr = mapped("neighbors"), mapped("indptr")
        if name == "graphsage_no_neighbors":
            indptr, edges = np.zeros(len(ids) + 1, dtype=np.uint64), np.empty(0, dtype=np.uint32)
        rng = np.random.default_rng(seed)
        counts = np.bincount(labels, minlength=2)
        weights = {i: float(len(labels) / (2 * counts[i])) for i in [0, 1]}
        if name == "sgd":
            model = SGDClassifier(loss="log_loss", alpha=.0001, tol=None, shuffle=False,
                                  class_weight=weights, random_state=seed)
            duration = POLICY["sgd_passes"]
        else:
            model = (FraudMLP(x.shape[1], 16) if name == "mlp" else GraphSAGE(x.shape[1], 16, .15))
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
            loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(counts[0] / counts[1])))
            duration = POLICY["epochs"]
        batch = POLICY["batch_size"]
        for epoch in range(duration):
            order = rng.permutation(len(nodes))
            if name != "sgd": model.train()
            for start in range(0, len(nodes), batch):
                require_resources(output, True)
                positions = order[start:start + batch]; current = nodes[positions]
                if name == "sgd":
                    model.partial_fit(np.array(x[current]), labels[positions], classes=np.array([0, 1]))
                else:
                    optimizer.zero_grad(set_to_none=True)
                    if name == "mlp":
                        logits = model(torch.from_numpy(np.array(x[current])))
                    else:
                        arrays = _batch_arrays(current, x, indptr, edges, POLICY["fanout"])
                        tensors = [torch.as_tensor(a, dtype=torch.float32 if i in (0, 1, 3)
                                                   else torch.long) for i, a in enumerate(arrays)]
                        logits = model(*tensors)
                    loss = loss_fn(logits, torch.tensor(labels[positions], dtype=torch.float32))
                    loss.backward(); optimizer.step()
            json_file(output / "state.json", {"state": "TRAINING", "completed_passes": epoch + 1}, replace=True)
        checkpoint = output / ("model.joblib" if name == "sgd" else "model.pt")
        if name == "sgd":
            joblib.dump(model, checkpoint); restored = joblib.load(checkpoint)
        else:
            torch.save({"state_dict": model.state_dict(), "input_size": x.shape[1],
                        "hidden_size": 16}, checkpoint)
            saved = torch.load(checkpoint, weights_only=True)
            restored = (FraudMLP(x.shape[1], 16) if name == "mlp" else GraphSAGE(x.shape[1], 16, .15))
            restored.load_state_dict(saved["state_dict"])
            model.eval(); restored.eval()

        def predict(learner, current):
            if name == "sgd": return learner.predict_proba(np.array(x[current]))[:, 1]
            with torch.no_grad():
                if name == "mlp": return torch.sigmoid(learner(torch.from_numpy(np.array(x[current])))).numpy()
                arrays = _batch_arrays(current, x, indptr, edges, POLICY["fanout"])
                tensors = [torch.as_tensor(a, dtype=torch.float32 if i in (0, 1, 3)
                                           else torch.long) for i, a in enumerate(arrays)]
                return torch.sigmoid(learner(*tensors)).numpy()

        for offset in range(0, len(ids), batch):
            require_resources(output, True)
            current = np.arange(offset, min(len(ids), offset + batch))
            scores = predict(model, current)
            if not np.allclose(scores, predict(restored, current), rtol=0, atol=1e-7):
                raise IntegrityError("Checkpoint reload prediction mismatch")
            if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
                raise IntegrityError("Invalid model probability")
            frame = pd.DataFrame({"TransactionID": ids[current], "TransactionDT": times[current],
                                  "split_code": codes[current], "fraud_score": scores,
                                  "alert": scores >= .5})
            frame.to_csv(output / "predictions.csv", index=False, mode="x" if offset == 0 else "a",
                         header=offset == 0, float_format="%.17g")
        metadata = json.loads((bundle / "metadata.json").read_text())
        json_file(output / "execution.json", {"synthetic": True, "model": name, "seed": seed,
                  "policy": POLICY, "passes_completed": duration, "training_ids_sha256":
                  json.loads((bundle / "frozen_plan.json").read_text())["split"]["id_sha256"]["train"],
                  "split_id": metadata["split_id"], "feature_protocol_id": metadata["feature_protocol_id"],
                  "graph_protocol": metadata["graph_protocol"], "graph_edges":
                  0 if name == "graphsage_no_neighbors" else (int(indptr[-1]) if name == "graphsage" else 0),
                  "class_weights": weights, "pid": os.getpid(), "torch": torch.__version__,
                  "peak_rss_mb": ResourceMonitor._peak_rss_mb(), "training_vram_mb": 0,
                  "wall_seconds": round(time.monotonic() - started, 3)})
        inventory = {p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size}
                     for p in [checkpoint, output / "predictions.csv", output / "execution.json"]}
        json_file(output / "completion.json", {"files": inventory,
                  "bundle_sha256": sha256_file(Path(directory) / "bundle_manifest.json")})
        json_file(output / "state.json", {"state": "VERIFYING", "manifest_sha256":
                  sha256_file(output / "completion.json")}, replace=True)
        verify_predictions(directory, output, _pending=True)
        json_file(output / "state.json", {"state": "COMPLETE", "manifest_sha256":
                  sha256_file(output / "completion.json")}, replace=True)
    except BaseException as error:
        json_file(output / "state.json", {"state": "INTERRUPTED" if isinstance(error, KeyboardInterrupt)
                  else "FAILED", "error": str(error)}, replace=True)
        raise
    finally:
        close_maps(worker_maps)


def run_synthetic_workers(directory, project_root, *, seeds=(13, 29), models=MODELS,
                          cancel_check=None, timeout=180):
    """Fresh process per model. No real-data training activation exists here."""
    directory = Path(directory).resolve(); root = Path(project_root).resolve()
    seal = verify_bundle(directory)
    if not seal["synthetic"] or seal["rows"] > 5000:
        raise PermissionError("Real-data training is not approved")
    if (not seeds or not models or len(set(seeds)) != len(seeds) or len(set(models)) != len(models)
            or any(s not in POLICY["seeds"] for s in seeds) or any(m not in MODELS for m in models)):
        raise ValueError("Outside fixed model/seed policy")
    require_resources(directory, True, running=False)
    outputs = []
    source_root = Path(__file__).resolve().parents[3]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(source_root / "src")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    for seed in seeds:
        for name in models:
            run_id = f"{directory.name}-{seed}-{name}"
            output = root / "experiments/runs" / run_id
            if not output.resolve().is_relative_to(root / "experiments/runs"):
                raise IntegrityError("Unsafe worker output path")
            output.mkdir(parents=True, exist_ok=False)
            json_file(output / "state.json", {"state": "RESERVED"})
            process = None
            try:
                with (output / "worker.log").open("x", encoding="utf-8") as log:
                    process = subprocess.Popen(
                        [sys.executable, "-B", "-m", "fraudshift.experiments.disk_worker",
                         "--bundle", str(directory), "--output", str(output), "--model", name,
                         "--seed", str(seed)], stdout=log, stderr=subprocess.STDOUT,
                        env=environment, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    start = time.monotonic()
                    while process.poll() is None:
                        require_resources(directory, True)
                        if cancel_check and cancel_check(): raise KeyboardInterrupt("Cancelled by caller")
                        if time.monotonic() - start > timeout: raise TimeoutError("Worker time budget exceeded")
                        time.sleep(.1)
                    if process.returncode:
                        raise RuntimeError(f"Worker failed with code {process.returncode}; inspect {output / 'worker.log'}")
                verify_predictions(directory, output)
                outputs.append(output)
            except BaseException as error:
                if process and process.poll() is None:
                    process.terminate()
                    try: process.wait(timeout=10)
                    except subprocess.TimeoutExpired: process.kill(); process.wait()
                json_file(output / "state.json", {"state": "INTERRUPTED" if isinstance(error, KeyboardInterrupt)
                          else "FAILED", "error": str(error), "retry": "new dataset/run ID required"}, replace=True)
                raise
    # Publish only after every requested worker has completed; no evaluation labels read.
    from fraudshift.experiments.registry import ExperimentRegistry, RunRecord
    registry = ExperimentRegistry(root / "experiments/runs")
    for output in outputs:
        execution = json.loads((output / "execution.json").read_text())
        artifacts = [{"path": p.relative_to(root).as_posix(), "sha256": sha256_file(p),
                      "bytes": p.stat().st_size} for p in output.iterdir() if p.is_file()]
        metadata = json.loads((directory / "bundle/metadata.json").read_text())
        plan = json.loads((directory / "bundle/frozen_plan.json").read_text())
        record = RunRecord(output.name, "experiment", execution["model"], "SYNTHETIC disk-worker validation",
                  "Synthetic stream/cache/interruption software verification; no real-data training",
                  seed=execution["seed"], dataset={"synthetic": True, "bundle": str(directory.relative_to(root)),
                  "bundle_sha256": sha256_file(directory / "bundle_manifest.json")},
                  split=plan["split"], features={"columns": metadata["columns"],
                  "feature_protocol_id": metadata["feature_protocol_id"]}, config=execution,
                  threshold={"value": .5, "selection": "predeclared, no evaluation-label tuning"},
                  resources={k: execution[k] for k in ["peak_rss_mb", "wall_seconds", "training_vram_mb"]},
                  artifacts=artifacts, comparable_under_fair_protocol=True,
                  limitations=["Synthetic software verification only; no performance evaluation",
                               "Real-data worker is disabled pending explicit training approval"])
        registry.record(record)
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)
    train_worker(args.bundle, args.output, args.model, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
