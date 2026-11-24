"""Synthetic only: no real data ingestion and no approved real-data worker path."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest

from fraudshift.experiments.adapter_validation import synthetic_plan
from fraudshift.experiments.disk_adapter import (
    FROZEN_PLAN_SHA256, IntegrityError, POLICY, ResourceError, file_inventory, inspect_bundle, json_file,
    load_plan, preflight, prepare_dataset, verify_bundle,
)
from fraudshift.experiments.disk_worker import run_synthetic_workers, verify_predictions
from fraudshift.experiments.numeric_preprocessing import fit_preprocessor, transform
from fraudshift.experiments.provenance import sha256_file
from fraudshift.experiments.splits import chronological_assignment


def enough(_):
    return {"free_disk": 20 * 2**30, "available_ram": 8 * 2**30, "rss": 200 * 2**20}


def import_ok():
    return {"import_ok": True, "version": "synthetic test probe"}


def prepare(plan, root, name, **kwargs):
    return prepare_dataset(plan, root, name, synthetic=True, probe=enough,
                           import_check=import_ok, chunk_size=17, **kwargs)


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    root = tmp_path_factory.mktemp("disk-adapter")
    base_plan = synthetic_plan(root, "base-data")
    base = prepare(base_plan, root, "adapter-original")

    def labels_changed(frame):
        code, _, _ = chronological_assignment(frame.TransactionDT.to_numpy())
        frame["isFraud"] = frame.isFraud.astype(object)
        frame.loc[code != 0, "isFraud"] = "EVALUATION_LABEL_MUST_NOT_BE_PARSED"
    mutation_plan = synthetic_plan(root, "mutated-data", mutate=labels_changed)
    mutated = prepare(mutation_plan, root, "adapter-label-mutated")
    return root, base_plan, base, mutation_plan, mutated


def test_chunked_mapping_and_preprocessing_match_reference(bundles):
    root, plan_path, bundle, *_ = bundles
    plan, columns, membership, assignment, used = load_plan(plan_path, root, synthetic=True)
    assert inspect_bundle(bundle)["ready"]
    raw = pd.read_csv(root / plan["dataset_path"], dtype={"TransactionDT": "int64",
                                                       "TransactionAmt": "float32", "signal": "float32"})
    selected = membership.loc[used | (assignment != 0)]
    rows = raw.set_index("TransactionID").loc[selected.TransactionID].reset_index()
    train_nodes = np.load(bundle / "bundle/train_nodes.npy")
    reference = fit_preprocessor(rows.iloc[train_nodes], columns)
    prep = json.loads((bundle / "bundle/preprocessing.json").read_text())
    assert prep == reference
    mapped = np.load(bundle / "bundle/features.npy", mmap_mode="r")
    assert isinstance(mapped, np.memmap) and mapped.dtype == np.float32
    np.testing.assert_allclose(mapped, transform(rows, reference), rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(np.load(bundle / "bundle/ids.npy"), selected.TransactionID)


def test_outer_labels_do_not_enter_cache(bundles):
    _, _, a, _, b = bundles
    for name in ["features.npy", "keys.npy", "training_labels.npy", "indptr.npy",
                 "neighbors.npy", "ids.npy", "times.npy", "train_nodes.npy", "preprocessing.json"]:
        assert sha256_file(a / "bundle" / name) == sha256_file(b / "bundle" / name)
    assert not (a / "bundle/raw.npy").exists() and not (b / "bundle/raw.npy").exists()


def test_future_features_and_csv_column_order_do_not_change_fit(tmp_path):
    base_plan = synthetic_plan(tmp_path, "future-base")
    def mutate(frame):
        codes, _, _ = chronological_assignment(frame.TransactionDT.to_numpy())
        frame.loc[codes != 0, ["signal", "TransactionAmt"]] = 1e7
        signal = frame.pop("signal"); frame["signal"] = signal
    changed_plan = synthetic_plan(tmp_path, "future-changed", mutate=mutate)
    base = prepare(base_plan, tmp_path, "future-bundle-base")
    changed = prepare(changed_plan, tmp_path, "future-bundle-changed")
    assert ((base / "bundle/preprocessing.json").read_bytes() ==
            (changed / "bundle/preprocessing.json").read_bytes())
    nodes = np.load(base / "bundle/train_nodes.npy")
    np.testing.assert_array_equal(np.load(base / "bundle/features.npy")[nodes],
                                  np.load(changed / "bundle/features.npy")[nodes])


def test_causal_edges_and_missing_keys(bundles):
    _, _, directory, *_ = bundles
    graph = directory / "bundle"
    times, keys, indptr, edges = [np.load(graph / (n + ".npy")) for n in
                                 ["times", "keys", "indptr", "neighbors"]]
    assert int(indptr[-1]) > 0
    for node in range(len(times)):
        prior = edges[indptr[node]:indptr[node + 1]]
        assert len(prior) <= 4 and node not in prior
        assert (times[prior] < times[node]).all()
        assert (keys[prior] == keys[node]).all()
        if keys[node] == 0: assert len(prior) == 0


@pytest.mark.parametrize("resource,value", [("available_ram", 0), ("free_disk", 0), ("rss", 3 * 2**30)])
def test_resource_gates_fail_closed(tmp_path, resource, value):
    def probe(path):
        result = enough(path); result[resource] = value; return result
    report = preflight(tmp_path, probe=probe, import_check=import_ok)
    assert not report["ok"]
    assert not preflight(tmp_path, probe=enough, import_check=lambda: {"import_ok": False})["ok"]
    plan = synthetic_plan(tmp_path, "resources")
    with pytest.raises(ResourceError):
        prepare_dataset(plan, tmp_path, "resource-denied", synthetic=True,
                        probe=probe, import_check=import_ok)
    assert not (tmp_path / "experiments/comparisons/resource-denied").exists()


@pytest.mark.parametrize("stage", ["INGESTING", "INGEST_CHUNK", "PREPROCESSING",
                                   "NORMALIZE_CHUNK", "GRAPH_BUILD", "SEALING"])
def test_interruption_leaves_unusable_output_and_new_id_recovers(tmp_path, stage):
    plan = synthetic_plan(tmp_path, "interrupt-data")
    def stop(name, directory):
        if name == stage: raise KeyboardInterrupt("synthetic interruption")
    with pytest.raises(KeyboardInterrupt):
        prepare(plan, tmp_path, "interrupted-output", fault_hook=stop)
    failed = tmp_path / "experiments/comparisons/interrupted-output"
    assert json.loads((failed / "state.json").read_text())["state"] == "INTERRUPTED"
    assert not inspect_bundle(failed)["ready"]
    with pytest.raises(FileExistsError): prepare(plan, tmp_path, "interrupted-output")
    rebuilt = prepare(plan, tmp_path, "recovered-new-id")
    assert verify_bundle(rebuilt)


def test_runtime_memory_abort_is_recorded(tmp_path):
    plan = synthetic_plan(tmp_path, "runtime-gate")
    low = False
    def hook(stage, directory):
        nonlocal low
        if stage == "PREPROCESSING": low = True
    def probe(path):
        report = enough(path)
        if low: report["available_ram"] = 0
        return report
    with pytest.raises(ResourceError):
        prepare_dataset(plan, tmp_path, "memory-aborted", synthetic=True, probe=probe,
                        import_check=import_ok, fault_hook=hook)
    failed = tmp_path / "experiments/comparisons/memory-aborted"
    assert json.loads((failed / "state.json").read_text())["state"] == "FAILED"
    assert not inspect_bundle(failed)["ready"]


@pytest.mark.parametrize("problem", ["missing", "duplicate", "timestamp", "feature", "fingerprint"])
def test_changed_csv_and_schema_are_rejected(tmp_path, problem):
    plan_path = synthetic_plan(tmp_path, "bad-input")
    plan = json.loads(plan_path.read_text()); raw_path = tmp_path / plan["dataset_path"]
    data = pd.read_csv(raw_path)
    if problem == "missing": data = data.iloc[:-1]
    if problem == "duplicate": data.iloc[0] = data.iloc[1]
    if problem == "timestamp": data.loc[0, "TransactionDT"] += 1
    if problem == "feature": data = data.drop(columns="signal")
    if problem == "fingerprint": data.loc[0, "signal"] += 1
    data.to_csv(raw_path, index=False)
    # Test identity/schema checks independently of the fingerprint guard, except its own case.
    if problem != "fingerprint":
        plan.update(dataset_bytes=raw_path.stat().st_size, dataset_sha256=sha256_file(raw_path))
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises((IntegrityError, ValueError)):
        prepare(plan_path, tmp_path, "bad-output")


def test_frozen_files_and_ready_cache_cannot_be_modified(tmp_path):
    plan_path = synthetic_plan(tmp_path, "corruption-data")
    plan = json.loads(plan_path.read_text())
    directory = prepare(plan_path, tmp_path, "corruption-base")
    with pytest.raises(FileExistsError): prepare(plan_path, tmp_path, "corruption-base")
    with (directory / "bundle/features.npy").open("ab") as f: f.write(b"corruption")
    with pytest.raises(IntegrityError): verify_bundle(directory)
    ids = tmp_path / plan["id_files"]["train"]["file"]
    with ids.open("ab") as f: f.write(b"corruption")
    with pytest.raises(IntegrityError): load_plan(plan_path, tmp_path, synthetic=True)


def test_hard_kill_has_no_completion_and_restarts(tmp_path):
    plan = synthetic_plan(tmp_path, "kill-data")
    marker = tmp_path / "paused"
    code = """
import sys,time
from pathlib import Path
from fraudshift.experiments.disk_adapter import prepare_dataset
def probe(_): return {'free_disk':20*2**30,'available_ram':8*2**30,'rss':200*2**20}
def hook(stage,directory):
 if stage=='INGEST_CHUNK':
  Path(sys.argv[3]).write_text('paused'); time.sleep(60)
prepare_dataset(Path(sys.argv[1]),Path(sys.argv[2]),'hard-killed-output',synthetic=True,
 probe=probe,import_check=lambda:{'import_ok':True},fault_hook=hook)
"""
    env = os.environ.copy(); env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    process = subprocess.Popen([sys.executable, "-B", "-c", code, str(plan), str(tmp_path), str(marker)],
                               env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        start = time.monotonic()
        while not marker.exists() and process.poll() is None and time.monotonic() - start < 15:
            time.sleep(.05)
        assert marker.exists()
        process.kill(); process.wait(timeout=10)
        interrupted = tmp_path / "experiments/comparisons/hard-killed-output"
        assert not inspect_bundle(interrupted)["ready"]
        assert inspect_bundle(prepare(plan, tmp_path, "after-hard-kill"))["ready"]
    finally:
        if process.poll() is None: process.kill(); process.wait()


def test_frozen_real_manifest_remains_pinned():
    root = Path(__file__).resolve().parents[1]
    assert sha256_file(root / "docs/IEEE_CIS_PLAN_MANIFEST.json") == FROZEN_PLAN_SHA256


def test_transient_windows_status_lock_is_bounded(monkeypatch, tmp_path):
    from fraudshift.experiments import disk_adapter
    replace = disk_adapter.os.replace
    attempts = []
    def transient(source, target):
        attempts.append(1)
        if len(attempts) < 3: raise PermissionError("synthetic scanner lock")
        return replace(source, target)
    monkeypatch.setattr(disk_adapter.os, "replace", transient)
    json_file(tmp_path / "state.json", {"state": "READY"}, replace=True)
    assert len(attempts) == 3
    assert json.loads((tmp_path / "state.json").read_text())["state"] == "READY"
    def persistent(*args): raise PermissionError("permanent synthetic lock")
    monkeypatch.setattr(disk_adapter.os, "replace", persistent)
    with pytest.raises(PermissionError):
        json_file(tmp_path / "state.json", {"state": "FAILED"}, replace=True)
    assert json.loads((tmp_path / "state.json").read_text())["state"] == "READY"


@pytest.mark.parametrize("seal", [{"synthetic": False, "rows": 258786},
                                  {"synthetic": True, "rows": 5001}])
def test_real_or_unbounded_training_cannot_be_activated(monkeypatch, tmp_path, seal):
    from fraudshift.experiments import disk_worker
    monkeypatch.setattr(disk_worker, "verify_bundle", lambda _: seal)
    with pytest.raises(PermissionError):
        disk_worker.train_worker(tmp_path, tmp_path, "sgd", 13)
    with pytest.raises(PermissionError):
        disk_worker.run_synthetic_workers(tmp_path, tmp_path)


def test_real_preparation_resource_gates_have_no_test_bypass():
    root = Path(__file__).resolve().parents[1]
    with pytest.raises(ValueError, match="synthetic-test-only"):
        prepare_dataset(root / "docs/IEEE_CIS_PLAN_MANIFEST.json", root,
                        "blocked-override", probe=enough)


def test_isolated_workers_align_and_never_read_outer_labels(bundles):
    root, _, base, _, changed = bundles
    outputs = run_synthetic_workers(base, root, seeds=(13,))
    altered = run_synthetic_workers(changed, root, seeds=(13,))
    pids = set()
    for a, b in zip(outputs, altered):
        verify_predictions(base, a); verify_predictions(changed, b)
        assert (a / "predictions.csv").read_bytes() == (b / "predictions.csv").read_bytes()
        info = json.loads((a / "execution.json").read_text())
        pids.add(info["pid"])
        assert info["passes_completed"] == (50 if info["model"] == "sgd" else 2)
        assert info["policy"] == POLICY
    assert len(pids) == 4
    with (outputs[0] / "predictions.csv").open("ab") as f: f.write(b"bad output")
    with pytest.raises(IntegrityError): verify_predictions(base, outputs[0])


def test_worker_cancellation_preserves_incomplete_output_and_recovers(tmp_path):
    plan = synthetic_plan(tmp_path, "cancel-data")
    bundle = prepare(plan, tmp_path, "cancel-worker")
    with pytest.raises(KeyboardInterrupt):
        run_synthetic_workers(bundle, tmp_path, seeds=(13,), models=("sgd",), cancel_check=lambda: True)
    failed = tmp_path / "experiments/runs/cancel-worker-13-sgd"
    assert json.loads((failed / "state.json").read_text())["state"] == "INTERRUPTED"
    with pytest.raises(IntegrityError): verify_predictions(bundle, failed)
    with pytest.raises(FileExistsError):
        run_synthetic_workers(bundle, tmp_path, seeds=(13,), models=("sgd",))
    recovered = prepare(plan, tmp_path, "new-worker-attempt")
    assert run_synthetic_workers(recovered, tmp_path, seeds=(13,), models=("sgd",))


def test_377_column_fixture_releases_maps_before_graph(monkeypatch, tmp_path):
    plan_path = synthetic_plan(tmp_path, "wide-synthetic")
    plan = json.loads(plan_path.read_text())
    raw_path = tmp_path / plan["dataset_path"]
    frame = pd.read_csv(raw_path)
    extra = pd.DataFrame(np.random.default_rng(3).normal(size=(len(frame), 374)),
                         columns=[f"numeric_{i}" for i in range(374)])
    pd.concat([frame, extra], axis=1).to_csv(raw_path, index=False)
    columns_path = tmp_path / plan["feature_columns_path"]
    columns = json.loads(columns_path.read_text()) + list(extra.columns)
    columns_path.write_text(json.dumps(columns), encoding="utf-8")
    plan.update(feature_count=377, feature_columns_sha256=sha256_file(columns_path),
                dataset_bytes=raw_path.stat().st_size, dataset_sha256=sha256_file(raw_path))
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    maps = []
    original = np.lib.format.open_memmap
    def capture(*args, **kwargs):
        array = original(*args, **kwargs); maps.append(array); return array
    monkeypatch.setattr(np.lib.format, "open_memmap", capture)
    def check(stage, directory):
        if stage == "GRAPH_BUILD":
            dense = [a for a in maps if a.ndim == 2 and a.shape[1] == 377]
            assert len(dense) == 1 and all(a._mmap.closed for a in dense)
    directory = prepare(plan_path, tmp_path, "wide-prepared", fault_hook=check)
    assert np.load(directory / "bundle/features.npy").shape[1] == 377
    assert maps and all(a._mmap.closed for a in maps)


def test_interrupted_prepare_closes_csv_and_maps_with_traceback_retained(monkeypatch, tmp_path):
    plan_path = synthetic_plan(tmp_path, "close-failure")
    maps, readers = [], []
    original_map, original_read = np.lib.format.open_memmap, pd.read_csv
    def capture_map(*args, **kwargs):
        array = original_map(*args, **kwargs); maps.append(array); return array
    def capture_reader(*args, **kwargs):
        result = original_read(*args, **kwargs)
        if isinstance(result, pd.io.parsers.TextFileReader): readers.append(result)
        return result
    monkeypatch.setattr(np.lib.format, "open_memmap", capture_map)
    monkeypatch.setattr(pd, "read_csv", capture_reader)
    def stop(stage, directory):
        if stage == "NORMALIZE_CHUNK": raise KeyboardInterrupt("retained traceback")
    with pytest.raises(KeyboardInterrupt) as error:
        prepare(plan_path, tmp_path, "closed-after-error", fault_hook=stop)
    assert error.value.__traceback__ is not None
    assert maps and all(a._mmap.closed for a in maps)
    assert readers and all(r.handles.handle.closed for r in readers)


@pytest.mark.parametrize("changed", ["ids", "times"])
def test_resealed_mapping_error_cannot_pass_semantic_verification(tmp_path, changed):
    plan_path = synthetic_plan(tmp_path, "semantic-alignment")
    directory = prepare(plan_path, tmp_path, "semantic-bundle")
    path = directory / "bundle" / (changed + ".npy")
    values = np.load(path)
    if changed == "ids": values[[0, 1]] = values[[1, 0]]
    else: values += 1
    np.save(path, values, allow_pickle=False)
    seal_path = directory / "bundle_manifest.json"
    seal = json.loads(seal_path.read_text()); seal["files"] = file_inventory(directory / "bundle")
    seal_path.write_text(json.dumps(seal), encoding="utf-8")
    state = json.loads((directory / "state.json").read_text())
    state["manifest_sha256"] = sha256_file(seal_path)
    (directory / "state.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(IntegrityError, match="per-ID"):
        verify_bundle(directory)


def test_prediction_verification_streams_and_detects_cross_chunk_duplicate(monkeypatch, tmp_path):
    from fraudshift.experiments import disk_worker
    plan = synthetic_plan(tmp_path, "streamed-predictions")
    directory = prepare(plan, tmp_path, "streamed-cache")
    metadata = json.loads((directory / "bundle/metadata.json").read_text())
    output = tmp_path / "prediction-output"; output.mkdir()
    frame = pd.DataFrame({"TransactionID": np.load(directory / "bundle/ids.npy"),
                          "TransactionDT": np.load(directory / "bundle/times.npy"),
                          "split_code": np.load(directory / "bundle/split_codes.npy"),
                          "fraud_score": .3, "alert": False})
    frame.loc[len(frame) - 1, "TransactionID"] = frame.loc[0, "TransactionID"]
    frame.to_csv(output / "predictions.csv", index=False)
    json_file(output / "execution.json", {"policy": POLICY, **{key: metadata[key]
              for key in ["split_id", "feature_protocol_id", "graph_protocol"]}})
    json_file(output / "completion.json", {"files": file_inventory(output),
              "bundle_sha256": sha256_file(directory / "bundle_manifest.json")})
    json_file(output / "state.json", {"state": "COMPLETE",
              "manifest_sha256": sha256_file(output / "completion.json")})
    original = pd.read_csv
    def bounded(path, **kwargs):
        if Path(path).name == "predictions.csv":
            assert kwargs["chunksize"] == 10000
            kwargs["chunksize"] = 5
        return original(path, **kwargs)
    monkeypatch.setattr(disk_worker.pd, "read_csv", bounded)
    with pytest.raises(IntegrityError, match="prediction ID"):
        verify_predictions(directory, output)


def test_worker_is_not_complete_until_post_write_validation_passes(monkeypatch, tmp_path):
    import torch
    from fraudshift.experiments import disk_worker
    directory = prepare(synthetic_plan(tmp_path, "publish-order"), tmp_path, "publish-cache")
    output = tmp_path / "model-output"; output.mkdir()
    json_file(output / "state.json", {"state": "RESERVED"})
    maps = []
    original_load = np.load
    def capture(*args, **kwargs):
        array = original_load(*args, **kwargs)
        if isinstance(array, np.memmap): maps.append(array)
        return array
    monkeypatch.setattr(np, "load", capture)
    def reject(bundle, path, **kwargs):
        assert json.loads((path / "state.json").read_text())["state"] == "VERIFYING"
        assert kwargs["_pending"] is True
        raise IntegrityError("synthetic post-write validation failure")
    monkeypatch.setattr(disk_worker, "verify_predictions", reject)
    old_threads = torch.get_num_threads()
    old_determinism = torch.are_deterministic_algorithms_enabled()
    try:
        with pytest.raises(IntegrityError, match="post-write"):
            disk_worker.train_worker(directory, output, "sgd", 13)
    finally:
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_determinism)
    assert json.loads((output / "state.json").read_text())["state"] == "FAILED"
    assert maps and all(array._mmap.closed for array in maps)
