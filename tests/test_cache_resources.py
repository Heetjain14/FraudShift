"""Preparation-only regression tests. No experiment-model training in this module."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from fraudshift.experiments import disk_adapter, preparation_benchmark
from fraudshift.experiments.adapter_validation import synthetic_plan
from fraudshift.experiments.cache_reuse import reuse_prepared_dataset, verify_reference
from fraudshift.experiments.disk_adapter import IntegrityError, prepare_dataset, verify_bundle
from fraudshift.experiments.preparation_benchmark import disk_bytes, measure_preparation
from fraudshift.experiments.provenance import sha256_file


def enough(_):
    return {"available_ram": 8 * 2**30, "free_disk": 20 * 2**30, "rss": 100 * 2**20}


def imported():
    return {"import_ok": True}


def prepare(plan, root, name, **kwargs):
    return prepare_dataset(plan, root, name, synthetic=True, probe=enough, import_check=imported,
                           chunk_size=31, **kwargs)


def reuse(source, plan, root, name):
    return reuse_prepared_dataset(source, plan, root, name, synthetic=True,
                                 probe=enough, import_check=imported)


def test_compact_cache_removes_only_new_scratch_and_preserves_features(tmp_path):
    plan = synthetic_plan(tmp_path, "storage-policy")
    retained = prepare(plan, tmp_path, "retained-cache", retain_raw=True)
    before = disk_adapter.file_inventory(retained)
    compact = prepare(plan, tmp_path, "compact-cache")
    assert (retained / "bundle/raw.npy").is_file()
    assert not (compact / "bundle/raw.npy").exists()
    assert json.loads((compact / "bundle/storage.json").read_text())["normalization"] == "in_place_scratch_then_rename"
    for name in ["features.npy", "keys.npy", "times.npy", "ids.npy", "preprocessing.json"]:
        assert sha256_file(retained / "bundle" / name) == sha256_file(compact / "bundle" / name)
    assert disk_adapter.file_inventory(retained) == before
    assert verify_bundle(retained)["format_version"] == verify_bundle(compact)["format_version"] == 3


def test_reuse_stores_no_payload_and_rehashes_on_every_use(monkeypatch, tmp_path):
    plan = synthetic_plan(tmp_path, "reuse-policy")
    source = prepare(plan, tmp_path, "canonical-cache")
    original = disk_adapter.file_inventory(source)
    reference = reuse(source, plan, tmp_path, "new-attempt")
    assert not (reference / "bundle").exists()
    assert disk_bytes(reference) < 4096
    calls = []
    sha = disk_adapter.sha256_file
    def counted(path, *args, **kwargs):
        calls.append(Path(path).name)
        return sha(path, *args, **kwargs)
    monkeypatch.setattr(disk_adapter, "sha256_file", counted)
    verify_reference(reference, tmp_path)
    assert "features.npy" in calls
    calls.clear()
    verify_reference(reference, tmp_path)
    assert "features.npy" in calls  # no persistent/mtime-only trust shortcut
    assert disk_adapter.file_inventory(source) == original
    with pytest.raises(FileExistsError): reuse(source, plan, tmp_path, "new-attempt")


def test_reuse_rejects_same_size_same_timestamp_corruption(tmp_path):
    plan = synthetic_plan(tmp_path, "tamper-policy")
    source = prepare(plan, tmp_path, "tamper-cache")
    reference = reuse(source, plan, tmp_path, "tamper-reference")
    path = source / "bundle/features.npy"; before = path.stat()
    with path.open("r+b") as f:
        f.seek(-1, os.SEEK_END); previous = f.read(1)
        f.seek(-1, os.SEEK_END); f.write(bytes([previous[0] ^ 1]))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert path.stat().st_size == before.st_size
    with pytest.raises(IntegrityError): verify_reference(reference, tmp_path)


def test_incomplete_cache_and_different_plan_cannot_be_reused(tmp_path):
    plan = synthetic_plan(tmp_path, "input-plan")
    def stop(stage, directory):
        if stage == "SCRATCH_FINALIZED": raise KeyboardInterrupt("after cleanup")
    with pytest.raises(KeyboardInterrupt):
        prepare(plan, tmp_path, "incomplete-cache", fault_hook=stop)
    failed = tmp_path / "experiments/comparisons/incomplete-cache"
    assert not (failed / "bundle/raw.npy").exists()
    with pytest.raises(IntegrityError): reuse(failed, plan, tmp_path, "blocked-reuse")
    ready = prepare(plan, tmp_path, "ready-cache")
    different = synthetic_plan(tmp_path, "different-plan", rows=322)
    with pytest.raises(IntegrityError): reuse(ready, different, tmp_path, "wrong-plan")
    recovered = prepare(plan, tmp_path, "restart-cache")
    assert verify_bundle(recovered)


def test_scratch_promotion_never_overwrites_existing_output(tmp_path):
    plan = synthetic_plan(tmp_path, "promotion-safety")
    def reserve(stage, directory):
        target = directory / "bundle/features.npy"
        if stage == "NORMALIZE_CHUNK" and not target.exists():
            target.write_bytes(b"pre-existing output must survive")
    with pytest.raises(IntegrityError, match="overwrite"):
        prepare(plan, tmp_path, "promotion-blocked", fault_hook=reserve)
    assert (tmp_path / "experiments/comparisons/promotion-blocked/bundle/features.npy").read_bytes() == b"pre-existing output must survive"


def test_single_verification_hashes_each_payload_once(monkeypatch, tmp_path):
    source = prepare(synthetic_plan(tmp_path, "hash-pass"), tmp_path, "hash-cache")
    original = disk_adapter.sha256_file; paths = []
    def count(path, *args, **kwargs):
        paths.append(Path(path).resolve()); return original(path, *args, **kwargs)
    monkeypatch.setattr(disk_adapter, "sha256_file", count)
    verify_bundle(source)
    assert paths.count((source / "bundle/frozen_membership.csv").resolve()) == 1
    assert paths.count((source / "bundle/feature_columns.json").resolve()) == 1
    assert paths.count((source / "bundle/features.npy").resolve()) == 1


def test_preparation_measurement_never_calls_model_workers(monkeypatch, tmp_path):
    from fraudshift.experiments import disk_worker
    def forbidden(*args, **kwargs): raise AssertionError("No model fitting in benchmark")
    monkeypatch.setattr(disk_worker, "train_worker", forbidden)
    monkeypatch.setattr(disk_worker, "run_synthetic_workers", forbidden)
    # Use the real preparation implementation, with labelled synthetic test probes only.
    original = disk_adapter.prepare_dataset
    def bounded(*args, **kwargs):
        return original(*args, **kwargs, probe=enough, import_check=imported)
    monkeypatch.setattr(disk_adapter, "prepare_dataset", bounded)
    plan = preparation_benchmark.wide_synthetic_plan(tmp_path, "measure-policy", rows=120, columns=37)
    measured = measure_preparation(tmp_path, plan, "measured-prep", "compact")
    assert measured["models_trained"] == 0 and measured["columns"] == 37
    assert measured["peak_logical_disk_bytes"] >= measured["final_logical_disk_bytes"]
    storage = json.loads((Path(measured["output"]) / "bundle/storage.json").read_text())
    assert storage["normalization"] == "in_place_scratch_then_rename"
    assert measured["prepare_hash_bytes"] > 0 and measured["verification_hash_bytes"] > 0
    assert measured["peak_rss_mib"] is None or measured["peak_rss_mib"] > 0


def test_strict_real_resource_gates_are_unchanged(tmp_path):
    result = disk_adapter.preflight(tmp_path, probe=lambda _: {
        "available_ram": 4 * 2**30 - 1, "free_disk": 5 * 2**30 - 1, "rss": 100 * 2**20},
        import_check=imported)
    assert not result["ok"] and len(result["failures"]) == 2
    with pytest.raises(ValueError, match="synthetic-test-only"):
        reuse_prepared_dataset(tmp_path, tmp_path, tmp_path, "cannot-bypass", probe=enough)


def test_benchmark_refuses_real_plan_without_preparing_it(monkeypatch, tmp_path):
    path = tmp_path / "not-synthetic.json"
    path.write_text(json.dumps({"synthetic": False, "metadata_rows": 590540}))
    monkeypatch.setattr(disk_adapter, "prepare_dataset", lambda *args, **kwargs: pytest.fail("No real data"))
    with pytest.raises(ValueError, match="generated data only"):
        measure_preparation(tmp_path, path, "no-real-data", "compact")
