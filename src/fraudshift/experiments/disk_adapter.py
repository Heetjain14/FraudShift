"""Frozen-plan CSV adapter. Preparation is separate from training; no torch import here.

The worker entrypoint in disk_worker deliberately refuses non-synthetic bundles.
No IEEE-CIS preparation or training is performed at import time.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from fraudshift.experiments.provenance import sha256_file
from fraudshift.experiments.splits import build_split_manifest, chronological_assignment

FROZEN_PLAN_SHA256 = "4abb4f46655218dbb4764bc5baf2eef7adc759001d3258ad85d5e101e559741f"
POLICY = {"seeds": [13, 29], "sgd_passes": 50, "epochs": 2, "hidden_size": 16,
          "batch_size": 64, "learning_rate": .001, "weight_decay": .01,
          "dropout": .15, "alpha": .0001, "max_neighbors": 4, "fanout": 2,
          "threshold": .5, "threads": 1, "device": "cpu"}
MODELS = ("sgd", "mlp", "graphsage", "graphsage_no_neighbors")


class IntegrityError(ValueError):
    pass


class ResourceError(RuntimeError):
    pass


def json_file(path, value, *, replace=False):
    path = Path(path)
    if not replace:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        return
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    # OneDrive/Windows scanners can briefly hold a status file open. Retry only
    # its atomic rename, not training or artifact creation. Persistent locks fail closed.
    for attempt in range(6):
        try:
            os.replace(temporary, path)
            break
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(.05 * (attempt + 1))


def resources(destination):
    """Actual available RAM and current RSS; fail closed when unavailable."""
    destination = Path(destination)
    while not destination.exists():
        destination = destination.parent
    report = {"free_disk": shutil.disk_usage(destination).free,
              "available_ram": None, "rss": None}
    if sys.platform == "win32":
        from ctypes import wintypes

        class Memory(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
                (name, ctypes.c_ulonglong) for name in
                ("total", "available", "page_total", "page_available", "virtual_total",
                 "virtual_available", "extended")]

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in
                ("peak", "working", "pp", "p", "np", "n", "pf", "ppf")]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        memory = Memory(); memory.length = ctypes.sizeof(memory)
        if kernel.GlobalMemoryStatusEx(ctypes.byref(memory)):
            report["available_ram"] = int(memory.available)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        counters = Counters(); counters.cb = ctypes.sizeof(counters)
        query = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            report["rss"] = int(counters.working)
    else:
        try:
            report["available_ram"] = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            pages = int(Path("/proc/self/statm").read_text().split()[1])
            report["rss"] = pages * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            pass
    return report


def torch_probe():
    """Import in a disposable process; never change environment or retry silently."""
    try:
        child = subprocess.run(
            [sys.executable, "-B", "-c", "import json,torch; print(json.dumps({'version':"
             "torch.__version__,'cuda_build':torch.version.cuda,'import_ok':True}))"],
            capture_output=True, text=True, timeout=60, check=False)
        if child.returncode:
            return {"import_ok": False, "error": child.stderr[-2000:]}
        return json.loads(child.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError) as error:
        return {"import_ok": False, "error": str(error)}


def preflight(destination, *, synthetic=False, running=False, probe=None, import_check=None):
    observed = (probe or resources)(destination)
    required_ram = ((128 if running else 256) * 2**20 if synthetic
                    else (2 if running else 4) * 2**30)
    required_disk = (10 * 2**20 if synthetic else (512 * 2**20 if running else 5 * 2**30))
    failures = []
    for name, minimum in [("available_ram", required_ram), ("free_disk", required_disk)]:
        if observed.get(name) is None or observed[name] < minimum:
            failures.append(f"{name} below {minimum} bytes or unavailable")
    if observed.get("rss") is None or observed["rss"] > 2 * 2**30:
        failures.append("worker RSS above 2 GiB or unavailable")
    torch_status = None
    if not running:
        torch_status = (import_check or torch_probe)()
        if not torch_status.get("import_ok"):
            failures.append("PyTorch import failed")
    return {"ok": not failures, "failures": failures, "resources": observed,
            "torch": torch_status, "synthetic": synthetic, "running": running}


def require_resources(destination, synthetic, running=True, probe=None, import_check=None):
    result = preflight(destination, synthetic=synthetic, running=running,
                       probe=probe, import_check=import_check)
    if not result["ok"]:
        raise ResourceError(json.dumps(result))
    return result


def inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise IntegrityError("Plan path escapes project root")
    return path


def load_plan(plan_path, project_root, *, synthetic=False):
    root = Path(project_root).resolve(); path = Path(plan_path).resolve()
    if not synthetic:
        if path != root / "docs/IEEE_CIS_PLAN_MANIFEST.json" or sha256_file(path) != FROZEN_PLAN_SHA256:
            raise IntegrityError("Frozen manifest changed or incorrect plan path")
    plan = json.loads(path.read_text(encoding="utf-8"))
    if synthetic and (plan.get("synthetic") is not True or plan["metadata_rows"] > 5000):
        raise IntegrityError("Synthetic validation requires an explicitly bounded synthetic plan")
    if plan["status"] != "PLANNED_NOT_EXECUTED":
        raise IntegrityError("Not a frozen planned dataset")
    for key, hash_key in [("membership_csv", "membership_csv_sha256"),
                          ("feature_columns_path", "feature_columns_sha256")]:
        if sha256_file(inside(root, plan[key])) != plan[hash_key]:
            raise IntegrityError(f"Changed {key}")
    columns = json.loads(inside(root, plan["feature_columns_path"]).read_text())
    if (len(columns) != plan["feature_count"] or len(set(columns)) != len(columns)
            or set(columns) & {"TransactionID", "isFraud", "card1"}):
        raise IntegrityError("Invalid frozen feature schema")
    membership = pd.read_csv(inside(root, plan["membership_csv"]),
                             dtype={"TransactionID": "int64", "TransactionDT": "int64"})
    if (len(membership) != plan["metadata_rows"] or membership.TransactionID.duplicated().any()
            or membership.TransactionID.isna().any()):
        raise IntegrityError("Invalid membership IDs")
    canonical = membership.sort_values(["TransactionDT", "TransactionID"], kind="stable")
    if not np.array_equal(canonical.index, np.arange(len(membership))):
        raise IntegrityError("Membership is not in canonical time/ID order")
    split, used = build_split_manifest(membership.TransactionID.to_numpy(),
                                      membership.TransactionDT.to_numpy(), labels=None,
                                      train_subset_modulus=plan["split"]["train_subset_modulus"])
    if split.to_dict() != plan["split"]:
        raise IntegrityError("Split manifest does not match exact membership")
    assignment, _, _ = chronological_assignment(membership.TransactionDT.to_numpy())
    if (not np.array_equal(membership["split"], np.asarray(["train", "validation", "holdout"])[assignment])
            or not np.array_equal(membership.selected_for_training, used)):
        raise IntegrityError("Split/subset assignments changed")
    masks = {"train_full": assignment == 0, "train": used,
             "validation": assignment == 1, "holdout": assignment == 2}
    for name, mask in masks.items():
        item = plan["id_files"][name]; file = inside(root, item["file"])
        if sha256_file(file) != item["sha256_npy_file"]:
            raise IntegrityError("Frozen ID file changed")
        ids = np.load(file, allow_pickle=False)
        if (ids.dtype != np.int64 or len(ids) != item["count"]
                or not np.array_equal(ids, membership.TransactionID.to_numpy()[mask])):
            raise IntegrityError("Frozen ID alignment changed")
    if int((used | (assignment != 0)).sum()) != plan["selected_graph_nodes"]:
        raise IntegrityError("Graph node count differs")
    return plan, columns, membership, assignment, used


def file_inventory(directory):
    return {p.relative_to(directory).as_posix(): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
            for p in sorted(directory.rglob("*")) if p.is_file()}


def close_maps(maps, *, flush=False):
    """Release Windows mappings deterministically, including retained tracebacks."""
    for array in maps:
        mapping = getattr(array, "_mmap", None)
        if mapping is not None and not mapping.closed:
            try:
                if flush:
                    array.flush()
            finally:
                mapping.close()


def verify_frozen_mapping(bundle, plan, ids, times, codes, *, verified_sha256=None):
    """Format v2 binds every node's ID/time/split to a frozen membership copy."""
    path = bundle / "frozen_membership.csv"
    if (verified_sha256 or sha256_file(path)) != plan["membership_csv_sha256"]:
        raise IntegrityError("Frozen membership copy changed")
    offset = 0
    with pd.read_csv(path, chunksize=10000, dtype={"TransactionID": "int64",
                     "TransactionDT": "int64"}) as reader:
        for chunk in reader:
            selected = chunk.loc[chunk.selected_for_training | (chunk["split"] != "train")]
            stop = offset + len(selected)
            expected_codes = selected["split"].map({"train": 0, "validation": 1, "holdout": 2})
            if (not np.array_equal(ids[offset:stop], selected.TransactionID)
                    or not np.array_equal(times[offset:stop], selected.TransactionDT)
                    or not np.array_equal(codes[offset:stop], expected_codes)):
                raise IntegrityError("Frozen per-ID time/split alignment mismatch")
            offset = stop
    if offset != len(ids):
        raise IntegrityError("Frozen selected row count mismatch")


def verify_bundle(directory):
    arrays = {}
    try:
        return _verify_bundle(directory, arrays)
    finally:
        close_maps(arrays.values())


def _verify_bundle(directory, arrays):
    directory = Path(directory)
    state = json.loads((directory / "state.json").read_text())
    if state["state"] != "READY":
        raise IntegrityError("Dataset output is incomplete, not READY")
    if state.get("manifest_sha256") != sha256_file(directory / "bundle_manifest.json"):
        raise IntegrityError("Completion manifest changed")
    seal = json.loads((directory / "bundle_manifest.json").read_text())
    actual_files = file_inventory(directory / "bundle")
    if actual_files != seal["files"]:
        raise IntegrityError("Dataset artifact inventory/hash mismatch")
    if seal["policy"] != POLICY:
        raise IntegrityError("Frozen experiment policy mismatch")
    bundle = directory / "bundle"
    plan = json.loads((bundle / "frozen_plan.json").read_text())
    metadata = json.loads((bundle / "metadata.json").read_text())
    if actual_files["feature_columns.json"]["sha256"] != plan["feature_columns_sha256"]:
        raise IntegrityError("Frozen column list changed")
    columns = json.loads((bundle / "feature_columns.json").read_text())
    for name in ["ids", "times", "split_codes", "train_nodes", "training_labels",
                 "features", "keys", "indptr", "neighbors"]:
        arrays[name] = np.load(bundle / (name + ".npy"), mmap_mode="r", allow_pickle=False)
    ids, codes, times = arrays["ids"], arrays["split_codes"], arrays["times"]
    if (len(ids) != seal["rows"] or len(np.unique(ids)) != len(ids)
            or ids.dtype != np.int64 or times.dtype != np.int64
            or len(times) != len(ids) or len(codes) != len(ids)
            or len(arrays["keys"]) != len(ids)
            or not np.isin(codes, [0, 1, 2]).all()
            or len(arrays["training_labels"]) != len(arrays["train_nodes"])
            or set(np.unique(arrays["training_labels"])) != {0, 1}
            or arrays["features"].shape != (len(ids), plan["feature_count"])
            or arrays["features"].dtype != np.float32 or metadata["policy"] != POLICY
            or metadata["columns"] != columns
            or json.loads((bundle / "preprocessing.json").read_text())["columns"] != columns
            or metadata["synthetic"] != seal["synthetic"]
            or metadata["split_id"] != plan["split"]["split_id"]
            or not np.array_equal(arrays["train_nodes"], np.flatnonzero(codes == 0))):
        raise IntegrityError("Invalid sealed feature/ID/policy alignment")
    for code, name in enumerate(["train", "validation", "holdout"]):
        selected_ids = ids[codes == code]
        digest = hashlib.sha256(np.sort(selected_ids).tobytes()).hexdigest()
        if digest != plan["split"]["id_sha256"][name]:
            raise IntegrityError("Sealed split ID content mismatch")
    version = seal.get("format_version", 1)
    if version not in (1, 2, 3):
        raise IntegrityError("Unsupported cache format")
    if version >= 2:
        verify_frozen_mapping(bundle, plan, ids, times, codes,
                              verified_sha256=actual_files["frozen_membership.csv"]["sha256"])
    if version == 3:
        storage = json.loads((bundle / "storage.json").read_text())
        if bool(storage["retain_raw"]) != ("raw.npy" in actual_files):
            raise IntegrityError("Cache storage inventory mismatch")
        if storage["retain_raw"] and (actual_files["raw.npy"]["sha256"] != storage["raw_sha256"]
                                     or actual_files["raw.npy"]["bytes"] != storage["raw_bytes"]):
            raise IntegrityError("Retained raw scratch digest mismatch")
    indptr, neighbors = arrays["indptr"], arrays["neighbors"]
    if (len(indptr) != len(ids) + 1 or indptr[0] != 0
            or indptr[-1] > len(neighbors) or (np.diff(indptr.astype(np.int64)) < 0).any()
            or not (times[:-1] <= times[1:]).all()):
        raise IntegrityError("Invalid graph pointers or chronological order")
    for target in range(len(ids)):
        prior = neighbors[indptr[target]:indptr[target + 1]]
        if (len(prior) > POLICY["max_neighbors"] or (prior >= len(ids)).any()
                or not (times[prior] < times[target]).all()
                or (len(prior) and (arrays["keys"][target] == 0
                                    or not (arrays["keys"][prior] == arrays["keys"][target]).all()))):
            raise IntegrityError("Invalid sealed causal edge")
    return seal


def inspect_bundle(directory):
    try:
        seal = verify_bundle(directory)
        return {"ready": True, "synthetic": seal["synthetic"], "rows": seal["rows"]}
    except (IntegrityError, OSError, ValueError, KeyError) as error:
        return {"ready": False, "error": str(error),
                "recovery": "preserve this directory; restart preparation under a new ID"}


def prepare_dataset(plan_path, project_root, comparison_id, *, synthetic=False,
                    chunk_size=10000, probe=None, import_check=None, fault_hook=None,
                    retain_raw=False):
    """Verify plan, stream selected features, fit only training IDs, seal immutable cache.

    Recovery always rebuilds under a new ID; partial caches are never resumed/reused.
    Test hooks cannot alter the real frozen policies and are not exposed by the CLI.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{5,80}", comparison_id):
        raise ValueError("Unsafe comparison ID")
    if not 1 <= chunk_size <= 10000:
        raise ValueError("CSV chunk size must be 1..10000")
    if not isinstance(retain_raw, bool):
        raise ValueError("retain_raw must be boolean")
    if not synthetic and any(x is not None for x in (probe, import_check, fault_hook)):
        raise ValueError("Resource overrides and fault hooks are synthetic-test-only")
    root = Path(project_root).resolve()
    directory = root / "experiments/comparisons" / comparison_id
    if not directory.resolve().is_relative_to(root / "experiments/comparisons"):
        raise IntegrityError("Unsafe output path")
    initial = require_resources(directory, synthetic, running=False, probe=probe, import_check=import_check)
    plan, columns, membership, assignment, used = load_plan(plan_path, root, synthetic=synthetic)
    source = inside(root, plan["dataset_path"])
    if source.stat().st_size != plan["dataset_bytes"] or sha256_file(source) != plan["dataset_sha256"]:
        raise IntegrityError("Dataset fingerprint changed")
    directory.mkdir(parents=True, exist_ok=False)
    bundle = directory / "bundle"; bundle.mkdir()
    managed_maps, readers = [], []

    def open_map(name, dtype, shape):
        array = np.lib.format.open_memmap(bundle / name, mode="w+", dtype=dtype, shape=shape)
        managed_maps.append(array)
        return array

    def stage(name):
        json_file(directory / "state.json", {"state": name, "comparison_id": comparison_id}, replace=True)
        require_resources(directory, synthetic, probe=probe)
        if fault_hook:
            fault_hook(name, directory)

    try:
        json_file(directory / "preflight.json", initial)
        stage("INGESTING")
        # An exact copy identifies the originally approved input manifest.
        with (bundle / "frozen_plan.json").open("xb") as f:
            f.write(Path(plan_path).read_bytes())
        with (bundle / "feature_columns.json").open("xb") as f:
            f.write(inside(root, plan["feature_columns_path"]).read_bytes())
        with inside(root, plan["membership_csv"]).open("rb") as source_membership:
            with (bundle / "frozen_membership.csv").open("xb") as target_membership:
                shutil.copyfileobj(source_membership, target_membership, length=1 << 20)
        source_root = Path(__file__).resolve().parents[3]
        source_hashes = {}
        for file in sorted((source_root / "src").rglob("*.py")):
            relative = file.relative_to(source_root)
            target = bundle / "source" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                f.write(file.read_bytes())
            source_hashes[relative.as_posix()] = sha256_file(target)
        try:
            commit = subprocess.check_output(["git", "-c", "safe.directory=" + source_root.as_posix(),
                       "-C", str(source_root), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        except (OSError, subprocess.CalledProcessError):
            commit = None
        json_file(bundle / "source.json", {"commit": commit, "actual_source_sha256": source_hashes,
                                           "python": sys.version, "torch_preflight": initial["torch"]})
        keep = used | (assignment != 0)
        selected = membership.loc[keep].reset_index(drop=True)
        ids = selected.TransactionID.to_numpy(); times = selected.TransactionDT.to_numpy()
        train_nodes = np.flatnonzero(assignment[keep] == 0)
        for name, array in [("ids", ids), ("times", times), ("split_codes", assignment[keep]),
                            ("train_nodes", train_nodes)]:
            np.save(bundle / (name + ".npy"), array, allow_pickle=False)
        n, width = len(ids), len(columns)
        raw = open_map("raw.npy", "float32", (n, width))
        keys = open_map("keys.npy", "uint64", (n,))
        all_ids = pd.Index(membership.TransactionID)
        selected_row = np.full(len(membership), -1, dtype=np.int64)
        selected_row[keep] = np.arange(n)

        def chunks(usecols, dtypes):
            seen = np.zeros(len(membership), dtype=bool)
            reader = pd.read_csv(source, usecols=usecols, dtype=dtypes, chunksize=chunk_size)
            readers.append(reader)
            for chunk in reader:
                require_resources(directory, synthetic, probe=probe)
                positions = all_ids.get_indexer(chunk.TransactionID)
                if ((positions < 0).any() or chunk.TransactionID.duplicated().any()
                        or seen[positions].any()):
                    raise IntegrityError("Extra or duplicate CSV TransactionID")
                if not np.array_equal(chunk.TransactionDT, membership.TransactionDT.to_numpy()[positions]):
                    raise IntegrityError("CSV timestamp/ID mismatch")
                seen[positions] = True
                yield chunk, selected_row[positions]
            if not seen.all():
                raise IntegrityError("Missing CSV TransactionID")
            reader.close()

        feature_cols = list(dict.fromkeys(["TransactionID", "TransactionDT", "card1", *columns]))
        dtypes = {c: "float32" for c in columns}
        dtypes.update(TransactionID="int64", TransactionDT="int64", card1="float64")
        for chunk, rows in chunks(feature_cols, dtypes):
            take = rows >= 0
            raw[rows[take]] = chunk.loc[take, columns].to_numpy(dtype=np.float32)
            card = chunk.loc[take, "card1"]
            if np.isinf(card.to_numpy()).any():
                raise IntegrityError("Infinite graph key")
            hashed = pd.util.hash_pandas_object(card, index=False).to_numpy(dtype=np.uint64)
            hashed[card.isna().to_numpy()] = 0
            keys[rows[take]] = hashed
            if fault_hook:
                fault_hook("INGEST_CHUNK", directory)
        raw.flush(); keys.flush()
        # Only selected training labels are parsed as numbers or persisted.
        labels = np.empty(len(train_nodes), dtype=np.uint8)
        train_row = np.full(n, -1, dtype=np.int64); train_row[train_nodes] = np.arange(len(train_nodes))
        for chunk, rows in chunks(["TransactionID", "TransactionDT", "isFraud"],
                                  {"TransactionID": "int64", "TransactionDT": "int64", "isFraud": "string"}):
            positions = np.flatnonzero(rows >= 0)
            positions = positions[train_row[rows[positions]] >= 0]
            parsed = pd.to_numeric(chunk.isFraud.iloc[positions], errors="raise").to_numpy()
            if not np.isin(parsed, [0, 1]).all():
                raise IntegrityError("Nonbinary selected training label")
            labels[train_row[rows[positions]]] = parsed
        if set(np.unique(labels)) != {0, 1}:
            raise IntegrityError("Selected training needs both classes")
        np.save(bundle / "training_labels.npy", labels, allow_pickle=False)
        stage("PREPROCESSING")
        medians, means, scales = [], [], []
        for col in range(width):
            require_resources(directory, synthetic, probe=probe)
            values = np.array(raw[train_nodes, col], dtype=np.float32)
            finite = np.isfinite(values)
            median = float(np.median(values[finite])) if finite.any() else 0.
            values[~finite] = median
            medians.append(median); means.append(float(values.mean(dtype=np.float64)))
            scale = float(values.std(dtype=np.float64))
            scales.append(scale if scale else 1.)
        prep = {"columns": columns, "medians": medians, "means": means, "scales": scales,
                "fit": "selected training IDs only", "output_dtype": "float32"}
        json_file(bundle / "preprocessing.json", prep)
        scratch = bundle / "raw.npy"
        storage = {"retain_raw": retain_raw, "raw_bytes": scratch.stat().st_size,
                   "raw_sha256": sha256_file(scratch),
                   "normalization": "separate_maps" if retain_raw else "in_place_scratch_then_rename",
                   "note": "only owned unsealed scratch is transformed; source dataset is unchanged"}
        # Statistics are already fitted on untouched training features. In-place
        # column/block writes now need only one dense file for compact preparation.
        normalized = open_map("features.npy", "float32", (n, width)) if retain_raw else raw
        for offset in range(0, n, chunk_size):
            require_resources(directory, synthetic, probe=probe)
            for col in range(width):
                values = np.array(raw[offset:offset + chunk_size, col], dtype=np.float64)
                values[~np.isfinite(values)] = medians[col]
                values -= means[col]; values /= scales[col]
                if not np.isfinite(values).all():
                    raise IntegrityError("Preprocessing produced nonfinite values")
                normalized[offset:offset + len(values), col] = values
            if fault_hook:
                fault_hook("NORMALIZE_CHUNK", directory)
        normalized.flush()
        # Neither dense map is needed by graph construction. Release resident pages now.
        close_maps([raw, normalized], flush=True)
        if not retain_raw:
            # Promote only this attempt's closed, normalized scratch. Never modify
            # any READY cache, historical artifact or original raw CSV.
            if scratch.resolve().parent != bundle.resolve() or scratch.is_symlink():
                raise IntegrityError("Unsafe scratch cleanup path")
            target = bundle / "features.npy"
            if target.exists() or target.is_symlink() or target.resolve().parent != bundle.resolve():
                raise IntegrityError("Scratch promotion would overwrite an artifact")
            for attempt in range(6):
                try:
                    scratch.rename(target)
                    break
                except PermissionError:
                    if attempt == 5: raise
                    time.sleep(.05 * (attempt + 1))
        json_file(bundle / "storage.json", storage)
        if fault_hook:
            fault_hook("SCRATCH_FINALIZED", directory)
        stage("GRAPH_BUILD")
        indptr = open_map("indptr.npy", "uint64", (n + 1,))
        edges = open_map("neighbors.npy", "uint32", (n * POLICY["max_neighbors"],))
        edges[:] = 0; indptr[0] = 0
        history = {}; offset = 0; start = 0
        while start < n:
            end = int(np.searchsorted(times, times[start], side="right"))
            for target in range(start, end):
                if target % 1024 == 0:
                    require_resources(directory, synthetic, probe=probe)
                key = int(keys[target]); prior = list(history.get(key, ())) if key else []
                if prior and (not (times[prior] < times[target]).all()
                              or not (keys[prior] == keys[target]).all()):
                    raise IntegrityError("Noncausal graph edge")
                edges[offset:offset + len(prior)] = prior
                offset += len(prior); indptr[target + 1] = offset
            for node in range(start, end):
                key = int(keys[node])
                if key:
                    if key not in history:
                        history[key] = deque(maxlen=POLICY["max_neighbors"])
                    history[key].append(node)
            start = end
        indptr.flush(); edges.flush()
        json_file(bundle / "metadata.json", {"synthetic": synthetic, "policy": POLICY,
                  "columns": columns, "rows": n, "graph_edges": offset,
                  "split_id": plan["split"]["split_id"],
                  "feature_protocol_id": hashlib.sha256(json.dumps(columns).encode()).hexdigest(),
                  "graph_protocol": "strict-earlier-selected-history-v1"})
        # Detect source changes between passes before accepting an immutable cache.
        if sha256_file(source) != plan["dataset_sha256"]:
            raise IntegrityError("Source CSV changed during preparation")
        stage("SEALING")
        close_maps(managed_maps, flush=True)
        seal = {"format_version": 3, "synthetic": synthetic, "rows": n, "policy": POLICY,
                "plan_sha256": sha256_file(bundle / "frozen_plan.json"), "files": file_inventory(bundle)}
        json_file(directory / "bundle_manifest.json", seal)
        # No hook after READY: interruption tests can stop at any preparatory stage.
        json_file(directory / "state.json", {"state": "READY", "comparison_id": comparison_id,
                  "manifest_sha256": sha256_file(directory / "bundle_manifest.json")}, replace=True)
        verify_bundle(directory)
        return directory
    except BaseException as error:
        state = "INTERRUPTED" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "FAILED"
        json_file(directory / "state.json", {"state": state, "error": str(error),
                  "recovery": "new ID and full restart required"}, replace=True)
        raise
    finally:
        for reader in readers:
            reader.close()
        close_maps(managed_maps)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["preflight", "inspect"])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args(argv)
    result = inspect_bundle(args.bundle) if args.command == "inspect" else preflight(args.root)
    print(json.dumps(result, indent=2))
    return 0 if result.get("ok", result.get("ready", False)) else 2


if __name__ == "__main__":
    raise SystemExit(main())
