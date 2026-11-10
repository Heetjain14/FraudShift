"""Preparation-only resource benchmark on bounded generated data. Never trains models."""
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

from fraudshift.experiments import disk_adapter, cache_reuse
from fraudshift.experiments.adapter_validation import synthetic_plan
from fraudshift.experiments.provenance import sha256_file
from fraudshift.experiments.registry import ResourceMonitor, new_run_id


def disk_bytes(directory):
    """Logical file bytes, not whole-volume deltas or allocated/compressed clusters."""
    directory = Path(directory)
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file()) if directory.exists() else 0


def wide_synthetic_plan(root, name, rows=5000, columns=377):
    if not 3 <= columns <= 377:
        raise ValueError("Benchmark width must be 3..377")
    path = synthetic_plan(root, name, rows=rows)
    root = Path(root).resolve(); plan = json.loads(path.read_text())
    raw_path = root / plan["dataset_path"]
    frame = pd.read_csv(raw_path)
    extra_names = [f"generated_numeric_{i}" for i in range(columns - 3)]
    extra = pd.DataFrame(np.random.default_rng(19).normal(size=(rows, len(extra_names))),
                         columns=extra_names)
    pd.concat([frame, extra], axis=1).to_csv(raw_path, index=False, float_format="%.17g")
    feature_path = root / plan["feature_columns_path"]
    # These are newly generated benchmark inputs, not the frozen IEEE-CIS files.
    features = json.loads(feature_path.read_text()) + extra_names
    feature_path.write_text(json.dumps(features, indent=2), encoding="utf-8")
    plan.update(feature_count=columns, feature_columns_sha256=sha256_file(feature_path),
                dataset_bytes=raw_path.stat().st_size, dataset_sha256=sha256_file(raw_path))
    path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return path


def measure_preparation(root, plan_path, name, mode, source=None):
    root = Path(root).resolve(); plan_path = Path(plan_path)
    plan = json.loads(plan_path.read_text())
    if plan.get("synthetic") is not True or not 120 <= plan["metadata_rows"] <= 5000:
        raise ValueError("Preparation benchmark accepts bounded generated data only")
    directory = root / "experiments/comparisons" / name
    counters = {"hash_calls": 0, "hash_bytes": 0, "hash_seconds": 0., "peak_logical_disk_bytes": 0}
    stages = []
    original_hash = disk_adapter.sha256_file

    def counted_hash(path, *args, **kwargs):
        size = Path(path).stat().st_size; started = time.perf_counter()
        value = original_hash(path, *args, **kwargs)
        counters["hash_calls"] += 1; counters["hash_bytes"] += size
        counters["hash_seconds"] += time.perf_counter() - started
        return value

    def capture(stage, output):
        counters["peak_logical_disk_bytes"] = max(counters["peak_logical_disk_bytes"], disk_bytes(output))
        stages.append({"stage": stage, "seconds_since_start": round(time.perf_counter() - start, 6),
                       "logical_disk_bytes": disk_bytes(output)})

    disk_adapter.sha256_file = counted_hash
    cache_reuse.sha256_file = counted_hash
    started_cpu = time.process_time(); start = time.perf_counter()
    try:
        if mode == "reuse":
            if source is None: raise ValueError("Cache source is required")
            output = cache_reuse.reuse_prepared_dataset(source, plan_path, root, name, synthetic=True)
        elif mode in ("retained", "compact"):
            output = disk_adapter.prepare_dataset(plan_path, root, name, synthetic=True,
                         chunk_size=1000, retain_raw=(mode == "retained"), fault_hook=capture)
        else:
            raise ValueError("Unknown preparation-only benchmark mode")
        prepare_seconds = time.perf_counter() - start
        prepare_hash_bytes = counters["hash_bytes"]
        verification_start = time.perf_counter()
        if mode == "reuse":
            canonical, seal = cache_reuse.verify_reference(output, root)
        else:
            canonical, seal = output, disk_adapter.verify_bundle(output)
        verification_seconds = time.perf_counter() - verification_start
        final_bytes = disk_bytes(output)
        counters["peak_logical_disk_bytes"] = max(counters["peak_logical_disk_bytes"], final_bytes)
        return {"synthetic": True, "models_trained": 0, "mode": mode, "output": str(output),
                "canonical_cache": str(canonical), "input_rows": plan["metadata_rows"],
                "selected_rows": seal["rows"], "columns": plan["feature_count"],
                "prepare_wall_seconds": round(prepare_seconds, 6),
                "verify_wall_seconds": round(verification_seconds, 6),
                "process_cpu_seconds": round(time.process_time() - started_cpu, 6),
                "peak_rss_mib": ResourceMonitor._peak_rss_mb(),
                "rss_scope": "isolated preparation-process lifetime; excludes torch import probe child",
                "final_logical_disk_bytes": final_bytes,
                "prepare_hash_bytes": prepare_hash_bytes,
                "verification_hash_bytes": counters["hash_bytes"] - prepare_hash_bytes,
                **counters, "stages": stages,
                "features_sha256": original_hash(canonical / "bundle/features.npy"),
                "disk_scope": "attempt directory file lengths; shared input fixture excluded"}
    finally:
        disk_adapter.sha256_file = original_hash
        cache_reuse.sha256_file = original_hash


def run_benchmark(root, rows=5000, columns=377):
    root = Path(root).resolve()
    name = new_run_id("prepbench", "synthetic")
    plan = wide_synthetic_plan(root, name, rows, columns)
    records = []
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[3] / "src")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    for mode in ("retained", "compact", "reuse"):
        arguments = [sys.executable, "-B", "-m", "fraudshift.experiments.preparation_benchmark",
                     "--child", "--root", str(root), "--plan", str(plan), "--name", name + "-" + mode,
                     "--mode", mode]
        if mode == "reuse": arguments += ["--source", records[1]["output"]]
        child = subprocess.run(arguments, capture_output=True, text=True, env=environment,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=180)
        if child.returncode:
            raise RuntimeError(f"Preparation benchmark {mode} failed; partial outputs retained: {child.stderr}")
        records.append(json.loads(child.stdout))
    if len({r["features_sha256"] for r in records}) != 1:
        raise disk_adapter.IntegrityError("Retained/compact/reused features differ")
    report = {"synthetic": True, "models_trained": 0, "benchmark_id": name,
              "input_plan": str(plan), "input_fixture_logical_bytes": disk_bytes(plan.parent),
              "records": records, "features_identical": True,
              "strict_real_preflight": disk_adapter.preflight(root),
              "limits": ["One measured trial per mode; OS caching/order affect timings",
                         "5000-row synthetic cap; no IEEE-CIS preparation or training",
                         "logical file bytes are not physical allocated clusters",
                         "all retained payloads are freshly hashed; no stat/mtime trust shortcut"]}
    disk_adapter.json_file(plan.parent / "benchmark_report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--columns", type=int, default=377)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--plan", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--name", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=["retained", "compact", "reuse"], help=argparse.SUPPRESS)
    parser.add_argument("--source", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    result = (measure_preparation(args.root, args.plan, args.name, args.mode, args.source)
              if args.child else run_benchmark(args.root, args.rows, args.columns))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
