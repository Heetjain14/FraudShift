"""Read-only gate for the frozen IEEE-CIS Phase 1B execution."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from fraudshift.experiments.disk_adapter import (
    FROZEN_PLAN_SHA256, MODELS, POLICY, IntegrityError, load_plan, resources, torch_probe,
)
from fraudshift.experiments.provenance import sha256_file


def run(root: str | Path, *, torch_attempts: int = 3) -> dict:
    root = Path(root).resolve()
    failures: list[str] = []
    plan_path = root / "docs" / "IEEE_CIS_PLAN_MANIFEST.json"
    required = [plan_path, root / "experiments" / "comparisons", root / "experiments" / "runs"]
    plan = None
    for path in required:
        if not path.exists():
            failures.append(f"missing required path: {path.relative_to(root)}")
    if not (root / "experiments" / "comparisons").is_dir() or not os.access(root / "experiments" / "comparisons", os.W_OK):
        failures.append("comparison output directory is not writable")
    if not (root / "experiments" / "runs").is_dir() or not os.access(root / "experiments" / "runs", os.W_OK):
        failures.append("run output directory is not writable")
    manifest_sha = None
    if plan_path.is_file():
        manifest_sha = sha256_file(plan_path)
        if manifest_sha != FROZEN_PLAN_SHA256:
            failures.append("frozen manifest SHA-256 mismatch")
        try:
            plan, _, _, _, _ = load_plan(plan_path, root, synthetic=False)
        except (OSError, ValueError, IntegrityError, KeyError) as error:
            failures.append(f"frozen plan validation failed: {error}")
    dataset = None
    if plan is not None:
        dataset = root / plan["dataset_path"]
        if not dataset.is_file():
            failures.append(f"missing dataset: {plan['dataset_path']}")
        else:
            if dataset.stat().st_size != plan["dataset_bytes"]:
                failures.append("dataset byte count mismatch")
            if sha256_file(dataset) != plan["dataset_sha256"]:
                failures.append("dataset SHA-256 mismatch")
        if POLICY["seeds"] != [13, 29] or tuple(MODELS) != (
                "sgd", "mlp", "graphsage", "graphsage_no_neighbors"):
            failures.append("loaded model/seed policy is not the frozen contract")
        if plan["split"]["protocol"] != "chronological-distinct-timestamps-v1":
            failures.append("split protocol mismatch")
        if plan["split"]["train_subset_modulus"] != 5:
            failures.append("training subset modulus mismatch")
    attempts = []
    for _ in range(max(1, int(torch_attempts))):
        attempts.append(torch_probe())
    if not all(item.get("import_ok") for item in attempts):
        failures.append("PyTorch import reliability check failed")
    observed = resources(root)
    if observed.get("available_ram") is None or observed["available_ram"] < 4 * 2**30:
        failures.append("available RAM below frozen 4 GiB gate")
    if observed.get("free_disk") is None or observed["free_disk"] < 5 * 2**30:
        failures.append("free disk below frozen 5 GiB gate")
    return {"ready": not failures, "mode": "READ_ONLY_PREFLIGHT", "root": str(root),
            "manifest_sha256": manifest_sha, "dataset": str(dataset.relative_to(root)) if dataset else None,
            "policy": {"models": list(MODELS), "seeds": POLICY["seeds"], "split_protocol":
                       plan["split"]["protocol"] if plan else None},
            "resources": observed, "torch_attempts": attempts, "failures": failures,
            "training_started": False, "artifacts_modified": False}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--torch-attempts", type=int, default=3)
    args = parser.parse_args(argv)
    result = run(args.root, torch_attempts=args.torch_attempts)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
