"""Preparation-cache reuse by reference. Every reuse verifies all retained bytes.

No metadata-only trust cache, no training, no automatic cleanup of historical data.
Reference directories are preparation records, not model-worker launch entrypoints.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

from fraudshift.experiments.disk_adapter import (
    IntegrityError, json_file, load_plan, require_resources, verify_bundle,
)
from fraudshift.experiments.provenance import sha256_file


def verify_reference(directory, project_root):
    directory = Path(directory).resolve(); root = Path(project_root).resolve()
    if not directory.is_relative_to(root / "experiments/comparisons"):
        raise IntegrityError("Reference outside comparison namespace")
    state = json.loads((directory / "state.json").read_text())
    reference_path = directory / "reuse.json"
    if state["state"] != "READY_REFERENCE" or state["reference_sha256"] != sha256_file(reference_path):
        raise IntegrityError("Incomplete or changed cache reference")
    reference = json.loads(reference_path.read_text())
    source = (root / reference["source"]).resolve()
    if source == directory or not source.is_relative_to(root / "experiments/comparisons"):
        raise IntegrityError("Unsafe cache source")
    # Source must be a canonical READY cache: references cannot chain/cycle.
    seal = verify_bundle(source)
    if (sha256_file(source / "bundle_manifest.json") != reference["bundle_sha256"]
            or seal["plan_sha256"] != reference["plan_sha256"]):
        raise IntegrityError("Cache reference compatibility mismatch")
    return source, seal


def reuse_prepared_dataset(source, plan_path, project_root, comparison_id, *, synthetic=False,
                          probe=None, import_check=None):
    """Reserve a new attempt record without copying/recomputing a verified cache.

    Frozen real-data launch gates stay 4 GiB RAM / 5 GiB disk. This API does not
    launch workers and does not authorize any real-data execution.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{5,80}", comparison_id):
        raise ValueError("Unsafe reference ID")
    if not synthetic and (probe is not None or import_check is not None):
        raise ValueError("Resource overrides are synthetic-test-only")
    root = Path(project_root).resolve(); source = Path(source).resolve()
    directory = root / "experiments/comparisons" / comparison_id
    if (not source.is_relative_to(root / "experiments/comparisons")
            or not directory.resolve().is_relative_to(root / "experiments/comparisons")):
        raise IntegrityError("Unsafe cache/reference namespace")
    require_resources(directory, synthetic, running=False, probe=probe, import_check=import_check)
    # Validate exact frozen policy, ID files and schema; no label columns are loaded.
    plan, _, _, _, _ = load_plan(plan_path, root, synthetic=synthetic)
    seal = verify_bundle(source)
    if (seal["plan_sha256"] != sha256_file(plan_path) or seal["synthetic"] != synthetic
            or seal["rows"] != plan["selected_graph_nodes"]):
        raise IntegrityError("Cache does not match the exact requested plan")
    # The original dataset fingerprint is still checked, not replaced with mtime trust.
    dataset = (root / plan["dataset_path"]).resolve()
    if not dataset.is_relative_to(root) or sha256_file(dataset) != plan["dataset_sha256"]:
        raise IntegrityError("Cache source dataset changed")
    directory.mkdir(parents=True, exist_ok=False)
    try:
        json_file(directory / "state.json", {"state": "RESERVING_REFERENCE"})
        json_file(directory / "reuse.json", {
            "source": source.relative_to(root).as_posix(),
            "bundle_sha256": sha256_file(source / "bundle_manifest.json"),
            "plan_sha256": sha256_file(plan_path), "synthetic": synthetic,
            "verification": "full SHA-256 and semantic verification on every use",
            "copied_payload_bytes": 0,
        })
        json_file(directory / "state.json", {"state": "READY_REFERENCE",
                  "reference_sha256": sha256_file(directory / "reuse.json")}, replace=True)
        return directory
    except BaseException as error:
        json_file(directory / "state.json", {"state": "FAILED", "error": str(error)}, replace=True)
        raise
