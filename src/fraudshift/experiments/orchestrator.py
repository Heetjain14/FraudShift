"""Fail-closed comparison orchestration and publication.

This module coordinates the already isolated workers.  Real-data execution is
deliberately refused in this revision; the same publication checks are usable
for a future reviewed real worker without weakening the adapter gates.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable

from fraudshift.experiments.disk_adapter import MODELS, POLICY, require_resources, verify_bundle
from fraudshift.experiments.disk_worker import run_synthetic_workers, verify_predictions
from fraudshift.experiments.provenance import sha256_file


class OrchestrationError(RuntimeError):
    """A comparison cannot be safely published."""


def _write(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def _required(seeds, models):
    expected = {(int(seed), str(model)) for seed in POLICY["seeds"] for model in MODELS}
    actual = {(int(seed), str(model)) for seed in seeds for model in models}
    if actual != expected:
        raise OrchestrationError("A frozen comparison requires both seeds and all four models")
    return [f"{seed}-{model}" for seed in POLICY["seeds"] for model in MODELS]


def publish_comparison(bundle, project_root, *, comparison_id, seeds=POLICY["seeds"],
                       models=MODELS, synthetic=False):
    """Publish one immutable machine-readable report only after all runs verify.

    No labels are read here.  Metrics are copied only from already registered
    worker records, so this function cannot silently evaluate or tune a model.
    """
    bundle = Path(bundle).resolve(); root = Path(project_root).resolve()
    if not bundle.is_relative_to(root / "experiments"):
        raise OrchestrationError("Bundle is outside the experiment directory")
    required = _required(seeds, models)
    seal = verify_bundle(bundle)
    if bool(seal["synthetic"]) != bool(synthetic):
        raise OrchestrationError("Synthetic/real mode does not match the sealed bundle")
    bundle_sha = sha256_file(bundle / "bundle_manifest.json")
    run_root = root / "experiments" / "runs"
    records = []
    for suffix in required:
        output = run_root / f"{bundle.name}-{suffix}"
        if not output.is_dir():
            raise OrchestrationError(f"Missing required run output: {output.name}")
        verify_predictions(bundle, output)
        state = json.loads((output / "state.json").read_text(encoding="utf-8"))
        if state.get("state") != "COMPLETE":
            raise OrchestrationError(f"Run is not COMPLETE: {output.name}")
        execution = json.loads((output / "execution.json").read_text(encoding="utf-8"))
        if execution.get("policy") != POLICY or execution.get("synthetic") != synthetic:
            raise OrchestrationError(f"Run policy/mode mismatch: {output.name}")
        record = {"run_id": output.name, "model": execution["model"],
                  "seed": execution["seed"], "execution": execution,
                  "output_sha256": sha256_file(output / "completion.json")}
        registry_record = run_root / output.name / "run.json"
        if registry_record.is_file():
            record["registry"] = json.loads(registry_record.read_text(encoding="utf-8"))
        records.append(record)
    report = {"schema_version": 1, "state": "COMPLETE", "synthetic": bool(synthetic),
              "comparison_id": comparison_id, "bundle": str(bundle.relative_to(root)),
              "bundle_sha256": bundle_sha, "policy": POLICY, "required_runs": required,
              "runs": records, "published_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "limitations": ["Publication verifies artifacts; it does not perform evaluation",
                              "Synthetic reports are software validation, not fraud evidence"]
              if synthetic else []}
    target = bundle / "comparison_report.json"
    if target.exists():
        raise OrchestrationError("Comparison report already exists; use a new comparison ID")
    _write(target, report)
    return target


def run_frozen_comparison(bundle, project_root, *, comparison_id, synthetic=False,
                          seeds=POLICY["seeds"], models=MODELS, cancel_check=None,
                          timeout=180):
    """Run a serialized frozen comparison and publish only an all-eight result.

    The real path is intentionally fail-closed until a separately reviewed real
    worker is integrated.  In particular, no flag can bypass the adapter's
    immutable resource gates or the worker's synthetic-only guard.
    """
    bundle = Path(bundle).resolve(); root = Path(project_root).resolve()
    _required(seeds, models)
    if not synthetic:
        raise PermissionError("Real-data orchestration is not activated; no training started")
    verify_bundle(bundle)
    require_resources(bundle, True, running=False)
    started = time.monotonic()
    state_path = bundle / "comparison_state.json"
    _write(state_path, {"state": "RUNNING", "comparison_id": comparison_id,
                        "synthetic": True})
    try:
        # run_synthetic_workers is intentionally serial and preserves each failure.
        outputs = run_synthetic_workers(bundle, root, seeds=tuple(seeds), models=tuple(models),
                                        cancel_check=cancel_check, timeout=timeout)
        report = publish_comparison(bundle, root, comparison_id=comparison_id,
                                    seeds=seeds, models=models, synthetic=True)
        _write(state_path, {"state": "COMPLETE", "comparison_id": comparison_id,
                            "synthetic": True, "wall_seconds": round(time.monotonic() - started, 3),
                            "outputs": [str(path.relative_to(root)) for path in outputs],
                            "report": str(report.relative_to(root))})
        return report
    except BaseException as error:
        _write(state_path, {"state": "INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED",
                            "comparison_id": comparison_id, "synthetic": True,
                            "error": str(error), "retry": "new bundle/comparison ID required"})
        raise
