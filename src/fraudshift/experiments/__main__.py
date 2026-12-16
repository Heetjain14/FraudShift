"""``python -m fraudshift.experiments <command>`` — registry, manifest and split utilities."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from fraudshift.experiments.legacy_import import import_legacy
from fraudshift.experiments.provenance import build_manifest, verify_manifest, write_manifest
from fraudshift.experiments.registry import ExperimentRegistry
from fraudshift.experiments.splits import chronological_assignment

MANIFEST_PATH = "baselines/v0.1/artifact_manifest.json"
MANIFEST_INCLUDE = ["artifacts", "configs/default.yaml"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m fraudshift.experiments")
    parser.add_argument("--root", default=".", help="project root (default: current directory)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("manifest-build", help="hash artifacts into baselines/v0.1/artifact_manifest.json")
    sub.add_parser("manifest-verify", help="check local artifacts against the stored manifest")
    sub.add_parser("legacy-import", help="register the original v0.1 runs (idempotent)")
    sub.add_parser("list", help="list recorded runs")
    sub.add_parser("report-baseline", help="write docs/baseline/BASELINE_REPORT_v0.1.md from legacy runs")
    compare = sub.add_parser("compare", help="markdown comparison of runs")
    compare.add_argument("run_ids", nargs="+")
    sub.add_parser("split-check", help="verify the shared split rule reproduces the saved GraphSAGE split")
    synthetic = sub.add_parser("synthetic-compare", help="run four models on generated synthetic data only")
    synthetic.add_argument("--rows", type=int, default=600)
    synthetic.add_argument("--seeds", nargs="+", type=int, default=[13, 29])
    synthetic.add_argument("--config", help="saved FairConfig JSON")
    preflight = sub.add_parser("research-preflight", help="read-only frozen IEEE-CIS readiness gate")
    preflight.add_argument("--torch-attempts", type=int, default=3)
    args = parser.parse_args(argv)
    root = Path(args.root)
    registry = ExperimentRegistry(root / "experiments" / "runs")

    if args.command == "synthetic-compare":
        from fraudshift.experiments.fair_runner import main as synthetic_main

        arguments = ["--root", str(root), "--rows", str(args.rows),
                     "--seeds", *map(str, args.seeds)]
        if args.config:
            arguments += ["--config", args.config]
        return synthetic_main(arguments)
    if args.command == "research-preflight":
        from fraudshift.experiments.research_preflight import main as preflight_main
        return preflight_main(["--root", str(root), "--torch-attempts", str(args.torch_attempts)])
    if args.command == "manifest-build":
        target = root / MANIFEST_PATH
        if target.exists():
            print(f"Refusing to overwrite existing manifest: {target}", file=sys.stderr)
            return 2
        manifest = build_manifest(root, MANIFEST_INCLUDE, label="v0.1 baseline artifacts")
        write_manifest(manifest, target)
        print(f"Wrote {target} ({len(manifest['files'])} files)")
    elif args.command == "manifest-verify":
        manifest = json.loads((root / MANIFEST_PATH).read_text(encoding="utf-8"))
        result = verify_manifest(root, manifest)
        print(json.dumps({k: len(v) for k, v in result.items()}, indent=2))
        for key in ("missing", "changed"):
            for name in result[key]:
                print(f"{key.upper()}: {name}")
        return 0 if not result["missing"] and not result["changed"] else 1
    elif args.command == "legacy-import":
        written = import_legacy(root, registry)
        print(f"Registered {len(written)} new legacy run(s): {written}")
    elif args.command == "list":
        for run in registry.list():
            print(f"{run['run_id']}  [{run['kind']}]  {run['model']}")
    elif args.command == "report-baseline":
        from fraudshift.experiments.baseline_report import render

        target = root / "docs" / "baseline" / "BASELINE_REPORT_v0.1.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render(registry), encoding="utf-8")
        print(f"Wrote {target}")
    elif args.command == "compare":
        print(registry.compare(args.run_ids))
    elif args.command == "split-check":
        gnn_dir = root / "artifacts" / "gnn"
        times = np.load(gnn_dir / "gnn_times.npy")
        report = json.loads((gnn_dir / "gnn_evaluation.json").read_text(encoding="utf-8"))
        assignment, train_cut, validation_cut = chronological_assignment(times)
        got = {n: int((assignment == i).sum()) for i, n in enumerate(("train", "validation", "test"))}
        want = {n: report["splits"][n]["rows"] for n in got}
        print(json.dumps({"recomputed_rows": got, "saved_rows": want,
                          "train_end_time": train_cut, "validation_end_time": validation_cut,
                          "saved_train_time_max": report["splits"]["train"]["time_max"],
                          "saved_validation_time_max": report["splits"]["validation"]["time_max"]}, indent=2))
        same = got == want and train_cut == report["splits"]["train"]["time_max"] \
            and validation_cut == report["splits"]["validation"]["time_max"]
        print("MATCH" if same else "MISMATCH")
        return 0 if same else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
