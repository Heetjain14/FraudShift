"""SHA-256 manifests that make saved artifacts verifiable and silent overwrites visible."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA = 1


def sha256_file(path: str | Path, block_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative_posix(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def build_manifest(root: str | Path, include: list[str], label: str) -> dict[str, Any]:
    """Hash every file under the given sub-paths (files or directories) of ``root``."""
    root_path = Path(root)
    files: list[Path] = []
    for item in include:
        target = root_path / item
        if target.is_file():
            files.append(target)
        elif target.is_dir():
            files.extend(p for p in target.rglob("*") if p.is_file())
    entries = {}
    for path in sorted(set(files)):
        entries[_relative_posix(root_path, path)] = {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    return {
        "schema_version": MANIFEST_SCHEMA,
        "label": label,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "Hashes identify file content only; they do not certify that the content is correct.",
        "files": entries,
    }


def verify_manifest(root: str | Path, manifest: dict[str, Any]) -> dict[str, list[str]]:
    """Compare files on disk with a manifest. Extra files are not errors."""
    root_path = Path(root)
    result: dict[str, list[str]] = {"ok": [], "missing": [], "changed": []}
    for relative, expected in manifest["files"].items():
        path = root_path / relative
        if not path.is_file():
            result["missing"].append(relative)
        elif path.stat().st_size != expected["bytes"] or sha256_file(path) != expected["sha256"]:
            result["changed"].append(relative)
        else:
            result["ok"].append(relative)
    return result


def write_manifest(manifest: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return destination
