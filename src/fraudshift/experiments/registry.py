"""Immutable, file-based experiment registry.

One directory per run: ``<root>/<run_id>/run.json``. Runs are never edited or overwritten;
a correction is recorded as a new run. Unknown values are stored as ``None`` rather than
guessed, so missing measurements stay visible.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
HEADLINE_METRICS = ("average_precision", "roc_auc", "precision", "recall", "f1", "brier_score")
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{5,120}$")
_ID_LOCK = threading.Lock()
_ID_COUNTER = 0
_ISSUED_IDS: set[str] = set()


def new_run_id(kind: str, label: str) -> str:
    """Return a process-scope unique ID without probabilistic randomness.

    The counter is protected for concurrent callers and the issued set prevents
    reuse if the clock moves backwards.  ``ExperimentRegistry.record`` remains
    the authoritative cross-process collision check and refuses overwrites.
    """
    global _ID_COUNTER
    slug = re.sub(r"[^A-Za-z0-9]+", "-", f"{kind}-{label}").strip("-").lower()[:60]
    with _ID_LOCK:
        while True:
            _ID_COUNTER += 1
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            candidate = f"{stamp}-{slug}-{_ID_COUNTER:08d}"
            if candidate not in _ISSUED_IDS:
                _ISSUED_IDS.add(candidate)
                return candidate


@dataclass
class RunRecord:
    """One experiment. ``kind`` is 'experiment' for new runs or 'legacy_import' for old ones."""

    run_id: str
    kind: str
    model: str
    label: str
    provenance: str
    seed: int | None = None
    dataset: dict[str, Any] = field(default_factory=dict)
    split: dict[str, Any] = field(default_factory=dict)
    features: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    threshold: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    resources: dict[str, Any] = field(default_factory=dict)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    comparable_under_fair_protocol: bool = False
    limitations: list[str] = field(default_factory=list)
    notes: str = ""
    created_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    schema_version: int = SCHEMA_VERSION

    def validate(self) -> None:
        if not _RUN_ID.match(self.run_id):
            raise ValueError(f"Invalid run_id: {self.run_id!r}")
        if self.kind not in {"experiment", "legacy_import"}:
            raise ValueError(f"Unknown run kind: {self.kind!r}")
        if not self.model or not self.provenance:
            raise ValueError("A run needs a model name and a provenance statement.")
        if self.comparable_under_fair_protocol and not self.split.get("split_id"):
            raise ValueError("A fair-protocol run must record the shared split_id.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExperimentRegistry:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _path(self, run_id: str) -> Path:
        if not _RUN_ID.match(run_id):
            raise ValueError(f"Invalid run_id: {run_id!r}")
        return self.root / run_id / "run.json"

    def record(self, run: RunRecord) -> Path:
        """Write a new run; refuses to overwrite an existing one."""
        run.validate()
        path = self._path(run.run_id)
        if path.exists():
            raise FileExistsError(f"Run already recorded and immutable: {run.run_id}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(run.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, path)
        return path

    def get(self, run_id: str) -> dict[str, Any]:
        path = self._path(run_id)
        if not path.is_file():
            raise FileNotFoundError(f"No such run: {run_id}")
        return json.loads(path.read_text(encoding="utf-8"))

    def list(self) -> list[dict[str, Any]]:
        if not self.root.is_dir():
            return []
        runs = [
            json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.root.glob("*/run.json"))
        ]
        return sorted(runs, key=lambda r: (r["created_utc"], r["run_id"]))

    def compare(self, run_ids: list[str], split: str = "holdout") -> str:
        """Markdown table of headline metrics; flags runs that are not fair-protocol comparable."""
        rows = [self.get(run_id) for run_id in run_ids]
        header = "| Run | Model | Train rows | " + " | ".join(HEADLINE_METRICS) + " | Fair protocol |"
        divider = "|" + "---|" * (4 + len(HEADLINE_METRICS))
        lines = [header, divider]
        for run in rows:
            metrics = run.get("metrics", {}).get(split) or {}
            cells = [
                "—" if metrics.get(name) is None else f"{metrics[name]:.4f}"
                for name in HEADLINE_METRICS
            ]
            train_rows = run.get("split", {}).get("train_rows")
            lines.append(
                f"| {run['run_id']} | {run['model']} | "
                f"{'—' if train_rows is None else f'{train_rows:,}'} | "
                + " | ".join(cells)
                + f" | {'yes' if run.get('comparable_under_fair_protocol') else 'NO'} |"
            )
        if not all(r.get("comparable_under_fair_protocol") for r in rows):
            lines.append(
                "\n*Rows marked NO were not trained and evaluated under the shared split protocol; "
                "do not read differences between them as controlled model effects.*"
            )
        return "\n".join(lines)


class ResourceMonitor:
    """Wall time plus best-effort peak memory. Unavailable measurements stay ``None``."""

    def __init__(self) -> None:
        self.start = 0.0
        self.result: dict[str, Any] = {}

    def __enter__(self) -> "ResourceMonitor":
        self.start = time.monotonic()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.result = {
            "wall_seconds": round(time.monotonic() - self.start, 3),
            "peak_rss_mb": self._peak_rss_mb(),
            "peak_gpu_mb": self._peak_gpu_mb(),
        }

    @staticmethod
    def _peak_rss_mb() -> float | None:
        if sys.platform == "win32":
            # Native Windows high-water mark; no optional psutil installation needed.
            import ctypes
            from ctypes import wintypes

            class MemoryCounters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                    (name, ctypes.c_size_t) for name in (
                        "peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
                        "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile",
                    )
                ]

            counters = MemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            query = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
            query.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
            query.restype = wintypes.BOOL
            if query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return round(counters.peak_working_set / 2**20, 1)
            return None
        try:
            import psutil  # optional dependency

            info = psutil.Process().memory_info()
            peak = getattr(info, "peak_wset", None)  # Windows high-water mark
            return round((peak or info.rss) / 2**20, 1)
        except ImportError:
            pass
        try:
            import resource  # POSIX only

            usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return round(usage / (2**20 if sys.platform == "darwin" else 2**10), 1)
        except ImportError:
            return None

    @staticmethod
    def _peak_gpu_mb() -> float | None:
        torch = sys.modules.get("torch")  # never import torch just to measure
        if torch is None or not torch.cuda.is_available():
            return None
        return round(torch.cuda.max_memory_allocated() / 2**20, 1)
