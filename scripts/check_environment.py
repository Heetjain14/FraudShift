"""Read-only environment report for FraudShift. Installs and changes nothing.

Run:  python scripts/check_environment.py
"""

from __future__ import annotations

import json
import platform
import sys


def main() -> None:
    report: dict[str, object] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("numpy", "pandas", "sklearn", "psutil"):
        try:
            module = __import__(name)
            report[name] = getattr(module, "__version__", "installed")
        except ImportError:
            report[name] = None
    if report["sklearn"] not in (None, "1.5.1"):
        report["sklearn_warning"] = "Saved SGD artifact was written with scikit-learn 1.5.1; other versions are unsupported."
    try:
        import torch

        cuda = torch.cuda.is_available()
        report["torch"] = {
            "version": torch.__version__,
            "cuda_build": torch.version.cuda,
            "cuda_available": cuda,
            "device_name": torch.cuda.get_device_name(0) if cuda else None,
            "vram_total_mb": round(torch.cuda.get_device_properties(0).total_memory / 2**20) if cuda else None,
        }
        if not cuda:
            report["torch"]["note"] = "CPU-only (a '+cpu' version string means a CPU-only build; GPU training needs a CUDA build)."
    except Exception as error:  # torch may be missing or blocked (e.g. WinError 4551)
        report["torch"] = {"import_error": f"{type(error).__name__}: {error}"}
    try:
        import psutil

        memory = psutil.virtual_memory()
        report["ram_total_gb"] = round(memory.total / 2**30, 1)
        report["ram_available_gb"] = round(memory.available / 2**30, 1)
    except ImportError:
        report["ram_total_gb"] = None
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
