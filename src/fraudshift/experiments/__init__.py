"""Experiment foundation: provenance, immutable run registry, shared split definitions.

Nothing in this package imports torch, so it works even when PyTorch is unavailable.
"""

from fraudshift.experiments.registry import ExperimentRegistry, ResourceMonitor, RunRecord
from fraudshift.experiments.splits import SplitManifest, build_split_manifest

__all__ = [
    "ExperimentRegistry",
    "ResourceMonitor",
    "RunRecord",
    "SplitManifest",
    "build_split_manifest",
]
