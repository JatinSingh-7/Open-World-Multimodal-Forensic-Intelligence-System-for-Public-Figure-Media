"""Dataset manifest, adapters, leakage-safe splitting, and robustness transforms."""

from src.datasets.adapters import build_dataset_manifest
from src.datasets.manifest import (
    ManifestRecord,
    read_manifest_jsonl,
    summarize_manifest,
    write_manifest_csv,
    write_manifest_jsonl,
)
from src.datasets.robustness import RobustnessProfile, RobustnessTransformSuite
from src.datasets.splitter import DataLeakageError, LeakageSafeSplitter

__all__ = [
    "DataLeakageError",
    "LeakageSafeSplitter",
    "ManifestRecord",
    "RobustnessProfile",
    "RobustnessTransformSuite",
    "build_dataset_manifest",
    "read_manifest_jsonl",
    "summarize_manifest",
    "write_manifest_csv",
    "write_manifest_jsonl",
]
