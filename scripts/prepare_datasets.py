"""Standalone CLI script wrapper for preparing dataset manifests and leakage-safe splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.adapters import build_dataset_manifest
from src.datasets.manifest import summarize_manifest, write_manifest_jsonl
from src.datasets.splitter import LeakageSafeSplitter


def main() -> None:
    parser = argparse.ArgumentParser(description="Build dataset manifest and leakage-safe splits.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--metadata", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--no-split", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = build_dataset_manifest(args.dataset, args.input, args.metadata)
    if not args.no_split and args.dataset.lower() != "df26":
        splitter = LeakageSafeSplitter(seed=args.seed)
        records = splitter.split(records)
        splitter.verify_no_leakage(records)
    write_manifest_jsonl(records, args.output)
    print(json.dumps(summarize_manifest(records), indent=2))


if __name__ == "__main__":
    main()
