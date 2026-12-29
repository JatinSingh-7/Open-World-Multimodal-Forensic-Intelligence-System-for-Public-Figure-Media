"""Write validation-split window logits and labels for scripts/calibrate.py."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.store import load_feature_records_jsonl
from src.fusion.inference import FusionRunner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-features", required=True)
    parser.add_argument("--checkpoint-dir", default="artifacts/checkpoints")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    directory = Path(args.checkpoint_dir)
    runner = FusionRunner(
        directory / "fusion_best.pt", directory / "fusion_scaler.json", directory / "no_calibration.json"
    )
    groups = defaultdict(list)
    for record in load_feature_records_jsonl(args.val_features):
        groups[record.sample_id].append(record)

    logits, labels = [], []
    for records in groups.values():
        records.sort(key=lambda r: r.window_index)
        result = runner.run(records)
        if result.status != "AVAILABLE":
            raise SystemExit(f"Fusion unavailable: {result.status} {result.warnings}")
        for record, logit in zip(records, result.window_logits):
            if record.label_window is not None:
                logits.append(logit)
                labels.append(record.label_window)
    if not logits:
        raise SystemExit("No labelled validation windows.")
    Path(args.output).write_text(json.dumps({"logits": logits, "labels": labels}), encoding="utf-8")
    print(f"Wrote {len(logits)} windows to {args.output}")


if __name__ == "__main__":
    main()
