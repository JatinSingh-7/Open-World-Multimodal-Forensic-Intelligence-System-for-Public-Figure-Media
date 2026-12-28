"""Fit post-training temperature/Platt calibration and select operating thresholds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibration.calibrator import PlattScaler, TemperatureScaler, select_operating_thresholds


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate validation logits and report FPR/FNR thresholds.")
    parser.add_argument("--logits-json", required=True, help='JSON containing {"logits": [...], "labels": [...]}.')
    parser.add_argument("--method", choices=["temperature", "platt"], default="temperature")
    parser.add_argument("--target-max-fpr", type=float, default=0.05)
    parser.add_argument("--target-max-fnr", type=float, default=0.05)
    parser.add_argument("--output", default="artifacts/checkpoints/fusion_calibration.json")
    args = parser.parse_args()

    payload = json.loads(Path(args.logits_json).read_text(encoding="utf-8"))
    logits = [float(x) for x in payload["logits"]]
    labels = [int(y) for y in payload["labels"]]
    scaler = TemperatureScaler() if args.method == "temperature" else PlattScaler()
    art = scaler.fit(logits, labels, fit_split="calibration")
    art.save(args.output)
    probs = [art.calibrate_logit(z) for z in logits]
    thr = select_operating_thresholds(probs, labels, args.target_max_fpr, args.target_max_fnr)
    print(json.dumps({"calibration": art.model_dump(), "thresholds": thr}, indent=2))


if __name__ == "__main__":
    main()
