"""Reproducible evaluation & 10-ablation CLI entrypoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.ablations import AblationSuiteRunner
from src.evaluation.reviewer_study import ReviewerStudyProtocol
from src.features.store import load_feature_records_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible 10-comparison ablation evaluation.")
    parser.add_argument("--train-features", required=True)
    parser.add_argument("--val-features", required=True)
    parser.add_argument("--test-features", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", required=True)
    parser.add_argument("--include-simulated-reviewer-demo", action="store_true")
    args = parser.parse_args()

    tr = load_feature_records_jsonl(args.train_features)
    va = load_feature_records_jsonl(args.val_features)
    te = load_feature_records_jsonl(args.test_features)
    res = AblationSuiteRunner().run_all(tr, va, te, threshold=args.threshold)
    if args.include_simulated_reviewer_demo:
        res["reviewer_study_protocol_demo"] = ReviewerStudyProtocol.run_simulated_demo(n_cases=20, seed=42)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({"data_origin": res["data_origin"], "output": str(out), "comparisons": list(res["comparisons"].keys())}, indent=2))


if __name__ == "__main__":
    main()
