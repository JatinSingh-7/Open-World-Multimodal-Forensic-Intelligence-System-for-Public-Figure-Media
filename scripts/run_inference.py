"""Run end-to-end forensic inference pipeline on a single media file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline.runner import ForensicPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a single image, video, or audio file.")
    parser.add_argument("media_path")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--public-figure", default=None)
    parser.add_argument("--audio-track", type=int, default=0)
    parser.add_argument("--reference-library", default=None)
    parser.add_argument("--mode", default="real_media_pipeline")
    parser.add_argument("--case-id", default=None)
    args = parser.parse_args()

    pipeline = ForensicPipeline(
        reference_library_path=args.reference_library,
        threshold_profile=args.profile,
    )
    report, jp, hp = pipeline.analyze_file(
        args.media_path,
        output_dir=args.output_dir,
        audio_track_index=args.audio_track,
        public_figure_label=args.public_figure,
        execution_mode=args.mode,
        case_id=args.case_id,
    )
    print(
        json.dumps(
            {
                "case_id": report.case_id,
                "label": report.assessment.label,
                "calibrated_manipulation_risk": report.assessment.calibrated_manipulation_risk,
                "human_review_required": report.assessment.human_review_required,
                "provenance_status": report.provenance.status,
                "report_json": str(jp),
                "report_html": str(hp),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
