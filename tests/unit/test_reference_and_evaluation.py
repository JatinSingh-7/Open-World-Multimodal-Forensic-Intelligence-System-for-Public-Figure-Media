"""Unit tests for trusted reference matching, DTW alignment, metrics, and reviewer simulation flag."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.generate_smoke_fixtures import create_synthetic_av_clip
from src.evaluation.metrics import (
    compute_auprc,
    compute_auroc,
    compute_classification_metrics,
    compute_eer,
    compute_temporal_localization_metrics,
)
from src.evaluation.reviewer_study import ReviewerStudyProtocol
from src.preprocessing.media import decode_media_streams
from src.reference.library import TrustedReferenceLibrary
from src.reference.matcher import ReferenceMatcher


class TestReferenceAndEvaluation(unittest.TestCase):
    def test_reference_library_requires_operator_approval_and_dtw_detects_divergence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ref_clip = create_synthetic_av_clip(Path(td) / "ref.mkv", duration_sec=4.0, fps=4)
            query_clip = create_synthetic_av_clip(Path(td) / "query.mkv", duration_sec=4.0, fps=4, splice_window=(2.0, 3.5))
            lib = TrustedReferenceLibrary(Path(td) / "ref_lib.json")

            with self.assertRaises(ValueError):
                lib.register(
                    reference_id="r_bad",
                    media_path=ref_clip,
                    source_url="https://example.org/clip",
                    source_org="Official Channel",
                    public_figure_label="Example Figure",
                    license_permission="Authorized",
                    approved_by=None,
                    verification_status="APPROVED",
                )

            lib.register(
                reference_id="r_001",
                media_path=ref_clip,
                source_url="https://example.org/official-video",
                source_org="Official Press Office",
                public_figure_label="Example Figure",
                license_permission="Authorized",
                approved_by="operator_alice",
                verification_status="APPROVED",
            )
            _, q_frames, q_audio, _ = decode_media_streams(query_clip, sample_fps=2.0)
            res = ReferenceMatcher(match_threshold=0.5, divergence_threshold=0.8).compare(
                q_frames, q_audio, lib, public_figure_label="Example Figure"
            )
            self.assertEqual(res.status, "MATCH_FOUND")
            self.assertEqual(res.identity_support.supporting_evidence_only, True)
            self.assertGreaterEqual(len(res.matches[0].divergent_intervals), 1)

    def test_exact_classification_and_temporal_metrics(self) -> None:
        labels = [0, 0, 1, 1]
        scores = [0.1, 0.2, 0.8, 0.9]
        self.assertEqual(compute_auroc(scores, labels), 1.0)
        self.assertEqual(compute_auprc(scores, labels), 1.0)
        self.assertEqual(compute_eer(scores, labels), 0.0)
        m = compute_classification_metrics(scores, labels, threshold=0.5, with_ci=True)
        self.assertEqual(m["fpr"], 0.0)
        self.assertEqual(m["fnr"], 0.0)
        self.assertIn("auroc_ci95", m)

        loc = compute_temporal_localization_metrics(
            predictions_by_video={"v1": [(1.0, 3.0, 0.9)], "v2": [(0.0, 1.0, 0.2)]},
            ground_truth_by_video={"v1": [(1.0, 3.0)]},
            iou_thresholds=(0.5, 0.75, 0.95),
            ar_limits=(10,),
        )
        self.assertEqual(loc["ap"]["AP@0.5"], 1.0)
        self.assertEqual(loc["ap"]["AP@0.95"], 1.0)
        self.assertEqual(loc["boundary_mae_sec"], 0.0)

    def test_reviewer_study_marks_simulated_flag(self) -> None:
        rep = ReviewerStudyProtocol.run_simulated_demo(n_cases=10, seed=1)
        self.assertTrue(rep["is_simulated"])
        self.assertEqual(rep["label"], "SIMULATED_HARNESS_NOT_REAL_USER_STUDY")


if __name__ == "__main__":
    unittest.main()
