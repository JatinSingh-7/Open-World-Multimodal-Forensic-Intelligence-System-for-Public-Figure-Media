"""Unit tests for feature schema/scaler, masked softmax, calibration, and DecisionPolicy."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from src.calibration.calibrator import TemperatureScaler, compute_ece, select_operating_thresholds, sigmoid
from src.features.scaler import FeatureScaler, SchemaMismatchError
from src.features.schema import WindowFeatureRecord
from src.fusion.decision import AssessmentLabel, DecisionPolicy
from src.fusion.network import masked_softmax_py
from src.fusion.postprocess import aggregate_window_scores, merge_suspicious_segments


class TestFeaturesFusionAndCalibration(unittest.TestCase):
    def test_scaler_schema_mismatch_rejected(self) -> None:
        r_ok = WindowFeatureRecord(window_index=0, start_seconds=0.0, end_seconds=2.0, visual_logit_diff=1.5)
        r_bad = WindowFeatureRecord(schema_version="9.9.9", window_index=0, start_seconds=0.0, end_seconds=2.0)
        scaler = FeatureScaler().fit([r_ok])
        with self.assertRaises(SchemaMismatchError):
            scaler.transform_record(r_bad)

        with tempfile.TemporaryDirectory() as td:
            p = scaler.save(Path(td) / "scaler.json")
            with self.assertRaises(SchemaMismatchError):
                FeatureScaler.load(p, expected_schema_version="2.0.0")

    def test_masked_softmax_excludes_missing_experts(self) -> None:
        w = masked_softmax_py([10.0, 1.0, 1.0, -2.0], [False, True, True, False])
        self.assertEqual(w[0], 0.0)
        self.assertEqual(w[3], 0.0)
        self.assertAlmostEqual(w[1], 0.5, places=6)
        self.assertAlmostEqual(w[2], 0.5, places=6)
        # All-missing returns zeros without NaN
        w_none = masked_softmax_py([1.0, 2.0, 3.0, 4.0], [False, False, False, False])
        self.assertEqual(w_none, [0.0, 0.0, 0.0, 0.0])
        self.assertTrue(all(math.isfinite(x) for x in w_none))

    def test_temperature_scaling_reduces_brier_and_ece(self) -> None:
        # Overconfident synthetic logits with label noise: T > 1 strictly lowers NLL and Brier score
        logits = [-6.0, -4.5, 4.5, 6.0, -5.0, 5.0, 4.0, -4.0, -3.5, 3.5] * 4
        labels = [0, 1, 1, 1, 0, 0, 1, 0, 0, 1] * 4
        art = TemperatureScaler().fit(logits, labels, fit_split="val")
        self.assertGreater(art.temperature, 1.0)
        assert art.brier_before is not None and art.brier_after is not None
        self.assertLess(art.brier_after, art.brier_before)
        probs = [art.calibrate_logit(z) for z in logits]
        self.assertAlmostEqual(compute_ece(probs, labels), art.ece_after, places=5)

        # Well-populated overconfident bins (80% accuracy at logit ±4 => true p=0.8/0.2, raw p=0.982/0.018)
        pop_logits = [-4.0] * 50 + [4.0] * 50
        pop_labels = [0] * 40 + [1] * 10 + [1] * 40 + [0] * 10
        art2 = TemperatureScaler().fit(pop_logits, pop_labels, fit_split="val")
        assert art2.ece_before is not None and art2.ece_after is not None
        self.assertLess(art2.ece_after, art2.ece_before)
        thr = select_operating_thresholds(probs, labels, target_max_fpr=0.25, target_max_fnr=0.25)
        self.assertIn("high_threshold_fpr", thr)
        self.assertIn("low_threshold_fnr", thr)

    def test_decision_policy_escalation_rules(self) -> None:
        policy = DecisionPolicy("default_triage", {"low_threshold": 0.3, "high_threshold": 0.7, "max_expert_disagreement": 0.4, "min_valid_experts": 1, "require_calibrated_for_definitive_label": True})
        # Missing score -> INCONCLUSIVE
        d_none = policy.decide(None, is_calibrated=False, valid_expert_count=0)
        self.assertEqual(d_none.label, AssessmentLabel.INCONCLUSIVE_REVIEW_REQUIRED)
        self.assertTrue(d_none.human_review_required)
        # Uncalibrated -> INCONCLUSIVE
        d_uncal = policy.decide(0.95, is_calibrated=False, valid_expert_count=2)
        self.assertEqual(d_uncal.label, AssessmentLabel.INCONCLUSIVE_REVIEW_REQUIRED)
        # High disagreement -> INCONCLUSIVE
        d_dis = policy.decide(0.85, is_calibrated=True, valid_expert_count=2, max_expert_disagreement=0.65)
        self.assertEqual(d_dis.label, AssessmentLabel.INCONCLUSIVE_REVIEW_REQUIRED)
        # Clear low -> LOW_MANIPULATION_EVIDENCE (never "verified authentic")
        d_low = policy.decide(0.12, is_calibrated=True, valid_expert_count=2, max_expert_disagreement=0.05)
        self.assertEqual(d_low.label, AssessmentLabel.LOW_MANIPULATION_EVIDENCE)
        self.assertTrue(any("NOT verified authentic" in l for l in d_low.limitations))
        # Clear high -> SUSPICIOUS
        d_high = policy.decide(0.88, is_calibrated=True, valid_expert_count=2, max_expert_disagreement=0.05)
        self.assertEqual(d_high.label, AssessmentLabel.SUSPICIOUS_MANIPULATION_EVIDENCE)

    def test_segment_merging_and_aggregation(self) -> None:
        wins = [
            {"window_index": 0, "start_seconds": 0.0, "end_seconds": 2.0, "risk_score": 0.1},
            {"window_index": 1, "start_seconds": 1.0, "end_seconds": 3.0, "risk_score": 0.85},
            {"window_index": 2, "start_seconds": 2.0, "end_seconds": 4.0, "risk_score": 0.9},
            {"window_index": 3, "start_seconds": 6.0, "end_seconds": 8.0, "risk_score": 0.2},
        ]
        merged = merge_suspicious_segments(wins, threshold=0.7, min_duration_sec=1.0, hysteresis_gap_sec=0.5)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["start_seconds"], 1.0)
        self.assertEqual(merged[0]["end_seconds"], 4.0)
        self.assertIsNotNone(aggregate_window_scores([w["risk_score"] for w in wins]))
        self.assertIsNone(aggregate_window_scores([None, None]))


if __name__ == "__main__":
    unittest.main()
