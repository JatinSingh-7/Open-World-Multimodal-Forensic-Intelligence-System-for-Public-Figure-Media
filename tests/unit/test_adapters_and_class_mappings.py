"""Unit tests for expert class mappings, UNAVAILABLE fallback, and failure isolation."""

from __future__ import annotations

import unittest
from typing import Any

from src.detectors.audio.aasist_adapter import (
    AASISTAdapter,
    AASIST_BONAFIDE_INDEX,
    AASIST_SPOOF_INDEX,
    convert_aasist_logits_to_risk,
)
from src.detectors.base import BaseExpertAdapter, ExpertOutput, ExpertStatus
from src.detectors.temporal.batfd_adapter import BATFDPlusAdapter, map_frame_proposal_to_seconds
from src.detectors.temporal.ftcn_adapter import FTCNAdapter
from src.detectors.visual.f3net_adapter import F3NetAdapter
from src.detectors.visual.gend_adapter import (
    GEND_FAKE_INDEX,
    GenDAdapter,
    convert_gend_logits_to_risk,
)


class _CrashingAdapter(BaseExpertAdapter):
    expert_name = "crashing_test"
    modality = "visual"

    def check_environment(self) -> tuple[bool, str]:
        return True, "ok"

    def _run_inference(self, **kwargs: Any) -> ExpertOutput:
        raise RuntimeError("boom inside detector")


class TestAdaptersAndClassMappings(unittest.TestCase):
    def test_gend_and_aasist_class_index_order_are_opposite(self) -> None:
        self.assertEqual(GEND_FAKE_INDEX, 1)
        self.assertEqual(AASIST_SPOOF_INDEX, 0)
        self.assertEqual(AASIST_BONAFIDE_INDEX, 1)

        # GenD: [real_logit, fake_logit] -> high index 1 => high fake risk
        self.assertGreater(convert_gend_logits_to_risk([-2.0, 3.0]), 0.99)
        self.assertLess(convert_gend_logits_to_risk([3.0, -2.0]), 0.01)

        # AASIST: [spoof_logit, bonafide_logit] -> high index 0 => high fake/spoof risk
        self.assertGreater(convert_aasist_logits_to_risk([3.0, -2.0]), 0.99)
        self.assertLess(convert_aasist_logits_to_risk([-2.0, 3.0]), 0.01)

    def test_batfd_proposal_timestamp_mapping(self) -> None:
        s, e = map_frame_proposal_to_seconds(25, 100, fps=25.0, duration_seconds=6.0)
        self.assertEqual((s, e), (1.0, 4.0))
        s2, e2 = map_frame_proposal_to_seconds(25, 250, fps=25.0, duration_seconds=6.0)
        self.assertEqual((s2, e2), (1.0, 6.0))

    def test_missing_dependencies_return_unavailable(self) -> None:
        self.assertEqual(GenDAdapter().infer(frames=[], windows=[]).status, ExpertStatus.UNAVAILABLE)
        self.assertEqual(AASISTAdapter().infer(audio=None, windows=[]).status, ExpertStatus.UNAVAILABLE)
        self.assertEqual(BATFDPlusAdapter().infer(media_path="x.mp4").status, ExpertStatus.UNAVAILABLE)
        self.assertEqual(F3NetAdapter().infer().status, ExpertStatus.UNAVAILABLE)
        self.assertEqual(FTCNAdapter().infer().status, ExpertStatus.UNAVAILABLE)

    def test_adapter_isolates_runtime_crash(self) -> None:
        out = _CrashingAdapter().infer()
        self.assertEqual(out.status, ExpertStatus.FAILED)
        self.assertIn("boom inside detector", out.error or "")


if __name__ == "__main__":
    unittest.main()
