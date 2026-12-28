"""Software smoke test of the feature -> baseline -> calibration -> 10-ablation pipeline.

Strictly uses synthetic test fixtures tagged `is_synthetic_fixture=True` and verifies that
no fake trained checkpoints are written to `artifacts/checkpoints/`.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.generate_smoke_fixtures import create_synthetic_feature_splits
from src.evaluation.ablations import AblationSuiteRunner
from src.features.store import load_feature_records_jsonl


class TestSyntheticFeatureSmoke(unittest.TestCase):
    def test_synthetic_ablation_smoke_and_no_fake_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = create_synthetic_feature_splits(Path(td), seed=123)
            tr = load_feature_records_jsonl(paths["train"])
            va = load_feature_records_jsonl(paths["val"])
            te = load_feature_records_jsonl(paths["test"])
            res = AblationSuiteRunner().run_all(tr, va, te)
            self.assertEqual(res["data_origin"], "SYNTHETIC_FIXTURE_ONLY_NOT_REAL_BENCHMARK_METRICS")
            self.assertEqual(len(res["comparisons"]), 10)
            self.assertEqual(res["comparisons"]["4_optional_specialist_only"]["status"], "SKIPPED_NOT_INTEGRATED")
            self.assertEqual(res["comparisons"]["1_gend_pe_only"]["status"], "OK")
            self.assertEqual(res["comparisons"]["10_fusion_missing_audio_modality"]["status"], "OK")

            ckpt_dir = Path("artifacts/checkpoints")
            if ckpt_dir.exists():
                self.assertEqual(list(ckpt_dir.glob("*.pt")), [])
                self.assertEqual(list(ckpt_dir.glob("*.pth")), [])


if __name__ == "__main__":
    unittest.main()
