"""Unit tests for manifest nullable labels, connected-component splitting, and DF26 lock."""

from __future__ import annotations

import unittest

from src.datasets.manifest import ManifestRecord
from src.datasets.splitter import DataLeakageError, LeakageSafeSplitter


class TestDatasetsAndLeakage(unittest.TestCase):
    def test_unknown_labels_remain_none(self) -> None:
        rec = ManifestRecord(sample_id="s1", dataset="custom")
        self.assertIsNone(rec.label_video)
        self.assertIsNone(rec.label_audio)
        self.assertIsNone(rec.label_visual)

    def test_group_splitting_keeps_source_and_identity_disjoint(self) -> None:
        records = [
            ManifestRecord(sample_id="v1_real", dataset="d1", source_video_id="src1", identity_id="idA", label_video=0),
            ManifestRecord(sample_id="v1_fake", dataset="d1", source_video_id="src1", identity_id="idA", label_video=1),
            ManifestRecord(sample_id="v2_real", dataset="d1", source_video_id="src2", identity_id="idB", label_video=0),
            ManifestRecord(sample_id="v3_real", dataset="d1", source_video_id="src3", identity_id="idC", label_video=0),
            ManifestRecord(sample_id="v4_fake", dataset="d1", source_video_id="src4", identity_id="idD", generator_id="unseen_gen", label_video=1),
            ManifestRecord(sample_id="v5_real", dataset="d1", source_video_id="src5", identity_id="idE", label_video=0),
            ManifestRecord(sample_id="v6_real", dataset="d1", source_video_id="src6", identity_id="idF", label_video=0),
        ]
        splitter = LeakageSafeSplitter(seed=7)
        split_recs = splitter.split(records, holdout_generators={"unseen_gen"})
        audit = splitter.verify_no_leakage(split_recs, raise_on_error=True)
        self.assertTrue(audit["passed"])

        by_id = {r.sample_id: r for r in split_recs}
        self.assertEqual(by_id["v1_real"].project_split, by_id["v1_fake"].project_split)
        self.assertEqual(by_id["v4_fake"].project_split, "unseen_generator_test")

    def test_df26_hard_holdout_lock(self) -> None:
        records = [
            ManifestRecord(sample_id="df26:fake/1.mp4", dataset="df26", label_video=1),
            ManifestRecord(sample_id="ff:real/1.mp4", dataset="faceforensics_pp", label_video=0),
        ]
        splitter = LeakageSafeSplitter()
        split_recs = splitter.split(records)
        self.assertEqual(split_recs[0].project_split, "final_holdout")

        with self.assertRaises(DataLeakageError):
            splitter.assert_not_holdout_for_development(split_recs, purpose="fusion_training")

        # Manually tampering DF26 into 'train' must fail verify_no_leakage
        tampered = split_recs[0].model_copy(update={"project_split": "train"})
        with self.assertRaises(DataLeakageError):
            splitter.verify_no_leakage([tampered], raise_on_error=True)


if __name__ == "__main__":
    unittest.main()
