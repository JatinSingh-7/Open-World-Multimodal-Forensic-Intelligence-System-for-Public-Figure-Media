"""Unit tests for YAML config loader, intake validator, SHA-256 immutability, and C2PA fallback."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.config.loader import load_all_configs
from src.ingest.intake import IntakeValidationError, IntakeValidator
from src.provenance.c2pa_inspector import C2PAInspector, ProvenanceStatus


class TestConfigAndIntake(unittest.TestCase):
    def test_load_all_configs(self) -> None:
        cfgs = load_all_configs("configs")
        self.assertIn("system", cfgs)
        self.assertIn("models", cfgs)
        self.assertIn("datasets", cfgs)
        self.assertIn("thresholds", cfgs)
        self.assertEqual(cfgs["models"]["gend"]["fake_class_index"], 1)
        self.assertEqual(cfgs["models"]["aasist"]["spoof_class_index"], 0)
        self.assertEqual(cfgs["models"]["aasist"]["bonafide_class_index"], 1)
        self.assertIn("df26", cfgs["datasets"]["strict_holdout_datasets"])
        self.assertEqual(cfgs["models"]["optional_experts"]["f3net"]["enabled"], False)

    def test_intake_image_and_sha256_immutable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            img_path = Path(td) / "sample.png"
            Image.new("RGB", (64, 64), (10, 120, 220)).save(img_path)
            raw_before = img_path.read_bytes()
            expected_sha = hashlib.sha256(raw_before).hexdigest()

            rec = IntakeValidator().validate(img_path)
            self.assertEqual(rec.sha256, expected_sha)
            self.assertEqual(rec.media_kind, "image")
            self.assertEqual(rec.width, 64)
            self.assertEqual(rec.height, 64)
            self.assertTrue(rec.has_video_stream)
            self.assertFalse(rec.has_audio_stream)
            self.assertEqual(img_path.read_bytes(), raw_before)

    def test_intake_rejects_bad_extension_and_empty(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "notes.txt"
            bad.write_text("hello", encoding="utf-8")
            with self.assertRaises(IntakeValidationError):
                IntakeValidator().validate(bad)
            empty = Path(td) / "empty.png"
            empty.write_bytes(b"")
            with self.assertRaises(IntakeValidationError):
                IntakeValidator().validate(empty)

    def test_c2pa_inspector_never_implies_fake(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test.png"
            Image.new("RGB", (32, 32), (100, 100, 100)).save(p)
            rep = C2PAInspector().inspect(p)
            self.assertIn(rep.status, {ProvenanceStatus.VERIFIER_UNAVAILABLE, ProvenanceStatus.ABSENT})
            self.assertIn("NOT evidence of manipulation", rep.interpretation_note)


if __name__ == "__main__":
    unittest.main()
