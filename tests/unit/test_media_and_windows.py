"""Unit tests for PyAV media decode, PTS window alignment, and exact AASIST padding."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.generate_smoke_fixtures import create_synthetic_av_clip
from src.preprocessing.audio import AASIST_OFFICIAL_NB_SAMP, AudioPreprocessor, pad_waveform_aasist
from src.preprocessing.media import decode_media_streams
from src.preprocessing.visual import VisualPreprocessor
from src.preprocessing.windows import build_temporal_windows


class TestMediaAndWindows(unittest.TestCase):
    def test_aasist_exact_repeat_padding(self) -> None:
        short = [0.1, 0.2, 0.3]
        padded = pad_waveform_aasist(short, max_len=AASIST_OFFICIAL_NB_SAMP)
        self.assertEqual(len(padded), AASIST_OFFICIAL_NB_SAMP)
        self.assertEqual(padded[:6], [0.1, 0.2, 0.3, 0.1, 0.2, 0.3])

        long_sig = [float(i) for i in range(AASIST_OFFICIAL_NB_SAMP + 500)]
        cut = pad_waveform_aasist(long_sig, max_len=AASIST_OFFICIAL_NB_SAMP)
        self.assertEqual(len(cut), AASIST_OFFICIAL_NB_SAMP)
        self.assertEqual(cut[-1], float(AASIST_OFFICIAL_NB_SAMP - 1))

    def test_decode_sync_windows_and_quality(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clip = create_synthetic_av_clip(Path(td) / "clip.mkv", duration_sec=4.0, fps=4, width=160, height=120)
            probe, frames, audio, _ = decode_media_streams(clip, sample_fps=2.0, target_audio_sr=16000)
            self.assertGreaterEqual(len(frames), 4)
            self.assertIsNotNone(audio)
            assert audio is not None
            self.assertEqual(audio.sample_rate, 16000)
            self.assertGreater(audio.duration_seconds, 3.5)

            wins = build_temporal_windows(
                probe.duration_seconds or 4.0, frames, audio, window_sec=2.0, stride_sec=1.0
            )
            self.assertGreaterEqual(len(wins), 3)
            self.assertEqual(wins[0].start_seconds, 0.0)
            self.assertEqual(wins[0].end_seconds, 2.0)
            self.assertTrue(all(w.has_video and w.has_audio for w in wins))

            v_prep = VisualPreprocessor()
            dets, det_warns = v_prep.detect_and_track(frames)
            self.assertTrue(any("face_detector_unavailable" in w for w in det_warns))
            vq = v_prep.compute_window_quality(wins, frames, dets)
            self.assertEqual(len(vq), len(wins))
            self.assertIsNotNone(vq[0].blur_score)

            a_prep = AudioPreprocessor()
            aq = a_prep.compute_window_quality(wins, audio)
            self.assertEqual(len(aq), len(wins))
            self.assertGreater(aq[0].valid_audio_duration_sec, 1.5)
            wav = a_prep.extract_aasist_waveform(audio, wins[0])
            self.assertEqual(len(wav), AASIST_OFFICIAL_NB_SAMP)


if __name__ == "__main__":
    unittest.main()
