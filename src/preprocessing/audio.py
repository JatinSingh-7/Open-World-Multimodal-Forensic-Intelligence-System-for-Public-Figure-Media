"""Audio preprocessing matching official AASIST conventions plus signal quality diagnostics."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from src.preprocessing.media import DecodedAudio
from src.preprocessing.windows import TemporalWindow

AASIST_OFFICIAL_NB_SAMP = 64600
AASIST_OFFICIAL_SAMPLE_RATE = 16000


def pad_waveform_aasist(samples: list[float], max_len: int = AASIST_OFFICIAL_NB_SAMP) -> list[float]:
    """Exact port of `clovaai/aasist/data_utils.py:pad(x, max_len=64600)`.

    Slices waveforms >= max_len; repeat-tiles shorter waveforms to max_len.
    """
    x_len = len(samples)
    if x_len == 0:
        raise ValueError("Cannot pad an empty audio waveform.")
    if x_len >= max_len:
        return samples[:max_len]
    num_repeats = int(max_len / x_len) + 1
    return (samples * num_repeats)[:max_len]


@dataclass
class AudioWindowQuality:
    window_index: int
    valid_audio_duration_sec: float
    sample_rate: int | None
    channels: int | None
    rms_db: float | None
    peak_amplitude: float | None
    clipping_ratio: float | None
    silence_ratio: float | None
    snr_estimate_db: float | None
    quality_score: float | None
    warnings: list[str] = field(default_factory=list)


class AudioPreprocessor:
    """Extracts AASIST-compatible windows and signal-quality measurements."""

    def __init__(
        self,
        expected_sample_rate: int = AASIST_OFFICIAL_SAMPLE_RATE,
        nb_samp: int = AASIST_OFFICIAL_NB_SAMP,
        clipping_threshold: float = 0.99,
        silence_threshold: float = 0.01,
    ) -> None:
        self.expected_sample_rate = expected_sample_rate
        self.nb_samp = nb_samp
        self.clipping_threshold = clipping_threshold
        self.silence_threshold = silence_threshold

    def compute_window_quality(
        self,
        windows: list[TemporalWindow],
        audio: DecodedAudio | None,
    ) -> list[AudioWindowQuality]:
        out: list[AudioWindowQuality] = []
        for win in windows:
            if audio is None or not win.has_audio or win.audio_start_sample is None or win.audio_end_sample is None:
                out.append(
                    AudioWindowQuality(
                        window_index=win.window_index,
                        valid_audio_duration_sec=0.0,
                        sample_rate=audio.original_sample_rate if audio else None,
                        channels=audio.original_channels if audio else None,
                        rms_db=None,
                        peak_amplitude=None,
                        clipping_ratio=None,
                        silence_ratio=None,
                        snr_estimate_db=None,
                        quality_score=None,
                        warnings=["no_audio_samples_in_window"],
                    )
                )
                continue

            seg = audio.samples[win.audio_start_sample : win.audio_end_sample]
            if not seg:
                out.append(
                    AudioWindowQuality(
                        window_index=win.window_index,
                        valid_audio_duration_sec=0.0,
                        sample_rate=audio.original_sample_rate,
                        channels=audio.original_channels,
                        rms_db=None,
                        peak_amplitude=None,
                        clipping_ratio=None,
                        silence_ratio=None,
                        snr_estimate_db=None,
                        quality_score=None,
                        warnings=["empty_audio_slice"],
                    )
                )
                continue

            dur = len(seg) / float(audio.sample_rate)
            sq_sum = 0.0
            peak = 0.0
            clipped = 0
            silent = 0
            # Compute frame-level energy (10 ms frames) for simple SNR estimate
            hop = max(1, audio.sample_rate // 100)
            frame_rms: list[float] = []
            for i in range(0, len(seg), hop):
                chunk = seg[i : i + hop]
                csq = 0.0
                for v in chunk:
                    av = abs(v)
                    sq_sum += v * v
                    csq += v * v
                    if av > peak:
                        peak = av
                    if av >= self.clipping_threshold:
                        clipped += 1
                    if av <= self.silence_threshold:
                        silent += 1
                frame_rms.append(math.sqrt(csq / len(chunk)))

            rms = math.sqrt(sq_sum / len(seg))
            rms_db = 20.0 * math.log10(max(rms, 1e-8))
            clip_ratio = clipped / float(len(seg))
            sil_ratio = silent / float(len(seg))
            frame_rms.sort()
            noise_floor = max(frame_rms[max(0, int(0.10 * len(frame_rms)) - 1)], 1e-6)
            sig_level = max(frame_rms[min(len(frame_rms) - 1, int(0.90 * len(frame_rms)))], 1e-6)
            snr_db = 20.0 * math.log10(sig_level / noise_floor)

            warnings: list[str] = []
            if clip_ratio > 0.02:
                warnings.append("audio_clipping_detected")
            if sil_ratio > 0.85:
                warnings.append("audio_mostly_silent")
            if dur < 1.0:
                warnings.append("short_audio_window_repeat_padded_for_aasist")
            if snr_db < 6.0 and sil_ratio < 0.85:
                warnings.append("low_estimated_audio_snr")

            q_score = (
                0.4 * max(0.0, min(1.0, snr_db / 25.0))
                + 0.3 * max(0.0, 1.0 - clip_ratio * 10.0)
                + 0.3 * max(0.0, 1.0 - max(0.0, sil_ratio - 0.5) * 2.0)
            )
            out.append(
                AudioWindowQuality(
                    window_index=win.window_index,
                    valid_audio_duration_sec=round(dur, 4),
                    sample_rate=audio.original_sample_rate or audio.sample_rate,
                    channels=audio.original_channels or audio.channels,
                    rms_db=round(rms_db, 2),
                    peak_amplitude=round(peak, 4),
                    clipping_ratio=round(clip_ratio, 4),
                    silence_ratio=round(sil_ratio, 4),
                    snr_estimate_db=round(snr_db, 2),
                    quality_score=round(q_score, 4),
                    warnings=warnings,
                )
            )
        return out

    def extract_aasist_waveform(
        self, audio: DecodedAudio, window: TemporalWindow
    ) -> list[float]:
        """Extract exact 64,600-sample waveform slice aligned to a window (centered if shorter than 4.04s)."""
        if audio.sample_rate != self.expected_sample_rate:
            raise ValueError(
                f"Expected {self.expected_sample_rate} Hz audio for AASIST, got {audio.sample_rate} Hz."
            )
        if window.audio_start_sample is None or window.audio_end_sample is None:
            raise ValueError(f"Window {window.window_index} has no audio slice.")
        raw = audio.samples[window.audio_start_sample : window.audio_end_sample]
        return pad_waveform_aasist(raw, max_len=self.nb_samp)
