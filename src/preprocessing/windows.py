"""Timestamp-aligned sliding temporal windows (never aligned by raw array index)."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.preprocessing.media import DecodedAudio, DecodedFrame


@dataclass
class TemporalWindow:
    window_index: int
    start_seconds: float
    end_seconds: float
    frame_indices: list[int] = field(default_factory=list)
    frame_timestamps: list[float] = field(default_factory=list)
    audio_start_sample: int | None = None
    audio_end_sample: int | None = None
    has_video: bool = False
    has_audio: bool = False


def build_temporal_windows(
    duration_seconds: float,
    frames: list[DecodedFrame],
    audio: DecodedAudio | None,
    window_sec: float = 2.0,
    stride_sec: float = 1.0,
    max_frames_per_window: int = 8,
) -> list[TemporalWindow]:
    """Partition original media timeline into overlapping windows aligned by PTS timestamps."""
    if window_sec <= 0 or stride_sec <= 0:
        raise ValueError("window_sec and stride_sec must be strictly positive.")

    inferred_dur = duration_seconds
    if frames:
        inferred_dur = max(inferred_dur, max(f.pts_seconds for f in frames))
    if audio is not None:
        inferred_dur = max(inferred_dur, audio.start_seconds + audio.duration_seconds)

    # Image-only or zero-duration media gets a single window [0.0, 0.0]
    if inferred_dur <= 0.0:
        return [
            TemporalWindow(
                window_index=0,
                start_seconds=0.0,
                end_seconds=0.0,
                frame_indices=[f.frame_index for f in frames[:max_frames_per_window]],
                frame_timestamps=[f.pts_seconds for f in frames[:max_frames_per_window]],
                audio_start_sample=None,
                audio_end_sample=None,
                has_video=bool(frames),
                has_audio=False,
            )
        ]

    starts: list[float] = []
    t = 0.0
    if inferred_dur <= window_sec:
        starts.append(0.0)
    else:
        while t + window_sec < inferred_dur - 1e-6:
            starts.append(round(t, 6))
            t += stride_sec
        last_start = round(max(0.0, inferred_dur - window_sec), 6)
        if not starts or abs(starts[-1] - last_start) > 1e-4:
            starts.append(last_start)

    windows: list[TemporalWindow] = []
    for idx, start in enumerate(starts):
        end = round(min(inferred_dur, start + window_sec) if inferred_dur <= window_sec else start + window_sec, 6)
        matched_frames = [
            f for f in frames if start - 1e-6 <= f.pts_seconds <= end + 1e-6
        ]
        if len(matched_frames) > max_frames_per_window:
            step = len(matched_frames) / float(max_frames_per_window)
            matched_frames = [matched_frames[int(i * step)] for i in range(max_frames_per_window)]

        a_start: int | None = None
        a_end: int | None = None
        has_audio = False
        if audio is not None and audio.samples:
            rel_start = max(0.0, start - audio.start_seconds)
            rel_end = max(0.0, end - audio.start_seconds)
            s_idx = int(round(rel_start * audio.sample_rate))
            e_idx = int(round(rel_end * audio.sample_rate))
            s_idx = max(0, min(s_idx, len(audio.samples)))
            e_idx = max(s_idx, min(e_idx, len(audio.samples)))
            if e_idx > s_idx:
                a_start = s_idx
                a_end = e_idx
                has_audio = True

        windows.append(
            TemporalWindow(
                window_index=idx,
                start_seconds=start,
                end_seconds=end,
                frame_indices=[f.frame_index for f in matched_frames],
                frame_timestamps=[f.pts_seconds for f in matched_frames],
                audio_start_sample=a_start,
                audio_end_sample=a_end,
                has_video=bool(matched_frames),
                has_audio=has_audio,
            )
        )
    return windows
