"""Media decoding, timestamp windowing, and visual/audio preprocessing."""

from src.preprocessing.audio import (
    AASIST_OFFICIAL_NB_SAMP,
    AASIST_OFFICIAL_SAMPLE_RATE,
    AudioPreprocessor,
    AudioWindowQuality,
    pad_waveform_aasist,
)
from src.preprocessing.media import (
    DecodedAudio,
    DecodedFrame,
    MediaProbeResult,
    TrackInfo,
    decode_media_streams,
    probe_media,
)
from src.preprocessing.visual import FaceDetection, IoUFaceTracker, VisualPreprocessor, VisualWindowQuality
from src.preprocessing.windows import TemporalWindow, build_temporal_windows

__all__ = [
    "AASIST_OFFICIAL_NB_SAMP",
    "AASIST_OFFICIAL_SAMPLE_RATE",
    "AudioPreprocessor",
    "AudioWindowQuality",
    "DecodedAudio",
    "DecodedFrame",
    "FaceDetection",
    "IoUFaceTracker",
    "MediaProbeResult",
    "TemporalWindow",
    "TrackInfo",
    "VisualPreprocessor",
    "VisualWindowQuality",
    "build_temporal_windows",
    "decode_media_streams",
    "pad_waveform_aasist",
    "probe_media",
]
