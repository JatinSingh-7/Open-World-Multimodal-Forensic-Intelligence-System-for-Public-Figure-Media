"""Timestamp-preserving media decoding via PyAV (numpy-free) with optional ffprobe enrichment."""

from __future__ import annotations

import array
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

try:
    import av  # type: ignore
except ImportError:  # pragma: no cover
    av = None


@dataclass
class TrackInfo:
    index: int
    stream_type: str
    codec: str | None
    duration_seconds: float | None
    bitrate: int | None
    sample_rate: int | None = None
    channels: int | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    rotation_degrees: int = 0
    is_vfr: bool = False


@dataclass
class MediaProbeResult:
    path: str
    format_name: str
    duration_seconds: float | None
    bitrate: int | None
    video_tracks: list[TrackInfo] = field(default_factory=list)
    audio_tracks: list[TrackInfo] = field(default_factory=list)
    ffprobe_metadata: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class DecodedFrame:
    frame_index: int
    pts_seconds: float
    image: Image.Image
    width: int
    height: int


@dataclass
class DecodedAudio:
    sample_rate: int
    channels: int
    duration_seconds: float
    start_seconds: float
    samples: list[float]  # Mono float samples in [-1.0, 1.0]
    codec: str | None = None
    bitrate: int | None = None
    original_sample_rate: int | None = None
    original_channels: int | None = None


def _extract_rotation(stream: Any) -> int:
    try:
        meta_rot = stream.metadata.get("rotate") if getattr(stream, "metadata", None) else None
        if meta_rot is not None:
            return int(float(meta_rot)) % 360
    except (TypeError, ValueError):
        pass
    for sd in getattr(stream, "side_data", None) or []:
        rot = getattr(sd, "rotation", None)
        if rot is not None:
            try:
                return int(round(float(rot))) % 360
            except (TypeError, ValueError):
                continue
    return 0


def _apply_rotation(img: Image.Image, rotation_degrees: int) -> Image.Image:
    rot = rotation_degrees % 360
    if rot == 90:
        return img.transpose(Image.Transpose.ROTATE_270)
    if rot == 180:
        return img.transpose(Image.Transpose.ROTATE_180)
    if rot == 270:
        return img.transpose(Image.Transpose.ROTATE_90)
    return img


def _run_ffprobe_optional(path: Path) -> dict[str, Any] | None:
    if shutil.which("ffprobe") is None:
        return None
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return dict(json.loads(res.stdout))
    except Exception:
        return None
    return None


def probe_media(file_path: str | Path, is_image: bool = False) -> MediaProbeResult:
    path = Path(file_path).resolve()
    if is_image:
        with Image.open(path) as img:
            w, h = img.size
            fmt = (img.format or path.suffix.lstrip(".")).lower()
        return MediaProbeResult(
            path=str(path),
            format_name=fmt,
            duration_seconds=0.0,
            bitrate=None,
            video_tracks=[
                TrackInfo(
                    index=0,
                    stream_type="video",
                    codec=fmt,
                    duration_seconds=0.0,
                    bitrate=None,
                    width=w,
                    height=h,
                    fps=None,
                )
            ],
            audio_tracks=[],
            ffprobe_metadata=_run_ffprobe_optional(path),
        )

    if av is None:
        raise RuntimeError("PyAV (`av`) is required for media probing.")

    warnings: list[str] = []
    video_tracks: list[TrackInfo] = []
    audio_tracks: list[TrackInfo] = []
    with av.open(str(path), mode="r") as container:
        fmt_name = str(container.format.name or path.suffix.lstrip("."))
        duration = (
            round(float(container.duration) / float(av.time_base), 6)
            if container.duration is not None and container.duration > 0
            else None
        )
        container_bitrate = int(container.bit_rate) if container.bit_rate else None
        for idx, stream in enumerate(container.streams):
            s_dur = (
                round(float(stream.duration * stream.time_base), 6)
                if stream.duration is not None and stream.time_base is not None
                else duration
            )
            s_br = int(stream.bit_rate) if getattr(stream, "bit_rate", None) else None
            if stream.type == "video":
                avg_fps = float(stream.average_rate) if stream.average_rate else None
                base_fps = float(stream.base_rate) if getattr(stream, "base_rate", None) else None
                is_vfr = bool(avg_fps and base_fps and abs(avg_fps - base_fps) > 0.25)
                if is_vfr:
                    warnings.append(f"video_track_{idx}_variable_frame_rate_detected")
                rot = _extract_rotation(stream)
                if rot:
                    warnings.append(f"video_track_{idx}_rotation_{rot}_degrees")
                video_tracks.append(
                    TrackInfo(
                        index=idx,
                        stream_type="video",
                        codec=getattr(stream.codec_context, "name", None),
                        duration_seconds=s_dur,
                        bitrate=s_br,
                        width=int(getattr(stream.codec_context, "width", 0) or 0) or None,
                        height=int(getattr(stream.codec_context, "height", 0) or 0) or None,
                        fps=round(avg_fps, 4) if avg_fps else None,
                        rotation_degrees=rot,
                        is_vfr=is_vfr,
                    )
                )
            elif stream.type == "audio":
                channels = getattr(stream.codec_context, "channels", None)
                if channels is None and getattr(stream.codec_context, "layout", None) is not None:
                    channels = getattr(stream.codec_context.layout, "nb_channels", None)
                audio_tracks.append(
                    TrackInfo(
                        index=idx,
                        stream_type="audio",
                        codec=getattr(stream.codec_context, "name", None),
                        duration_seconds=s_dur,
                        bitrate=s_br,
                        sample_rate=int(getattr(stream.codec_context, "rate", 0) or 0) or None,
                        channels=int(channels) if channels is not None else None,
                    )
                )

    if len(audio_tracks) > 1:
        warnings.append(f"multiple_audio_tracks_detected:{len(audio_tracks)}")

    return MediaProbeResult(
        path=str(path),
        format_name=fmt_name,
        duration_seconds=duration,
        bitrate=container_bitrate,
        video_tracks=video_tracks,
        audio_tracks=audio_tracks,
        ffprobe_metadata=_run_ffprobe_optional(path),
        warnings=warnings,
    )


def decode_media_streams(
    file_path: str | Path,
    is_image: bool = False,
    sample_fps: float = 2.0,
    target_audio_sr: int = 16000,
    audio_track_index: int = 0,
    max_frames: int = 1200,
) -> tuple[MediaProbeResult, list[DecodedFrame], DecodedAudio | None, list[str]]:
    """Decode video frames and mono audio while strictly preserving presentation timestamps."""
    path = Path(file_path).resolve()
    probe = probe_media(path, is_image=is_image)
    warnings = list(probe.warnings)

    if is_image:
        with Image.open(path) as img:
            rgb = img.convert("RGB").copy()
        frame = DecodedFrame(
            frame_index=0,
            pts_seconds=0.0,
            image=rgb,
            width=rgb.width,
            height=rgb.height,
        )
        return probe, [frame], None, warnings

    if av is None:
        raise RuntimeError("PyAV (`av`) is required for media decoding.")

    frames: list[DecodedFrame] = []
    min_interval = 1.0 / max(sample_fps, 0.1)
    next_keep_pts: float | None = None
    frame_idx = 0
    dropped_frames = 0

    if probe.video_tracks:
        rotation = probe.video_tracks[0].rotation_degrees
        try:
            with av.open(str(path), mode="r") as container:
                vstream = container.streams.video[0]
                v_tb = float(vstream.time_base) if vstream.time_base else 0.0
                avg_fps = probe.video_tracks[0].fps or 25.0
                for raw_frame in container.decode(vstream):
                    if len(frames) >= max_frames:
                        warnings.append(f"video_frame_cap_reached:{max_frames}")
                        break
                    if raw_frame.pts is not None and v_tb > 0.0:
                        pts_sec = float(raw_frame.pts) * v_tb
                    else:
                        pts_sec = frame_idx / avg_fps
                    if next_keep_pts is None or pts_sec + 1e-6 >= next_keep_pts:
                        try:
                            pil_img = raw_frame.to_image().convert("RGB")
                            if rotation:
                                pil_img = _apply_rotation(pil_img, rotation)
                            frames.append(
                                DecodedFrame(
                                    frame_index=frame_idx,
                                    pts_seconds=round(pts_sec, 6),
                                    image=pil_img,
                                    width=pil_img.width,
                                    height=pil_img.height,
                                )
                            )
                            next_keep_pts = pts_sec + min_interval
                        except Exception:
                            dropped_frames += 1
                    frame_idx += 1
        except Exception as exc:
            warnings.append(f"video_decode_error:{type(exc).__name__}:{exc}")

    if dropped_frames > 0:
        warnings.append(f"video_frames_dropped:{dropped_frames}")

    decoded_audio: DecodedAudio | None = None
    if probe.audio_tracks:
        if audio_track_index >= len(probe.audio_tracks):
            warnings.append(
                f"requested_audio_track_out_of_range:{audio_track_index};falling_back_to_0"
            )
            audio_track_index = 0
        chosen_track = probe.audio_tracks[audio_track_index]
        samples_arr = array.array("h")
        start_pts: float | None = None
        try:
            with av.open(str(path), mode="r") as container:
                astream = container.streams.audio[audio_track_index]
                a_tb = float(astream.time_base) if astream.time_base else 0.0
                resampler = av.AudioResampler(format="s16", layout="mono", rate=target_audio_sr)
                for raw_af in container.decode(astream):
                    if start_pts is None:
                        if raw_af.pts is not None and a_tb > 0.0:
                            start_pts = float(raw_af.pts) * a_tb
                        else:
                            start_pts = 0.0
                    resampled_list = resampler.resample(raw_af)
                    if not isinstance(resampled_list, list):
                        resampled_list = [resampled_list] if resampled_list is not None else []
                    for r_frame in resampled_list:
                        n_samples = int(r_frame.samples)
                        raw_bytes = bytes(r_frame.planes[0])[: n_samples * 2]
                        chunk = array.array("h")
                        chunk.frombytes(raw_bytes)
                        samples_arr.extend(chunk)
                # Flush resampler tail
                flushed = resampler.resample(None)
                if not isinstance(flushed, list):
                    flushed = [flushed] if flushed is not None else []
                for r_frame in flushed:
                    n_samples = int(r_frame.samples)
                    raw_bytes = bytes(r_frame.planes[0])[: n_samples * 2]
                    chunk = array.array("h")
                    chunk.frombytes(raw_bytes)
                    samples_arr.extend(chunk)
            float_samples = [s / 32768.0 for s in samples_arr]
            a_dur = len(float_samples) / float(target_audio_sr)
            decoded_audio = DecodedAudio(
                sample_rate=target_audio_sr,
                channels=1,
                duration_seconds=round(a_dur, 6),
                start_seconds=round(start_pts or 0.0, 6),
                samples=float_samples,
                codec=chosen_track.codec,
                bitrate=chosen_track.bitrate,
                original_sample_rate=chosen_track.sample_rate,
                original_channels=chosen_track.channels,
            )
        except Exception as exc:
            warnings.append(f"audio_decode_error:{type(exc).__name__}:{exc}")
            decoded_audio = None
    else:
        warnings.append("no_audio_stream_present")

    return probe, frames, decoded_audio, warnings
