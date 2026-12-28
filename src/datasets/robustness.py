"""Label-preserving robustness transforms using PyAV and Pillow."""

from __future__ import annotations

import array
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter

try:
    import av  # type: ignore
except ImportError:  # pragma: no cover
    av = None


@dataclass
class RobustnessProfile:
    name: str
    video_bitrate: int | None = None
    scale_factor: float = 1.0
    crop_ratio: float = 1.0
    gaussian_blur_radius: float = 0.0
    pixel_noise_std: float = 0.0
    target_fps: float | None = None
    audio_gain_db: float = 0.0
    audio_noise_std: float = 0.0


def apply_image_transform(img: Image.Image, profile: RobustnessProfile, seed: int = 42) -> Image.Image:
    out = img.convert("RGB")
    w, h = out.size
    if 0.1 < profile.crop_ratio < 1.0:
        cw = max(8, int(w * profile.crop_ratio))
        ch = max(8, int(h * profile.crop_ratio))
        x0 = (w - cw) // 2
        y0 = (h - ch) // 2
        out = out.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.Resampling.BILINEAR)
    if 0.1 < profile.scale_factor < 1.0:
        sw = max(16, int(w * profile.scale_factor))
        sh = max(16, int(h * profile.scale_factor))
        out = out.resize((sw, sh), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)
    if profile.gaussian_blur_radius > 0.0:
        out = out.filter(ImageFilter.GaussianBlur(radius=profile.gaussian_blur_radius))
    if profile.pixel_noise_std > 0.0:
        rng = random.Random(seed)
        raw = bytearray(out.tobytes())
        std = profile.pixel_noise_std
        for i in range(len(raw)):
            nv = int(round(raw[i] + rng.gauss(0.0, std)))
            raw[i] = 0 if nv < 0 else (255 if nv > 255 else nv)
        out = Image.frombytes("RGB", out.size, bytes(raw))
    return out


def apply_audio_transform(samples: list[float], profile: RobustnessProfile, seed: int = 42) -> list[float]:
    gain = 10.0 ** (profile.audio_gain_db / 20.0)
    rng = random.Random(seed)
    out: list[float] = []
    for s in samples:
        v = s * gain
        if profile.audio_noise_std > 0.0:
            v += rng.gauss(0.0, profile.audio_noise_std)
        out.append(-1.0 if v < -1.0 else (1.0 if v > 1.0 else v))
    return out


class RobustnessTransformSuite:
    """Applies realistic social-media compression/degradation transforms for robustness evaluation."""

    DEFAULT_PROFILES = {
        "social_light": RobustnessProfile(
            name="social_light", video_bitrate=1_500_000, scale_factor=0.75, gaussian_blur_radius=0.5
        ),
        "social_heavy": RobustnessProfile(
            name="social_heavy",
            video_bitrate=450_000,
            scale_factor=0.5,
            gaussian_blur_radius=1.2,
            pixel_noise_std=6.0,
            audio_noise_std=0.015,
            audio_gain_db=-3.0,
        ),
        "low_fps": RobustnessProfile(name="low_fps", target_fps=10.0),
    }

    def transform_video_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        profile: RobustnessProfile,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Re-encode video/audio into a Matroska container with applied degradation profile."""
        if av is None:
            raise RuntimeError("PyAV (`av`) is required for robustness video transforms.")
        inp = Path(input_path).resolve()
        out = Path(output_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)

        v_written = 0
        a_written = 0
        with av.open(str(inp), mode="r") as src, av.open(str(out), mode="w", format="matroska") as dst:
            v_out = None
            a_out = None
            target_fps = 12.0
            if src.streams.video:
                sv = src.streams.video[0]
                src_fps = float(sv.average_rate) if sv.average_rate else 12.0
                target_fps = float(profile.target_fps or src_fps)
                w = sv.codec_context.width
                h = sv.codec_context.height
                v_out = dst.add_stream("mpeg4", rate=max(1, int(round(target_fps))))
                v_out.width = w
                v_out.height = h
                v_out.pix_fmt = "yuv420p"
                if profile.video_bitrate:
                    v_out.bit_rate = profile.video_bitrate
            if src.streams.audio:
                a_out = dst.add_stream("pcm_s16le", rate=16000)
                a_out.layout = "mono"

            if v_out is not None:
                min_dt = 1.0 / max(1.0, target_fps)
                next_t = 0.0
                v_tb = float(src.streams.video[0].time_base or 0.0)
                for idx, frame in enumerate(src.decode(video=0)):
                    t = float(frame.pts) * v_tb if (frame.pts is not None and v_tb > 0.0) else idx / target_fps
                    if t + 1e-6 < next_t:
                        continue
                    transformed = apply_image_transform(frame.to_image(), profile, seed=seed + idx)
                    vf = av.VideoFrame.from_image(transformed)
                    vf.pts = v_written
                    for pkt in v_out.encode(vf):
                        dst.mux(pkt)
                    v_written += 1
                    next_t = t + min_dt
                for pkt in v_out.encode():
                    dst.mux(pkt)

            if a_out is not None:
                resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
                buf = array.array("h")
                with av.open(str(inp), mode="r") as src_a:
                    for af in src_a.decode(audio=0):
                        rlist = resampler.resample(af)
                        if not isinstance(rlist, list):
                            rlist = [rlist] if rlist is not None else []
                        for rf in rlist:
                            chunk = array.array("h")
                            chunk.frombytes(bytes(rf.planes[0])[: int(rf.samples) * 2])
                            buf.extend(chunk)
                floats = [s / 32768.0 for s in buf]
                t_floats = apply_audio_transform(floats, profile, seed=seed)
                int_samples = [int(max(-32768, min(32767, round(x * 32767.0)))) for x in t_floats]
                step = 1600
                pts = 0
                for i in range(0, len(int_samples), step):
                    seg = int_samples[i : i + step]
                    if not seg:
                        continue
                    af_out = av.AudioFrame(format="s16", layout="mono", samples=len(seg))
                    af_out.sample_rate = 16000
                    af_out.pts = pts
                    arr_seg = array.array("h", seg)
                    af_out.planes[0].update(arr_seg.tobytes())
                    for pkt in a_out.encode(af_out):
                        dst.mux(pkt)
                    pts += len(seg)
                    a_written += len(seg)
                for pkt in a_out.encode():
                    dst.mux(pkt)

        return {
            "profile": profile.name,
            "input_path": str(inp),
            "output_path": str(out),
            "video_frames_written": v_written,
            "audio_samples_written": a_written,
            "seed": seed,
        }
