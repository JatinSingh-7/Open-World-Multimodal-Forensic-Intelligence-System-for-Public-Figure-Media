"""Generate deterministic SYNTHETIC smoke fixtures (never real deepfake benchmark data)."""

from __future__ import annotations

import argparse
import array
import json
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.schema import WindowFeatureRecord
from src.features.store import save_feature_records_jsonl


def create_synthetic_av_clip(
    output_path: str | Path,
    duration_sec: float = 4.0,
    fps: int = 4,
    width: int = 160,
    height: int = 120,
    splice_window: tuple[float, float] | None = None,
) -> Path:
    import av  # type: ignore

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    total_frames = int(round(duration_sec * fps))
    sr = 16000

    with av.open(str(out), mode="w", format="matroska") as container:
        vs = container.add_stream("mpeg4", rate=fps)
        vs.width = width
        vs.height = height
        vs.pix_fmt = "yuv420p"
        aus = container.add_stream("pcm_s16le", rate=sr)
        aus.layout = "mono"

        for i in range(total_frames):
            t = i / float(fps)
            spliced = bool(splice_window and splice_window[0] <= t <= splice_window[1])
            base_color = (200, 60, 60) if spliced else (45 + (i * 10) % 120, 120, 185)
            img = Image.new("RGB", (width, height), base_color)
            draw = ImageDraw.Draw(img)
            # Simple synthetic geometric pattern so blur/dHash metrics are non-trivial
            offset = (i * 8) % max(20, width - 40)
            draw.rectangle([offset, 20, offset + 32, height - 20], fill=(240, 240, 220) if not spliced else (10, 10, 10))
            draw.ellipse([width // 2 - 18, height // 2 - 18, width // 2 + 18, height // 2 + 18], outline=(255, 255, 255), width=2)
            vf = av.VideoFrame.from_image(img)
            vf.pts = i
            for pkt in vs.encode(vf):
                container.mux(pkt)
        for pkt in vs.encode():
            container.mux(pkt)

        # Generate deterministic sine tone audio (different frequency in splice window)
        total_samples = int(round(duration_sec * sr))
        step = 1600
        for s_idx in range(0, total_samples, step):
            chunk_len = min(step, total_samples - s_idx)
            arr = array.array("h")
            for k in range(chunk_len):
                t = (s_idx + k) / float(sr)
                spliced = bool(splice_window and splice_window[0] <= t <= splice_window[1])
                freq = 880.0 if spliced else 320.0
                val = 0.45 * math.sin(2.0 * math.pi * freq * t)
                arr.append(int(val * 32767.0))
            af = av.AudioFrame(format="s16", layout="mono", samples=chunk_len)
            af.sample_rate = sr
            af.pts = s_idx
            af.planes[0].update(arr.tobytes())
            for pkt in aus.encode(af):
                container.mux(pkt)
        for pkt in aus.encode():
            container.mux(pkt)
    return out


def create_synthetic_feature_splits(out_dir: str | Path, seed: int = 42) -> dict[str, str]:
    """Generate explicitly flagged SYNTHETIC feature JSONL splits for software smoke testing only."""
    rng = random.Random(seed)
    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    for split_name, n_videos in (("train", 40), ("val", 12), ("test", 16)):
        recs: list[WindowFeatureRecord] = []
        for vi in range(n_videos):
            label = 1 if (vi % 2 == 1) else 0
            sid = f"SYNTH_{split_name}_{vi:03d}"
            for wi in range(3):
                v_logit = (1.6 if label == 1 else -1.6) + rng.gauss(0.0, 0.9)
                v_prob = 1.0 / (1.0 + math.exp(-v_logit))
                a_logit = (1.4 if label == 1 else -1.4) + rng.gauss(0.0, 1.0)
                a_prob = 1.0 / (1.0 + math.exp(-a_logit))
                t_score = max(0.0, min(1.0, (0.72 if label == 1 else 0.25) + rng.gauss(0.0, 0.15)))
                ref_div = max(0.0, min(1.0, (0.65 if label == 1 else 0.15) + rng.gauss(0.0, 0.15)))
                recs.append(
                    WindowFeatureRecord(
                        sample_id=sid,
                        window_index=wi,
                        start_seconds=float(wi),
                        end_seconds=float(wi + 2),
                        visual_logit_diff=round(v_logit, 4),
                        visual_prob_mean=round(v_prob, 4),
                        visual_prob_max=round(min(1.0, v_prob + 0.05), 4),
                        visual_prob_median=round(v_prob, 4),
                        visual_prob_std=round(abs(rng.gauss(0.04, 0.02)), 4),
                        visual_prob_p90=round(min(1.0, v_prob + 0.04), 4),
                        visual_prob_trend=round(rng.gauss(0.0, 0.05), 4),
                        visual_valid_face_count=1.0,
                        audio_logit_diff=round(a_logit, 4),
                        audio_prob_spoof=round(a_prob, 4),
                        audio_valid_duration_sec=2.0,
                        temporal_proposal_score_max=round(t_score, 4),
                        temporal_proposal_overlap_ratio=0.8 if label == 1 else 0.1,
                        temporal_boundary_confidence=round(t_score, 4),
                        cross_modal_disagreement=round(abs(v_prob - a_prob), 4),
                        ref_match_score=round(0.85 + rng.gauss(0.0, 0.05), 4),
                        ref_match_coverage=round(0.9 if label == 0 else 0.55, 4),
                        ref_window_divergence=round(ref_div, 4),
                        q_visual_blur_score=round(max(0.2, min(1.0, 0.75 + rng.gauss(0.0, 0.1))), 4),
                        q_visual_face_visibility=0.95,
                        q_visual_tracking_conf=0.92,
                        q_visual_resolution_norm=0.85,
                        q_visual_overall=0.82,
                        q_audio_snr_db=round(18.0 + rng.gauss(0.0, 3.0), 2),
                        q_audio_clipping_ratio=0.0,
                        q_audio_silence_ratio=0.05,
                        q_audio_rms_db=-12.0,
                        q_audio_overall=0.85,
                        valid_visual=True,
                        valid_audio=True,
                        valid_temporal_av=True,
                        valid_reference=True,
                        is_synthetic_fixture=True,
                        label_window=label,
                        label_video=label,
                        label_visual=label,
                        label_audio=label,
                        label_av=label,
                    )
                )
        out_p = base / f"synthetic_{split_name}_features.jsonl"
        save_feature_records_jsonl(recs, out_p)
        paths[split_name] = str(out_p)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Create deterministic synthetic smoke fixtures.")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out = Path(args.out_dir)
    ref_clip = create_synthetic_av_clip(out / "synthetic_reference.mkv", duration_sec=4.0, splice_window=None)
    query_clip = create_synthetic_av_clip(out / "synthetic_query_spliced.mkv", duration_sec=4.0, splice_window=(2.0, 3.5))
    feat_paths = create_synthetic_feature_splits(out / "features")
    print(json.dumps({"reference_clip": str(ref_clip), "query_clip": str(query_clip), "features": feat_paths}, indent=2))


if __name__ == "__main__":
    main()
