"""Extract per-window specialist features from a manifest JSONL into cached feature JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.manifest import read_manifest_jsonl
from src.detectors.audio.aasist_adapter import AASISTAdapter
from src.detectors.temporal.batfd_adapter import BATFDPlusAdapter
from src.detectors.visual.gend_adapter import GenDAdapter
from src.features.builder import build_window_features
from src.features.store import save_feature_records_jsonl
from src.preprocessing.audio import AudioPreprocessor
from src.preprocessing.media import decode_media_streams
from src.preprocessing.visual import VisualPreprocessor
from src.preprocessing.windows import build_temporal_windows
from src.provenance.c2pa_inspector import C2PAInspector


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract cached expert features from manifest.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample-fps", type=float, default=2.0)
    args = parser.parse_args()

    manifest = read_manifest_jsonl(args.manifest)
    v_adapter = GenDAdapter()
    a_adapter = AASISTAdapter()
    t_adapter = BATFDPlusAdapter()
    v_prep = VisualPreprocessor()
    a_prep = AudioPreprocessor()
    prov_insp = C2PAInspector()

    all_feats = []
    for rec in manifest:
        media = rec.media_path or rec.video_path or rec.audio_path
        if not media or not Path(media).exists():
            continue
        is_img = Path(media).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        probe, frames, audio, _ = decode_media_streams(media, is_image=is_img, sample_fps=args.sample_fps)
        dur = float(rec.duration_sec or probe.duration_seconds or 0.0)
        wins = build_temporal_windows(dur, frames, audio)
        dets, _ = v_prep.detect_and_track(frames)
        vq = v_prep.compute_window_quality(wins, frames, dets)
        aq = a_prep.compute_window_quality(wins, audio)
        prov = prov_insp.inspect(media)
        vo = v_adapter.infer(frames=frames, windows=wins, detections_by_frame=dets, sha256=rec.sha256 or "")
        ao = a_adapter.infer(audio=audio, windows=wins)
        fps = probe.video_tracks[0].fps if (probe.video_tracks and probe.video_tracks[0].fps) else 25.0
        to = t_adapter.infer(media_path=media, fps=fps, duration_seconds=dur)
        feats = build_window_features(rec.sample_id, wins, vq, aq, vo, ao, to, None, prov)
        for f in feats:
            f.label_video = rec.label_video
            f.label_visual = rec.label_visual
            f.label_audio = rec.label_audio
            f.label_av = rec.label_av
            if rec.segments:
                hit = any(min(f.end_seconds, s[1]) > max(f.start_seconds, s[0]) for s in rec.segments)
                f.label_window = int(hit)
            else:
                # A fake clip without timestamps does not say which windows are fake.
                f.label_window = 0 if rec.label_video == 0 else None
            all_feats.append(f)

    save_feature_records_jsonl(all_feats, args.output)
    print(json.dumps({"samples_in_manifest": len(manifest), "feature_windows_saved": len(all_feats), "output": args.output}, indent=2))


if __name__ == "__main__":
    main()
