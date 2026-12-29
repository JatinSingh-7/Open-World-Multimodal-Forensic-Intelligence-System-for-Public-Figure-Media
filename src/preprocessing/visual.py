"""Visual preprocessing, quality metrics, pluggable face detection, and IoU face tracking."""

from __future__ import annotations

import math
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any

from PIL import Image, ImageFilter, ImageStat

from src.preprocessing.media import DecodedFrame
from src.preprocessing.windows import TemporalWindow


@dataclass
class FaceDetection:
    frame_index: int
    pts_seconds: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    track_id: int | None = None
    landmarks: list[tuple[float, float]] | None = None
    is_full_frame_fallback: bool = False


@dataclass
class VisualWindowQuality:
    window_index: int
    sampled_frame_count: int
    detected_face_count: int
    valid_face_crop_count: int
    tracking_confidence: float | None
    face_visibility_ratio: float | None
    blur_score: float | None  # Higher = sharper (0..1 normalized edge energy)
    brightness_mean: float | None
    contrast_std: float | None
    quality_score: float | None  # Aggregate 0..1 heuristic quality indicator
    resolution: tuple[int, int] | None
    warnings: list[str] = field(default_factory=list)


def _compute_image_metrics(image: Image.Image) -> tuple[float, float, float]:
    """Compute blur sharpness proxy, brightness, and contrast using Pillow only."""
    gray = image.convert("L")
    stat = ImageStat.Stat(gray)
    brightness = float(stat.mean[0]) / 255.0
    contrast = float(stat.stddev[0]) / 128.0
    # Resize for deterministic fast edge energy estimate
    small = gray.resize((128, 128), Image.Resampling.BILINEAR)
    edges = small.filter(ImageFilter.FIND_EDGES)
    edge_var = float(ImageStat.Stat(edges).var[0])
    # Map edge variance smoothly to (0, 1)
    blur_sharpness = 1.0 - math.exp(-edge_var / 600.0)
    return round(blur_sharpness, 4), round(brightness, 4), round(min(1.0, contrast), 4)


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class IoUFaceTracker:
    """Lightweight deterministic IoU tracker assigning stable track IDs without identity claims."""

    def __init__(self, iou_threshold: float = 0.3) -> None:
        self.iou_threshold = iou_threshold
        self._next_id = 1
        self._last_boxes: dict[int, tuple[float, float, float, float]] = {}

    def assign(self, detections: list[FaceDetection]) -> list[FaceDetection]:
        used_tracks: set[int] = set()
        for det in detections:
            best_id: int | None = None
            best_iou = self.iou_threshold
            for tid, prev_box in self._last_boxes.items():
                if tid in used_tracks:
                    continue
                score = _bbox_iou(prev_box, det.bbox)
                if score >= best_iou:
                    best_iou = score
                    best_id = tid
            if best_id is None:
                best_id = self._next_id
                self._next_id += 1
            det.track_id = best_id
            used_tracks.add(best_id)
            self._last_boxes[best_id] = det.bbox
        return detections


class VisualPreprocessor:
    """Extracts visual quality indicators and optional RetinaFace-aligned crops (scale=1.3)."""

    def __init__(self, face_scale: float = 1.3, face_threshold: float = 0.5) -> None:
        self.face_scale = face_scale
        self.face_threshold = face_threshold
        self._detector: Any | None = None
        self._detector_checked = False

    def _try_load_face_detector(self) -> Any | None:
        if self._detector_checked:
            return self._detector
        self._detector_checked = True
        repo = os.getenv("GEND_REPO_PATH", "")
        weights = os.getenv("FACE_DETECTOR_PATH", "artifacts/checkpoints/det_10g.onnx")
        if not repo or not os.path.isfile(weights):
            return None
        try:
            import numpy as np

            from src.detectors.gend_bridge import load_gend_file

            module = load_gend_file(Path(repo), "src/retinaface.py", "src.retinaface")
            model = module.RetinaFace(weights, providers=["CPUExecutionProvider"])
            model.prepare(ctx_id=0, nms_thresh=0.4, input_size=(640, 640), det_thresh=self.face_threshold)
        except (ImportError, OSError):
            return None

        def detect(image: Any, threshold: float) -> list[tuple[Any, float, Any]]:
            boxes, points = model.detect(np.asarray(image.convert("RGB"))[:, :, ::-1].copy())
            return [(b[:4], float(b[4]), points[k].tolist()) for k, b in enumerate(boxes)]

        self._detector = detect
        return self._detector

    def detect_and_track(
        self, frames: list[DecodedFrame], target_track_id: int | None = None
    ) -> tuple[dict[int, list[FaceDetection]], list[str]]:
        """Detect faces per frame; fall back to full-frame context with explicit warning."""
        warnings: list[str] = []
        detector = self._try_load_face_detector()
        tracker = IoUFaceTracker()
        by_frame: dict[int, list[FaceDetection]] = {}

        if detector is None:
            warnings.append("face_detector_unavailable_using_full_frame_context")
            for f in frames:
                by_frame[f.frame_index] = [
                    FaceDetection(
                        frame_index=f.frame_index,
                        pts_seconds=f.pts_seconds,
                        bbox=(0.0, 0.0, float(f.width), float(f.height)),
                        confidence=0.0,
                        track_id=None,
                        is_full_frame_fallback=True,
                    )
                ]
            return by_frame, warnings

        for f in frames:
            dets: list[FaceDetection] = []
            # Hook for real RetinaFace detector injected in GenD GPU env
            raw = detector(f.image, self.face_threshold)
            for bbox, conf, lms in raw:
                dets.append(
                    FaceDetection(
                        frame_index=f.frame_index,
                        pts_seconds=f.pts_seconds,
                        bbox=tuple(float(v) for v in bbox[:4]),  # type: ignore[arg-type]
                        confidence=float(conf),
                        landmarks=lms,
                    )
                )
            dets = tracker.assign(dets)
            if target_track_id is not None:
                dets = [d for d in dets if d.track_id == target_track_id]
            by_frame[f.frame_index] = dets
        return by_frame, warnings

    def compute_window_quality(
        self,
        windows: list[TemporalWindow],
        frames: list[DecodedFrame],
        detections_by_frame: dict[int, list[FaceDetection]],
    ) -> list[VisualWindowQuality]:
        frame_map = {f.frame_index: f for f in frames}
        out: list[VisualWindowQuality] = []
        for win in windows:
            win_frames = [frame_map[idx] for idx in win.frame_indices if idx in frame_map]
            if not win_frames:
                out.append(
                    VisualWindowQuality(
                        window_index=win.window_index,
                        sampled_frame_count=0,
                        detected_face_count=0,
                        valid_face_crop_count=0,
                        tracking_confidence=None,
                        face_visibility_ratio=None,
                        blur_score=None,
                        brightness_mean=None,
                        contrast_std=None,
                        quality_score=None,
                        resolution=None,
                        warnings=["no_video_frames_in_window"],
                    )
                )
                continue

            blurs: list[float] = []
            brights: list[float] = []
            contrs: list[float] = []
            detected_faces = 0
            valid_crops = 0
            confs: list[float] = []
            win_warnings: list[str] = []
            fallback_only = True

            for f in win_frames:
                b, br, c = _compute_image_metrics(f.image)
                blurs.append(b)
                brights.append(br)
                contrs.append(c)
                dets = detections_by_frame.get(f.frame_index, [])
                real_dets = [d for d in dets if not d.is_full_frame_fallback]
                if real_dets:
                    fallback_only = False
                    detected_faces += len(real_dets)
                    for d in real_dets:
                        confs.append(d.confidence)
                        bw = max(0.0, d.bbox[2] - d.bbox[0])
                        bh = max(0.0, d.bbox[3] - d.bbox[1])
                        if bw >= 32 and bh >= 32 and d.confidence >= self.face_threshold:
                            valid_crops += 1

            mean_blur = sum(blurs) / len(blurs)
            mean_bright = sum(brights) / len(brights)
            mean_contr = sum(contrs) / len(contrs)
            w, h = win_frames[0].width, win_frames[0].height
            res_factor = min(1.0, math.sqrt((w * h) / float(224 * 224)))
            exposure_factor = max(0.1, 1.0 - abs(mean_bright - 0.5) * 1.5)
            q_score = round(0.45 * mean_blur + 0.30 * res_factor + 0.25 * exposure_factor, 4)

            if mean_blur < 0.25:
                win_warnings.append("low_visual_sharpness_or_heavy_blur")
            if w < 160 or h < 160:
                win_warnings.append("low_video_resolution")
            if fallback_only:
                win_warnings.append("face_crops_unavailable_full_frame_context_only")

            out.append(
                VisualWindowQuality(
                    window_index=win.window_index,
                    sampled_frame_count=len(win_frames),
                    detected_face_count=detected_faces,
                    valid_face_crop_count=valid_crops,
                    tracking_confidence=round(sum(confs) / len(confs), 4) if confs else None,
                    face_visibility_ratio=(
                        round(min(1.0, valid_crops / float(len(win_frames))), 4)
                        if not fallback_only
                        else None
                    ),
                    blur_score=round(mean_blur, 4),
                    brightness_mean=round(mean_bright, 4),
                    contrast_std=round(mean_contr, 4),
                    quality_score=q_score,
                    resolution=(w, h),
                    warnings=win_warnings,
                )
            )
        return out
