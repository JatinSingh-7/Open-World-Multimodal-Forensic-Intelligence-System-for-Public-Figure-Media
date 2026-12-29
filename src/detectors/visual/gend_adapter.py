"""Visual expert adapter wrapping official yermandy/GenD (GenD_PE_L / GenD_CLIP_L_14).

Verified official class mapping (`yermandy/GenD/app/run.py`):
  index 0 -> "real"
  index 1 -> "fake"  (p_fake = softmax(logits, dim=-1)[1])

Verified official PerceptionEncoder preprocessing (`yermandy/GenD/src/hf/modeling_gend.py`):
  timm backbone `vit_pe_core_large_patch14_336` with input_size overridden to (3, 224, 224)
  and timm.data.create_transform(**data_config, is_training=False).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from src.detectors.gend_bridge import load_gend_file
from src.detectors.base import (
    BaseExpertAdapter,
    ExpertOutput,
    ExpertStatus,
    SegmentEvidence,
    compute_stats,
    softmax_probs,
)
from src.preprocessing.media import DecodedFrame
from src.preprocessing.visual import FaceDetection
from src.preprocessing.windows import TemporalWindow

GEND_CLASS_MAPPING = {"0": "real", "1": "fake"}
GEND_FAKE_INDEX = 1
GEND_PREPROC_VERSION = "gend_official_pe_224_scale1.3_v1"


def convert_gend_logits_to_risk(logits: list[float]) -> float:
    """Convert raw 2-class GenD logits [real, fake] to fake probability using verified index 1."""
    if len(logits) != 2:
        raise ValueError(f"Expected 2 GenD logits [real, fake], got length {len(logits)}.")
    probs = softmax_probs(logits)
    return float(probs[GEND_FAKE_INDEX])


def crop_face_with_scale(frame_img: Any, det: FaceDetection, scale: float = 1.3) -> Any:
    """Crop padded square face box around detected bbox matching GenD scale=1.3 convention."""
    x1, y1, x2, y2 = det.bbox
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    side = max(w, h) * scale
    img_w, img_h = frame_img.size
    left = max(0, int(round(cx - 0.5 * side)))
    top = max(0, int(round(cy - 0.5 * side)))
    right = min(img_w, int(round(cx + 0.5 * side)))
    bottom = min(img_h, int(round(cy + 0.5 * side)))
    if right <= left or bottom <= top:
        return frame_img
    return frame_img.crop((left, top, right, bottom))


class GenDAdapter(BaseExpertAdapter):
    """Non-destructive wrapper around official yermandy/GenD Hugging Face models."""

    expert_name = "gend_pe"
    modality = "visual"

    def __init__(
        self,
        checkpoint_id: str | None = None,
        repo_path: str | Path | None = None,
        batch_size: int = 2,
        face_scale: float = 1.3,
        device: str = "auto",
        cache_dir: str | Path | None = None,
    ) -> None:
        self.checkpoint_id = checkpoint_id or os.getenv("GEND_CHECKPOINT_ID", "yermandy/GenD_PE_L")
        rp = repo_path or os.getenv("GEND_REPO_PATH", "")
        self.repo_path = Path(rp) if rp else None
        self.batch_size = max(1, int(batch_size))
        self.face_scale = float(face_scale)
        self.requested_device = device
        cd = cache_dir or os.getenv("GEND_CACHE_DIR", "artifacts/features/gend")
        self.cache_dir = Path(cd) if cd else None
        self._model: Any = None
        self._preproc: Any = None
        self._device: str | None = None

    def check_environment(self) -> tuple[bool, str]:
        missing: list[str] = []
        for mod in ("torch", "transformers", "timm"):
            try:
                __import__(mod)
            except ImportError:
                missing.append(mod)
        if missing:
            return (
                False,
                f"GenD visual expert unavailable (missing packages: {', '.join(missing)}). "
                "Install isolated env from environments/requirements-gend.txt.",
            )
        if self.repo_path is None or not (self.repo_path / "src" / "hf" / "modeling_gend.py").exists():
            return (
                False,
                "GenD repo checkout not configured (`GEND_REPO_PATH` must point to cloned yermandy/GenD containing src/hf/modeling_gend.py).",
            )
        return True, "ready"

    def _load_model(self) -> None:
        if self._model is not None:
            return
        import torch  # type: ignore

        assert self.repo_path is not None
        GenD = load_gend_file(self.repo_path, "src/hf/modeling_gend.py", "gend_modeling").GenD

        if self.requested_device == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            dev = self.requested_device
        model = GenD.from_pretrained(self.checkpoint_id)
        model.eval()
        model.to(dev)
        self._model = model
        self._preproc = model.feature_extractor.preprocess
        self._device = dev

    def _face_crop(self, image: Any, det: FaceDetection) -> Any:
        """Official GenD five-landmark alignment; box crop if landmarks are absent."""
        if not det.landmarks or self.repo_path is None:
            return crop_face_with_scale(image, det, self.face_scale)
        import numpy as np
        from PIL import Image

        load_gend_file(self.repo_path, "src/retinaface.py", "src.retinaface")
        official = load_gend_file(self.repo_path, "detector.py", "gend_detector")
        bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        aligned, _ = official.align_face(
            bgr, np.array(det.landmarks, dtype=np.float32), target_size=(256, 256), scale=self.face_scale
        )
        return Image.fromarray(aligned[:, :, ::-1].copy())

    def _cache_path(self, sha256: str) -> Path | None:
        if not self.cache_dir or not sha256:
            return None
        safe_id = self.checkpoint_id.replace("/", "__")
        return self.cache_dir / f"{sha256}_{safe_id}_{GEND_PREPROC_VERSION}.json"

    def _run_inference(self, **kwargs: Any) -> ExpertOutput:
        import torch  # type: ignore

        t0 = time.perf_counter()
        frames: list[DecodedFrame] = kwargs["frames"]
        windows: list[TemporalWindow] = kwargs["windows"]
        detections_by_frame: dict[int, list[FaceDetection]] = kwargs.get("detections_by_frame", {})
        sha256: str = kwargs.get("sha256", "")

        signature = repr([(f.frame_index, round(f.pts_seconds, 3)) for f in frames])
        signature += repr([(w.start_seconds, w.end_seconds) for w in windows])
        signature += repr([(k, [d.bbox for d in v]) for k, v in sorted(detections_by_frame.items())])
        digest = hashlib.sha256(signature.encode()).hexdigest()[:16]
        cache_file = self._cache_path(f"{sha256}_{digest}" if sha256 else "")
        if cache_file and cache_file.exists():
            cached = ExpertOutput.model_validate_json(cache_file.read_text(encoding="utf-8"))
            cached.execution_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return cached

        self._load_model()
        assert self._model is not None and self._preproc is not None and self._device is not None

        frame_scores: dict[int, tuple[list[float], float, list[float], bool]] = {}
        raw_logits_all: list[list[float]] = []
        warnings: list[str] = []

        crops: list[tuple[int, Any, bool]] = []
        for frame in frames:
            dets = detections_by_frame.get(frame.frame_index, [])
            real_dets = [d for d in dets if not d.is_full_frame_fallback]
            if not real_dets:
                continue  # as in official GenD: frames without a face are not scored
            largest = max(
                real_dets,
                key=lambda d: max(0.0, d.bbox[2] - d.bbox[0]) * max(0.0, d.bbox[3] - d.bbox[1]),
            )
            crops.append((frame.frame_index, self._face_crop(frame.image, largest), False))

        if not crops:
            return ExpertOutput(
                expert_name=self.expert_name,
                modality=self.modality,
                status=ExpertStatus.UNAVAILABLE,
                checkpoint_id=self.checkpoint_id,
                preprocessing_version=GEND_PREPROC_VERSION,
                class_mapping=GEND_CLASS_MAPPING,
                warnings=["no_face_detected_or_face_detector_not_configured"],
                license_note="MIT (yermandy/GenD)",
            )

        with torch.no_grad():
            for i in range(0, len(crops), self.batch_size):
                batch_items = crops[i : i + self.batch_size]
                tensors = torch.stack([self._preproc(item[1]) for item in batch_items]).to(self._device)
                feats = self._model.feature_extractor(tensors)
                feats_norm = torch.nn.functional.normalize(feats, p=2, dim=1)
                logits_t = self._model.model(feats)
                for j, (f_idx, _, is_fallback) in enumerate(batch_items):
                    lg = [float(x) for x in logits_t[j].detach().cpu().tolist()]
                    p_fake = convert_gend_logits_to_risk(lg)
                    emb = [float(x) for x in feats_norm[j].detach().cpu().tolist()[:64]]
                    frame_scores[f_idx] = (lg, p_fake, emb, is_fallback)
                    raw_logits_all.append(lg)

        segments: list[SegmentEvidence] = []
        for win in windows:
            scores: list[float] = []
            lgs: list[list[float]] = []
            embs: list[list[float]] = []
            win_warnings: list[str] = []
            used_fallback = False
            for f_idx in win.frame_indices:
                if f_idx not in frame_scores:
                    continue
                lg, pf, emb, is_fb = frame_scores[f_idx]
                lgs.append(lg)
                scores.append(pf)
                embs.append(emb)
                if is_fb:
                    used_fallback = True
            if used_fallback:
                win_warnings.append("scored_on_full_frame_fallback_not_aligned_face_crop")
            stats = compute_stats(scores)
            mean_logits = (
                [sum(l[0] for l in lgs) / len(lgs), sum(l[1] for l in lgs) / len(lgs)]
                if lgs
                else None
            )
            mean_emb = (
                [sum(e[d] for e in embs) / len(embs) for d in range(len(embs[0]))]
                if embs
                else None
            )
            segments.append(
                SegmentEvidence(
                    window_index=win.window_index,
                    start_seconds=win.start_seconds,
                    end_seconds=win.end_seconds,
                    manipulation_prob=stats["mean"],
                    confidence=None,
                    raw_logits=mean_logits,
                    embedding=mean_emb,
                    stats=stats,
                    valid_count=len(scores),
                    quality_warnings=win_warnings,
                )
            )

        out = ExpertOutput(
            expert_name=self.expert_name,
            modality=self.modality,
            status=ExpertStatus.AVAILABLE,
            checkpoint_id=self.checkpoint_id,
            checkpoint_revision=None,
            preprocessing_version=GEND_PREPROC_VERSION,
            class_mapping=GEND_CLASS_MAPPING,
            segments=segments,
            raw_logits=raw_logits_all,
            embeddings_summary={"embedding_prefix_dim": 64, "normalized": True},
            execution_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            device=self._device,
            warnings=warnings,
            license_note="MIT (yermandy/GenD)",
        )
        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(out.model_dump_json(indent=2), encoding="utf-8")
        return out
