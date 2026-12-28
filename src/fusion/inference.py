"""Inference runner loading persisted fusion checkpoint + scaler + calibration artifact.

Returns explicit UNAVAILABLE_NO_TRAINED_CHECKPOINT (with null risk scores) when no real
trained fusion model exists — never fabricates weights or fake scores.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.calibration.calibrator import CalibrationArtifact
from src.features.scaler import FeatureScaler
from src.features.schema import (
    AUDIO_FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    QUALITY_FEATURE_NAMES,
    REFERENCE_FEATURE_NAMES,
    TEMPORAL_AV_FEATURE_NAMES,
    VISUAL_FEATURE_NAMES,
    WindowFeatureRecord,
)
from src.fusion.network import FusionConfig, ReliabilityGatedFusionNet, TORCH_AVAILABLE


@dataclass
class FusionInferenceResult:
    status: str  # AVAILABLE | UNAVAILABLE_NO_TRAINED_CHECKPOINT | UNAVAILABLE_NO_TORCH | FAILED
    window_scores: list[float | None] = field(default_factory=list)
    window_logits: list[float | None] = field(default_factory=list)
    expert_weights: list[dict[str, float]] = field(default_factory=list)
    video_logit: float | None = None
    video_risk: float | None = None
    is_calibrated: bool = False
    checkpoint_id: str | None = None
    warnings: list[str] = field(default_factory=list)


class FusionRunner:
    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        scaler_path: str | Path | None = None,
        calibration_path: str | Path | None = None,
    ) -> None:
        self.checkpoint_path = Path(
            checkpoint_path or os.getenv("FUSION_CHECKPOINT_PATH", "artifacts/checkpoints/fusion_best.pt")
        )
        self.scaler_path = Path(
            scaler_path or os.getenv("FUSION_SCALER_PATH", "artifacts/checkpoints/fusion_scaler.json")
        )
        self.calibration_path = Path(
            calibration_path or os.getenv("FUSION_CALIBRATION_PATH", "artifacts/checkpoints/fusion_calibration.json")
        )

    def run(self, records: list[WindowFeatureRecord]) -> FusionInferenceResult:
        n = len(records)
        if not TORCH_AVAILABLE:
            return FusionInferenceResult(
                status="UNAVAILABLE_NO_TORCH",
                window_scores=[None] * n,
                window_logits=[None] * n,
                expert_weights=[{} for _ in range(n)],
                warnings=["PyTorch is not installed; fusion network inference unavailable."],
            )
        if not self.checkpoint_path.exists() or not self.scaler_path.exists():
            return FusionInferenceResult(
                status="UNAVAILABLE_NO_TRAINED_CHECKPOINT",
                window_scores=[None] * n,
                window_logits=[None] * n,
                expert_weights=[{} for _ in range(n)],
                warnings=[
                    "No trained fusion checkpoint/scaler found in artifacts/checkpoints/. "
                    "Train on licensed real datasets via scripts/train_fusion.py."
                ],
            )
        if not records:
            return FusionInferenceResult(status="UNAVAILABLE_NO_WINDOWS")

        import torch  # type: ignore

        try:
            scaler = FeatureScaler.load(self.scaler_path, expected_schema_version=FEATURE_SCHEMA_VERSION)
            ckpt: dict[str, Any] = torch.load(str(self.checkpoint_path), map_location="cpu")
            cfg = FusionConfig(**ckpt["fusion_config"])
            model = ReliabilityGatedFusionNet(cfg)
            model.load_state_dict(ckpt["state_dict"], strict=True)
            model.eval()

            cal = CalibrationArtifact.load(self.calibration_path) if self.calibration_path.exists() else None
            t_rows = [scaler.transform_record(r) for r in records]

            def _tensor_group(names: list[str]) -> torch.Tensor:
                return torch.tensor([[[row[k] for k in names] for row in t_rows]], dtype=torch.float32)

            v_x = _tensor_group(VISUAL_FEATURE_NAMES)
            a_x = _tensor_group(AUDIO_FEATURE_NAMES)
            t_x = _tensor_group(TEMPORAL_AV_FEATURE_NAMES)
            r_x = _tensor_group(REFERENCE_FEATURE_NAMES)
            q_x = _tensor_group(QUALITY_FEATURE_NAMES)
            valid_m = torch.tensor(
                [[
                    [float(r.valid_visual), float(r.valid_audio), float(r.valid_temporal_av), float(r.valid_reference)]
                    for r in records
                ]],
                dtype=torch.float32,
            )

            with torch.no_grad():
                out = model(v_x, a_x, t_x, r_x, q_x, valid_m)
                w_logits = [float(x) for x in out["window_logit"][0].tolist()]
                v_logit = float(out["video_logit"][0].item())
                gw = out["gate_weights"][0].tolist()

            if cal is not None:
                w_scores = [round(cal.calibrate_logit(z), 6) for z in w_logits]
                v_risk = round(cal.calibrate_logit(v_logit), 6)
                is_cal = True
            else:
                w_scores = [round(float(torch.sigmoid(torch.tensor(z)).item()), 6) for z in w_logits]
                v_risk = round(float(torch.sigmoid(torch.tensor(v_logit)).item()), 6)
                is_cal = False

            names = ("visual", "audio", "temporal_av", "reference")
            weight_dicts = [
                {k: round(float(w), 6) for k, w in zip(names, row)} for row in gw
            ]
            return FusionInferenceResult(
                status="AVAILABLE",
                window_scores=w_scores,
                window_logits=[round(z, 6) for z in w_logits],
                expert_weights=weight_dicts,
                video_logit=round(v_logit, 6),
                video_risk=v_risk,
                is_calibrated=is_cal,
                checkpoint_id=self.checkpoint_path.name,
            )
        except Exception as exc:
            return FusionInferenceResult(
                status="FAILED",
                window_scores=[None] * n,
                window_logits=[None] * n,
                expert_weights=[{} for _ in range(n)],
                warnings=[f"Fusion inference failed: {type(exc).__name__}: {exc}"],
            )
