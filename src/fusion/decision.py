"""Decision policy producing honest triage labels and human-review escalation reasons."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class AssessmentLabel(str, Enum):
    LOW_MANIPULATION_EVIDENCE = "LOW_MANIPULATION_EVIDENCE"
    SUSPICIOUS_MANIPULATION_EVIDENCE = "SUSPICIOUS_MANIPULATION_EVIDENCE"
    INCONCLUSIVE_REVIEW_REQUIRED = "INCONCLUSIVE_REVIEW_REQUIRED"


class DecisionOutcome(BaseModel):
    label: AssessmentLabel
    calibrated_manipulation_risk: float | None = None
    threshold_profile: str
    human_review_required: bool
    escalation_reasons: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class DecisionPolicy:
    """Routes borderline, conflicting, missing, uncalibrated, or low-quality cases to human review.

    Never collapses provenance status into the deepfake label, and never emits
    'verified authentic'.
    """

    def __init__(self, profile_name: str, profile_cfg: dict[str, Any]) -> None:
        self.profile_name = profile_name
        self.low_threshold = float(profile_cfg.get("low_threshold", 0.30))
        self.high_threshold = float(profile_cfg.get("high_threshold", 0.70))
        self.max_disagreement = float(profile_cfg.get("max_expert_disagreement", 0.40))
        self.min_valid_experts = int(profile_cfg.get("min_valid_experts", 1))
        self.min_visual_quality = float(profile_cfg.get("min_visual_quality", 0.25))
        self.min_audio_quality = float(profile_cfg.get("min_audio_quality", 0.25))
        self.require_calibrated = bool(
            profile_cfg.get("require_calibrated_for_definitive_label", True)
        )

    def decide(
        self,
        calibrated_risk: float | None,
        is_calibrated: bool,
        valid_expert_count: int,
        max_expert_disagreement: float | None = None,
        mean_visual_quality: float | None = None,
        mean_audio_quality: float | None = None,
        missing_modalities: list[str] | None = None,
        extra_limitations: list[str] | None = None,
    ) -> DecisionOutcome:
        reasons: list[str] = []
        limitations: list[str] = list(extra_limitations or [])

        if missing_modalities:
            limitations.append(f"Unavailable modalities/experts: {', '.join(missing_modalities)}.")

        if valid_expert_count < self.min_valid_experts:
            reasons.append(
                f"insufficient_valid_experts:{valid_expert_count}<{self.min_valid_experts}"
            )
        if calibrated_risk is None:
            reasons.append("no_calibrated_fusion_risk_available")
        if self.require_calibrated and not is_calibrated:
            reasons.append("model_output_not_calibrated_on_validation_split")
        if max_expert_disagreement is not None and max_expert_disagreement >= self.max_disagreement:
            reasons.append(
                f"high_cross_expert_disagreement:{max_expert_disagreement:.3f}>={self.max_disagreement:.3f}"
            )
        if mean_visual_quality is not None and mean_visual_quality < self.min_visual_quality:
            reasons.append(f"low_visual_quality:{mean_visual_quality:.3f}")
            limitations.append("Visual stream quality below threshold; frame scores may be degraded.")
        if mean_audio_quality is not None and mean_audio_quality < self.min_audio_quality:
            reasons.append(f"low_audio_quality:{mean_audio_quality:.3f}")
            limitations.append("Audio stream quality below threshold; anti-spoof scores may be degraded.")

        if reasons:
            return DecisionOutcome(
                label=AssessmentLabel.INCONCLUSIVE_REVIEW_REQUIRED,
                calibrated_manipulation_risk=round(calibrated_risk, 6) if calibrated_risk is not None else None,
                threshold_profile=self.profile_name,
                human_review_required=True,
                escalation_reasons=reasons,
                limitations=limitations,
            )

        assert calibrated_risk is not None
        if calibrated_risk >= self.high_threshold:
            return DecisionOutcome(
                label=AssessmentLabel.SUSPICIOUS_MANIPULATION_EVIDENCE,
                calibrated_manipulation_risk=round(calibrated_risk, 6),
                threshold_profile=self.profile_name,
                human_review_required=True,
                escalation_reasons=[f"risk_above_high_threshold:{calibrated_risk:.3f}>={self.high_threshold:.3f}"],
                limitations=limitations,
            )
        if calibrated_risk <= self.low_threshold:
            limitations.append(
                "No significant manipulation evidence detected by available checks; NOT verified authentic."
            )
            return DecisionOutcome(
                label=AssessmentLabel.LOW_MANIPULATION_EVIDENCE,
                calibrated_manipulation_risk=round(calibrated_risk, 6),
                threshold_profile=self.profile_name,
                human_review_required=False,
                escalation_reasons=[],
                limitations=limitations,
            )
        return DecisionOutcome(
            label=AssessmentLabel.INCONCLUSIVE_REVIEW_REQUIRED,
            calibrated_manipulation_risk=round(calibrated_risk, 6),
            threshold_profile=self.profile_name,
            human_review_required=True,
            escalation_reasons=[
                f"borderline_risk_in_review_band:{self.low_threshold:.3f}<{calibrated_risk:.3f}<{self.high_threshold:.3f}"
            ],
            limitations=limitations,
        )
