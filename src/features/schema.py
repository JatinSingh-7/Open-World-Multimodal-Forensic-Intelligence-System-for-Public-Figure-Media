"""Versioned per-temporal-window feature schema separating learned features from audit metadata."""

from __future__ import annotations

from pydantic import BaseModel, Field

FEATURE_SCHEMA_VERSION = "1.0.0"

# Ordered numeric feature names consumed by scaler & fusion network (no dataset/label leakage!).
VISUAL_FEATURE_NAMES = [
    "visual_logit_diff",
    "visual_prob_mean",
    "visual_prob_max",
    "visual_prob_median",
    "visual_prob_std",
    "visual_prob_p90",
    "visual_prob_trend",
    "visual_valid_face_count",
]
AUDIO_FEATURE_NAMES = [
    "audio_logit_diff",
    "audio_prob_spoof",
    "audio_valid_duration_sec",
]
TEMPORAL_AV_FEATURE_NAMES = [
    "temporal_proposal_score_max",
    "temporal_proposal_overlap_ratio",
    "temporal_boundary_confidence",
    "cross_modal_disagreement",
]
REFERENCE_FEATURE_NAMES = [
    "ref_match_score",
    "ref_match_coverage",
    "ref_window_divergence",
]
QUALITY_FEATURE_NAMES = [
    "q_visual_blur_score",
    "q_visual_face_visibility",
    "q_visual_tracking_conf",
    "q_visual_resolution_norm",
    "q_visual_overall",
    "q_audio_snr_db",
    "q_audio_clipping_ratio",
    "q_audio_silence_ratio",
    "q_audio_rms_db",
    "q_audio_overall",
]

ALL_NUMERIC_FEATURES = (
    VISUAL_FEATURE_NAMES
    + AUDIO_FEATURE_NAMES
    + TEMPORAL_AV_FEATURE_NAMES
    + REFERENCE_FEATURE_NAMES
    + QUALITY_FEATURE_NAMES
)


class WindowFeatureRecord(BaseModel):
    schema_version: str = FEATURE_SCHEMA_VERSION
    sample_id: str | None = None
    window_index: int
    start_seconds: float
    end_seconds: float

    # Visual features (None when unavailable — never fabricate 0.0 as a valid low score)
    visual_logit_diff: float | None = None  # logit_fake - logit_real
    visual_prob_mean: float | None = None
    visual_prob_max: float | None = None
    visual_prob_median: float | None = None
    visual_prob_std: float | None = None
    visual_prob_p90: float | None = None
    visual_prob_trend: float | None = None
    visual_valid_face_count: float | None = None
    visual_embedding: list[float] | None = None

    # Audio features
    audio_logit_diff: float | None = None  # logit_spoof - logit_bonafide
    audio_prob_spoof: float | None = None
    audio_valid_duration_sec: float | None = None
    audio_embedding: list[float] | None = None

    # Temporal / audiovisual features
    temporal_proposal_score_max: float | None = None
    temporal_proposal_overlap_ratio: float | None = None
    temporal_boundary_confidence: float | None = None
    cross_modal_disagreement: float | None = None

    # Reference features (supporting identity similarity is NOT included in manipulation features)
    ref_match_score: float | None = None
    ref_match_coverage: float | None = None
    ref_window_divergence: float | None = None

    # Separate categorical provenance channel (excluded from deepfake logit by default)
    provenance_status: str = "VERIFIER_UNAVAILABLE"

    # Media quality features
    q_visual_blur_score: float | None = None
    q_visual_face_visibility: float | None = None
    q_visual_tracking_conf: float | None = None
    q_visual_resolution_norm: float | None = None
    q_visual_overall: float | None = None
    q_audio_snr_db: float | None = None
    q_audio_clipping_ratio: float | None = None
    q_audio_silence_ratio: float | None = None
    q_audio_rms_db: float | None = None
    q_audio_overall: float | None = None

    # Explicit per-expert validity/missingness masks
    valid_visual: bool = False
    valid_audio: bool = False
    valid_temporal_av: bool = False
    valid_reference: bool = False
    valid_optional_freq: bool = False

    # Audit metadata (STRICTLY excluded from model feature vectors)
    checkpoint_versions: dict[str, str] = Field(default_factory=dict)
    preprocessing_versions: dict[str, str] = Field(default_factory=dict)
    is_synthetic_fixture: bool = False

    # Optional training targets (never passed as inputs!)
    label_window: int | None = None
    label_video: int | None = None
    label_visual: int | None = None
    label_audio: int | None = None
    label_av: int | None = None
    boundary_start_offset: float | None = None
    boundary_end_offset: float | None = None

    def get_numeric_dict(self) -> dict[str, float | None]:
        return {name: getattr(self, name) for name in ALL_NUMERIC_FEATURES}

    def get_validity_mask(self) -> dict[str, bool]:
        return {
            "visual": self.valid_visual,
            "audio": self.valid_audio,
            "temporal_av": self.valid_temporal_av,
            "reference": self.valid_reference,
        }
