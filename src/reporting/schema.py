"""Section 13 JSON output contract (v1.0.0) preserving null for missing scores."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

OUTPUT_SCHEMA_VERSION = "1.0.0"


class FileSummary(BaseModel):
    sha256: str
    filename: str
    media_kind: str
    duration_seconds: float | None = None
    video_stream: bool
    audio_stream: bool
    file_size_bytes: int
    width: int | None = None
    height: int | None = None


class AssessmentSummary(BaseModel):
    label: str  # LOW_MANIPULATION_EVIDENCE | SUSPICIOUS_MANIPULATION_EVIDENCE | INCONCLUSIVE_REVIEW_REQUIRED
    calibrated_manipulation_risk: float | None = None
    threshold_profile: str
    human_review_required: bool
    escalation_reasons: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class ProvenanceSummary(BaseModel):
    status: str
    validator: str | None = None
    signer: str | None = None
    details: list[str] = Field(default_factory=list)


class TimelineEntry(BaseModel):
    window_index: int
    start_seconds: float
    end_seconds: float
    label: str
    risk_score: float | None = None
    expert_weights: dict[str, float] = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)
    quality_warnings: list[str] = Field(default_factory=list)


class AuditMetadata(BaseModel):
    pipeline_version: str
    output_schema_version: str = OUTPUT_SCHEMA_VERSION
    feature_schema_version: str = "1.0.0"
    created_at: str
    execution_mode: str = "real_media_pipeline"  # real_media_pipeline | synthetic_smoke_fixture
    model_versions: dict[str, str | None] = Field(default_factory=dict)
    operational_metrics: dict[str, Any] = Field(default_factory=dict)


class ForensicReport(BaseModel):
    schema_version: str = OUTPUT_SCHEMA_VERSION
    case_id: str
    file: FileSummary
    assessment: AssessmentSummary
    provenance: ProvenanceSummary
    experts: dict[str, Any]
    timeline: list[TimelineEntry] = Field(default_factory=list)
    merged_suspicious_segments: list[dict[str, Any]] = Field(default_factory=list)
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    audit: AuditMetadata
