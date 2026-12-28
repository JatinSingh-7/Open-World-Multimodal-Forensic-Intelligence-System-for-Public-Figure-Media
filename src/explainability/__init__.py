"""Explainability package."""

from src.explainability.evidence import (
    EvidenceBuilder,
    EvidenceItem,
    compute_attention_rollout,
    render_audio_envelope_svg,
)

__all__ = ["EvidenceBuilder", "EvidenceItem", "compute_attention_rollout", "render_audio_envelope_svg"]
