"""Grounded explainability artifacts: strict evidence linkage, thumbnails, SVG waveform, and ViT rollout hook."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.detectors.base import ExpertOutput, ExpertStatus
from src.preprocessing.media import DecodedAudio, DecodedFrame
from src.provenance.c2pa_inspector import ProvenanceReport
from src.reference.matcher import ReferenceComparisonResult


class EvidenceItem(BaseModel):
    evidence_id: str
    kind: str  # visual_frame_evidence | audio_window_evidence | temporal_proposal_evidence | reference_alignment_evidence | provenance_record | quality_warning | disagreement_warning
    source: str
    start_seconds: float | None = None
    end_seconds: float | None = None
    summary: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    artifact_path: str | None = None


def render_audio_envelope_svg(audio: DecodedAudio, output_path: Path, bins: int = 160) -> Path:
    """Render lightweight SVG RMS envelope diagnostic (NOT proof of voice cloning)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(audio.samples)
    if n == 0:
        output_path.write_text("<svg xmlns='http://www.w3.org/2000/svg' width='640' height='80'></svg>", encoding="utf-8")
        return output_path
    step = max(1, n // bins)
    vals: list[float] = []
    for i in range(0, n, step):
        seg = audio.samples[i : i + step]
        vals.append(math.sqrt(sum(s * s for s in seg) / len(seg)))
    peak = max(vals) if vals else 1.0
    if peak < 1e-6:
        peak = 1.0
    w, h = 640, 96
    bar_w = max(1.0, w / float(len(vals)))
    bars: list[str] = []
    for idx, v in enumerate(vals):
        bh = max(2.0, (v / peak) * (h - 24))
        x = idx * bar_w
        y = (h - 14) - bh
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(1.0, bar_w - 0.5):.1f}" height="{bh:.1f}" fill="#3b82f6" />')
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        '<rect width="100%" height="100%" fill="#0f172a" rx="6"/>'
        + "".join(bars)
        + f'<text x="8" y="{h - 3}" fill="#cbd5e1" font-size="10" font-family="sans-serif">'
        f'Audio RMS Envelope ({audio.duration_seconds:.2f}s @ {audio.sample_rate}Hz) — diagnostic only, NOT standalone proof of cloning.'
        "</text></svg>"
    )
    output_path.write_text(svg, encoding="utf-8")
    return output_path


def compute_attention_rollout(attention_matrices: list[Any]) -> Any:
    """Attention rollout utility hook (Abnar & Zuidema 2020) requiring real ViT attention tensors.

    Never fabricates a heatmap when raw attention weights are unavailable.
    """
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise RuntimeError("PyTorch required for ViT attention rollout.") from exc
    if not attention_matrices:
        raise ValueError("Real attention weight tensors are required; cannot fabricate rollout map.")
    result = torch.eye(attention_matrices[0].size(-1), device=attention_matrices[0].device)
    for attn in attention_matrices:
        fused = attn.mean(dim=1)  # average across heads
        eye = torch.eye(fused.size(-1), device=fused.device).unsqueeze(0)
        a_hat = 0.5 * fused + 0.5 * eye
        a_hat = a_hat / a_hat.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        result = torch.bmm(a_hat, result)
    return result


class EvidenceBuilder:
    """Constructs evidence items mapped 1:1 to recorded model outputs or metadata."""

    def build(
        self,
        case_dir: Path,
        frames: list[DecodedFrame],
        audio: DecodedAudio | None,
        provenance: ProvenanceReport,
        expert_outputs: dict[str, ExpertOutput],
        reference_result: ReferenceComparisonResult,
        quality_warnings: list[str],
        max_thumbnails: int = 8,
    ) -> list[EvidenceItem]:
        items: list[EvidenceItem] = []
        counter = 1

        def next_id(prefix: str) -> str:
            nonlocal counter
            eid = f"{prefix}_{counter:03d}"
            counter += 1
            return eid

        # Provenance record
        items.append(
            EvidenceItem(
                evidence_id=next_id("prov"),
                kind="provenance_record",
                source="c2pa_inspector",
                summary=f"C2PA provenance status: {provenance.status.value}. {provenance.interpretation_note}",
                metrics={"status": provenance.status.value, "validator": provenance.validator, "signer": provenance.signer},
            )
        )

        # Save real thumbnails for sampled frames (never fabricate heatmaps)
        thumb_dir = case_dir / "thumbnails"
        if frames:
            thumb_dir.mkdir(parents=True, exist_ok=True)
            step = max(1, len(frames) // max(1, max_thumbnails))
            selected = frames[::step][:max_thumbnails]
            for f in selected:
                tp = thumb_dir / f"frame_{f.frame_index:05d}_{f.pts_seconds:.2f}s.png"
                thumb = f.image.copy()
                thumb.thumbnail((256, 256))
                thumb.save(tp, format="PNG")
                items.append(
                    EvidenceItem(
                        evidence_id=next_id("frame"),
                        kind="visual_frame_evidence",
                        source="media_decoder",
                        start_seconds=f.pts_seconds,
                        end_seconds=f.pts_seconds,
                        summary=f"Decoded frame #{f.frame_index} at {f.pts_seconds:.3f}s ({f.width}x{f.height}). No synthetic heatmap fabricated.",
                        metrics={"frame_index": f.frame_index, "width": f.width, "height": f.height},
                        artifact_path=str(tp),
                    )
                )

        # Audio envelope diagnostic SVG
        if audio is not None and audio.samples:
            svg_path = case_dir / "audio_envelope.svg"
            render_audio_envelope_svg(audio, svg_path)
            items.append(
                EvidenceItem(
                    evidence_id=next_id("aud"),
                    kind="audio_window_evidence",
                    source="audio_preprocessor",
                    start_seconds=audio.start_seconds,
                    end_seconds=round(audio.start_seconds + audio.duration_seconds, 3),
                    summary="Audio RMS envelope diagnostic generated (visual aid only, not standalone proof of cloning).",
                    metrics={"sample_rate": audio.sample_rate, "duration_seconds": audio.duration_seconds},
                    artifact_path=str(svg_path),
                )
            )

        # Expert outputs
        for key, out in expert_outputs.items():
            if out.status != ExpertStatus.AVAILABLE:
                items.append(
                    EvidenceItem(
                        evidence_id=next_id("exp"),
                        kind="quality_warning",
                        source=out.expert_name,
                        summary=f"Expert '{out.expert_name}' status={out.status.value}: {'; '.join(out.warnings) or out.error or 'unavailable'}",
                        metrics={"expert_key": key, "status": out.status.value},
                    )
                )
                continue
            for seg in out.segments:
                if seg.manipulation_prob is None:
                    continue
                items.append(
                    EvidenceItem(
                        evidence_id=next_id(key[:4]),
                        kind="temporal_proposal_evidence" if key == "temporal_av" else (
                            "visual_frame_evidence" if key == "visual" else "audio_window_evidence"
                        ),
                        source=out.expert_name,
                        start_seconds=seg.start_seconds,
                        end_seconds=seg.end_seconds,
                        summary=(
                            f"{out.expert_name} reported manipulation score {seg.manipulation_prob:.3f} "
                            f"for [{seg.start_seconds:.2f}s, {seg.end_seconds:.2f}s] (checkpoint={out.checkpoint_id})."
                        ),
                        metrics={"manipulation_prob": seg.manipulation_prob, "raw_logits": seg.raw_logits, "valid_count": seg.valid_count},
                    )
                )

        # Reference matches
        for m in reference_result.matches:
            items.append(
                EvidenceItem(
                    evidence_id=next_id("ref"),
                    kind="reference_alignment_evidence",
                    source=f"reference:{m.reference_id}",
                    summary=(
                        f"Matched approved reference '{m.reference_id}' ({m.source_org}) with score "
                        f"{m.overall_match_score:.3f}, coverage {m.match_coverage:.3f}, "
                        f"{len(m.divergent_intervals)} divergent interval(s)."
                    ),
                    metrics={
                        "source_url": m.source_url,
                        "sha256": m.sha256,
                        "approved_by": m.approved_by,
                        "divergent_intervals": [d.model_dump() for d in m.divergent_intervals],
                    },
                )
            )

        # Quality warnings
        for qw in sorted(set(quality_warnings)):
            items.append(
                EvidenceItem(
                    evidence_id=next_id("warn"),
                    kind="quality_warning",
                    source="quality_check",
                    summary=f"Media/pipeline quality warning: {qw}",
                    metrics={"warning_code": qw},
                )
            )
        return items
