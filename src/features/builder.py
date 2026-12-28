"""Builds ordered WindowFeatureRecord lists from windows, expert outputs, quality, and references."""

from __future__ import annotations

import math

from src.detectors.base import ExpertOutput, ExpertStatus
from src.features.schema import FEATURE_SCHEMA_VERSION, WindowFeatureRecord
from src.preprocessing.audio import AudioWindowQuality
from src.preprocessing.visual import VisualWindowQuality
from src.preprocessing.windows import TemporalWindow
from src.provenance.c2pa_inspector import ProvenanceReport
from src.reference.matcher import ReferenceComparisonResult


def _overlap_ratio(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    dur = max(0.0, a_end - a_start)
    if dur <= 0.0:
        return 0.0
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    return round(min(1.0, inter / dur), 4)


def build_window_features(
    sample_id: str | None,
    windows: list[TemporalWindow],
    visual_quality: list[VisualWindowQuality],
    audio_quality: list[AudioWindowQuality],
    visual_output: ExpertOutput | None,
    audio_output: ExpertOutput | None,
    temporal_output: ExpertOutput | None,
    reference_result: ReferenceComparisonResult | None,
    provenance: ProvenanceReport | None,
) -> list[WindowFeatureRecord]:
    v_qual_map = {q.window_index: q for q in visual_quality}
    a_qual_map = {q.window_index: q for q in audio_quality}

    v_seg_map = (
        {s.window_index: s for s in visual_output.segments if s.window_index is not None}
        if visual_output and visual_output.status == ExpertStatus.AVAILABLE
        else {}
    )
    a_seg_map = (
        {s.window_index: s for s in audio_output.segments if s.window_index is not None}
        if audio_output and audio_output.status == ExpertStatus.AVAILABLE
        else {}
    )
    t_props = (
        temporal_output.segments
        if temporal_output and temporal_output.status == ExpertStatus.AVAILABLE
        else []
    )

    ckpt_versions: dict[str, str] = {}
    preproc_versions: dict[str, str] = {}
    for out in (visual_output, audio_output, temporal_output):
        if out and out.checkpoint_id:
            ckpt_versions[out.expert_name] = out.checkpoint_id
        if out and out.preprocessing_version:
            preproc_versions[out.expert_name] = out.preprocessing_version

    prov_status = provenance.status.value if provenance else "VERIFIER_UNAVAILABLE"
    best_match = reference_result.matches[0] if (reference_result and reference_result.matches) else None

    records: list[WindowFeatureRecord] = []
    for win in windows:
        vq = v_qual_map.get(win.window_index)
        aq = a_qual_map.get(win.window_index)
        vs = v_seg_map.get(win.window_index)
        aus = a_seg_map.get(win.window_index)

        valid_v = bool(vs is not None and vs.manipulation_prob is not None and vs.valid_count > 0)
        v_logit_diff = (
            round(vs.raw_logits[1] - vs.raw_logits[0], 6)
            if (valid_v and vs and vs.raw_logits and len(vs.raw_logits) == 2)
            else None
        )

        valid_a = bool(aus is not None and aus.manipulation_prob is not None and aus.valid_count > 0)
        # AASIST index order is [0=spoof, 1=bonafide], so spoof - bonafide = raw_logits[0] - raw_logits[1]
        a_logit_diff = (
            round(aus.raw_logits[0] - aus.raw_logits[1], 6)
            if (valid_a and aus and aus.raw_logits and len(aus.raw_logits) == 2)
            else None
        )

        # Match BA-TFD+ temporal proposals overlapping this window
        valid_t = False
        t_score_max: float | None = None
        t_overlap: float | None = None
        t_bconf: float | None = None
        if t_props:
            overlaps = []
            for p in t_props:
                ov = _overlap_ratio(win.start_seconds, win.end_seconds, p.start_seconds, p.end_seconds)
                if ov > 0.0 and p.manipulation_prob is not None:
                    overlaps.append((p.manipulation_prob, ov, p.confidence or p.manipulation_prob))
            if overlaps:
                valid_t = True
                best_t = max(overlaps, key=lambda x: x[0])
                t_score_max = round(best_t[0], 6)
                t_overlap = round(max(x[1] for x in overlaps), 4)
                t_bconf = round(best_t[2], 6)

        disagreement: float | None = None
        if valid_v and valid_a and vs and aus and vs.manipulation_prob is not None and aus.manipulation_prob is not None:
            disagreement = round(abs(vs.manipulation_prob - aus.manipulation_prob), 6)

        valid_ref = best_match is not None
        ref_div: float | None = None
        if best_match is not None:
            div_hits = [
                1.0 - d.mean_similarity
                for d in best_match.divergent_intervals
                if _overlap_ratio(win.start_seconds, win.end_seconds, d.query_start_seconds, d.query_end_seconds) > 0.0
            ]
            ref_div = round(max(div_hits), 4) if div_hits else 0.0

        res_norm: float | None = None
        if vq and vq.resolution:
            rw, rh = vq.resolution
            res_norm = round(min(1.0, math.sqrt((rw * rh) / float(224 * 224))), 4)

        records.append(
            WindowFeatureRecord(
                schema_version=FEATURE_SCHEMA_VERSION,
                sample_id=sample_id,
                window_index=win.window_index,
                start_seconds=win.start_seconds,
                end_seconds=win.end_seconds,
                visual_logit_diff=v_logit_diff,
                visual_prob_mean=vs.stats.get("mean") if (valid_v and vs) else None,
                visual_prob_max=vs.stats.get("max") if (valid_v and vs) else None,
                visual_prob_median=vs.stats.get("median") if (valid_v and vs) else None,
                visual_prob_std=vs.stats.get("std") if (valid_v and vs) else None,
                visual_prob_p90=vs.stats.get("p90") if (valid_v and vs) else None,
                visual_prob_trend=vs.stats.get("trend") if (valid_v and vs) else None,
                visual_valid_face_count=float(vq.valid_face_crop_count) if vq else None,
                visual_embedding=vs.embedding if (valid_v and vs) else None,
                audio_logit_diff=a_logit_diff,
                audio_prob_spoof=aus.manipulation_prob if (valid_a and aus) else None,
                audio_valid_duration_sec=aq.valid_audio_duration_sec if aq else None,
                audio_embedding=aus.embedding if (valid_a and aus) else None,
                temporal_proposal_score_max=t_score_max,
                temporal_proposal_overlap_ratio=t_overlap,
                temporal_boundary_confidence=t_bconf,
                cross_modal_disagreement=disagreement,
                ref_match_score=best_match.overall_match_score if best_match else None,
                ref_match_coverage=best_match.match_coverage if best_match else None,
                ref_window_divergence=ref_div,
                provenance_status=prov_status,
                q_visual_blur_score=vq.blur_score if vq else None,
                q_visual_face_visibility=vq.face_visibility_ratio if vq else None,
                q_visual_tracking_conf=vq.tracking_confidence if vq else None,
                q_visual_resolution_norm=res_norm,
                q_visual_overall=vq.quality_score if vq else None,
                q_audio_snr_db=aq.snr_estimate_db if aq else None,
                q_audio_clipping_ratio=aq.clipping_ratio if aq else None,
                q_audio_silence_ratio=aq.silence_ratio if aq else None,
                q_audio_rms_db=aq.rms_db if aq else None,
                q_audio_overall=aq.quality_score if aq else None,
                valid_visual=valid_v,
                valid_audio=valid_a,
                valid_temporal_av=valid_t,
                valid_reference=valid_ref,
                checkpoint_versions=ckpt_versions,
                preprocessing_versions=preproc_versions,
            )
        )
    return records
