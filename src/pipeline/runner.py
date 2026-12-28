"""End-to-end deterministic 11-stage multimodal forensic intelligence pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config.loader import load_all_configs
from src.detectors.audio.aasist_adapter import AASISTAdapter
from src.detectors.base import BaseExpertAdapter, ExpertOutput, ExpertStatus
from src.detectors.temporal.batfd_adapter import BATFDPlusAdapter
from src.detectors.visual.gend_adapter import GenDAdapter
from src.evaluation.operational import OperationalProfiler
from src.explainability.evidence import EvidenceBuilder
from src.features.builder import build_window_features
from src.features.schema import FEATURE_SCHEMA_VERSION
from src.fusion.decision import AssessmentLabel, DecisionPolicy
from src.fusion.inference import FusionRunner
from src.fusion.postprocess import aggregate_window_scores, merge_suspicious_segments, smooth_scores
from src.ingest.intake import IntakeValidator
from src.preprocessing.audio import AudioPreprocessor
from src.preprocessing.media import decode_media_streams
from src.preprocessing.visual import VisualPreprocessor
from src.preprocessing.windows import build_temporal_windows
from src.provenance.c2pa_inspector import C2PAInspector
from src.reference.library import TrustedReferenceLibrary
from src.reference.matcher import ReferenceMatcher
from src.reporting.audit_log import AuditLogger
from src.reporting.html_report import render_html_report
from src.reporting.schema import (
    AssessmentSummary,
    AuditMetadata,
    FileSummary,
    ForensicReport,
    OUTPUT_SCHEMA_VERSION,
    ProvenanceSummary,
    TimelineEntry,
)


class ForensicPipeline:
    """Orchestrates Intake -> Provenance -> Decode -> Windows -> Preprocess -> Experts ->
    Reference -> Features -> Fusion/Calibration -> Decision -> Evidence/Reports/Audit.
    """

    def __init__(
        self,
        configs_dir: str | Path = "configs",
        visual_adapter: BaseExpertAdapter | None = None,
        audio_adapter: BaseExpertAdapter | None = None,
        temporal_adapter: BaseExpertAdapter | None = None,
        reference_library_path: str | Path | None = None,
        audit_log_path: str | Path | None = None,
        threshold_profile: str | None = None,
    ) -> None:
        self.cfgs = load_all_configs(configs_dir)
        sys_cfg = self.cfgs.get("system", {})
        mod_cfg = self.cfgs.get("models", {})
        thr_cfg = self.cfgs.get("thresholds", {})

        self.pipeline_version = str(sys_cfg.get("pipeline_version", "0.1.0"))
        intake_cfg = sys_cfg.get("intake", {})
        self.intake = IntakeValidator(
            max_file_size_mb=float(intake_cfg.get("max_file_size_mb", 500.0)),
            max_duration_sec=float(intake_cfg.get("max_duration_sec", 3600.0)),
            allowed_image_extensions=set(intake_cfg.get("allowed_image_extensions", [])) or None,
            allowed_video_extensions=set(intake_cfg.get("allowed_video_extensions", [])) or None,
            allowed_audio_extensions=set(intake_cfg.get("allowed_audio_extensions", [])) or None,
        )
        self.provenance_inspector = C2PAInspector()
        win_cfg = sys_cfg.get("windowing", {})
        self.window_sec = float(win_cfg.get("window_sec", 2.0))
        self.stride_sec = float(win_cfg.get("stride_sec", 1.0))
        self.sample_fps = float(win_cfg.get("sample_fps", 2.0))
        self.max_frames_per_window = int(win_cfg.get("max_frames_per_window", 8))
        self.target_audio_sr = int(win_cfg.get("audio_sample_rate", 16000))
        self.default_audio_track = int(win_cfg.get("audio_track_index", 0))

        gend_cfg = mod_cfg.get("gend", {})
        aasist_cfg = mod_cfg.get("aasist", {})
        batfd_cfg = mod_cfg.get("batfd_plus", {})
        fus_cfg = mod_cfg.get("fusion", {})

        self.visual_preproc = VisualPreprocessor(
            face_scale=float(gend_cfg.get("face_scale", 1.3)),
            face_threshold=float(gend_cfg.get("face_det_threshold", 0.5)),
        )
        self.audio_preproc = AudioPreprocessor(
            expected_sample_rate=int(aasist_cfg.get("sample_rate", 16000)),
            nb_samp=int(aasist_cfg.get("nb_samp", 64600)),
        )

        self.visual_adapter = visual_adapter or GenDAdapter(
            checkpoint_id=gend_cfg.get("primary_checkpoint"),
            batch_size=int(gend_cfg.get("batch_size", 2)),
            face_scale=float(gend_cfg.get("face_scale", 1.3)),
            device=str(sys_cfg.get("runtime", {}).get("device", "auto")),
        )
        self.audio_adapter = audio_adapter or AASISTAdapter(
            variant=aasist_cfg.get("variant", "AASIST-L"),
            checkpoint_path=aasist_cfg.get("checkpoint_path"),
            device=str(sys_cfg.get("runtime", {}).get("device", "auto")),
        )
        self.temporal_adapter = temporal_adapter or BATFDPlusAdapter(
            checkpoint_path=batfd_cfg.get("checkpoint_path"),
        )

        storage_cfg = sys_cfg.get("storage", {})
        self.reports_dir = Path(storage_cfg.get("reports_dir", "artifacts/reports"))
        self.ref_lib = TrustedReferenceLibrary(
            reference_library_path or storage_cfg.get("reference_library_path", "data/reference_library.json")
        )
        self.ref_matcher = ReferenceMatcher(sample_fps=self.sample_fps)
        self.fusion_runner = FusionRunner(
            checkpoint_path=fus_cfg.get("checkpoint_path"),
            scaler_path=fus_cfg.get("scaler_path"),
            calibration_path=fus_cfg.get("calibration_path"),
        )
        self.evidence_builder = EvidenceBuilder()
        self.audit_logger = AuditLogger(
            audit_log_path or storage_cfg.get("audit_log_path", "artifacts/audit/audit_log.jsonl")
        )

        active_prof = threshold_profile or str(thr_cfg.get("active_profile", "default_triage"))
        prof_cfg = (thr_cfg.get("profiles") or {}).get(active_prof, {})
        self.profile_cfg = prof_cfg
        self.decision_policy = DecisionPolicy(active_prof, prof_cfg)

    def analyze_file(
        self,
        file_path: str | Path,
        output_dir: str | Path | None = None,
        audio_track_index: int | None = None,
        target_track_id: int | None = None,
        public_figure_label: str | None = None,
        execution_mode: str = "real_media_pipeline",
        case_id: str | None = None,
    ) -> tuple[ForensicReport, Path, Path]:
        profiler = OperationalProfiler()
        profiler.start(0.0)

        # 1. Secure intake
        ingest = self.intake.validate(file_path, case_id=case_id)
        profiler._media_duration_sec = float(ingest.duration_seconds or 0.0)
        case_dir = Path(output_dir) if output_dir else (self.reports_dir / ingest.case_id)
        case_dir.mkdir(parents=True, exist_ok=True)

        # 2. Provenance inspection (separate orthogonal channel)
        provenance = self.provenance_inspector.inspect(ingest.original_path)

        # 3. Media decode & PTS synchronization
        probe, frames, audio, decode_warnings = decode_media_streams(
            ingest.original_path,
            is_image=(ingest.media_kind == "image"),
            sample_fps=self.sample_fps,
            target_audio_sr=self.target_audio_sr,
            audio_track_index=(
                audio_track_index if audio_track_index is not None else self.default_audio_track
            ),
        )
        duration = float(ingest.duration_seconds or probe.duration_seconds or 0.0)
        profiler._media_duration_sec = duration

        # 4. Temporal sliding windows
        windows = build_temporal_windows(
            duration_seconds=duration,
            frames=frames,
            audio=audio,
            window_sec=self.window_sec,
            stride_sec=self.stride_sec,
            max_frames_per_window=self.max_frames_per_window,
        )

        # 5 & 6. Visual & audio preprocessing + quality metrics
        detections_by_frame, v_det_warnings = self.visual_preproc.detect_and_track(
            frames, target_track_id=target_track_id
        )
        v_qual = self.visual_preproc.compute_window_quality(windows, frames, detections_by_frame)
        a_qual = self.audio_preproc.compute_window_quality(windows, audio)

        all_warnings: list[str] = list(ingest.warnings) + list(decode_warnings) + list(v_det_warnings)
        for q in v_qual:
            all_warnings.extend(q.warnings)
        for q in a_qual:
            all_warnings.extend(q.warnings)

        # 7. Isolated specialist expert inference
        visual_out: ExpertOutput = self.visual_adapter.infer(
            frames=frames,
            windows=windows,
            detections_by_frame=detections_by_frame,
            sha256=ingest.sha256,
        )
        audio_out: ExpertOutput = self.audio_adapter.infer(
            audio=audio,
            windows=windows,
        )
        fps_for_batfd = probe.video_tracks[0].fps if (probe.video_tracks and probe.video_tracks[0].fps) else 25.0
        temporal_out: ExpertOutput = self.temporal_adapter.infer(
            media_path=ingest.original_path,
            fps=fps_for_batfd,
            duration_seconds=duration,
        )
        expert_outputs = {
            "visual": visual_out,
            "audio": audio_out,
            "temporal_av": temporal_out,
        }

        # 8. Trusted reference comparison
        ref_result = self.ref_matcher.compare(
            query_frames=frames,
            query_audio=audio,
            library=self.ref_lib,
            public_figure_label=public_figure_label,
        )
        all_warnings.extend(ref_result.warnings)

        # 9. Versioned feature contract & fusion + calibration
        feat_records = build_window_features(
            sample_id=ingest.case_id,
            windows=windows,
            visual_quality=v_qual,
            audio_quality=a_qual,
            visual_output=visual_out,
            audio_output=audio_out,
            temporal_output=temporal_out,
            reference_result=ref_result,
            provenance=provenance,
        )
        fusion_res = self.fusion_runner.run(feat_records)
        all_warnings.extend(fusion_res.warnings)

        # 10. Grounded evidence items (created before timeline to link evidence IDs)
        ev_items = self.evidence_builder.build(
            case_dir=case_dir,
            frames=frames,
            audio=audio,
            provenance=provenance,
            expert_outputs=expert_outputs,
            reference_result=ref_result,
            quality_warnings=all_warnings,
        )

        smoothed = smooth_scores(
            fusion_res.window_scores, window=int(self.profile_cfg.get("smoothing_window", 3))
        )
        raw_timeline: list[dict[str, Any]] = []
        timeline_entries: list[TimelineEntry] = []
        for i, rec in enumerate(feat_records):
            sc = smoothed[i]
            if sc is None:
                lbl = AssessmentLabel.INCONCLUSIVE_REVIEW_REQUIRED.value
            elif sc >= self.decision_policy.high_threshold:
                lbl = AssessmentLabel.SUSPICIOUS_MANIPULATION_EVIDENCE.value
            elif sc <= self.decision_policy.low_threshold:
                lbl = AssessmentLabel.LOW_MANIPULATION_EVIDENCE.value
            else:
                lbl = AssessmentLabel.INCONCLUSIVE_REVIEW_REQUIRED.value

            win_ev_ids = [
                ev.evidence_id
                for ev in ev_items
                if ev.start_seconds is not None
                and rec.start_seconds - 1e-6 <= ev.start_seconds <= rec.end_seconds + 1e-6
            ]
            win_warns: list[str] = []
            if i < len(v_qual):
                win_warns.extend(v_qual[i].warnings)
            if i < len(a_qual):
                win_warns.extend(a_qual[i].warnings)

            gw = fusion_res.expert_weights[i] if i < len(fusion_res.expert_weights) else {}
            raw_timeline.append(
                {
                    "window_index": rec.window_index,
                    "start_seconds": rec.start_seconds,
                    "end_seconds": rec.end_seconds,
                    "risk_score": sc,
                }
            )
            timeline_entries.append(
                TimelineEntry(
                    window_index=rec.window_index,
                    start_seconds=rec.start_seconds,
                    end_seconds=rec.end_seconds,
                    label=lbl,
                    risk_score=sc,
                    expert_weights=gw,
                    evidence_ids=win_ev_ids,
                    quality_warnings=sorted(set(win_warns)),
                )
            )

        merged_segs = merge_suspicious_segments(
            raw_timeline,
            threshold=self.decision_policy.high_threshold,
            min_duration_sec=float(self.profile_cfg.get("min_segment_duration_sec", 1.0)),
            hysteresis_gap_sec=float(self.profile_cfg.get("hysteresis_gap_sec", 1.0)),
        )

        # Video-level calibrated score (never fall back to raw max spike)
        vid_risk = fusion_res.video_risk
        if vid_risk is None:
            vid_risk = aggregate_window_scores(
                smoothed,
                method=str(self.profile_cfg.get("video_aggregation", "trimmed_mean_top_quantile")),
                top_quantile=float(self.profile_cfg.get("top_quantile", 0.80)),
            )

        valid_expert_count = sum(
            1 for o in expert_outputs.values() if o.status == ExpertStatus.AVAILABLE
        )
        missing_modalities = [
            f"{k}({o.status.value})"
            for k, o in expert_outputs.items()
            if o.status != ExpertStatus.AVAILABLE
        ]
        disagreements = [
            r.cross_modal_disagreement
            for r in feat_records
            if r.cross_modal_disagreement is not None
        ]
        vq_scores = [q.quality_score for q in v_qual if q.quality_score is not None]
        aq_scores = [q.quality_score for q in a_qual if q.quality_score is not None]

        extra_lims: list[str] = []
        if fusion_res.status != "AVAILABLE":
            extra_lims.append(f"Fusion network unavailable ({fusion_res.status}).")
        if ref_result.status == "NO_APPROVED_REFERENCES":
            extra_lims.append("No approved trusted reference media available for comparison.")

        decision = self.decision_policy.decide(
            calibrated_risk=vid_risk,
            is_calibrated=fusion_res.is_calibrated,
            valid_expert_count=valid_expert_count,
            max_expert_disagreement=max(disagreements) if disagreements else None,
            mean_visual_quality=(sum(vq_scores) / len(vq_scores)) if vq_scores else None,
            mean_audio_quality=(sum(aq_scores) / len(aq_scores)) if aq_scores else None,
            missing_modalities=missing_modalities,
            extra_limitations=extra_lims,
        )

        op_metrics = profiler.stop()
        model_versions: dict[str, str | None] = {
            k: o.checkpoint_id for k, o in expert_outputs.items()
        }
        model_versions["fusion"] = fusion_res.checkpoint_id

        report = ForensicReport(
            schema_version=OUTPUT_SCHEMA_VERSION,
            case_id=ingest.case_id,
            file=FileSummary(
                sha256=ingest.sha256,
                filename=ingest.filename,
                media_kind=ingest.media_kind,
                duration_seconds=duration,
                video_stream=ingest.has_video_stream,
                audio_stream=ingest.has_audio_stream,
                file_size_bytes=ingest.file_size_bytes,
                width=ingest.width,
                height=ingest.height,
            ),
            assessment=AssessmentSummary(
                label=decision.label.value,
                calibrated_manipulation_risk=decision.calibrated_manipulation_risk,
                threshold_profile=decision.threshold_profile,
                human_review_required=decision.human_review_required,
                escalation_reasons=decision.escalation_reasons,
                limitations=decision.limitations,
            ),
            provenance=ProvenanceSummary(
                status=provenance.status.value,
                validator=provenance.validator,
                signer=provenance.signer,
                details=provenance.details,
            ),
            experts={
                "visual": {
                    "status": visual_out.status.value,
                    "checkpoint": visual_out.checkpoint_id,
                    "class_mapping": visual_out.class_mapping,
                    "segments": [s.model_dump() for s in visual_out.segments],
                    "warnings": visual_out.warnings,
                    "error": visual_out.error,
                    "setup_hint": visual_out.setup_hint,
                },
                "audio": {
                    "status": audio_out.status.value,
                    "checkpoint": audio_out.checkpoint_id,
                    "class_mapping": audio_out.class_mapping,
                    "segments": [s.model_dump() for s in audio_out.segments],
                    "warnings": audio_out.warnings,
                    "error": audio_out.error,
                    "setup_hint": audio_out.setup_hint,
                },
                "temporal_av": {
                    "status": temporal_out.status.value,
                    "checkpoint": temporal_out.checkpoint_id,
                    "segments": [s.model_dump() for s in temporal_out.segments],
                    "warnings": temporal_out.warnings,
                    "error": temporal_out.error,
                    "setup_hint": temporal_out.setup_hint,
                    "license_note": temporal_out.license_note,
                },
                "reference": ref_result.model_dump(),
            },
            timeline=timeline_entries,
            merged_suspicious_segments=merged_segs,
            evidence=[e.model_dump() for e in ev_items],
            audit=AuditMetadata(
                pipeline_version=self.pipeline_version,
                output_schema_version=OUTPUT_SCHEMA_VERSION,
                feature_schema_version=FEATURE_SCHEMA_VERSION,
                created_at=datetime.now(timezone.utc).isoformat(),
                execution_mode=execution_mode,
                model_versions=model_versions,
                operational_metrics=op_metrics,
            ),
        )

        # 11. Save JSON + HTML evidence package + append-only audit log
        json_path = case_dir / "report.json"
        html_path = case_dir / "report.html"
        json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        render_html_report(report, html_path)

        self.audit_logger.record(
            event_type="CASE_ANALYZED",
            case_id=ingest.case_id,
            actor="system",
            payload={
                "sha256": ingest.sha256,
                "label": decision.label.value,
                "human_review_required": decision.human_review_required,
                "execution_mode": execution_mode,
                "report_json": str(json_path),
            },
        )
        return report, json_path, html_path
