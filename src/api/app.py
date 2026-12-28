"""FastAPI moderator-triage API service preserving privacy headers and audit logging."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from src.pipeline.runner import ForensicPipeline
from src.reference.library import TrustedReferenceLibrary
from src.reporting.audit_log import AuditLogger


class ReviewDisposition(BaseModel):
    reviewer_id: str
    decision: str  # ESCALATE | DISMISS_LOW_EVIDENCE | NEEDS_MORE_CONTEXT
    notes: str = ""


def create_app(
    configs_dir: str | Path = "configs",
    reports_dir: str | Path | None = None,
    reference_library_path: str | Path | None = None,
    audit_log_path: str | Path | None = None,
) -> FastAPI:
    app = FastAPI(
        title="Open-World Multimodal Forensic Intelligence System",
        version="0.1.0",
        description="Moderator-triage evidence packaging API (Problem 5 — India AI Fest 2027).",
    )
    pipeline = ForensicPipeline(
        configs_dir=configs_dir,
        reference_library_path=reference_library_path,
        audit_log_path=audit_log_path,
    )
    if reports_dir is not None:
        pipeline.reports_dir = Path(reports_dir)
    pipeline.reports_dir.mkdir(parents=True, exist_ok=True)
    audit = pipeline.audit_logger
    ref_lib: TrustedReferenceLibrary = pipeline.ref_lib

    @app.middleware("http")
    async def privacy_headers(request: Any, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        cases = sorted(
            [p.parent.name for p in pipeline.reports_dir.glob("*/report.json")],
            reverse=True,
        )[:25]
        rows = "".join(
            f'<li><a href="/v1/cases/{cid}/report">{cid}</a> '
            f'(<a href="/v1/cases/{cid}">JSON</a>)</li>'
            for cid in cases
        ) or "<li>No cases analyzed yet.</li>"
        return (
            "<!doctype html><html><head><meta charset='utf-8'><title>Forensic Review Queue</title></head>"
            "<body style='font-family:sans-serif;max-width:860px;margin:24px auto;padding:0 16px;'>"
            "<h1>Forensic Intelligence — Moderator Review Queue</h1>"
            "<p>Triage support only. Use <code>POST /v1/analyze</code> to submit media or inspect existing cases below.</p>"
            f"<ul>{rows}</ul></body></html>"
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": pipeline.pipeline_version,
            "experts": {
                "visual": pipeline.visual_adapter.check_environment()[0],
                "audio": pipeline.audio_adapter.check_environment()[0],
                "temporal_av": pipeline.temporal_adapter.check_environment()[0],
            },
            "fusion_checkpoint_present": pipeline.fusion_runner.checkpoint_path.exists(),
        }

    @app.post("/v1/analyze")
    async def analyze(
        file: UploadFile = File(...),
        public_figure_label: str | None = Form(None),
        audio_track_index: int = Form(0),
    ) -> JSONResponse:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Missing upload filename.")
        suffix = Path(file.filename).suffix.lower()
        with tempfile.TemporaryDirectory(prefix="forensic_upload_") as td:
            tmp_path = Path(td) / f"upload{suffix}"
            with tmp_path.open("wb") as out_fh:
                shutil.copyfileobj(file.file, out_fh)
            try:
                report, _, _ = pipeline.analyze_file(
                    tmp_path,
                    audio_track_index=audio_track_index,
                    public_figure_label=public_figure_label,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(status_code=200, content=report.model_dump())

    @app.get("/v1/cases/{case_id}")
    async def get_case(case_id: str) -> JSONResponse:
        jp = pipeline.reports_dir / case_id / "report.json"
        if not jp.exists():
            raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
        return JSONResponse(content=json.loads(jp.read_text(encoding="utf-8")))

    @app.get("/v1/cases/{case_id}/report", response_class=HTMLResponse)
    async def get_case_html(case_id: str) -> HTMLResponse:
        hp = pipeline.reports_dir / case_id / "report.html"
        if not hp.exists():
            raise HTTPException(status_code=404, detail=f"HTML report for '{case_id}' not found.")
        return HTMLResponse(content=hp.read_text(encoding="utf-8"))

    @app.post("/v1/cases/{case_id}/review")
    async def record_review(case_id: str, body: ReviewDisposition) -> dict[str, Any]:
        jp = pipeline.reports_dir / case_id / "report.json"
        if not jp.exists():
            raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
        entry = audit.record(
            event_type="MODERATOR_REVIEW_DISPOSITION",
            case_id=case_id,
            actor=body.reviewer_id,
            payload={"decision": body.decision, "notes": body.notes},
        )
        return {"recorded": True, "audit_entry_hash": entry["entry_hash"]}

    @app.get("/v1/references")
    async def list_references() -> dict[str, Any]:
        return {"references": [r.model_dump() for r in ref_lib.list_all()]}

    @app.post("/v1/references")
    async def register_reference(
        reference_id: str = Form(...),
        media_path: str = Form(...),
        source_url: str = Form(...),
        source_org: str = Form(...),
        public_figure_label: str = Form(...),
        license_permission: str = Form(...),
        approved_by: str = Form(...),
        capture_or_publication_date: str | None = Form(None),
    ) -> dict[str, Any]:
        try:
            rec = ref_lib.register(
                reference_id=reference_id,
                media_path=media_path,
                source_url=source_url,
                source_org=source_org,
                public_figure_label=public_figure_label,
                license_permission=license_permission,
                approved_by=approved_by,
                capture_or_publication_date=capture_or_publication_date,
                verification_status="APPROVED",
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        audit.record("REFERENCE_REGISTERED", reference_id, actor=approved_by, payload={"sha256": rec.sha256})
        return rec.model_dump()

    return app


app = create_app()
