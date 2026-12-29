"""Integration tests for full 11-stage ForensicPipeline and FastAPI ASGI endpoints."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from scripts.generate_smoke_fixtures import create_synthetic_av_clip
import os

# These tests check behaviour without models, so ignore any model paths set on this machine.
for _key in ("GEND_REPO_PATH", "AASIST_REPO_PATH", "BATFD_REPO_PATH", "FACE_DETECTOR_PATH"):
    os.environ[_key] = ""

from src.api.app import create_app
from src.pipeline.runner import ForensicPipeline
from src.reference.library import TrustedReferenceLibrary


async def _asgi_request(
    app: Any,
    method: str,
    path: str,
    headers: list[tuple[bytes, bytes]] | None = None,
    body: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers or [],
    }
    sent = False
    status_code = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(msg: dict[str, Any]) -> None:
        nonlocal status_code
        if msg["type"] == "http.response.start":
            status_code = int(msg["status"])
            for k, v in msg.get("headers", []):
                resp_headers[k.decode("latin1").lower()] = v.decode("latin1")
        elif msg["type"] == "http.response.body":
            chunks.append(msg.get("body", b""))

    await app(scope, receive, send)
    return status_code, resp_headers, b"".join(chunks)


def _multipart_upload(field: str, filename: str, content: bytes, content_type: str = "application/octet-stream") -> tuple[str, bytes]:
    boundary = "----ForensicTestBoundary12345"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("utf-8")
    return f"multipart/form-data; boundary={boundary}", body


class TestPipelineAndAPI(unittest.TestCase):
    def test_full_pipeline_json_contract_and_html_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ref_clip = create_synthetic_av_clip(Path(td) / "ref.mkv", duration_sec=4.0, fps=4)
            query_clip = create_synthetic_av_clip(Path(td) / "query.mkv", duration_sec=4.0, fps=4, splice_window=(2.0, 3.0))
            lib_path = Path(td) / "ref_lib.json"
            TrustedReferenceLibrary(lib_path).register(
                reference_id="ref_01",
                media_path=ref_clip,
                source_url="https://example.org/official",
                source_org="Official Broadcaster",
                public_figure_label="Test Figure",
                license_permission="Authorized",
                approved_by="qa_reviewer",
            )
            pipe = ForensicPipeline(
                reference_library_path=lib_path,
                audit_log_path=Path(td) / "audit.jsonl",
            )
            report, jp, hp = pipe.analyze_file(
                query_clip,
                output_dir=Path(td) / "out",
                public_figure_label="Test Figure",
                execution_mode="synthetic_smoke_fixture",
                case_id="case_smoke_001",
            )
            data = json.loads(jp.read_text(encoding="utf-8"))
            self.assertEqual(data["case_id"], "case_smoke_001")
            self.assertIsNone(data["assessment"]["calibrated_manipulation_risk"])
            self.assertEqual(data["assessment"]["label"], "INCONCLUSIVE_REVIEW_REQUIRED")
            self.assertTrue(data["assessment"]["human_review_required"])
            self.assertEqual(data["experts"]["visual"]["status"], "UNAVAILABLE")
            self.assertEqual(data["experts"]["audio"]["status"], "UNAVAILABLE")
            self.assertEqual(data["experts"]["temporal_av"]["status"], "UNAVAILABLE")
            self.assertEqual(data["experts"]["reference"]["status"], "MATCH_FOUND")
            self.assertTrue(len(data["timeline"]) >= 3)
            self.assertIsNone(data["timeline"][0]["risk_score"])
            self.assertTrue(hp.exists())
            self.assertIn("SYNTHETIC_SMOKE_FIXTURE", hp.read_text(encoding="utf-8"))
            self.assertTrue((Path(td) / "audit.jsonl").exists())

    def test_fastapi_endpoints_in_process_without_httpx(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clip = create_synthetic_av_clip(Path(td) / "upload.mkv", duration_sec=2.0, fps=4)
            app = create_app(
                reports_dir=Path(td) / "reports",
                reference_library_path=Path(td) / "refs.json",
                audit_log_path=Path(td) / "audit.jsonl",
            )
            code, hdrs, body = asyncio.run(_asgi_request(app, "GET", "/health"))
            self.assertEqual(code, 200)
            self.assertEqual(hdrs.get("cache-control"), "no-store")
            self.assertEqual(json.loads(body)["status"], "ok")

            ctype, mbody = _multipart_upload("file", "upload.mkv", clip.read_bytes(), "video/x-matroska")
            code, _, body = asyncio.run(
                _asgi_request(
                    app,
                    "POST",
                    "/v1/analyze",
                    headers=[(b"content-type", ctype.encode("ascii"))],
                    body=mbody,
                )
            )
            self.assertEqual(code, 200)
            case_data = json.loads(body)
            cid = case_data["case_id"]

            code_get, _, _ = asyncio.run(_asgi_request(app, "GET", f"/v1/cases/{cid}"))
            self.assertEqual(code_get, 200)
            code_html, _, hbody = asyncio.run(_asgi_request(app, "GET", f"/v1/cases/{cid}/report"))
            self.assertEqual(code_html, 200)
            self.assertIn(b"Forensic Evidence Package", hbody)

            rev_payload = json.dumps({"reviewer_id": "mod_1", "decision": "ESCALATE", "notes": "Needs human check"}).encode("utf-8")
            code_rev, _, rbody = asyncio.run(
                _asgi_request(
                    app,
                    "POST",
                    f"/v1/cases/{cid}/review",
                    headers=[(b"content-type", b"application/json")],
                    body=rev_payload,
                )
            )
            self.assertEqual(code_rev, 200)
            self.assertTrue(json.loads(rbody)["recorded"])


if __name__ == "__main__":
    unittest.main()
