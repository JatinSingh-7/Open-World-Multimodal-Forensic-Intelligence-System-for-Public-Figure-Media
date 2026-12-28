"""C2PA Content Credentials inspection kept strictly orthogonal to deepfake detection."""

from __future__ import annotations

import json
import os
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

try:
    import c2pa  # type: ignore
    _HAS_C2PA = True
except ImportError:
    c2pa = None
    _HAS_C2PA = False


class ProvenanceStatus(str, Enum):
    VERIFIED = "VERIFIED"
    INVALID_SIGNATURE = "INVALID_SIGNATURE"
    ABSENT = "ABSENT"
    UNSUPPORTED_OR_UNREADABLE = "UNSUPPORTED_OR_UNREADABLE"
    VERIFIER_UNAVAILABLE = "VERIFIER_UNAVAILABLE"
    VERIFICATION_ERROR = "VERIFICATION_ERROR"


class ProvenanceReport(BaseModel):
    status: ProvenanceStatus
    validator: str | None = None
    manifest_present: bool | None = None
    signer: str | None = None
    trust_status: str | None = None
    assertions: list[str] = Field(default_factory=list)
    raw_markers_found: list[str] = Field(default_factory=list)
    details: list[str] = Field(default_factory=list)
    interpretation_note: str = (
        "Missing C2PA metadata is NOT evidence of manipulation; "
        "a valid C2PA credential confirms provenance chain integrity, NOT factual truth."
    )


def _scan_raw_c2pa_markers(path: Path, max_scan_bytes: int = 8 * 1024 * 1024) -> list[str]:
    """Read-only byte scan for C2PA/JUMBF markers when c2pa-python is not installed."""
    markers: list[str] = []
    size = path.stat().st_size
    try:
        with path.open("rb") as fh:
            head = fh.read(min(size, max_scan_bytes // 2))
            tail = b""
            if size > max_scan_bytes // 2:
                fh.seek(max(0, size - max_scan_bytes // 2))
                tail = fh.read(max_scan_bytes // 2)
        blob = head + tail
        for needle, label in (
            (b"c2pa", "c2pa_label"),
            (b"jumb", "jumbf_box"),
            (b"ca.manifest", "ca_manifest_marker"),
            (b"urn:c2pa", "c2pa_urn"),
        ):
            if needle in blob:
                markers.append(label)
    except OSError:
        return []
    return markers


class C2PAInspector:
    """Validates C2PA Content Credentials using official contentauth/c2pa-python when available."""

    def __init__(self, trust_anchors_path: str | Path | None = None) -> None:
        env_path = os.getenv("C2PA_TRUST_ANCHORS_PATH", "").strip()
        resolved = trust_anchors_path or (env_path if env_path else None)
        self.trust_anchors_path = Path(resolved) if resolved else None

    def inspect(self, file_path: str | Path) -> ProvenanceReport:
        path = Path(file_path).resolve()
        if not path.exists():
            return ProvenanceReport(
                status=ProvenanceStatus.VERIFICATION_ERROR,
                validator="c2pa-python" if _HAS_C2PA else None,
                details=[f"File not found: {path}"],
            )

        if not _HAS_C2PA:
            markers = _scan_raw_c2pa_markers(path)
            details = [
                "Official `c2pa-python` library is not installed in this runtime.",
                "Install with: pip install c2pa-python",
            ]
            if markers:
                details.append(
                    f"Raw container marker scan detected {markers}; cryptographic signature NOT verified."
                )
            else:
                details.append("No raw C2PA/JUMBF byte markers observed in scanned header/tail.")
            return ProvenanceReport(
                status=ProvenanceStatus.VERIFIER_UNAVAILABLE,
                validator=None,
                manifest_present=None,
                raw_markers_found=markers,
                details=details,
            )

        try:
            settings = None
            if self.trust_anchors_path and self.trust_anchors_path.exists():
                anchors = self.trust_anchors_path.read_text(encoding="utf-8")
                settings = c2pa.Settings.from_dict(
                    {
                        "verify": {"verify_cert_anchors": True},
                        "trust": {"trust_anchors": anchors},
                    }
                )

            with c2pa.Context(settings) as context:
                with c2pa.Reader(str(path), context=context) as reader:
                    raw_json = reader.detailed_json()

            data: dict[str, Any] = json.loads(raw_json) if isinstance(raw_json, str) else dict(raw_json)
            active_id = data.get("active_manifest")
            manifests = data.get("manifests") or {}
            active = manifests.get(active_id, {}) if active_id else {}
            validation_status = data.get("validation_status") or []
            error_codes = [
                str(entry.get("code", ""))
                for entry in validation_status
                if isinstance(entry, dict) and entry.get("code")
            ]

            sig_info = active.get("signature_info") or {}
            signer = sig_info.get("issuer") or sig_info.get("common_name")
            assertions = [
                str(a.get("label", ""))
                for a in (active.get("assertions") or [])
                if isinstance(a, dict) and a.get("label")
            ]

            invalid_hits = [
                code
                for code in error_codes
                if any(tok in code.lower() for tok in ("mismatch", "invalid", "untrusted", "expired", "revoked"))
            ]
            if invalid_hits:
                return ProvenanceReport(
                    status=ProvenanceStatus.INVALID_SIGNATURE,
                    validator="c2pa-python",
                    manifest_present=True,
                    signer=signer,
                    trust_status="validation_issues",
                    assertions=assertions,
                    details=[f"C2PA validation reported issues: {invalid_hits}"],
                )

            trust_status = "trusted_anchor_verified" if settings is not None else "signature_parsed_no_trust_bundle"
            return ProvenanceReport(
                status=ProvenanceStatus.VERIFIED,
                validator="c2pa-python",
                manifest_present=True,
                signer=signer,
                trust_status=trust_status,
                assertions=assertions,
                details=[f"Active manifest: {active_id}"],
            )
        except Exception as exc:
            msg = str(exc)
            lowered = msg.lower()
            if "no jumbf" in lowered or "no claim" in lowered or "not found" in lowered:
                return ProvenanceReport(
                    status=ProvenanceStatus.ABSENT,
                    validator="c2pa-python",
                    manifest_present=False,
                    details=["No embedded C2PA manifest found in file."],
                )
            if "unsupported" in lowered or "mime" in lowered or "format" in lowered:
                return ProvenanceReport(
                    status=ProvenanceStatus.UNSUPPORTED_OR_UNREADABLE,
                    validator="c2pa-python",
                    manifest_present=None,
                    details=[f"Format unsupported or unreadable by C2PA reader: {msg}"],
                )
            return ProvenanceReport(
                status=ProvenanceStatus.VERIFICATION_ERROR,
                validator="c2pa-python",
                manifest_present=None,
                details=[f"C2PA verification error: {type(exc).__name__}: {msg}"],
            )
