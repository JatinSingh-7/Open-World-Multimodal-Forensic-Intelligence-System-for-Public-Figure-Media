"""Auditable curated reference library (never scrapes untrusted web media)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from src.ingest.intake import compute_sha256

VerificationStatus = Literal["APPROVED", "PENDING", "REVOKED"]


class ReferenceRecord(BaseModel):
    reference_id: str
    media_path: str
    source_url: str
    source_org: str
    capture_or_publication_date: str | None = None
    public_figure_label: str
    license_permission: str
    verification_status: VerificationStatus = "PENDING"
    sha256: str
    approved_by: str | None = None
    approved_at: str | None = None
    notes: list[str] = Field(default_factory=list)


class TrustedReferenceLibrary:
    """Stores curated trusted-source reference records with operator approval provenance."""

    def __init__(self, library_path: str | Path = "data/reference_library.json") -> None:
        self.library_path = Path(library_path)
        self._records: dict[str, ReferenceRecord] = {}
        if self.library_path.exists():
            self._load()

    def _load(self) -> None:
        raw = json.loads(self.library_path.read_text(encoding="utf-8"))
        for item in raw.get("references", []):
            rec = ReferenceRecord.model_validate(item)
            self._records[rec.reference_id] = rec

    def _save(self) -> None:
        self.library_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0.0",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "references": [r.model_dump() for r in self._records.values()],
        }
        self.library_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def register(
        self,
        reference_id: str,
        media_path: str | Path,
        source_url: str,
        source_org: str,
        public_figure_label: str,
        license_permission: str,
        approved_by: str | None = None,
        capture_or_publication_date: str | None = None,
        verification_status: VerificationStatus = "APPROVED",
    ) -> ReferenceRecord:
        path = Path(media_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Reference media not found: {path}")
        if verification_status == "APPROVED" and not approved_by:
            raise ValueError("APPROVED reference records require an auditable `approved_by` operator name.")
        if not source_url or not source_org or not license_permission:
            raise ValueError("source_url, source_org, and license_permission are required.")
        rec = ReferenceRecord(
            reference_id=reference_id,
            media_path=str(path),
            source_url=source_url,
            source_org=source_org,
            capture_or_publication_date=capture_or_publication_date,
            public_figure_label=public_figure_label,
            license_permission=license_permission,
            verification_status=verification_status,
            sha256=compute_sha256(path),
            approved_by=approved_by,
            approved_at=datetime.now(timezone.utc).isoformat() if verification_status == "APPROVED" else None,
        )
        self._records[rec.reference_id] = rec
        self._save()
        return rec

    def list_approved(self, public_figure_label: str | None = None) -> list[ReferenceRecord]:
        out = [r for r in self._records.values() if r.verification_status == "APPROVED"]
        if public_figure_label:
            target = public_figure_label.lower().strip()
            out = [r for r in out if r.public_figure_label.lower().strip() == target]
        return out

    def list_all(self) -> list[ReferenceRecord]:
        return list(self._records.values())

    def get(self, reference_id: str) -> ReferenceRecord | None:
        return self._records.get(reference_id)
