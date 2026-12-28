"""Manifest schema preserving nullable labels (never coercing unknown labels to real)."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator


class ManifestRecord(BaseModel):
    sample_id: str
    dataset: str
    media_path: str | None = None
    audio_path: str | None = None
    video_path: str | None = None
    sha256: str | None = None

    # Labels remain None when unavailable; never default unknown to 0 ("real").
    label_video: int | None = None  # 0=real, 1=fake
    label_visual: int | None = None
    label_audio: int | None = None
    label_av: int | None = None

    manipulation_type: str | None = None
    generator_id: str | None = None
    source_video_id: str | None = None
    identity_id: str | None = None
    speaker_id: str | None = None

    segment_start_sec: float | None = None
    segment_end_sec: float | None = None
    segments: list[list[float]] = Field(default_factory=list)  # [[start, end], ...]

    fps: float | None = None
    width: int | None = None
    height: int | None = None
    codec: str | None = None
    bitrate: int | None = None
    duration_sec: float | None = None
    sample_rate: int | None = None

    compression_level: str | None = None
    post_processing: str | None = None
    official_split: str | None = None
    project_split: str | None = None
    oof_fold: int | None = None
    license_reference: str | None = None
    is_synthetic_fixture: bool = False

    @field_validator("label_video", "label_visual", "label_audio", "label_av")
    @classmethod
    def _validate_binary_or_none(cls, v: int | None) -> int | None:
        if v is None:
            return None
        if v not in (0, 1):
            raise ValueError(f"Binary labels must be 0, 1, or None (got {v!r}).")
        return v


def write_manifest_jsonl(records: list[ManifestRecord], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")
    return out


def read_manifest_jsonl(path: str | Path) -> list[ManifestRecord]:
    records: list[ManifestRecord] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(ManifestRecord.model_validate_json(stripped))
    return records


def write_manifest_csv(records: list[ManifestRecord], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(ManifestRecord.model_fields.keys())
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for rec in records:
            row = rec.model_dump()
            row["segments"] = json.dumps(row["segments"])
            writer.writerow(row)
    return out


def summarize_manifest(records: list[ManifestRecord]) -> dict[str, Any]:
    return {
        "total_records": len(records),
        "datasets": dict(Counter(r.dataset for r in records)),
        "label_video_counts": dict(Counter(str(r.label_video) for r in records)),
        "project_splits": dict(Counter(str(r.project_split) for r in records)),
        "official_splits": dict(Counter(str(r.official_split) for r in records)),
        "has_temporal_segments": sum(1 for r in records if r.segments or r.segment_start_sec is not None),
        "unknown_video_labels": sum(1 for r in records if r.label_video is None),
    }
