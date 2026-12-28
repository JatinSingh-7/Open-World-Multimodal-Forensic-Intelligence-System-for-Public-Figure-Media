"""Feature record JSONL storage and schema-validated loading."""

from __future__ import annotations

from pathlib import Path

from src.features.schema import FEATURE_SCHEMA_VERSION, WindowFeatureRecord
from src.features.scaler import SchemaMismatchError


def save_feature_records_jsonl(records: list[WindowFeatureRecord], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")
    return out


def load_feature_records_jsonl(
    path: str | Path, expected_schema_version: str = FEATURE_SCHEMA_VERSION
) -> list[WindowFeatureRecord]:
    out: list[WindowFeatureRecord] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            rec = WindowFeatureRecord.model_validate_json(stripped)
            if rec.schema_version != expected_schema_version:
                raise SchemaMismatchError(
                    f"Feature schema mismatch: expected {expected_schema_version}, got {rec.schema_version}."
                )
            out.append(rec)
    return out
