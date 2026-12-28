"""Train-only feature scaler with strict schema-version validation and JSON persistence."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from src.features.schema import ALL_NUMERIC_FEATURES, FEATURE_SCHEMA_VERSION, WindowFeatureRecord


class SchemaMismatchError(ValueError):
    """Raised when feature schema versions or column names do not match persisted artifacts."""


class FeatureScaler:
    """Fits mean/std strictly on non-null training-split observations per feature."""

    def __init__(
        self,
        schema_version: str = FEATURE_SCHEMA_VERSION,
        feature_names: list[str] | None = None,
    ) -> None:
        self.schema_version = schema_version
        self.feature_names = list(feature_names or ALL_NUMERIC_FEATURES)
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        self.fitted: bool = False

    def fit(self, train_records: list[WindowFeatureRecord]) -> "FeatureScaler":
        if not train_records:
            raise ValueError("Cannot fit FeatureScaler on empty training records.")
        for rec in train_records:
            if rec.schema_version != self.schema_version:
                raise SchemaMismatchError(
                    f"Schema mismatch: expected {self.schema_version}, got {rec.schema_version}"
                )
        for name in self.feature_names:
            vals = [
                float(v)
                for r in train_records
                if (v := getattr(r, name, None)) is not None and math.isfinite(float(v))
            ]
            if not vals:
                self.means[name] = 0.0
                self.stds[name] = 1.0
                self.counts[name] = 0
                continue
            mean_v = sum(vals) / len(vals)
            var = sum((x - mean_v) ** 2 for x in vals) / len(vals)
            std_v = math.sqrt(var)
            self.means[name] = mean_v
            self.stds[name] = std_v if std_v > 1e-6 else 1.0
            self.counts[name] = len(vals)
        self.fitted = True
        return self

    def transform_record(self, rec: WindowFeatureRecord) -> dict[str, float]:
        if not self.fitted:
            raise RuntimeError("FeatureScaler must be fitted before transform.")
        if rec.schema_version != self.schema_version:
            raise SchemaMismatchError(
                f"Schema mismatch: scaler={self.schema_version}, record={rec.schema_version}"
            )
        # Missing values map to 0.0 (the standardized training mean) ONLY paired with valid_mask=0
        # so masked softmax & downstream encoders explicitly know the entry is absent.
        out: dict[str, float] = {}
        for name in self.feature_names:
            raw = getattr(rec, name, None)
            if raw is None or not math.isfinite(float(raw)):
                out[name] = 0.0
            else:
                out[name] = (float(raw) - self.means[name]) / self.stds[name]
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "feature_names": self.feature_names,
            "means": self.means,
            "stds": self.stds,
            "counts": self.counts,
            "fitted": self.fitted,
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path, expected_schema_version: str = FEATURE_SCHEMA_VERSION) -> "FeatureScaler":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        sv = data.get("schema_version")
        if sv != expected_schema_version:
            raise SchemaMismatchError(
                f"Persisted scaler schema '{sv}' != expected '{expected_schema_version}'."
            )
        scaler = cls(schema_version=sv, feature_names=data["feature_names"])
        scaler.means = {k: float(v) for k, v in data["means"].items()}
        scaler.stds = {k: float(v) for k, v in data["stds"].items()}
        scaler.counts = {k: int(v) for k, v in data["counts"].items()}
        scaler.fitted = bool(data.get("fitted", True))
        return scaler
