"""Typed base contract for isolated forensic expert adapters."""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ExpertStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    UNAVAILABLE = "UNAVAILABLE"
    DEGRADED = "DEGRADED"
    FAILED = "FAILED"


class SegmentEvidence(BaseModel):
    window_index: int | None = None
    start_seconds: float
    end_seconds: float
    manipulation_prob: float | None = None  # Never substitute 0.0 for missing
    confidence: float | None = None
    raw_logits: list[float] | None = None
    embedding: list[float] | None = None
    stats: dict[str, float | int | None] = Field(default_factory=dict)
    valid_count: int = 0
    quality_warnings: list[str] = Field(default_factory=list)


class ExpertOutput(BaseModel):
    expert_name: str
    modality: str
    status: ExpertStatus
    checkpoint_id: str | None = None
    checkpoint_revision: str | None = None
    preprocessing_version: str | None = None
    class_mapping: dict[str, str] = Field(default_factory=dict)
    segments: list[SegmentEvidence] = Field(default_factory=list)
    raw_logits: list[list[float]] = Field(default_factory=list)
    embeddings_summary: dict[str, Any] = Field(default_factory=dict)
    execution_time_ms: float = 0.0
    device: str | None = None
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)
    license_note: str | None = None
    setup_hint: str | None = None


def softmax_probs(logits: list[float]) -> list[float]:
    if not logits:
        raise ValueError("Cannot compute softmax over empty logits.")
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    denom = sum(exps)
    return [e / denom for e in exps]


def compute_stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "mean": None,
            "max": None,
            "median": None,
            "std": None,
            "p90": None,
            "trend": None,
            "count": 0,
        }
    s = sorted(values)
    n = len(s)
    mean_v = sum(values) / n
    var = sum((v - mean_v) ** 2 for v in values) / n
    mid = n // 2
    med = s[mid] if n % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])
    p90_idx = min(n - 1, max(0, int(math.ceil(0.9 * n)) - 1))
    trend = (values[-1] - values[0]) if n >= 2 else 0.0
    return {
        "mean": round(mean_v, 6),
        "max": round(s[-1], 6),
        "median": round(med, 6),
        "std": round(math.sqrt(var), 6),
        "p90": round(s[p90_idx], 6),
        "trend": round(trend, 6),
        "count": n,
    }


class BaseExpertAdapter(ABC):
    """All specialist adapters inherit exception isolation and availability checks."""

    expert_name: str = "base"
    modality: str = "unknown"

    @abstractmethod
    def check_environment(self) -> tuple[bool, str]:
        """Return (is_available, diagnostic_message)."""

    def is_available(self) -> bool:
        ok, _ = self.check_environment()
        return ok

    @abstractmethod
    def _run_inference(self, **kwargs: Any) -> ExpertOutput:
        """Execute specialist inference and return typed ExpertOutput."""

    def infer(self, **kwargs: Any) -> ExpertOutput:
        t0 = time.perf_counter()
        ok, msg = self.check_environment()
        if not ok:
            return ExpertOutput(
                expert_name=self.expert_name,
                modality=self.modality,
                status=ExpertStatus.UNAVAILABLE,
                error=None,
                warnings=[msg],
                setup_hint=msg,
                execution_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        try:
            out = self._run_inference(**kwargs)
            if out.execution_time_ms == 0.0:
                out.execution_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return out
        except Exception as exc:
            return ExpertOutput(
                expert_name=self.expert_name,
                modality=self.modality,
                status=ExpertStatus.FAILED,
                error=f"{type(exc).__name__}: {exc}",
                execution_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
