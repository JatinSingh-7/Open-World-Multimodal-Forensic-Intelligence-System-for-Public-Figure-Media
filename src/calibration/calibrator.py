"""Post-training probability calibration (temperature & Platt scaling) and threshold selection."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


def sigmoid(z: float) -> float:
    if z >= 0.0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)
    e = math.exp(z)
    return e / (1.0 + e)


def _nll(probs: list[float], labels: list[int]) -> float:
    eps = 1e-12
    total = 0.0
    for p, y in zip(probs, labels):
        pc = max(eps, min(1.0 - eps, p))
        total -= y * math.log(pc) + (1 - y) * math.log(1.0 - pc)
    return total / max(1, len(labels))


def compute_brier_score(probs: list[float], labels: list[int]) -> float:
    if not probs or len(probs) != len(labels):
        raise ValueError("probs and labels must be non-empty and equal length.")
    return sum((p - float(y)) ** 2 for p, y in zip(probs, labels)) / len(probs)


def compute_ece(probs: list[float], labels: list[int], num_bins: int = 15) -> float:
    """Expected Calibration Error with equal-width probability bins."""
    if not probs or len(probs) != len(labels):
        raise ValueError("probs and labels must be non-empty and equal length.")
    n = len(probs)
    ece = 0.0
    for b in range(num_bins):
        lo = b / num_bins
        hi = (b + 1) / num_bins
        idxs = [
            i for i, p in enumerate(probs)
            if (p >= lo and (p < hi if b < num_bins - 1 else p <= hi))
        ]
        if not idxs:
            continue
        mean_conf = sum(probs[i] for i in idxs) / len(idxs)
        mean_acc = sum(float(labels[i]) for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(mean_conf - mean_acc)
    return ece


class CalibrationArtifact(BaseModel):
    method: str  # "temperature" | "platt"
    temperature: float = 1.0
    platt_a: float = 1.0
    platt_b: float = 0.0
    fit_split: str = "calibration"
    n_samples: int = 0
    brier_before: float | None = None
    brier_after: float | None = None
    ece_before: float | None = None
    ece_after: float | None = None
    notes: list[str] = Field(default_factory=list)

    def calibrate_logit(self, logit: float) -> float:
        if self.method == "temperature":
            return sigmoid(logit / max(self.temperature, 1e-4))
        return sigmoid(self.platt_a * logit + self.platt_b)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationArtifact":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class TemperatureScaler:
    """Fits scalar temperature T > 0 minimizing negative log-likelihood on a calibration split."""

    def fit(
        self, logits: list[float], labels: list[int], fit_split: str = "calibration"
    ) -> CalibrationArtifact:
        if not logits or len(logits) != len(labels):
            raise ValueError("logits and labels must be non-empty and equal length.")
        raw_probs = [sigmoid(z) for z in logits]
        brier_before = compute_brier_score(raw_probs, labels)
        ece_before = compute_ece(raw_probs, labels)

        # Log-space grid search followed by golden-section refinement for robust global minimum
        def obj(log_t: float) -> float:
            t = math.exp(log_t)
            return _nll([sigmoid(z / t) for z in logits], labels)

        grid = [math.log(0.1) + i * (math.log(10.0) - math.log(0.1)) / 80.0 for i in range(81)]
        best_lt = min(grid, key=obj)
        lo = best_lt - 0.15
        hi = best_lt + 0.15
        phi = (math.sqrt(5.0) - 1.0) / 2.0
        for _ in range(40):
            c = hi - phi * (hi - lo)
            d = lo + phi * (hi - lo)
            if obj(c) < obj(d):
                hi = d
            else:
                lo = c
        best_t = math.exp(0.5 * (lo + hi))
        cal_probs = [sigmoid(z / best_t) for z in logits]
        return CalibrationArtifact(
            method="temperature",
            temperature=round(best_t, 6),
            fit_split=fit_split,
            n_samples=len(labels),
            brier_before=round(brier_before, 6),
            brier_after=round(compute_brier_score(cal_probs, labels), 6),
            ece_before=round(ece_before, 6),
            ece_after=round(compute_ece(cal_probs, labels), 6),
        )


class PlattScaler:
    """Fits affine logit scaling sigmoid(a * z + b) via gradient descent."""

    def fit(
        self, logits: list[float], labels: list[int], fit_split: str = "calibration", lr: float = 0.05, epochs: int = 400
    ) -> CalibrationArtifact:
        if not logits or len(logits) != len(labels):
            raise ValueError("logits and labels must be non-empty and equal length.")
        raw_probs = [sigmoid(z) for z in logits]
        brier_before = compute_brier_score(raw_probs, labels)
        ece_before = compute_ece(raw_probs, labels)

        a, b = 1.0, 0.0
        n = len(labels)
        for _ in range(epochs):
            ga = 0.0
            gb = 0.0
            for z, y in zip(logits, labels):
                err = sigmoid(a * z + b) - float(y)
                ga += err * z
                gb += err
            a -= lr * (ga / n)
            b -= lr * (gb / n)
        cal_probs = [sigmoid(a * z + b) for z in logits]
        return CalibrationArtifact(
            method="platt",
            platt_a=round(a, 6),
            platt_b=round(b, 6),
            fit_split=fit_split,
            n_samples=len(labels),
            brier_before=round(brier_before, 6),
            brier_after=round(compute_brier_score(cal_probs, labels), 6),
            ece_before=round(ece_before, 6),
            ece_after=round(compute_ece(cal_probs, labels), 6),
        )


def select_operating_thresholds(
    probs: list[float],
    labels: list[int],
    target_max_fpr: float = 0.05,
    target_max_fnr: float = 0.05,
) -> dict[str, Any]:
    """Find low (low-FNR) and high (low-FPR) operating thresholds on validation split."""
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Need both positive and negative validation examples to select thresholds.")

    candidates = [round(i / 200.0, 4) for i in range(1, 200)]

    def rates(thr: float) -> tuple[float, float]:
        fp = sum(1 for p, y in zip(probs, labels) if y == 0 and p >= thr)
        fn = sum(1 for p, y in zip(probs, labels) if y == 1 and p < thr)
        return fp / n_neg, fn / n_pos

    high_thr = 0.99
    high_fpr, high_fnr = rates(high_thr)
    for thr in candidates:
        fpr, fnr = rates(thr)
        if fpr <= target_max_fpr:
            high_thr, high_fpr, high_fnr = thr, fpr, fnr
            break

    low_thr = 0.01
    low_fpr, low_fnr = rates(low_thr)
    for thr in reversed(candidates):
        fpr, fnr = rates(thr)
        if fnr <= target_max_fnr:
            low_thr, low_fpr, low_fnr = thr, fpr, fnr
            break

    return {
        "target_max_fpr": target_max_fpr,
        "target_max_fnr": target_max_fnr,
        "high_threshold": high_thr,
        "high_threshold_fpr": round(high_fpr, 6),
        "high_threshold_fnr": round(high_fnr, 6),
        "low_threshold": low_thr,
        "low_threshold_fpr": round(low_fpr, 6),
        "low_threshold_fnr": round(low_fnr, 6),
    }
