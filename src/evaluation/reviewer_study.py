"""Reproducible reviewer-time study protocol and clearly labeled simulated task harness."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any


@dataclass
class ReviewerTrialResult:
    case_id: str
    condition: str  # "manual_only" | "evidence_assisted"
    completion_time_sec: float
    correct_decision: bool
    confidence_1_to_5: int


class ReviewerStudyProtocol:
    """Computes paired reviewer efficiency metrics; marks synthetic runs `is_simulated=True`."""

    @staticmethod
    def summarize(trials: list[ReviewerTrialResult], is_simulated: bool) -> dict[str, Any]:
        manual = [t for t in trials if t.condition == "manual_only"]
        assisted = [t for t in trials if t.condition == "evidence_assisted"]
        if not manual or not assisted:
            raise ValueError("Need both manual_only and evidence_assisted trials.")

        def _stats(items: list[ReviewerTrialResult]) -> dict[str, float]:
            n = len(items)
            return {
                "n_trials": n,
                "mean_time_sec": round(sum(t.completion_time_sec for t in items) / n, 2),
                "accuracy": round(sum(1 for t in items if t.correct_decision) / n, 4),
                "error_rate": round(sum(1 for t in items if not t.correct_decision) / n, 4),
                "mean_confidence": round(sum(t.confidence_1_to_5 for t in items) / n, 2),
            }

        m_stats = _stats(manual)
        a_stats = _stats(assisted)
        pct_reduction = (
            round(100.0 * (m_stats["mean_time_sec"] - a_stats["mean_time_sec"]) / m_stats["mean_time_sec"], 2)
            if m_stats["mean_time_sec"] > 0
            else 0.0
        )
        return {
            "is_simulated": is_simulated,
            "label": "SIMULATED_HARNESS_NOT_REAL_USER_STUDY" if is_simulated else "HUMAN_REVIEWER_STUDY",
            "manual_only": m_stats,
            "evidence_assisted": a_stats,
            "time_reduction_pct": pct_reduction,
        }

    @classmethod
    def run_simulated_demo(cls, n_cases: int = 20, seed: int = 42) -> dict[str, Any]:
        """Deterministic protocol smoke test ONLY — never report as real user-study evidence."""
        rng = random.Random(seed)
        trials: list[ReviewerTrialResult] = []
        for i in range(n_cases):
            cid = f"sim_case_{i:03d}"
            trials.append(
                ReviewerTrialResult(
                    case_id=cid,
                    condition="manual_only",
                    completion_time_sec=round(rng.uniform(110.0, 220.0), 2),
                    correct_decision=rng.random() < 0.75,
                    confidence_1_to_5=rng.randint(2, 4),
                )
            )
            trials.append(
                ReviewerTrialResult(
                    case_id=cid,
                    condition="evidence_assisted",
                    completion_time_sec=round(rng.uniform(35.0, 95.0), 2),
                    correct_decision=rng.random() < 0.85,
                    confidence_1_to_5=rng.randint(3, 5),
                )
            )
        return cls.summarize(trials, is_simulated=True)
