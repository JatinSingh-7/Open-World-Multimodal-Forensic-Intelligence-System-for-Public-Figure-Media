"""Temporal window smoothing, hysteresis segment merging, and validated video aggregation."""

from __future__ import annotations

import math
from typing import Any


def smooth_scores(scores: list[float | None], window: int = 3) -> list[float | None]:
    if window <= 1 or len(scores) <= 1:
        return list(scores)
    half = window // 2
    out: list[float | None] = []
    for i, val in enumerate(scores):
        if val is None:
            out.append(None)
            continue
        nbrs = [
            s
            for s in scores[max(0, i - half) : min(len(scores), i + half + 1)]
            if s is not None
        ]
        out.append(round(sum(nbrs) / len(nbrs), 6) if nbrs else None)
    return out


def merge_suspicious_segments(
    windows: list[dict[str, Any]],
    threshold: float,
    min_duration_sec: float = 1.0,
    hysteresis_gap_sec: float = 1.0,
) -> list[dict[str, Any]]:
    """Merge adjacent suspicious windows while retaining original unmerged scores separately."""
    hits = [
        w for w in windows
        if w.get("risk_score") is not None and float(w["risk_score"]) >= threshold
    ]
    if not hits:
        return []
    hits.sort(key=lambda w: float(w["start_seconds"]))
    merged: list[dict[str, Any]] = []
    cur_start = float(hits[0]["start_seconds"])
    cur_end = float(hits[0]["end_seconds"])
    cur_scores = [float(hits[0]["risk_score"])]
    cur_ids = [hits[0].get("window_index")]

    for h in hits[1:]:
        hs = float(h["start_seconds"])
        he = float(h["end_seconds"])
        if hs <= cur_end + hysteresis_gap_sec:
            cur_end = max(cur_end, he)
            cur_scores.append(float(h["risk_score"]))
            cur_ids.append(h.get("window_index"))
        else:
            if (cur_end - cur_start) >= min_duration_sec:
                merged.append(
                    {
                        "start_seconds": round(cur_start, 3),
                        "end_seconds": round(cur_end, 3),
                        "duration_seconds": round(cur_end - cur_start, 3),
                        "mean_risk": round(sum(cur_scores) / len(cur_scores), 6),
                        "max_risk": round(max(cur_scores), 6),
                        "window_indices": cur_ids,
                    }
                )
            cur_start, cur_end = hs, he
            cur_scores = [float(h["risk_score"])]
            cur_ids = [h.get("window_index")]

    if (cur_end - cur_start) >= min_duration_sec:
        merged.append(
            {
                "start_seconds": round(cur_start, 3),
                "end_seconds": round(cur_end, 3),
                "duration_seconds": round(cur_end - cur_start, 3),
                "mean_risk": round(sum(cur_scores) / len(cur_scores), 6),
                "max_risk": round(max(cur_scores), 6),
                "window_indices": cur_ids,
            }
        )
    return merged


def aggregate_window_scores(
    scores: list[float | None],
    method: str = "trimmed_mean_top_quantile",
    top_quantile: float = 0.80,
) -> float | None:
    """Aggregate window probabilities without relying blindly on a single noisy max spike."""
    valid = sorted(float(s) for s in scores if s is not None)
    if not valid:
        return None
    if len(valid) == 1:
        return round(valid[0], 6)
    if method == "mean":
        return round(sum(valid) / len(valid), 6)
    # Default: mean of upper tail above top_quantile (robust to single-frame glitches yet catches partials)
    start_idx = max(0, min(len(valid) - 1, int(math.floor(top_quantile * len(valid)))))
    tail = valid[start_idx:]
    return round(sum(tail) / len(tail), 6)
