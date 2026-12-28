"""Perceptual visual (dHash) + audio-envelope + DTW reference sequence alignment.

Keeps source-content alignment strictly separate from identity-similarity support.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import BaseModel, Field

from src.preprocessing.media import DecodedAudio, DecodedFrame, decode_media_streams
from src.reference.library import ReferenceRecord, TrustedReferenceLibrary


def compute_dhash64(img: Image.Image) -> int:
    """Compute 64-bit difference hash (dHash) using Pillow only."""
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    px = list(gray.get_flattened_data()) if hasattr(gray, "get_flattened_data") else list(gray.getdata())
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            if px[offset + col] > px[offset + col + 1]:
                bits |= 1 << (row * 8 + col)
    return bits


def hamming_similarity(a: int, b: int) -> float:
    dist = (a ^ b).bit_count()
    return 1.0 - (dist / 64.0)


def compute_audio_envelope(audio: DecodedAudio | None, bins_per_sec: float = 2.0) -> list[float]:
    if audio is None or not audio.samples:
        return []
    hop = max(1, int(round(audio.sample_rate / bins_per_sec)))
    env: list[float] = []
    for i in range(0, len(audio.samples), hop):
        seg = audio.samples[i : i + hop]
        rms = math.sqrt(sum(v * v for v in seg) / len(seg))
        env.append(rms)
    peak = max(env) if env else 1.0
    if peak > 1e-8:
        env = [e / peak for e in env]
    return env


def dtw_align_similarity(seq_a: list[float], seq_b: list[float], dist_fn: Any) -> tuple[float, list[tuple[int, int, float]]]:
    """Simple Dynamic Time Warping alignment returning mean similarity and warped path."""
    n, m = len(seq_a), len(seq_b)
    if n == 0 or m == 0:
        return 0.0, []
    inf = float("inf")
    dp = [[inf] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = float(dist_fn(seq_a[i - 1], seq_b[j - 1]))
            best_prev = (dp[i - 1][j - 1], (i - 1, j - 1))
            if dp[i - 1][j] < best_prev[0]:
                best_prev = (dp[i - 1][j], (i - 1, j))
            if dp[i][j - 1] < best_prev[0]:
                best_prev = (dp[i][j - 1], (i, j - 1))
            dp[i][j] = cost + best_prev[0]
            back[i][j] = best_prev[1]
    path: list[tuple[int, int, float]] = []
    ci, cj = n, m
    while ci > 0 and cj > 0:
        c = float(dist_fn(seq_a[ci - 1], seq_b[cj - 1]))
        path.append((ci - 1, cj - 1, max(0.0, 1.0 - c)))
        prev = back[ci][cj]
        if prev is None:
            break
        ci, cj = prev
    path.reverse()
    mean_sim = sum(p[2] for p in path) / len(path) if path else 0.0
    return mean_sim, path


class AlignedRegion(BaseModel):
    query_start_seconds: float
    query_end_seconds: float
    ref_start_seconds: float
    ref_end_seconds: float
    similarity: float


class DivergentInterval(BaseModel):
    query_start_seconds: float
    query_end_seconds: float
    mean_similarity: float
    modality: str


class ReferenceMatch(BaseModel):
    reference_id: str
    source_url: str
    source_org: str
    public_figure_label: str
    sha256: str
    approved_by: str | None = None
    match_method: str
    overall_match_score: float
    visual_similarity: float | None = None
    audio_similarity: float | None = None
    match_coverage: float
    aligned_regions: list[AlignedRegion] = Field(default_factory=list)
    divergent_intervals: list[DivergentInterval] = Field(default_factory=list)


class IdentitySupportRecord(BaseModel):
    """Explicitly segregated from manipulation evidence (preserving identity != authentic)."""

    status: str = "UNAVAILABLE"
    face_identity_similarity: float | None = None
    speaker_identity_similarity: float | None = None
    supporting_evidence_only: bool = True
    note: str = (
        "High face or voice identity similarity does NOT prove authenticity; "
        "convincing face swaps and voice clones intentionally preserve identity."
    )


class ReferenceComparisonResult(BaseModel):
    status: str  # MATCH_FOUND | NO_MATCH_FOUND | NO_APPROVED_REFERENCES
    matches: list[ReferenceMatch] = Field(default_factory=list)
    best_match_score: float | None = None
    best_match_coverage: float | None = None
    identity_support: IdentitySupportRecord = Field(default_factory=IdentitySupportRecord)
    warnings: list[str] = Field(default_factory=list)


class ReferenceMatcher:
    """Aligns query media against approved reference items using dHash + audio envelope + DTW."""

    def __init__(
        self,
        match_threshold: float = 0.65,
        divergence_threshold: float = 0.70,
        sample_fps: float = 2.0,
    ) -> None:
        self.match_threshold = match_threshold
        self.divergence_threshold = divergence_threshold
        self.sample_fps = sample_fps

    def compare_against_records(
        self,
        query_frames: list[DecodedFrame],
        query_audio: DecodedAudio | None,
        references: list[ReferenceRecord],
    ) -> ReferenceComparisonResult:
        approved = [r for r in references if r.verification_status == "APPROVED"]
        if not approved:
            return ReferenceComparisonResult(status="NO_APPROVED_REFERENCES")

        q_hashes = [(f.pts_seconds, compute_dhash64(f.image)) for f in query_frames]
        q_env = compute_audio_envelope(query_audio, bins_per_sec=2.0)

        matches: list[ReferenceMatch] = []
        warnings: list[str] = []

        for ref in approved:
            ref_path = Path(ref.media_path)
            if not ref_path.exists():
                warnings.append(f"reference_media_missing:{ref.reference_id}")
                continue
            is_img = ref_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
            try:
                _, r_frames, r_audio, _ = decode_media_streams(
                    ref_path, is_image=is_img, sample_fps=self.sample_fps, max_frames=600
                )
            except Exception as exc:
                warnings.append(f"reference_decode_failed:{ref.reference_id}:{exc}")
                continue

            v_sim: float | None = None
            a_sim: float | None = None
            aligned: list[AlignedRegion] = []
            divergent: list[DivergentInterval] = []
            matched_steps = 0
            total_steps = 0

            if q_hashes and r_frames:
                r_hashes = [(f.pts_seconds, compute_dhash64(f.image)) for f in r_frames]
                v_sim, v_path = dtw_align_similarity(
                    [h for _, h in q_hashes],
                    [h for _, h in r_hashes],
                    lambda ha, hb: 1.0 - hamming_similarity(ha, hb),
                )
                total_steps += len(v_path)
                for qi, ri, sim in v_path:
                    qt = q_hashes[qi][0]
                    rt = r_hashes[ri][0]
                    if sim >= self.divergence_threshold:
                        matched_steps += 1
                        aligned.append(
                            AlignedRegion(
                                query_start_seconds=round(qt, 3),
                                query_end_seconds=round(qt + (1.0 / self.sample_fps), 3),
                                ref_start_seconds=round(rt, 3),
                                ref_end_seconds=round(rt + (1.0 / self.sample_fps), 3),
                                similarity=round(sim, 4),
                            )
                        )
                    else:
                        divergent.append(
                            DivergentInterval(
                                query_start_seconds=round(qt, 3),
                                query_end_seconds=round(qt + (1.0 / self.sample_fps), 3),
                                mean_similarity=round(sim, 4),
                                modality="visual",
                            )
                        )

            if q_env and r_audio is not None:
                r_env = compute_audio_envelope(r_audio, bins_per_sec=2.0)
                if r_env:
                    a_sim, _ = dtw_align_similarity(q_env, r_env, lambda ea, eb: abs(ea - eb))

            components = [c for c in (v_sim, a_sim) if c is not None]
            if not components:
                continue
            overall = sum(components) / len(components)
            coverage = (matched_steps / float(total_steps)) if total_steps > 0 else (a_sim or 0.0)
            if overall >= self.match_threshold or (v_sim is not None and v_sim >= self.match_threshold):
                matches.append(
                    ReferenceMatch(
                        reference_id=ref.reference_id,
                        source_url=ref.source_url,
                        source_org=ref.source_org,
                        public_figure_label=ref.public_figure_label,
                        sha256=ref.sha256,
                        approved_by=ref.approved_by,
                        match_method="dhash64_audio_envelope_dtw_v1",
                        overall_match_score=round(overall, 4),
                        visual_similarity=round(v_sim, 4) if v_sim is not None else None,
                        audio_similarity=round(a_sim, 4) if a_sim is not None else None,
                        match_coverage=round(coverage, 4),
                        aligned_regions=aligned[:50],
                        divergent_intervals=_merge_divergent(divergent),
                    )
                )

        matches.sort(key=lambda m: m.overall_match_score, reverse=True)
        return ReferenceComparisonResult(
            status="MATCH_FOUND" if matches else "NO_MATCH_FOUND",
            matches=matches,
            best_match_score=matches[0].overall_match_score if matches else None,
            best_match_coverage=matches[0].match_coverage if matches else None,
            warnings=warnings,
        )

    def compare(
        self,
        query_frames: list[DecodedFrame],
        query_audio: DecodedAudio | None,
        library: TrustedReferenceLibrary,
        public_figure_label: str | None = None,
    ) -> ReferenceComparisonResult:
        refs = library.list_approved(public_figure_label=public_figure_label)
        return self.compare_against_records(query_frames, query_audio, refs)


def _merge_divergent(items: list[DivergentInterval], gap: float = 0.6) -> list[DivergentInterval]:
    if not items:
        return []
    ordered = sorted(items, key=lambda d: d.query_start_seconds)
    merged: list[DivergentInterval] = []
    cur = ordered[0]
    sims = [cur.mean_similarity]
    for nxt in ordered[1:]:
        if nxt.modality == cur.modality and nxt.query_start_seconds <= cur.query_end_seconds + gap:
            cur = DivergentInterval(
                query_start_seconds=cur.query_start_seconds,
                query_end_seconds=max(cur.query_end_seconds, nxt.query_end_seconds),
                mean_similarity=0.0,
                modality=cur.modality,
            )
            sims.append(nxt.mean_similarity)
        else:
            cur.mean_similarity = round(sum(sims) / len(sims), 4)
            merged.append(cur)
            cur = nxt
            sims = [nxt.mean_similarity]
    cur.mean_similarity = round(sum(sims) / len(sims), 4)
    merged.append(cur)
    return merged
