"""Trusted reference intelligence package."""

from src.reference.library import ReferenceRecord, TrustedReferenceLibrary
from src.reference.matcher import (
    AlignedRegion,
    DivergentInterval,
    IdentitySupportRecord,
    ReferenceComparisonResult,
    ReferenceMatch,
    ReferenceMatcher,
    compute_dhash64,
    hamming_similarity,
)

__all__ = [
    "AlignedRegion",
    "DivergentInterval",
    "IdentitySupportRecord",
    "ReferenceComparisonResult",
    "ReferenceMatch",
    "ReferenceMatcher",
    "ReferenceRecord",
    "TrustedReferenceLibrary",
    "compute_dhash64",
    "hamming_similarity",
]
