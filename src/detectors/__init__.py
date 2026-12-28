"""Detector adapters package."""

from src.detectors.audio.aasist_adapter import (
    AASISTAdapter,
    AASIST_BONAFIDE_INDEX,
    AASIST_CLASS_MAPPING,
    AASIST_SPOOF_INDEX,
    convert_aasist_logits_to_risk,
)
from src.detectors.base import BaseExpertAdapter, ExpertOutput, ExpertStatus, SegmentEvidence
from src.detectors.temporal.batfd_adapter import BATFDPlusAdapter, map_frame_proposal_to_seconds
from src.detectors.temporal.ftcn_adapter import FTCNAdapter
from src.detectors.visual.f3net_adapter import F3NetAdapter
from src.detectors.visual.gend_adapter import (
    GEND_CLASS_MAPPING,
    GEND_FAKE_INDEX,
    GenDAdapter,
    convert_gend_logits_to_risk,
)

__all__ = [
    "AASISTAdapter",
    "AASIST_BONAFIDE_INDEX",
    "AASIST_CLASS_MAPPING",
    "AASIST_SPOOF_INDEX",
    "BATFDPlusAdapter",
    "BaseExpertAdapter",
    "ExpertOutput",
    "ExpertStatus",
    "F3NetAdapter",
    "FTCNAdapter",
    "GEND_CLASS_MAPPING",
    "GEND_FAKE_INDEX",
    "GenDAdapter",
    "SegmentEvidence",
    "convert_aasist_logits_to_risk",
    "convert_gend_logits_to_risk",
    "map_frame_proposal_to_seconds",
]
