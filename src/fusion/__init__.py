"""Reliability-gated fusion network, baselines, postprocessing, and decision policy."""

from src.fusion.baseline import PurePythonLogisticBaseline
from src.fusion.decision import AssessmentLabel, DecisionOutcome, DecisionPolicy
from src.fusion.inference import FusionInferenceResult, FusionRunner
from src.fusion.network import (
    EXPERT_NAMES,
    FusionConfig,
    MultiTaskForensicLoss,
    ReliabilityGatedFusionNet,
    TORCH_AVAILABLE,
    masked_softmax_py,
)
from src.fusion.postprocess import aggregate_window_scores, merge_suspicious_segments, smooth_scores

__all__ = [
    "AssessmentLabel",
    "DecisionOutcome",
    "DecisionPolicy",
    "EXPERT_NAMES",
    "FusionConfig",
    "FusionInferenceResult",
    "FusionRunner",
    "MultiTaskForensicLoss",
    "PurePythonLogisticBaseline",
    "ReliabilityGatedFusionNet",
    "TORCH_AVAILABLE",
    "aggregate_window_scores",
    "masked_softmax_py",
    "merge_suspicious_segments",
    "smooth_scores",
]
