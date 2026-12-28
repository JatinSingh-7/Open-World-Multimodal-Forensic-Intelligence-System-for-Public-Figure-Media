"""Evaluation package."""

from src.evaluation.ablations import AblationSuiteRunner
from src.evaluation.metrics import (
    bootstrap_ci,
    compute_auprc,
    compute_auroc,
    compute_classification_metrics,
    compute_eer,
    compute_sliced_metrics,
    compute_temporal_localization_metrics,
    confusion_matrix_at_threshold,
    temporal_iou,
)
from src.evaluation.operational import OperationalProfiler
from src.evaluation.reviewer_study import ReviewerStudyProtocol, ReviewerTrialResult

__all__ = [
    "AblationSuiteRunner",
    "OperationalProfiler",
    "ReviewerStudyProtocol",
    "ReviewerTrialResult",
    "bootstrap_ci",
    "compute_auprc",
    "compute_auroc",
    "compute_classification_metrics",
    "compute_eer",
    "compute_sliced_metrics",
    "compute_temporal_localization_metrics",
    "confusion_matrix_at_threshold",
    "temporal_iou",
]
