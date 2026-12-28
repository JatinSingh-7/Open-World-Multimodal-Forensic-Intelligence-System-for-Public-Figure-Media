"""Versioned feature contract, builder, scaler, and storage."""

from src.features.builder import build_window_features
from src.features.scaler import FeatureScaler, SchemaMismatchError
from src.features.schema import (
    ALL_NUMERIC_FEATURES,
    AUDIO_FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    QUALITY_FEATURE_NAMES,
    REFERENCE_FEATURE_NAMES,
    TEMPORAL_AV_FEATURE_NAMES,
    VISUAL_FEATURE_NAMES,
    WindowFeatureRecord,
)
from src.features.store import load_feature_records_jsonl, save_feature_records_jsonl

__all__ = [
    "ALL_NUMERIC_FEATURES",
    "AUDIO_FEATURE_NAMES",
    "FEATURE_SCHEMA_VERSION",
    "FeatureScaler",
    "QUALITY_FEATURE_NAMES",
    "REFERENCE_FEATURE_NAMES",
    "SchemaMismatchError",
    "TEMPORAL_AV_FEATURE_NAMES",
    "VISUAL_FEATURE_NAMES",
    "WindowFeatureRecord",
    "build_window_features",
    "load_feature_records_jsonl",
    "save_feature_records_jsonl",
]
