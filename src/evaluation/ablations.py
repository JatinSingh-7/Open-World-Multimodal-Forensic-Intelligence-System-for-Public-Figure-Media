"""Mandatory 10-comparison ablation runner (Section 8).

Never fabricates benchmark claims: clearly labels whether evaluated on real expert features
or a synthetic software-smoke fixture.
"""

from __future__ import annotations

from typing import Any

from src.calibration.calibrator import TemperatureScaler
from src.evaluation.metrics import compute_classification_metrics
from src.features.scaler import FeatureScaler
from src.features.schema import (
    ALL_NUMERIC_FEATURES,
    AUDIO_FEATURE_NAMES,
    QUALITY_FEATURE_NAMES,
    REFERENCE_FEATURE_NAMES,
    TEMPORAL_AV_FEATURE_NAMES,
    VISUAL_FEATURE_NAMES,
    WindowFeatureRecord,
)
from src.fusion.baseline import PurePythonLogisticBaseline


def _extract_matrix(
    records: list[WindowFeatureRecord],
    scaler: FeatureScaler,
    cols: list[str],
    drop_modality: str | None = None,
) -> tuple[list[list[float]], list[int]]:
    X: list[list[float]] = []
    y: list[int] = []
    for r in records:
        label = r.label_window if r.label_window is not None else r.label_video
        if label is None:
            continue
        tr = scaler.transform_record(r)
        row: list[float] = []
        for k in cols:
            if drop_modality == "audio" and k in AUDIO_FEATURE_NAMES:
                row.append(0.0)
            elif drop_modality == "visual" and k in VISUAL_FEATURE_NAMES:
                row.append(0.0)
            else:
                row.append(tr[k])
        X.append(row)
        y.append(int(label))
    return X, y


class AblationSuiteRunner:
    """Runs the 10 specified comparisons on identical train/val/test feature records."""

    def run_all(
        self,
        train_records: list[WindowFeatureRecord],
        val_records: list[WindowFeatureRecord],
        test_records: list[WindowFeatureRecord],
        threshold: float = 0.5,
    ) -> dict[str, Any]:
        is_synthetic = any(
            r.is_synthetic_fixture for r in (train_records + val_records + test_records)
        )
        scaler = FeatureScaler().fit(train_records)

        specs: list[tuple[str, list[str], str | None, str]] = [
            ("1_gend_pe_only", VISUAL_FEATURE_NAMES, None, "visual_only"),
            ("2_aasist_l_only", AUDIO_FEATURE_NAMES, None, "audio_only"),
            ("3_batfd_plus_only", TEMPORAL_AV_FEATURE_NAMES, None, "temporal_only"),
            ("4_optional_specialist_only", [], None, "not_integrated_disabled_by_flag"),
            ("5_simple_calibrated_fusion", VISUAL_FEATURE_NAMES + AUDIO_FEATURE_NAMES, None, "logistic_baseline"),
            ("6_full_feature_fusion_baseline", ALL_NUMERIC_FEATURES, None, "full_logistic_proxy_until_torch_gpu"),
            (
                "7_fusion_without_quality",
                [c for c in ALL_NUMERIC_FEATURES if c not in QUALITY_FEATURE_NAMES],
                None,
                "ablation_no_quality",
            ),
            (
                "8_fusion_without_reference",
                [c for c in ALL_NUMERIC_FEATURES if c not in REFERENCE_FEATURE_NAMES],
                None,
                "ablation_no_reference",
            ),
            (
                "9_fusion_without_temporal_av",
                [c for c in ALL_NUMERIC_FEATURES if c not in TEMPORAL_AV_FEATURE_NAMES],
                None,
                "ablation_no_temporal_av",
            ),
            ("10_fusion_missing_audio_modality", ALL_NUMERIC_FEATURES, "audio", "degraded_audio_masked"),
        ]

        results: dict[str, Any] = {}
        for name, cols, drop_mod, note in specs:
            if not cols:
                results[name] = {"status": "SKIPPED_NOT_INTEGRATED", "note": note}
                continue
            X_tr, y_tr = _extract_matrix(train_records, scaler, cols)
            X_va, y_va = _extract_matrix(val_records, scaler, cols)
            X_te, y_te = _extract_matrix(test_records, scaler, cols, drop_modality=drop_mod)
            if len(set(y_tr)) < 2 or len(set(y_te)) < 2:
                results[name] = {"status": "INSUFFICIENT_CLASSES", "note": note}
                continue
            clf = PurePythonLogisticBaseline(l2=0.05, lr=0.15, epochs=250).fit(X_tr, y_tr)
            test_logits = clf.predict_logits(X_te)
            if X_va and len(set(y_va)) >= 2:
                val_logits = clf.predict_logits(X_va)
                cal = TemperatureScaler().fit(val_logits, y_va, fit_split="val")
                cal_probs = [cal.calibrate_logit(z) for z in test_logits]
                cal_info: dict[str, Any] | None = {"temperature": cal.temperature, "ece_after": cal.ece_after}
            else:
                cal_probs = clf.predict_proba(X_te)
                cal_info = None
            metrics = compute_classification_metrics(cal_probs, y_te, threshold=threshold, with_ci=True)
            results[name] = {
                "status": "OK",
                "note": note,
                "calibration": cal_info,
                "metrics": metrics,
            }

        return {
            "data_origin": "SYNTHETIC_FIXTURE_ONLY_NOT_REAL_BENCHMARK_METRICS" if is_synthetic else "REAL_FEATURE_DATASET",
            "warning": (
                "Generated on synthetic software-smoke features. Do NOT cite as real deepfake detection accuracy."
                if is_synthetic
                else "Logistic proxy shown where PyTorch GPU checkpoint is not trained; run full PyTorch ablation on RTX 4050."
            ),
            "comparisons": results,
        }
