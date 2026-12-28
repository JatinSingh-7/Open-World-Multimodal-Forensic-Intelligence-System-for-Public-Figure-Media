# Evaluation and Ablation Protocol

## 1. Metrics Reported

### Classification & Calibration
- **FPR** (authentic clips incorrectly flagged) and **FNR** (missed deepfakes) at explicitly stated validation-selected thresholds.
- **AUROC** and **AUPRC** (exact trapezoidal integration).
- **Precision, Recall, F1**, and confusion matrix (`TP`, `FP`, `TN`, `FN`).
- **EER** (Equal Error Rate) for audio anti-spoofing (ASVspoof protocols).
- **Brier Score** and **ECE** (Expected Calibration Error, 15 equal-width bins by default) before and after post-training calibration.
- **Bootstrap 95% Confidence Intervals** (deterministic seed).
- **Sliced Breakdowns**: per-dataset, per-generator, per-modality, and per-compression level (`clean`, `social_light`, `social_heavy`, `low_fps`).

### Temporal Localization
- **Temporal IoU** and boundary error (MAE on start/end timestamps).
- **Temporal AP@{0.5, 0.75, 0.95}** and **AR@{10, 20, 50, 100}** (compatible with LAV-DF conventions).

### Operational Performance
- Wall-clock latency (seconds), **seconds per media minute**, clips/hour throughput.
- Peak process RSS (`resource.getrusage` / `tracemalloc`) and peak CUDA VRAM (when GPU available).

## 2. Mandatory 10-Comparison Ablation Suite (`src/evaluation/ablations.py`)

1. `gend_pe_only` — GenD-PE visual expert alone.
2. `aasist_l_only` — AASIST-L audio expert alone.
3. `batfd_plus_only` — BA-TFD+ temporal localizer alone (when checkpoint & LAV-DF eval set available).
4. `optional_specialist_only` — F3-Net or Face X-ray alone (only if integrated).
5. `simple_calibrated_fusion` — Calibrated logistic regression / transparent MLP baseline.
6. `reliability_gated_fusion` — Proposed `ReliabilityGatedFusionNet`.
7. `fusion_no_quality` — Proposed fusion with quality features ablated.
8. `fusion_no_reference` — Proposed fusion with reference features ablated.
9. `fusion_no_temporal_av` — Proposed fusion with BA-TFD+/AV features ablated.
10. `fusion_missing_modality` — Proposed fusion evaluated with audio or visual modality masked/degraded.

Acceptance rule: the proposed fusion model is accepted as an improvement ONLY if it improves a clearly stated held-out metric or FPR/FNR operating-point tradeoff without unacceptable regressions elsewhere. Negative results must be preserved and reported.

## 3. Data Splitting & DF26 Holdout Lock
- Group by `source_video_id` AND `identity_id`/`speaker_id` (connected components).
- Hold out at least one unseen generator family.
- Fit `FeatureScaler` strictly on the training split; fit `TemperatureScaler`/`PlattScaler` and select thresholds strictly on the held-out calibration/validation split.
- **DF26** is strictly locked to final evaluation only — never used for training, fine-tuning, calibration, threshold tuning, or architecture selection.

## 4. Reviewer-Time Study Protocol (`src/evaluation/reviewer_study.py`)
- Randomized crossover study comparing manual media review vs. review assisted by the JSON/HTML forensic evidence package.
- Measures: completion time (seconds), decision agreement with ground truth / expert consensus, reviewer confidence (1–5), and error rate.
- Any synthetic harness output carries `"is_simulated": true` and must never be reported as real human study evidence.
