# Implementation Status (`2026-12-28`)

Branch: `feat/forensic-intelligence-mvp`  
Execution Host Inspected: **Remote Linux CPU Devbox (`devbox`, Ubuntu 24.04.5 LTS, 4 vCPUs, 15.64 GiB RAM, 84.84 GiB free disk, NO CUDA GPU, NO PyPI/HF outbound DNS)**. See [`docs/environment_report.md`](environment_report.md).

## Component Status

| Component | Status | Notes |
| --- | --- | --- |
| Project layout, `.gitignore`, `.env.example`, `pyproject.toml`, YAML configs + stdlib fallback loader | **COMPLETE** | Verified by unit tests. |
| Isolated env pins (`core`, `gend`, `aasist`, `batfd`, `ftcn`) & `scripts/setup_windows_envs.ps1` | **COMPLETE** | Pins verified directly against upstream GitHub repos. |
| Research notes, dataset license matrix, architecture Mermaid diagrams, evaluation protocol, model card | **COMPLETE** | Checked `2026-12-28`. |
| Secure intake (`src/ingest/intake.py`): magic bytes, Pillow/PyAV validation, SHA-256, immutable original | **COMPLETE** | Tested with image & MKV AV fixtures. |
| C2PA provenance inspector (`src/provenance/c2pa_inspector.py`) | **PARTIAL (SDK absent here)** | Official `c2pa-python` path implemented; falls back cleanly to `VERIFIER_UNAVAILABLE` + read-only raw marker scan when `c2pa` is not installed. |
| PyAV media decoder, PTS sync, VFR/rotation/multi-track handling (`src/preprocessing/media.py`) | **COMPLETE** | Works numpy-free via PyAV 19.0.2 + Pillow 13.0.0. Standalone `ffmpeg`/`ffprobe` binaries absent here (optional enrichment). |
| Timestamp sliding windows, visual quality/IoU tracking, audio SNR/clipping/exact AASIST 64,600 pad | **COMPLETE** | Verified by unit tests. Official GenD `RetinaFace` ONNX hook wired via `FACE_DETECTOR_PATH` / `artifacts/checkpoints/det_10g.onnx` + `gend_bridge`. |
| Manifest schema (nullable labels), dataset adapters, connected-component `LeakageSafeSplitter`, DF26 lock | **COMPLETE** | DF26 hard-block enforced & tested. |
| Robustness transforms (`src/datasets/robustness.py`) | **COMPLETE** | Re-encodes video/audio degradations via PyAV + Pillow. |
| GenD-PE visual adapter (`src/detectors/visual/gend_adapter.py`) | **ADAPTER COMPLETE / CHECKPOINT UNAVAILABLE** | Verified `0=real, 1=fake` mapping, `gend_bridge` (`src` collision fix), official 5-landmark `align_face`, digest cache key, and faceless-frame skipping (`UNAVAILABLE` if no faces). Cannot run neural inference here (missing `torch`, `transformers`, `timm`, repo, HF network). |
| AASIST-L audio adapter (`src/detectors/audio/aasist_adapter.py`) | **ADAPTER COMPLETE / CHECKPOINT UNAVAILABLE** | Verified `0=spoof, 1=bonafide` mapping, `AASIST-L.conf` (85,306 params), and `AASIST_CHECKPOINT_PATH` env var precedence. Cannot run neural inference here (missing `torch`, `AASIST-L.pth`, repo). |
| BA-TFD+ isolated adapter + worker (`batfd_adapter.py`, `scripts/workers/batfd_worker.py`) | **ADAPTER COMPLETE / WORKER STUBBED** | Subprocess JSON IPC contract and timestamp mapping complete. Upstream LAV-DF 512-frame tensor hook must be verified against local checkout inside Python 3.10 `.venv-batfd`. `CC BY-NC 4.0`. |
| Optional F3-Net / FTCN adapters | **DISABLED BY FLAG** | Explicitly marked `UNAVAILABLE` pending ablation / legacy Docker setup. |
| Trusted Reference Library + dHash/Audio-Envelope DTW Matcher (`src/reference/`) | **COMPLETE** | Verified detecting spliced divergent segment; identity support segregated. |
| Feature schema v1.0.0, train-only `FeatureScaler`, JSONL store (`src/features/`) | **COMPLETE** | Strict schema-version rejection tested. |
| `ReliabilityGatedFusionNet` (PyTorch) + `MultiTaskForensicLoss` + `FusionTrainer` + `gend_finetune.py` | **CODE COMPLETE / UNTRAINED** | Masked softmax, temporal GRU/Transformer, device guard, synthetic-fixture save guard implemented. PyTorch runtime unavailable here; **zero checkpoints saved**. |
| Post-training calibration (`TemperatureScaler`, `PlattScaler`, ECE, Brier, thresholds) & `DecisionPolicy` | **COMPLETE** | Pure-Python exact optimizers tested. |
| Evaluation metrics (AUROC, AUPRC, EER, FPR/FNR, Brier, ECE, CIs, Temporal AP/AR), 10-ablation runner, operational profiler, simulated reviewer protocol | **COMPLETE** | Tested on synthetic fixtures only (clearly tagged). |
| Grounded explainability (real thumbnails, SVG envelope, ViT rollout hook), Section 13 JSON v1.0.0, HTML report, hash-chained audit log | **COMPLETE** | Smoke JSON/HTML generated cleanly. |
| 11-stage `ForensicPipeline`, Click CLI, standalone scripts, FastAPI service | **COMPLETE** | Verified via unit + in-process ASGI integration tests + CLI smoke run. |

## Measured Verification Results (This VM — Software Only)
- `python3 -m compileall -q src scripts tests` -> **exit 0**.
- `python3 -m unittest discover -s tests -v` -> **Ran 27 tests in 5.711s — OK** (0 warnings).
- `python3 scripts/export_logits.py --help` -> **exit 0**.
- CLI smoke inference (`scripts/run_inference.py` on synthetic MKV fixture): generated `artifacts/reports/smoke_sample/report.json` (`label="INCONCLUSIVE_REVIEW_REQUIRED"`, `calibrated_manipulation_risk=null`, `human_review_required=true`, `provenance.status="VERIFIER_UNAVAILABLE"`, `reference.status="MATCH_FOUND"`) and `report.html` + 8 thumbnails + `audio_envelope.svg`.
- CLI smoke evaluation (`scripts/evaluate.py` on synthetic feature splits): generated `artifacts/reports/smoke_eval_synthetic.json` with `data_origin="SYNTHETIC_FIXTURE_ONLY_NOT_REAL_BENCHMARK_METRICS"` and all 10 ablation keys (`4_optional_specialist_only` marked `SKIPPED_NOT_INTEGRATED`).
- `artifacts/checkpoints/`: **does not exist (zero fabricated model weights)**.
- Real deepfake benchmark AUROC / FPR / FNR / EER / AP: **NOT MEASURED YET** (blocked by missing GPU, PyPI/HF network, checkpoints, and licensed datasets).

## Integrated Fixes (`forensic-fixed.zip`, `2026-12-29`)
- Added `src/detectors/gend_bridge.py` (`load_gend_file`) to isolate `yermandy/GenD` imports from this project's `src` package namespace.
- Added UTF-8 BOM-safe `_load_dotenv()` in `src/__init__.py` without overriding already-set environment variables.
- Wired official GenD `RetinaFace` ONNX detection (`FACE_DETECTOR_PATH` / `artifacts/checkpoints/det_10g.onnx`) in `src/preprocessing/visual.py` and 5-landmark `align_face`, frame/window/bbox digest cache key, and faceless-frame skipping (`UNAVAILABLE` when no faces found) in `src/detectors/visual/gend_adapter.py`.
- Gave `AASIST_CHECKPOINT_PATH` environment variable precedence over the constructor default in `src/detectors/audio/aasist_adapter.py`.
- Fixed window-level supervision in `scripts/extract_features.py`: fake videos without segment timestamps now set `label_window=None` (only real videos set `0`).
- Added `scripts/export_logits.py` (validation logits export for `scripts/calibrate.py`), `environments/requirements-inference.txt`, `scripts/setup_inference.ps1`, `.gitignore` entry for `external/`, and updated `README.md`.
- Cleared model env vars in `tests/integration/test_pipeline_and_api.py` and `test_missing_dependencies_return_unavailable`, and added unit tests for `load_gend_file`, `AASIST_CHECKPOINT_PATH` precedence, and `_load_dotenv`.

## Blockers in This Remote Runtime
1. **No CUDA GPU / no `nvidia-smi`**: GPU training and fast backbone inference cannot run on `devbox`.
2. **Restricted outbound network**: `pypi.org`, `huggingface.co`, `raw.githubusercontent.com`, and `archive.ubuntu.com` fail DNS resolution (only `github.com` reachable). Cannot install `torch`, `transformers`, `timm`, `c2pa-python`, `numpy`, or download checkpoints here.
3. **No licensed datasets mounted**: FaceForensics++, Celeb-DF v2, FakeAVCeleb, ASVspoof 5, LAV-DF, AV-Deepfake1M, SynthForensics, and DF26 are not present on disk (most require request forms, EULA acceptance, or HF terms).
4. **No standalone `ffmpeg`/`ffprobe` binaries** (mitigated for core decoding by bundled PyAV `libav*`).

## Exact Next Commands on Windows 11 + RTX 4050 (6 GB VRAM)
1. Pull branch `feat/forensic-intelligence-mvp` and run `.\scripts\setup_windows_envs.ps1`.
2. Download `AASIST-L.pth`, clone `yermandy/GenD` and `clovaai/aasist`, and configure `.env`.
3. Download lawful datasets you have approved access to (starting with **ASVspoof 5** from Zenodo `14498691` and **LAV-DF** / **FakeAVCeleb** after terms acceptance).
4. Run `scripts/inspect_environment.py`, `scripts/prepare_datasets.py`, `scripts/extract_features.py`, `scripts/train_fusion.py`, `scripts/calibrate.py`, and `scripts/evaluate.py`.
5. Keep **DF26** strictly locked until architecture, preprocessing, and thresholds are frozen.
