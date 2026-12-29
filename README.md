# Open-World Multimodal Forensic Intelligence System for Public-Figure Media

> **Current Status (`2026-12-28`, Branch `feat/forensic-intelligence-mvp`)**:
> End-to-end orchestration pipeline, media decoding/sync, provenance adapter, dataset/leakage governance, isolated specialist adapters, PyTorch `ReliabilityGatedFusionNet`, calibration, evaluation/10-ablation suite, grounded explainability, JSON+HTML reports, Click CLI, and FastAPI service are **implemented and verified with 24 passing `unittest` tests on CPU**.
> **No neural model checkpoints are bundled or trained yet**: this remote devbox has no CUDA GPU and no outbound PyPI/Hugging Face access. See [`docs/implementation_status.md`](docs/implementation_status.md) and [`docs/environment_report.md`](docs/environment_report.md).

Built for **India AI Fest 2027 — Problem 5** (*Detecting Deepfakes and Synthetic Content of Public Figures*). Designed for **evidence-led forensic triage and human moderation**, NOT autonomous real/fake proof.

## Key Design Principles
- **Result Labels**: `LOW_MANIPULATION_EVIDENCE` (never `"verified authentic"`), `SUSPICIOUS_MANIPULATION_EVIDENCE`, and `INCONCLUSIVE_REVIEW_REQUIRED`.
- **Orthogonal Provenance**: C2PA Content Credentials are reported separately in `provenance.status`; missing credentials are NOT evidence of manipulation, and valid signatures do NOT prove factual truth.
- **Verified Class Mappings**:
  - `yermandy/GenD` (`GenD_PE_L`): `0 = real`, `1 = fake` (`p_fake = softmax(logits)[1]`)
  - `clovaai/aasist` (`AASIST-L`): `0 = spoof`, `1 = bonafide` (`p_spoof = softmax(logits)[0]`)
- **Missingness Safety**: Unavailable/failed experts emit `null` in JSON and `0.0` in explicit validity masks; `ReliabilityGatedFusionNet` excludes missing experts from the softmax denominator.
- **Supporting Identity Only**: Face/voice identity similarity is strictly segregated inside `reference.identity_support` (`supporting_evidence_only: true`).
- **DF26 Strict Holdout Lock**: `src/datasets/splitter.py` hard-blocks `df26` from `train`, `val`, and `calibration` splits.

## Architecture & Docs
- [`docs/architecture.md`](docs/architecture.md) — 11-stage pipeline & `ReliabilityGatedFusionNet` diagrams
- [`docs/research_notes.md`](docs/research_notes.md) — Verified official repo/checkpoint specs & licenses
- [`docs/dataset_licenses.md`](docs/dataset_licenses.md) — Dataset availability, access, and licensing matrix
- [`docs/evaluation_protocol.md`](docs/evaluation_protocol.md) — Metrics, 10-ablation suite, DF26 lock, reviewer study
- [`docs/model_card.md`](docs/model_card.md) — Intended use, limitations, prohibited claims
- [`docs/environment_report.md`](docs/environment_report.md) — Verified hardware/tooling check of execution host
- [`docs/implementation_status.md`](docs/implementation_status.md) — Complete vs. partial vs. blocked items & next commands

## Windows 11 (RTX 4050 6 GB VRAM) Setup — Isolated Environments

Incompatible research dependencies are kept in **separate virtual environments** (`environments/`):

```powershell
# 1. Create isolated venvs (.venv-core, .venv-gend, .venv-aasist, optional .venv-batfd Python 3.10)
.\scripts\setup_windows_envs.ps1

# 2. Configure local environment variables
Copy-Item .env.example .env

# 3. Install CUDA PyTorch into .venv-core for fusion training/inference (check CUDA version via nvidia-smi)
.\.venv-core\Scripts\pip.exe install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 4. Clone official expert repos outside/next to project (keep vendor code untouched)
git clone https://github.com/yermandy/GenD.git ..\external\GenD
git clone https://github.com/clovaai/aasist.git ..\external\aasist
# Optional (CC BY-NC 4.0, requires Python 3.10 .venv-batfd):
git clone https://github.com/ControlNet/LAV-DF.git ..\external\LAV-DF

# 5. Download official MIT AASIST-L checkpoint (426 KB) into artifacts\checkpoints\
New-Item -ItemType Directory -Force artifacts\checkpoints | Out-Null
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/clovaai/aasist/main/models/weights/AASIST-L.pth" -OutFile "artifacts\checkpoints\AASIST-L.pth"

# 6. Inspect actual GPU/CUDA/FFmpeg environment
.\.venv-core\Scripts\python.exe scripts\inspect_environment.py --output docs\environment_report.md
```

Set `GEND_REPO_PATH=..\external\GenD`, `AASIST_REPO_PATH=..\external\aasist`, and (optional) `BATFD_PYTHON_EXE`, `BATFD_REPO_PATH`, `BATFD_CHECKPOINT_PATH` in `.env` or your shell.

## Quick setup for analysis (one environment)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_inference.ps1
.\.venv\Scripts\python.exe scripts\run_inference.py path\to\video.mp4 --output-dir artifacts\reports\case_001
```

Use this instead of the separate environments above. After training, run `scripts/export_logits.py` before `scripts/calibrate.py`.

## End-to-End Commands

```powershell
# Verify unit / integration / smoke tests
python -m unittest discover -s tests -v

# Prepare dataset manifest with leakage-safe source+identity splits (never pass df26 to training!)
python scripts/prepare_datasets.py --dataset lav_df --input data/raw/lav_df --output data/manifests/lav_df.jsonl

# Extract cached per-window features
python scripts/extract_features.py --manifest data/manifests/lav_df.jsonl --output artifacts/features/all_windows.jsonl

# Train ReliabilityGatedFusionNet (refuses synthetic fixtures and large CPU runs unless --allow-cpu)
python scripts/train_fusion.py --train-features artifacts/features/train.jsonl --val-features artifacts/features/val.jsonl --output-dir artifacts/checkpoints

# Fit post-training temperature calibration & select FPR/FNR operating thresholds
python scripts/calibrate.py --logits-json artifacts/features/val_logits.json --output artifacts/checkpoints/fusion_calibration.json

# Run 10-comparison ablation evaluation suite
python scripts/evaluate.py --train-features artifacts/features/train.jsonl --val-features artifacts/features/val.jsonl --test-features artifacts/features/test.jsonl --output artifacts/reports/eval_results.json

# Run single-file forensic inference (generates report.json + print-ready report.html)
python scripts/run_inference.py path/to/video.mp4 --output-dir artifacts/reports/case_001

# Start FastAPI moderator review queue service
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

## Synthetic Smoke Demo (Software Verification Only)

```bash
python3 scripts/generate_smoke_fixtures.py --out-dir tmp_smoke
python3 scripts/run_inference.py tmp_smoke/synthetic_query_spliced.mkv \
  --output-dir artifacts/reports/smoke_sample \
  --mode synthetic_smoke_fixture
python3 scripts/evaluate.py \
  --train-features tmp_smoke/features/synthetic_train_features.jsonl \
  --val-features tmp_smoke/features/synthetic_val_features.jsonl \
  --test-features tmp_smoke/features/synthetic_test_features.jsonl \
  --output artifacts/reports/smoke_eval_synthetic.json \
  --include-simulated-reviewer-demo
```

Sample smoke outputs (explicitly marked `SYNTHETIC_SMOKE_FIXTURE` / `SYNTHETIC_FIXTURE_ONLY_NOT_REAL_BENCHMARK_METRICS`):
- [`artifacts/reports/smoke_sample/report.json`](artifacts/reports/smoke_sample/report.json)
- [`artifacts/reports/smoke_sample/report.html`](artifacts/reports/smoke_sample/report.html)
- [`artifacts/reports/smoke_eval_synthetic.json`](artifacts/reports/smoke_eval_synthetic.json)