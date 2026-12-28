# Research Notes & Official Repository Verification

Verified on `2026-12-28` directly against official GitHub repositories, model cards, and published papers.

## 1. Summary Decision Matrix

| Component | Official Source | License | Inclusion Decision | Runtime Strategy |
| --- | --- | --- | --- | --- |
| **GenD-PE (`GenD_PE_L`)** | `yermandy/GenD` (WACV 2026, arXiv:2508.06248) | MIT | **Primary Visual Expert** | Isolated `.venv-gend` (Python 3.12, `torch==2.8.0`, `transformers==4.56.2`, `timm==1.0.20`). |
| **GenD-CLIP (`GenD_CLIP_L_14`)** | `yermandy/GenD` / HF collection | MIT | Benchmark visual baseline | Same `.venv-gend` environment; config-selectable. |
| **AASIST-L** | `clovaai/aasist` (arXiv:2110.01200) | MIT | **Primary Audio Expert** | Isolated `.venv-aasist` (`AASIST-L.pth`, 85,306 params, 426 KB). Full `AASIST.pth` (1.28 MB) optional. |
| **BA-TFD+ (LAV-DF)** | `ControlNet/LAV-DF` (CVIU 2023) | **CC BY-NC 4.0** | **Leading Temporal/AV Localizer** | Strictly isolated `.venv-batfd` (**Python `<3.11`**, `pytorch_lightning==1.7.*`). Subprocess JSON contract. Non-commercial only. |
| **c2pa-python** | `contentauth/c2pa-python` (`c2pa-rs`) | Apache-2.0 / MIT | **Provenance Validator** | Core env (`c2pa.Context` + `c2pa.Reader`). Separate `provenance_status` field. |
| **F3-Net** | Qian et al. (arXiv:2007.09355) | Unverified / third-party reimpls | Optional (disabled by default) | Feature-flagged adapter only; sensitive to social-media recompression; must pass ablation first. |
| **Face X-ray** | Li et al. (CVPR 2020, arXiv:1912.13458) | No maintained official checkpoint | Omitted from runtime path | Only detects blending boundaries; misses fully synthetic video. Documented in `configs/models.yaml`. |
| **FTCN** | `yinglinzheng/FTCN` (ICCV 2021) | No explicit repo license file | Optional baseline (disabled by default) | Upstream recommends Docker `pytorch/pytorch:1.4-cuda10.1-cudnn7-devel`. Coherence classifier, NOT boundary localizer. |
| **Identity Embeddings (ArcFace / ECAPA-TDNN)** | Optional external encoders | Varies per model | Supporting evidence ONLY | Never treated as real/fake signal; face swaps and voice clones preserve identity. |

---

## 2. Verified Implementation Details

### 2.1 Visual Expert: `yermandy/GenD`
- **Repository**: `https://github.com/yermandy/GenD` (MIT License, pushed `2026-12-07`).
- **HF Models**: `yermandy/GenD_PE_L` (primary), `yermandy/GenD_CLIP_L_14`, `yermandy/GenD_DINOv3_L` (all ~0.3B params).
- **Method**: Parameter-efficient LayerNorm fine-tuning (~0.03% of parameters), L2-normalized hyperspherical feature manifold, alignment + uniformity metric learning alongside classification, trained on paired real/fake clips from the same source video.
- **Verified Exact Preprocessing (`src/hf/modeling_gend.py` & `detector.py` & `app/run.py`)**:
  - `PerceptionEncoder`: `timm.create_model("vit_pe_core_large_patch14_336", pretrained=True, dynamic_img_size=True)`, overrides `data_config["input_size"] = (3, 224, 224)`, applies `timm.data.create_transform(**data_config, is_training=False)`, replaces `backbone.head = nn.Identity()`.
  - `CLIPEncoder`: `CLIPProcessor.from_pretrained(model_name)` returning `pixel_values[0]`, `vision_model(x).pooler_output`.
  - `DINOEncoder`: `AutoImageProcessor.from_pretrained(model_name)`, CLS token `last_hidden_state[:, 0]`.
  - Face detection/alignment in `app/run.py`: RetinaFace with `face_thresh=0.5`, 5-landmark `align_face(..., scale=1.3)`.
- **Verified Class Index Order (`app/run.py`)**:
  - `logits = model(batch)` -> `probs = logits.softmax(dim=-1)` -> **`p_fake = float(probs[1])`** (`0: "real"`, `1: "fake"`).
- **Pre-classifier Embeddings**: `model.feature_extractor(batch)` yields the embedding vector prior to `LinearProbe` (`LinearNorm` L2-normalizes before linear projection).
- **Pinned Dependencies**: Python 3.12, `torch==2.8.0`, `torchvision==0.23.0`, `transformers==4.56.2`, `timm==1.0.20`, `opencv-python-headless==4.12.0.88`, `onnxruntime-gpu==1.21.0`, `peft==0.15.2`, `pytorch-metric-learning==2.8.1`, `lightning==2.5.5`.
- **Limitations**: Frame/crop classifier only; cannot localize temporal manipulation boundaries or pixel regions by itself. Do NOT fabricate heatmaps from frame scores.

### 2.2 Audio Expert: `clovaai/aasist`
- **Repository**: `https://github.com/clovaai/aasist` (MIT License).
- **Checkpoints (verified in `models/weights/`)**:
  - `AASIST-L.pth`: `426,428` bytes (SHA-1 git blob `fe15b35f76ac8994f0ec40293ebcb09ba655082a`), `85,306` parameters. Reported ASVspoof 2019 LA EER: `0.99%`, min t-DCF: `0.0309`.
  - `AASIST.pth`: `1,281,532` bytes (SHA-1 git blob `edbce171dbae13ae448f210e9fd62a0b861b5713`). Reported ASVspoof 2019 LA EER: `0.83%`, min t-DCF: `0.0275`.
  - *Note*: Published ASVspoof 2019 LA EER is NOT expected performance on in-the-wild public-figure media or ASVspoof 5.
- **Verified Exact `AASIST-L.conf`**:
  - `nb_samp: 64600` (~4.0375 s at 16 kHz mono), `first_conv: 128`, `filts: [70, [1, 32], [32, 32], [32, 24], [24, 24]]`, `gat_dims: [24, 32]`, `pool_ratios: [0.4, 0.5, 0.7, 0.5]`, `temperatures: [2.0, 2.0, 100.0, 100.0]`.
- **Verified Exact Preprocessing (`data_utils.py`)**:
  - Reads waveform via `soundfile` (16 kHz mono), slices `x[:64600]` if `len >= 64600`, else repeat-tiles `np.tile(x, int(max_len / x_len) + 1)[:max_len]`.
- **Verified Class Index Order (`data_utils.py` & `main.py`)**:
  - `d_meta[key] = 1 if label == "bonafide" else 0`.
  - `_, batch_out = model(batch_x)` -> `batch_out[:, 1]` is the **bonafide** logit.
  - Therefore **`0: "spoof" (fake)`**, **`1: "bonafide" (real)`** — **OPPOSITE of GenD!**
- **Penultimate Embedding**: `last_hidden, output = model(x)` returns a 160-D (`5 * gat_dims[1] = 5 * 32`) embedding for AASIST-L.

### 2.3 Temporal & Multimodal Localization: `ControlNet/LAV-DF` (BA-TFD+)
- **Repository**: `https://github.com/ControlNet/LAV-DF` (License: **CC BY-NC 4.0** — non-commercial research only).
- **Pretrained Release**: `https://github.com/ControlNet/LAV-DF/releases/download/pretrained_model_v2/batfd_plus_default.ckpt`.
- **Reported LAV-DF Benchmark**: AP@0.5 `96.30`, AP@0.75 `84.96`, AP@0.95 `4.44`, AR@100 `81.62`, AR@50 `80.48`, AR@20 `79.40`, AR@10 `78.75`.
- **Verified `config/batfd_plus_default.toml`**: `num_frames: 512`, `max_duration: 40`, `video_encoder: mvit_b`, `audio_encoder: vit_b`, `boundary_module: {hidden_dims: [512, 128], samples: 10}`, `soft_nms: {alpha: 0.7234, t1: 0.1968, t2: 0.4123}`.
- **Dependency & Compute Constraints**: Python `>=3.7, <3.11`, `pytorch_lightning==1.7.*`, `torchmetrics==0.7.*`, FP32 multi-GPU training. **Must never be installed into Python 3.11/3.12 core env**, and must not be trained on a 6 GB laptop GPU.

### 2.4 Content Provenance: `contentauth/c2pa-python`
- **Repository**: `https://github.com/contentauth/c2pa-python` (Python bindings for `c2pa-rs`, requires Python 3.10+).
- **API Verified (`examples/read.py`)**: `c2pa.Settings.from_dict(...)` -> `with c2pa.Context(settings) as ctx:` -> `with c2pa.Reader(media_path, context=ctx) as reader:` -> `reader.detailed_json()`.
- **Forensic Rule**: Missing C2PA metadata is common on social media and is NOT evidence of manipulation; a valid C2PA signature proves provenance chain integrity, NOT factual truth of spoken statements.

### 2.5 Why F3-Net / Face X-ray / FTCN Are Excluded or Deferred
- **F3-Net**: Uses DCT frequency-aware decomposition + local frequency statistics (arXiv:2007.09355). Useful in compression studies, but social-media recompression distorts high-frequency cues and third-party weights lack consistent licensing/provenance. Included only as a disabled feature-flagged adapter.
- **Face X-ray**: Targets blending boundaries (CVPR 2020); ineffective against end-to-end synthetic talking-head/T2V generation and lacks an official maintained checkpoint. Omitted.
- **FTCN**: ICCV 2021 temporal coherence network (`yinglinzheng/FTCN`). Upstream explicitly recommends `pytorch/pytorch:1.4-cuda10.1-cudnn7-devel` Docker image and provides no training code. It is a clip-level coherence detector, not a boundary localizer. Included only as a disabled stub adapter with clear documentation.
