# Dataset Availability, Licensing, and Split Governance Matrix

Last verified against official repositories, Zenodo, and Hugging Face cards on **`2026-12-28`**.
No gated dataset is bypassed or automatically downloaded by this repository.

| Dataset | Source URL | Access Status | License / Terms | Commercial Use? | Modalities | Scale (Verified) | Key Annotation Fields | Split & Role Policy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **FaceForensics++** | `https://github.com/ondyari/FaceForensics` | Gated (Google Form request) | FaceForensics++ Terms of Use | No (research/academic) | Video (+ masks) | 1,000 original + DF, F2F, FS, NT, FaceShifter (c0/c23/c40) | Video label, manipulation method, source ID, masks | Official split; group by source video. Visual train/val/test. |
| **Celeb-DF v2** | `https://github.com/yuezunli/celeb-deepfakeforensics` | Gated (Google/Tencent form) | Celeb-DF Research License | No | Video | 590 Celeb-real + 300 YouTube-real + 5,639 synthesis | Video label, source/target IDs, `List_of_testing_videos.txt` (518) | Respect official test list; cross-dataset eval or identity-disjoint split. |
| **DF40** | `https://github.com/YZY-stack/DF40` | Mixed (derived from FF++/CDF/etc.; no repo LICENSE file) | Base dataset terms apply | No | Image/Video | 40 deepfake techniques (FS, FR, EFS, Editing) | Technique/generator ID, label, base corpus | Unseen-generator & cross-method evaluation. |
| **ASVspoof 5** | `https://zenodo.org/records/14498691` / `https://www.asvspoof.org/` | Public Zenodo record | **CC BY-NC-ND 4.0** | No | Audio | ~2,000 speakers; 32 attack IDs (A01–A32, incl. 7 adversarial) | `bonafide`/`spoof`, speaker ID, attack ID, codec | **7 speaker-disjoint partitions** (official protocol). Audio anti-spoof benchmark (not AV substitute). |
| **FakeAVCeleb** | `https://github.com/DASH-Lab/FakeAVCeleb` | Gated (Google Form request) | Research terms (custom) | No | Audio + Video | Real/fake A/V combinations (refer to official site after access) | `label_visual`, `label_audio`, `label_av`, method, race/gender/id | Identity-disjoint train/val/test for multimodal fusion. |
| **LAV-DF** | `https://github.com/ControlNet/LAV-DF` | Release / request terms | **CC BY-NC 4.0** | No | Audio + Video | Localized A, V, and AV manipulations | `fake_periods` `[start, end]`, `modify_video`, `modify_audio`, speaker | Official splits. Temporal localization training/evaluation. |
| **AV-Deepfake1M / 1M++** | `https://github.com/ControlNet/AV-Deepfake1M` / HF `ControlNet/AV-Deepfake1M-PlusPlus` | Gated (signed EULA required) | **EULA + CC BY-NC 4.0** | No | Audio + Video | ~1M (v1) / ~2M (1M++) clips with perturbations | Video label, temporal `[start, end]`, perturbation tags | Official train/val/testA/testB (check subject overlap notes). |
| **SynthForensics** | `https://huggingface.co/datasets/SynthForensics/SynthForensics` (arXiv:2602.04939v2) | Public HF (NeurIPS 2026 E&D) | **CC BY-NC 4.0** | No | Synthetic Video | v2: 20,445 videos (10,904 T2V + 9,541 I2V, 1,363 FF++/DFD sources, 4 compression levels) | Generator ID, prompt/caption, source ID, compression | Synthetic-video robustness & compression holdout. |
| **DF26** | `https://huggingface.co/datasets/DF26/DF26` (arXiv:2609.07369) | Controlled-access HF form | DF26 Dataset License (closed-source subset eval-only; no redistribution or gen-model training) | No | Talking-head Video | Controlled access (verify post-approval) | Real / AI generator family, scenario | **STRICT FINAL HOLDOUT ONLY.** Hard-blocked from train, val, calibration, threshold tuning, and model selection in `src/datasets/splitter.py`. |

## Setup Instructions for Gated / External Datasets

1. **ASVspoof 5**: Review `README.txt` and `LICENSE.txt` at `https://zenodo.org/records/14498691`, download to `data/raw/asvspoof5/`, then run:
   ```powershell
   python scripts/prepare_datasets.py --dataset asvspoof5 --input data/raw/asvspoof5 --output data/manifests/asvspoof5.jsonl
   ```
2. **FaceForensics++ / Celeb-DF v2 / FakeAVCeleb**: Submit the official Google Request Forms linked above, accept terms, download via the authors' script into `data/raw/<dataset>/`, and build manifests with `scripts/prepare_datasets.py`.
3. **LAV-DF**: Check CC BY-NC 4.0 terms, place extracted dataset + `metadata.json` in `data/raw/lav_df/`, and build manifests with `scripts/prepare_datasets.py --dataset lav_df`.
4. **AV-Deepfake1M / 1M++**: Sign and submit the official EULA before accessing Hugging Face / download links.
5. **SynthForensics**: Confirm CC BY-NC 4.0 non-commercial terms and available disk space before pulling subsets from Hugging Face.
6. **DF26 (Locked Final Holdout)**: Only download after accepting the DF26 HF license. Tag with `official_split="final_holdout_only"`; never pass DF26 manifests to `train_fusion.py` or `calibrate.py` (enforced by code).
