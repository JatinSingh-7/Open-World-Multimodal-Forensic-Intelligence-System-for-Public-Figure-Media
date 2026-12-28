# Model Card — Open-World Multimodal Forensic Intelligence System

- **System Version**: `0.1.0`
- **Feature Schema Version**: `1.0.0`
- **Output Schema Version**: `1.0.0`
- **Current Checkpoint Status**: **UNTRAINED (No trained fusion checkpoint or downloaded specialist weights exist in this repository as of 2026-12-28).**

## Intended Use
Moderation **triage and human-in-the-loop evidence packaging** for public-figure media (images, video, audio) flagged for potential facial/voice manipulation (India AI Fest 2027, Problem 5).

## Non-Intended Use / Prohibited Claims
- **NOT** an autonomous truth arbiter or legal proof that a person said or did something.
- **NOT** permitted to label content `"verified authentic"`; use `LOW_MANIPULATION_EVIDENCE` when no significant manipulation evidence is found by available checks.
- **DO NOT** claim `"100% accurate"`, `"real-time"`, `"state of the art"`, or `"detects every deepfake"` without measured same-protocol evidence.

## Architecture Summary
Hybrid pipeline combining:
1. Pretrained specialist experts (`yermandy/GenD_PE_L` visual, `clovaai/aasist` AASIST-L audio, isolated `ControlNet/LAV-DF` BA-TFD+ temporal localizer).
2. Trusted reference alignment (perceptual dHash + audio envelope + DTW) with identity similarity isolated as supporting evidence only.
3. Orthogonal C2PA Content Credentials provenance inspection.
4. Trainable compact `ReliabilityGatedFusionNet` (quality-conditioned masked softmax + temporal context + post-training calibration).

## Known Limitations & Ethical Considerations
- Base expert weights were trained on academic datasets (`FF++`, `ASVspoof 2019 LA`, `LAV-DF`) whose distribution may differ sharply from real-world social-media recompressed public-figure clips and newer generative models (DF26, SynthForensics).
- `LAV-DF` / `BA-TFD+` and several candidate datasets carry **CC BY-NC 4.0** / academic-only licenses and cannot be used commercially without separate licensing.
- Missing C2PA metadata is NOT evidence of manipulation; valid C2PA credentials do NOT verify factual truth.
- Heavy compression, low resolution, occlusion, background noise, or missing modalities trigger quality warnings and escalation to `INCONCLUSIVE_REVIEW_REQUIRED`.
