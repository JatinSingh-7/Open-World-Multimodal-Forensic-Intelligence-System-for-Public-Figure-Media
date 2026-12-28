# System Architecture

## 1. End-to-End 11-Stage Forensic Pipeline

```mermaid
flowchart TD
    A["1. Secure Intake (SHA-256, Magic Bytes, Immutable Store)"] --> B["2. C2PA Provenance Check (Separate Channel)"]
    A --> C["3. PyAV Decode & PTS Synchronization (VFR, Rotation, Multi-Track)"]
    C --> D["4. Sliding Temporal Windows (2s window, 1s stride, Timestamp-Aligned)"]
    D --> E["5. Visual Preprocessing (Face Tracks / Full-Frame + Blur/Quality)"]
    D --> F["6. Audio Preprocessing (16kHz Mono, 64600-Sample Pad, SNR/Clipping)"]
    E --> G1["7a. GenD-PE Visual Expert (Isolated env, 0=real, 1=fake)"]
    F --> G2["7b. AASIST-L Audio Expert (Isolated env, 0=spoof, 1=bonafide)"]
    D --> G3["7c. BA-TFD+ Localizer (Isolated Python <3.11 Worker, CC BY-NC 4.0)"]
    D --> H["8. Trusted Reference Matcher (dHash + Audio Envelope + DTW Alignment)"]
    G1 --> I["9. Versioned Per-Window Feature Contract + Train-Only Scaler"]
    G2 --> I
    G3 --> I
    H --> I
    B --> I
    I --> J["10. Reliability-Gated Fusion + Post-Training Calibration + Decision Policy"]
    J --> K["11. Grounded Evidence Package (JSON v1.0.0 + Print-Ready HTML + Audit Log)"]
```

## 2. Original Trainable Model: `ReliabilityGatedFusionNet`

```mermaid
flowchart TD
    V["Visual Features (GenD logits/stats/emb)"] --> PV["Visual Projection MLP"]
    AU["Audio Features (AASIST-L logits/stats/emb)"] --> PA["Audio Projection MLP"]
    TM["Temporal/AV Features (BA-TFD+ proposals/scores)"] --> PT["Temporal/AV Projection MLP"]
    RF["Reference Features (DTW match/coverage/divergence)"] --> PR["Reference Projection MLP"]
    QF["Media Quality + Explicit Validity Masks"] --> GM["Reliability Gating MLP"]
    PV --> GM
    PA --> GM
    PT --> GM
    PR --> GM
    GM --> MS["Masked Softmax (Zero Weight for Missing/Failed Experts)"]
    MS --> CB["Weighted Expert Fusion + Residual Raw Evidence"]
    CB --> TC["Temporal Context Layer (BiGRU or Compact Transformer)"]
    TC --> HW["Per-Window Manipulation Logit"]
    TC --> HA["Auxiliary Modality Logits (Visual, Audio, AV)"]
    TC --> HB["Optional Boundary Offsets (start/end delta)"]
    TC --> HV["Masked Attention Pooling -> Video Logit"]
    HV --> CAL["Post-Training Temperature / Platt Calibration"]
    CAL --> DEC["Triage Policy (LOW / SUSPICIOUS / INCONCLUSIVE_REVIEW_REQUIRED)"]
```

## 3. Core Design Guarantees

1. **Missingness Never Equals Fake or Zero**: Failed/unavailable experts emit `null` scores in JSON and `0.0` in explicit validity masks. Masked softmax excludes missing experts from the denominator.
2. **Orthogonal Provenance**: `provenance.status` (C2PA) is reported in its own channel and never collapsed into the deepfake class.
3. **Supporting Identity Only**: Face/voice identity similarity is isolated inside `reference.identity_support` with `supporting_evidence_only: true`.
4. **Dependency Isolation**: Incompatible experts (`GenD`, `AASIST`, `BA-TFD+`, optional `FTCN`) run in separate environments or isolated worker subprocesses connected by versioned JSON/NPZ contracts.
5. **Leakage Prevention**: Source videos, derivatives, and identities/speakers are grouped inside one split via connected components; `df26` is hard-blocked from training, validation, and calibration.
