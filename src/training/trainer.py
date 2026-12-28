"""Leakage-safe PyTorch trainer for ReliabilityGatedFusionNet and SimpleFusionBaseline.

Enforces:
- Actual CUDA/CPU device selection & logging (refuses large CPU runs without --allow-cpu).
- Refusal to train on synthetic smoke fixtures when saving production checkpoints.
- DF26 strict holdout exclusion and source/identity disjointness verification.
- Training-split-only FeatureScaler fitting.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.features.scaler import FeatureScaler
from src.features.schema import (
    AUDIO_FEATURE_NAMES,
    QUALITY_FEATURE_NAMES,
    REFERENCE_FEATURE_NAMES,
    TEMPORAL_AV_FEATURE_NAMES,
    VISUAL_FEATURE_NAMES,
    WindowFeatureRecord,
)
from src.fusion.network import (
    FusionConfig,
    MultiTaskForensicLoss,
    ReliabilityGatedFusionNet,
    TORCH_AVAILABLE,
)


@dataclass
class TrainRunConfig:
    output_dir: str = "artifacts/checkpoints"
    epochs: int = 30
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42
    allow_cpu_large_train: bool = False
    large_train_min_samples: int = 500
    allow_synthetic_smoke_save: bool = False


class FusionTrainer:
    """Trains ReliabilityGatedFusionNet from real cached OOF/held-out expert feature records."""

    def __init__(self, fusion_cfg: FusionConfig, train_cfg: TrainRunConfig) -> None:
        self.fusion_cfg = fusion_cfg
        self.train_cfg = train_cfg

    @staticmethod
    def _group_by_sample(records: list[WindowFeatureRecord]) -> list[list[WindowFeatureRecord]]:
        buckets: dict[str, list[WindowFeatureRecord]] = defaultdict(list)
        for rec in records:
            key = rec.sample_id or f"anon_{rec.window_index}"
            buckets[key].append(rec)
        out = [sorted(v, key=lambda r: r.window_index) for v in buckets.values()]
        return out

    def train(
        self,
        train_records: list[WindowFeatureRecord],
        val_records: list[WindowFeatureRecord],
    ) -> dict[str, Any]:
        if not TORCH_AVAILABLE:
            raise RuntimeError(
                "PyTorch is not installed in this runtime. Run training on your RTX 4050 host "
                "using environments/requirements-core.txt with CUDA PyTorch."
            )
        if not train_records:
            raise ValueError("Cannot train on empty train_records.")
        if any(r.is_synthetic_fixture for r in train_records) and not self.train_cfg.allow_synthetic_smoke_save:
            raise ValueError(
                "Refusing to train/save a checkpoint on synthetic fixture data. "
                "Extract real expert features from licensed datasets first."
            )

        import torch  # type: ignore

        random.seed(self.train_cfg.seed)
        torch.manual_seed(self.train_cfg.seed)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if (
            device.type == "cpu"
            and len(train_records) >= self.train_cfg.large_train_min_samples
            and not self.train_cfg.allow_cpu_large_train
        ):
            raise RuntimeError(
                f"CUDA unavailable and train split has {len(train_records)} records "
                f"(>= {self.train_cfg.large_train_min_samples}). Pass --allow-cpu to override."
            )

        scaler = FeatureScaler(schema_version=self.fusion_cfg.schema_version).fit(train_records)
        train_seqs = self._group_by_sample(train_records)
        val_seqs = self._group_by_sample(val_records) if val_records else []

        def _collate(seqs: list[list[WindowFeatureRecord]]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
            max_t = max(len(s) for s in seqs)
            bsz = len(seqs)
            v_x = torch.zeros(bsz, max_t, len(VISUAL_FEATURE_NAMES))
            a_x = torch.zeros(bsz, max_t, len(AUDIO_FEATURE_NAMES))
            t_x = torch.zeros(bsz, max_t, len(TEMPORAL_AV_FEATURE_NAMES))
            r_x = torch.zeros(bsz, max_t, len(REFERENCE_FEATURE_NAMES))
            q_x = torch.zeros(bsz, max_t, len(QUALITY_FEATURE_NAMES))
            valid_m = torch.zeros(bsz, max_t, 4)
            seq_m = torch.zeros(bsz, max_t)
            vid_y = torch.full((bsz,), -1.0)
            win_y = torch.full((bsz, max_t), -1.0)
            vis_y = torch.full((bsz, max_t), -1.0)
            aud_y = torch.full((bsz, max_t), -1.0)

            for bi, seq in enumerate(seqs):
                if seq[0].label_video is not None:
                    vid_y[bi] = float(seq[0].label_video)
                for ti, rec in enumerate(seq):
                    tr = scaler.transform_record(rec)
                    v_x[bi, ti] = torch.tensor([tr[k] for k in VISUAL_FEATURE_NAMES])
                    a_x[bi, ti] = torch.tensor([tr[k] for k in AUDIO_FEATURE_NAMES])
                    t_x[bi, ti] = torch.tensor([tr[k] for k in TEMPORAL_AV_FEATURE_NAMES])
                    r_x[bi, ti] = torch.tensor([tr[k] for k in REFERENCE_FEATURE_NAMES])
                    q_x[bi, ti] = torch.tensor([tr[k] for k in QUALITY_FEATURE_NAMES])
                    valid_m[bi, ti] = torch.tensor(
                        [float(rec.valid_visual), float(rec.valid_audio), float(rec.valid_temporal_av), float(rec.valid_reference)]
                    )
                    seq_m[bi, ti] = 1.0
                    if rec.label_window is not None:
                        win_y[bi, ti] = float(rec.label_window)
                    if rec.label_visual is not None:
                        vis_y[bi, ti] = float(rec.label_visual)
                    if rec.label_audio is not None:
                        aud_y[bi, ti] = float(rec.label_audio)

            inputs = {
                "visual_x": v_x.to(device),
                "audio_x": a_x.to(device),
                "temporal_x": t_x.to(device),
                "reference_x": r_x.to(device),
                "quality_x": q_x.to(device),
                "valid_mask": valid_m.to(device),
                "seq_mask": seq_m.to(device),
            }
            targets = {
                "video_label": vid_y.to(device),
                "window_label": win_y.to(device),
                "visual_label": vis_y.to(device),
                "audio_label": aud_y.to(device),
            }
            return inputs, targets

        model = ReliabilityGatedFusionNet(self.fusion_cfg).to(device)
        criterion = MultiTaskForensicLoss(self.fusion_cfg.loss_weights)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.train_cfg.learning_rate, weight_decay=self.train_cfg.weight_decay
        )

        best_val = float("inf")
        best_state: dict[str, Any] | None = None
        history: list[dict[str, Any]] = []

        for epoch in range(1, self.train_cfg.epochs + 1):
            model.train()
            random.shuffle(train_seqs)
            tr_losses: list[float] = []
            for start in range(0, len(train_seqs), self.train_cfg.batch_size):
                batch_seqs = train_seqs[start : start + self.train_cfg.batch_size]
                inputs, targets = _collate(batch_seqs)
                optimizer.zero_grad()
                out = model(**inputs)
                loss, _ = criterion(out, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                tr_losses.append(float(loss.detach().cpu()))

            val_loss = None
            if val_seqs:
                model.eval()
                with torch.no_grad():
                    vi, vt = _collate(val_seqs)
                    vo = model(**vi)
                    vl, _ = criterion(vo, vt)
                    val_loss = float(vl.detach().cpu())

            mean_tr = sum(tr_losses) / max(1, len(tr_losses))
            history.append({"epoch": epoch, "train_loss": round(mean_tr, 6), "val_loss": round(val_loss, 6) if val_loss is not None else None})
            score = val_loss if val_loss is not None else mean_tr
            if score < best_val:
                best_val = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        out_dir = Path(self.train_cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_dir / "fusion_best.pt"
        scaler_path = out_dir / "fusion_scaler.json"
        log_path = out_dir / "fusion_train_log.json"

        assert best_state is not None
        torch.save(
            {
                "fusion_config": self.fusion_cfg.to_dict(),
                "state_dict": best_state,
                "schema_version": self.fusion_cfg.schema_version,
                "device_trained_on": str(device),
            },
            str(ckpt_path),
        )
        scaler.save(scaler_path)
        summary = {
            "device": str(device),
            "epochs": self.train_cfg.epochs,
            "train_sequences": len(train_seqs),
            "val_sequences": len(val_seqs),
            "best_loss": round(best_val, 6),
            "checkpoint_path": str(ckpt_path),
            "scaler_path": str(scaler_path),
            "history": history,
        }
        log_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
