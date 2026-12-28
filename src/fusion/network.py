"""Original trainable Reliability-Gated Multimodal Evidence Fusion Network (PyTorch).

Uses guarded PyTorch imports so core preprocessing/evaluation/API run on CPU hosts
without torch installed, while providing the full trainable PyTorch architecture
and multi-task loss for GPU/CPU training once real cached expert features exist.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from src.features.schema import (
    AUDIO_FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    QUALITY_FEATURE_NAMES,
    REFERENCE_FEATURE_NAMES,
    TEMPORAL_AV_FEATURE_NAMES,
    VISUAL_FEATURE_NAMES,
)

try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    nn = None
    F = None
    TORCH_AVAILABLE = False


EXPERT_NAMES = ("visual", "audio", "temporal_av", "reference")


def masked_softmax_py(logits: list[float], valid_mask: list[bool]) -> list[float]:
    """Pure-Python reference implementation of strict masked softmax over valid experts only.

    Missing/failed experts receive exact weight 0.0 and are excluded from the denominator.
    If all experts are missing, returns all 0.0 (never NaN).
    """
    if len(logits) != len(valid_mask):
        raise ValueError("logits and valid_mask must have identical lengths.")
    valid_vals = [x for x, ok in zip(logits, valid_mask) if ok]
    if not valid_vals:
        return [0.0 for _ in logits]
    m = max(valid_vals)
    exps = [math.exp(x - m) if ok else 0.0 for x, ok in zip(logits, valid_mask)]
    denom = sum(exps)
    if denom <= 0.0:
        return [0.0 for _ in logits]
    return [e / denom for e in exps]


@dataclass
class FusionConfig:
    schema_version: str = FEATURE_SCHEMA_VERSION
    latent_dim: int = 128
    temporal_encoder: str = "gru"  # "gru" | "transformer"
    temporal_layers: int = 1
    dropout: float = 0.2
    visual_dim: int = len(VISUAL_FEATURE_NAMES)
    audio_dim: int = len(AUDIO_FEATURE_NAMES)
    temporal_av_dim: int = len(TEMPORAL_AV_FEATURE_NAMES)
    reference_dim: int = len(REFERENCE_FEATURE_NAMES)
    quality_dim: int = len(QUALITY_FEATURE_NAMES)
    use_quality_features: bool = True
    use_reference_features: bool = True
    use_temporal_av_features: bool = True
    loss_weights: dict[str, float] = field(
        default_factory=lambda: {"video": 1.0, "segment": 1.0, "boundary": 0.5, "aux": 0.3, "reg": 0.05}
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "latent_dim": self.latent_dim,
            "temporal_encoder": self.temporal_encoder,
            "temporal_layers": self.temporal_layers,
            "dropout": self.dropout,
            "visual_dim": self.visual_dim,
            "audio_dim": self.audio_dim,
            "temporal_av_dim": self.temporal_av_dim,
            "reference_dim": self.reference_dim,
            "quality_dim": self.quality_dim,
            "use_quality_features": self.use_quality_features,
            "use_reference_features": self.use_reference_features,
            "use_temporal_av_features": self.use_temporal_av_features,
            "loss_weights": self.loss_weights,
        }


if TORCH_AVAILABLE:

    class ExpertProjectionEncoder(nn.Module):
        def __init__(self, in_dim: int, latent_dim: int, dropout: float) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, latent_dim),
                nn.LayerNorm(latent_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(latent_dim, latent_dim),
                nn.LayerNorm(latent_dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)


    class ReliabilityGate(nn.Module):
        def __init__(self, latent_dim: int, quality_dim: int, use_quality: bool, dropout: float) -> None:
            super().__init__()
            self.use_quality = use_quality
            in_dim = latent_dim + (quality_dim if use_quality else 0) + 1
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, max(32, latent_dim // 2)),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(max(32, latent_dim // 2), 1),
            )

        def forward(
            self,
            expert_embeds: list[torch.Tensor],
            quality_vec: torch.Tensor,
            valid_mask: torch.Tensor,
        ) -> torch.Tensor:
            """Compute masked softmax weights [B, T, E] excluding missing/failed experts."""
            logits_per_exp: list[torch.Tensor] = []
            for e_idx, emb in enumerate(expert_embeds):
                flag = valid_mask[..., e_idx : e_idx + 1].to(emb.dtype)
                parts = [emb]
                if self.use_quality:
                    parts.append(quality_vec)
                parts.append(flag)
                gate_in = torch.cat(parts, dim=-1)
                logits_per_exp.append(self.mlp(gate_in))
            gate_logits = torch.cat(logits_per_exp, dim=-1)  # [B, T, E]
            mask_bool = valid_mask > 0.5
            masked_logits = gate_logits.masked_fill(~mask_bool, -1e9)
            weights = F.softmax(masked_logits, dim=-1)
            # Guard against all-missing windows producing uniform weights over masked entries
            has_any = mask_bool.any(dim=-1, keepdim=True).to(weights.dtype)
            return weights * has_any * mask_bool.to(weights.dtype)


    class ReliabilityGatedFusionNet(nn.Module):
        """Quality-conditioned mixture-of-experts temporal fusion network."""

        def __init__(self, cfg: FusionConfig) -> None:
            super().__init__()
            self.cfg = cfg
            d = cfg.latent_dim
            self.enc_visual = ExpertProjectionEncoder(cfg.visual_dim, d, cfg.dropout)
            self.enc_audio = ExpertProjectionEncoder(cfg.audio_dim, d, cfg.dropout)
            self.enc_temporal = ExpertProjectionEncoder(cfg.temporal_av_dim, d, cfg.dropout)
            self.enc_reference = ExpertProjectionEncoder(cfg.reference_dim, d, cfg.dropout)

            self.gate = ReliabilityGate(
                latent_dim=d,
                quality_dim=cfg.quality_dim,
                use_quality=cfg.use_quality_features,
                dropout=cfg.dropout,
            )

            # Residual raw score + quality projection ensures gating cannot erase strong evidence.
            raw_dim = (
                cfg.visual_dim
                + cfg.audio_dim
                + cfg.temporal_av_dim
                + cfg.reference_dim
                + cfg.quality_dim
                + len(EXPERT_NAMES)
            )
            self.combine_proj = nn.Sequential(
                nn.Linear(d + raw_dim, d),
                nn.LayerNorm(d),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
            )

            if cfg.temporal_encoder == "transformer":
                enc_layer = nn.TransformerEncoderLayer(
                    d_model=d, nhead=4, dim_feedforward=d * 2, dropout=cfg.dropout, batch_first=True
                )
                self.temporal: nn.Module = nn.TransformerEncoder(enc_layer, num_layers=cfg.temporal_layers)
            else:
                self.temporal = nn.GRU(
                    input_size=d,
                    hidden_size=d // 2,
                    num_layers=cfg.temporal_layers,
                    batch_first=True,
                    bidirectional=True,
                    dropout=cfg.dropout if cfg.temporal_layers > 1 else 0.0,
                )

            self.window_head = nn.Linear(d, 1)
            self.aux_visual_head = nn.Linear(d, 1)
            self.aux_audio_head = nn.Linear(d, 1)
            self.aux_av_head = nn.Linear(d, 1)
            self.boundary_head = nn.Linear(d, 2)  # [start_offset, end_offset]
            self.video_attn = nn.Linear(d, 1)
            self.video_head = nn.Linear(d, 1)

        def forward(
            self,
            visual_x: torch.Tensor,
            audio_x: torch.Tensor,
            temporal_x: torch.Tensor,
            reference_x: torch.Tensor,
            quality_x: torch.Tensor,
            valid_mask: torch.Tensor,  # [B, T, 4] for (visual, audio, temporal_av, reference)
            seq_mask: torch.Tensor | None = None,  # [B, T]
        ) -> dict[str, torch.Tensor]:
            eff_mask = valid_mask.clone()
            if not self.cfg.use_temporal_av_features:
                temporal_x = torch.zeros_like(temporal_x)
                eff_mask[..., 2] = 0.0
            if not self.cfg.use_reference_features:
                reference_x = torch.zeros_like(reference_x)
                eff_mask[..., 3] = 0.0
            if not self.cfg.use_quality_features:
                quality_x = torch.zeros_like(quality_x)

            embs = [
                self.enc_visual(visual_x),
                self.enc_audio(audio_x),
                self.enc_temporal(temporal_x),
                self.enc_reference(reference_x),
            ]
            weights = self.gate(embs, quality_x, eff_mask)  # [B, T, 4]
            stacked = torch.stack(embs, dim=2)  # [B, T, 4, D]
            fused_emb = (stacked * weights.unsqueeze(-1)).sum(dim=2)  # [B, T, D]

            raw_concat = torch.cat(
                [visual_x, audio_x, temporal_x, reference_x, quality_x, eff_mask], dim=-1
            )
            h = self.combine_proj(torch.cat([fused_emb, raw_concat], dim=-1))

            if self.cfg.temporal_encoder == "transformer":
                key_pad = (seq_mask < 0.5) if seq_mask is not None else None
                t_out = self.temporal(h, src_key_padding_mask=key_pad)
            else:
                t_out, _ = self.temporal(h)

            if seq_mask is None:
                seq_mask_f = torch.ones(t_out.shape[:2], device=t_out.device, dtype=t_out.dtype)
            else:
                seq_mask_f = seq_mask.to(t_out.dtype)

            window_logit = self.window_head(t_out).squeeze(-1)
            attn_scores = self.video_attn(t_out).squeeze(-1).masked_fill(seq_mask_f < 0.5, -1e9)
            attn_w = F.softmax(attn_scores, dim=-1)
            video_ctx = (t_out * attn_w.unsqueeze(-1)).sum(dim=1)
            video_logit = self.video_head(video_ctx).squeeze(-1)

            missingness = 1.0 - eff_mask.mean(dim=-1)
            return {
                "window_logit": window_logit,
                "video_logit": video_logit,
                "aux_visual_logit": self.aux_visual_head(t_out).squeeze(-1),
                "aux_audio_logit": self.aux_audio_head(t_out).squeeze(-1),
                "aux_av_logit": self.aux_av_head(t_out).squeeze(-1),
                "boundary_offsets": self.boundary_head(t_out),
                "gate_weights": weights,
                "missingness_ratio": missingness,
            }


    class MultiTaskForensicLoss(nn.Module):
        """Multi-task objective enabling each term strictly when labels exist."""

        def __init__(self, weights: dict[str, float] | None = None, pos_weight: float = 1.0) -> None:
            super().__init__()
            self.w = weights or {"video": 1.0, "segment": 1.0, "boundary": 0.5, "aux": 0.3, "reg": 0.05}
            self.pos_weight = pos_weight

        def forward(
            self,
            outputs: dict[str, torch.Tensor],
            targets: dict[str, torch.Tensor | None],
        ) -> tuple[torch.Tensor, dict[str, float]]:
            device = outputs["video_logit"].device
            pw = torch.tensor([self.pos_weight], device=device)
            total = torch.tensor(0.0, device=device)
            breakdown: dict[str, float] = {}

            if targets.get("video_label") is not None:
                vl = targets["video_label"].float()  # type: ignore[union-attr]
                mask = vl >= 0.0
                if mask.any():
                    lv = F.binary_cross_entropy_with_logits(
                        outputs["video_logit"][mask], vl[mask], pos_weight=pw
                    )
                    total = total + self.w["video"] * lv
                    breakdown["video"] = float(lv.detach().cpu())

            if targets.get("window_label") is not None:
                wl = targets["window_label"].float()  # type: ignore[union-attr]
                mask = wl >= 0.0
                if mask.any():
                    ls = F.binary_cross_entropy_with_logits(
                        outputs["window_logit"][mask], wl[mask], pos_weight=pw
                    )
                    total = total + self.w["segment"] * ls
                    breakdown["segment"] = float(ls.detach().cpu())

            if targets.get("boundary_target") is not None:
                bt = targets["boundary_target"].float()  # type: ignore[union-attr]
                bm = targets.get("boundary_mask")
                if bm is not None and bm.any():  # type: ignore[union-attr]
                    lb = F.smooth_l1_loss(outputs["boundary_offsets"][bm], bt[bm])
                    total = total + self.w["boundary"] * lb
                    breakdown["boundary"] = float(lb.detach().cpu())

            aux_losses: list[torch.Tensor] = []
            for key, head_key in (
                ("visual_label", "aux_visual_logit"),
                ("audio_label", "aux_audio_logit"),
                ("av_label", "aux_av_logit"),
            ):
                tk = targets.get(key)
                if tk is not None:
                    tk_f = tk.float()
                    m = tk_f >= 0.0
                    if m.any():
                        aux_losses.append(F.binary_cross_entropy_with_logits(outputs[head_key][m], tk_f[m]))
            if aux_losses:
                la = torch.stack(aux_losses).mean()
                total = total + self.w["aux"] * la
                breakdown["aux"] = float(la.detach().cpu())

            # Gate entropy regularization prevents single-expert collapse when multiple experts valid
            gw = outputs["gate_weights"].clamp(min=1e-7)
            ent_penalty = -(gw * gw.log()).sum(dim=-1).mean()
            reg_loss = -0.1 * ent_penalty
            total = total + self.w["reg"] * reg_loss
            breakdown["reg"] = float(reg_loss.detach().cpu())
            return total, breakdown
else:

    class ReliabilityGatedFusionNet:  # type: ignore[no-redef]
        def __init__(self, cfg: FusionConfig) -> None:
            raise RuntimeError("PyTorch is not installed in this runtime. Install from environments/requirements-core.txt.")


    class MultiTaskForensicLoss:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("PyTorch is not installed in this runtime.")
