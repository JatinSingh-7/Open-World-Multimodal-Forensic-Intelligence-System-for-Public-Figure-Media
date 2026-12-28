"""GenD-style parameter-efficient LayerNorm fine-tuning utilities (for 6 GB RTX 4050 GPU)."""

from __future__ import annotations

from typing import Any


def freeze_backbone_except_layernorm(model: Any) -> dict[str, int]:
    """Freeze all parameters except LayerNorm scales/biases and linear classification head."""
    import torch.nn as nn  # type: ignore

    for param in model.parameters():
        param.requires_grad = False

    for module in model.modules():
        if isinstance(module, nn.LayerNorm):
            for param in module.parameters():
                param.requires_grad = True

    if hasattr(model, "model"):
        for param in model.model.parameters():
            param.requires_grad = True

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable}


def alignment_uniformity_loss(
    norm_embeddings: Any,
    labels: Any,
    alpha: float = 2.0,
    t: float = 2.0,
) -> Any:
    """Hyperspherical alignment + uniformity objective from GenD (arXiv:2508.06248)."""
    import torch  # type: ignore

    pairwise_sq = torch.cdist(norm_embeddings, norm_embeddings, p=2.0).pow(2)
    same_class = labels.unsqueeze(0) == labels.unsqueeze(1)
    eye = torch.eye(labels.size(0), device=labels.device, dtype=torch.bool)
    pos_mask = same_class & (~eye)
    align_loss = pairwise_sq[pos_mask].pow(alpha / 2.0).mean() if pos_mask.any() else torch.tensor(0.0, device=labels.device)
    tri_mask = ~eye
    unif_loss = pairwise_sq[tri_mask].mul(-t).exp().mean().log() if tri_mask.any() else torch.tensor(0.0, device=labels.device)
    return align_loss, unif_loss
