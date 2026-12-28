"""Optional feature-flagged F3-Net frequency-domain expert adapter (disabled by default)."""

from __future__ import annotations

import os
from typing import Any

from src.detectors.base import BaseExpertAdapter, ExpertOutput


class F3NetAdapter(BaseExpertAdapter):
    """Disabled optional frequency-domain specialist pending compression-robustness ablation."""

    expert_name = "f3net_freq"
    modality = "visual_frequency"

    def __init__(self, enabled: bool = False, checkpoint_path: str | None = None) -> None:
        self.enabled = enabled or os.getenv("F3NET_ENABLED", "false").lower() == "true"
        self.checkpoint_path = checkpoint_path or os.getenv("F3NET_CHECKPOINT_PATH", "")

    def check_environment(self) -> tuple[bool, str]:
        if not self.enabled:
            return (
                False,
                "F3-Net is disabled by feature flag (`optional_experts.f3net.enabled=false`). "
                "Enable only after verifying official weights/license and passing compression ablation.",
            )
        if not self.checkpoint_path or not os.path.exists(self.checkpoint_path):
            return False, f"F3-Net checkpoint not found at '{self.checkpoint_path}'."
        return False, "F3-Net inference backend not yet wired; requires verified official checkpoint schema."

    def _run_inference(self, **kwargs: Any) -> ExpertOutput:
        raise RuntimeError("F3-Net adapter is disabled pending verified checkpoint integration.")
