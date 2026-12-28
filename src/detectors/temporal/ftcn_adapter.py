"""Optional legacy FTCN temporal-coherence baseline adapter (disabled by default)."""

from __future__ import annotations

import os
from typing import Any

from src.detectors.base import BaseExpertAdapter, ExpertOutput


class FTCNAdapter(BaseExpertAdapter):
    """Disabled optional baseline; FTCN is a coherence classifier, NOT a boundary localizer."""

    expert_name = "ftcn_baseline"
    modality = "temporal_visual"

    def __init__(self, enabled: bool = False, checkpoint_path: str | None = None) -> None:
        self.enabled = enabled or os.getenv("FTCN_ENABLED", "false").lower() == "true"
        self.checkpoint_path = checkpoint_path or os.getenv("FTCN_CHECKPOINT_PATH", "")

    def check_environment(self) -> tuple[bool, str]:
        if not self.enabled:
            return (
                False,
                "FTCN is disabled by feature flag (`optional_experts.ftcn.enabled=false`). "
                "Requires legacy Docker image `pytorch/pytorch:1.4-cuda10.1-cudnn7-devel` per yinglinzheng/FTCN.",
            )
        return False, "FTCN Docker bridge not configured; not used as a temporal boundary localizer."

    def _run_inference(self, **kwargs: Any) -> ExpertOutput:
        raise RuntimeError("FTCN adapter is disabled.")
