"""Audio anti-spoofing expert adapter wrapping official clovaai/aasist (AASIST-L default).

Verified official class mapping (`clovaai/aasist/data_utils.py` & `main.py`):
  index 0 -> "spoof" (fake)
  index 1 -> "bonafide" (real)  (main.py logs `batch_out[:, 1]` as bonafide score)

Verified official AASIST-L config (`config/AASIST-L.conf`):
  nb_samp=64600, first_conv=128, filts=[70, [1, 32], [32, 32], [32, 24], [24, 24]],
  gat_dims=[24, 32], pool_ratios=[0.4, 0.5, 0.7, 0.5], temperatures=[2.0, 2.0, 100.0, 100.0].
  Parameters: 85,306.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

from src.detectors.base import (
    BaseExpertAdapter,
    ExpertOutput,
    ExpertStatus,
    SegmentEvidence,
    softmax_probs,
)
from src.preprocessing.audio import AASIST_OFFICIAL_NB_SAMP, AudioPreprocessor
from src.preprocessing.media import DecodedAudio
from src.preprocessing.windows import TemporalWindow

AASIST_CLASS_MAPPING = {"0": "spoof", "1": "bonafide"}
AASIST_SPOOF_INDEX = 0
AASIST_BONAFIDE_INDEX = 1
AASIST_PREPROC_VERSION = "aasist_official_raw_16k_64600_v1"

AASIST_L_MODEL_CONFIG: dict[str, Any] = {
    "architecture": "AASIST",
    "nb_samp": 64600,
    "first_conv": 128,
    "filts": [70, [1, 32], [32, 32], [32, 24], [24, 24]],
    "gat_dims": [24, 32],
    "pool_ratios": [0.4, 0.5, 0.7, 0.5],
    "temperatures": [2.0, 2.0, 100.0, 100.0],
}

AASIST_FULL_MODEL_CONFIG: dict[str, Any] = {
    "architecture": "AASIST",
    "nb_samp": 64600,
    "first_conv": 128,
    "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]],
    "gat_dims": [64, 32],
    "pool_ratios": [0.5, 0.7, 0.5, 0.5],
    "temperatures": [2.0, 2.0, 100.0, 100.0],
}


def convert_aasist_logits_to_risk(logits: list[float]) -> float:
    """Convert raw AASIST logits [spoof, bonafide] to spoof probability (index 0)."""
    if len(logits) != 2:
        raise ValueError(f"Expected 2 AASIST logits [spoof, bonafide], got length {len(logits)}.")
    probs = softmax_probs(logits)
    return float(probs[AASIST_SPOOF_INDEX])


class AASISTAdapter(BaseExpertAdapter):
    """Wraps official clovaai/aasist pretrained checkpoints without modifying upstream code."""

    expert_name = "aasist_l"
    modality = "audio"

    def __init__(
        self,
        variant: str | None = None,
        checkpoint_path: str | Path | None = None,
        repo_path: str | Path | None = None,
        device: str = "auto",
    ) -> None:
        self.variant = (variant or os.getenv("AASIST_VARIANT", "AASIST-L")).upper()
        self.expert_name = "aasist_l" if self.variant == "AASIST-L" else "aasist"
        default_ckpt = (
            "artifacts/checkpoints/AASIST-L.pth"
            if self.variant == "AASIST-L"
            else "artifacts/checkpoints/AASIST.pth"
        )
        cp = os.getenv("AASIST_CHECKPOINT_PATH") or checkpoint_path or default_ckpt
        self.checkpoint_path = Path(cp)
        rp = repo_path or os.getenv("AASIST_REPO_PATH", "")
        self.repo_path = Path(rp) if rp else None
        self.requested_device = device
        self.preprocessor = AudioPreprocessor(nb_samp=AASIST_OFFICIAL_NB_SAMP)
        self._model: Any = None
        self._device: str | None = None

    def check_environment(self) -> tuple[bool, str]:
        try:
            __import__("torch")
        except ImportError:
            return (
                False,
                "AASIST audio expert unavailable (`torch` not installed). "
                "Install isolated env from environments/requirements-aasist.txt.",
            )
        if not self.checkpoint_path.exists():
            return (
                False,
                f"AASIST checkpoint not found at {self.checkpoint_path}. "
                "Download official MIT weights from https://raw.githubusercontent.com/clovaai/aasist/main/models/weights/AASIST-L.pth",
            )
        if self.repo_path is None or not (self.repo_path / "models" / "AASIST.py").exists():
            return (
                False,
                "Official clovaai/aasist checkout not configured (`AASIST_REPO_PATH` must point to cloned clovaai/aasist).",
            )
        return True, "ready"

    def _load_model(self) -> None:
        if self._model is not None:
            return
        import torch  # type: ignore

        assert self.repo_path is not None
        if str(self.repo_path) not in sys.path:
            sys.path.insert(0, str(self.repo_path))
        from models.AASIST import Model as AASISTModel  # type: ignore

        d_args = AASIST_L_MODEL_CONFIG if self.variant == "AASIST-L" else AASIST_FULL_MODEL_CONFIG
        dev = (
            ("cuda" if torch.cuda.is_available() else "cpu")
            if self.requested_device == "auto"
            else self.requested_device
        )
        model = AASISTModel(d_args)
        state = torch.load(str(self.checkpoint_path), map_location=dev)
        model.load_state_dict(state)
        model.eval()
        model.to(dev)
        self._model = model
        self._device = dev

    def _run_inference(self, **kwargs: Any) -> ExpertOutput:
        import torch  # type: ignore

        t0 = time.perf_counter()
        audio: DecodedAudio | None = kwargs.get("audio")
        windows: list[TemporalWindow] = kwargs["windows"]
        if audio is None or not audio.samples:
            return ExpertOutput(
                expert_name=self.expert_name,
                modality=self.modality,
                status=ExpertStatus.UNAVAILABLE,
                checkpoint_id=str(self.checkpoint_path.name),
                preprocessing_version=AASIST_PREPROC_VERSION,
                class_mapping=AASIST_CLASS_MAPPING,
                warnings=["no_audio_stream_in_media"],
                license_note="MIT (clovaai/aasist)",
            )

        self._load_model()
        assert self._model is not None and self._device is not None

        segments: list[SegmentEvidence] = []
        raw_logits_all: list[list[float]] = []
        with torch.no_grad():
            for win in windows:
                if not win.has_audio:
                    segments.append(
                        SegmentEvidence(
                            window_index=win.window_index,
                            start_seconds=win.start_seconds,
                            end_seconds=win.end_seconds,
                            manipulation_prob=None,
                            valid_count=0,
                            quality_warnings=["no_audio_in_window"],
                        )
                    )
                    continue
                wav = self.preprocessor.extract_aasist_waveform(audio, win)
                x = torch.tensor([wav], dtype=torch.float32, device=self._device)
                last_hidden, out_logits = self._model(x)
                lg = [float(v) for v in out_logits[0].detach().cpu().tolist()]
                emb = [float(v) for v in last_hidden[0].detach().cpu().tolist()]
                p_spoof = convert_aasist_logits_to_risk(lg)
                raw_logits_all.append(lg)
                segments.append(
                    SegmentEvidence(
                        window_index=win.window_index,
                        start_seconds=win.start_seconds,
                        end_seconds=win.end_seconds,
                        manipulation_prob=round(p_spoof, 6),
                        raw_logits=lg,
                        embedding=emb,
                        stats={"p_bonafide": round(1.0 - p_spoof, 6), "p_spoof": round(p_spoof, 6)},
                        valid_count=1,
                    )
                )

        return ExpertOutput(
            expert_name=self.expert_name,
            modality=self.modality,
            status=ExpertStatus.AVAILABLE,
            checkpoint_id=f"{self.variant}:{self.checkpoint_path.name}",
            preprocessing_version=AASIST_PREPROC_VERSION,
            class_mapping=AASIST_CLASS_MAPPING,
            segments=segments,
            raw_logits=raw_logits_all,
            embeddings_summary={"embedding_dim": 160 if self.variant == "AASIST-L" else 160},
            execution_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            device=self._device,
            license_note="MIT (clovaai/aasist)",
        )
