"""Isolated subprocess adapter for ControlNet/LAV-DF BA-TFD+ temporal localization.

CRITICAL: LAV-DF requires Python < 3.11 and pytorch_lightning==1.7.*, which conflicts with
the core/GenD Python 3.11/3.12 environment. Never import LAV-DF directly into core.
LICENSE: CC BY-NC 4.0 (Non-Commercial research only).
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from src.detectors.base import BaseExpertAdapter, ExpertOutput, ExpertStatus, SegmentEvidence

BATFD_PREPROC_VERSION = "lavdf_batfd_plus_512f_40s_v1"
BATFD_DEFAULT_SOFT_NMS = {"alpha": 0.7234, "t1": 0.1968, "t2": 0.4123}


def map_frame_proposal_to_seconds(
    begin_frame: float,
    end_frame: float,
    fps: float,
    duration_seconds: float | None = None,
) -> tuple[float, float]:
    """Convert BA-TFD+ frame-unit segment proposals back to original-media timestamps."""
    if fps <= 0.0:
        raise ValueError(f"fps must be positive (got {fps}).")
    start_s = max(0.0, float(begin_frame) / fps)
    end_s = max(start_s, float(end_frame) / fps)
    if duration_seconds is not None and duration_seconds > 0:
        start_s = min(start_s, duration_seconds)
        end_s = min(end_s, duration_seconds)
    return round(start_s, 4), round(end_s, 4)


class BATFDPlusAdapter(BaseExpertAdapter):
    """Communicates with an isolated Python <3.11 BA-TFD+ worker via JSON request/response."""

    expert_name = "batfd_plus"
    modality = "temporal_av"

    def __init__(
        self,
        python_exe: str | None = None,
        repo_path: str | Path | None = None,
        checkpoint_path: str | Path | None = None,
        config_path: str | Path | None = None,
        timeout_sec: int = 300,
    ) -> None:
        self.python_exe = python_exe or os.getenv("BATFD_PYTHON_EXE", "")
        rp = repo_path or os.getenv("BATFD_REPO_PATH", "")
        self.repo_path = Path(rp) if rp else None
        cp = checkpoint_path or os.getenv(
            "BATFD_CHECKPOINT_PATH", "artifacts/checkpoints/batfd_plus_default.ckpt"
        )
        self.checkpoint_path = Path(cp)
        cfg = config_path or os.getenv("BATFD_CONFIG_PATH", "")
        self.config_path = Path(cfg) if cfg else None
        self.timeout_sec = timeout_sec
        self.worker_script = Path(__file__).resolve().parents[3] / "scripts" / "workers" / "batfd_worker.py"

    def check_environment(self) -> tuple[bool, str]:
        if not self.python_exe or not Path(self.python_exe).exists():
            return (
                False,
                "BA-TFD+ isolated worker unavailable (`BATFD_PYTHON_EXE` not set or missing). "
                "Create a Python 3.10 venv using environments/requirements-batfd.txt (CC BY-NC 4.0 only).",
            )
        if not self.repo_path or not self.repo_path.exists():
            return (
                False,
                "LAV-DF checkout not configured (`BATFD_REPO_PATH` must point to ControlNet/LAV-DF).",
            )
        if not self.checkpoint_path.exists():
            return (
                False,
                f"BA-TFD+ checkpoint missing at {self.checkpoint_path}. "
                "Download official release batfd_plus_default.ckpt (CC BY-NC 4.0).",
            )
        if not self.worker_script.exists():
            return False, f"Worker script missing at {self.worker_script}."
        return True, "ready"

    def _run_inference(self, **kwargs: Any) -> ExpertOutput:
        t0 = time.perf_counter()
        media_path = str(kwargs["media_path"])
        fps = float(kwargs.get("fps") or 25.0)
        duration_sec = kwargs.get("duration_seconds")

        with tempfile.TemporaryDirectory(prefix="batfd_ipc_") as td:
            req_path = Path(td) / "request.json"
            resp_path = Path(td) / "response.json"
            req_payload = {
                "media_path": media_path,
                "repo_path": str(self.repo_path),
                "checkpoint_path": str(self.checkpoint_path),
                "config_path": str(self.config_path) if self.config_path else "",
                "soft_nms": BATFD_DEFAULT_SOFT_NMS,
                "fps": fps,
                "duration_seconds": duration_sec,
            }
            req_path.write_text(json.dumps(req_payload), encoding="utf-8")
            proc = subprocess.run(
                [self.python_exe, str(self.worker_script), "--request", str(req_path), "--response", str(resp_path)],
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                check=False,
            )
            if proc.returncode != 0 or not resp_path.exists():
                raise RuntimeError(
                    f"BA-TFD+ worker failed (exit={proc.returncode}): {(proc.stderr or proc.stdout)[:500]}"
                )
            data = json.loads(resp_path.read_text(encoding="utf-8"))

        proposals = data.get("proposals") or []
        segments: list[SegmentEvidence] = []
        for idx, prop in enumerate(proposals):
            start_s, end_s = map_frame_proposal_to_seconds(
                prop["begin_frame"], prop["end_frame"], fps=fps, duration_seconds=duration_sec
            )
            segments.append(
                SegmentEvidence(
                    window_index=idx,
                    start_seconds=start_s,
                    end_seconds=end_s,
                    manipulation_prob=float(prop["score"]),
                    confidence=float(prop.get("boundary_confidence", prop["score"])),
                    stats={
                        "begin_frame": prop["begin_frame"],
                        "end_frame": prop["end_frame"],
                        "modality": prop.get("modality", "fusion"),
                    },
                    valid_count=1,
                )
            )
        return ExpertOutput(
            expert_name=self.expert_name,
            modality=self.modality,
            status=ExpertStatus.AVAILABLE,
            checkpoint_id=self.checkpoint_path.name,
            preprocessing_version=BATFD_PREPROC_VERSION,
            class_mapping={"score": "temporal_forgery_proposal_confidence"},
            segments=segments,
            execution_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            device=data.get("device"),
            license_note="CC BY-NC 4.0 (ControlNet/LAV-DF — non-commercial research only)",
        )
