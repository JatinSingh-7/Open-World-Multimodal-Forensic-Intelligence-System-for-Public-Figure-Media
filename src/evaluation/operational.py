"""Operational latency, throughput, RSS RAM, and optional CUDA VRAM profiling."""

from __future__ import annotations

import resource
import sys
import time
import tracemalloc
from typing import Any


class OperationalProfiler:
    def __init__(self) -> None:
        self._t0 = 0.0
        self._media_duration_sec = 0.0

    def start(self, media_duration_sec: float = 0.0) -> None:
        self._media_duration_sec = max(0.0, float(media_duration_sec))
        tracemalloc.start()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass
        self._t0 = time.perf_counter()

    def stop(self) -> dict[str, Any]:
        elapsed = max(1e-6, time.perf_counter() - self._t0)
        _, peak_py = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        ru_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KB; macOS reports bytes.
        rss_mb = (ru_rss / (1024.0 * 1024.0)) if sys.platform == "darwin" else (ru_rss / 1024.0)

        peak_vram_mb: float | None = None
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
        except ImportError:
            pass

        sec_per_media_min = (
            round(elapsed / (self._media_duration_sec / 60.0), 3)
            if self._media_duration_sec > 0.0
            else None
        )
        return {
            "wall_time_sec": round(elapsed, 4),
            "media_duration_sec": round(self._media_duration_sec, 4),
            "seconds_per_media_minute": sec_per_media_min,
            "clips_per_hour_at_single_worker": round(3600.0 / elapsed, 1),
            "peak_python_alloc_mb": round(peak_py / (1024.0 * 1024.0), 2),
            "peak_process_rss_mb": round(rss_mb, 2),
            "peak_cuda_vram_mb": peak_vram_mb,
        }
