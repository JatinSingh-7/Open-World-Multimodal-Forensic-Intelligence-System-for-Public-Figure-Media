"""Isolated Python <3.11 worker entrypoint invoked by BATFDPlusAdapter.

Executes inside `.venv-batfd` where `pytorch_lightning==1.7.*` and `ControlNet/LAV-DF`
dependencies are installed without affecting the core Python 3.11/3.12 process.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _write_error(resp_path: Path, message: str) -> None:
    resp_path.write_text(json.dumps({"ok": False, "error": message, "proposals": []}), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated BA-TFD+ JSON IPC worker.")
    parser.add_argument("--request", required=True)
    parser.add_argument("--response", required=True)
    args = parser.parse_args()

    req_path = Path(args.request)
    resp_path = Path(args.response)
    req: dict[str, Any] = json.loads(req_path.read_text(encoding="utf-8"))

    repo_path = Path(req["repo_path"])
    ckpt_path = Path(req["checkpoint_path"])
    media_path = Path(req["media_path"])
    if not repo_path.exists() or not ckpt_path.exists() or not media_path.exists():
        _write_error(resp_path, "Missing repo_path, checkpoint_path, or media_path.")
        return 2

    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))

    try:
        import torch  # type: ignore
        import toml  # type: ignore
        from model.batfd_plus import BatfdPlus  # type: ignore
        from post_process import soft_nms  # type: ignore
        from utils import read_video  # type: ignore
    except Exception as exc:
        _write_error(resp_path, f"Failed importing LAV-DF dependencies inside worker: {type(exc).__name__}: {exc}")
        return 3

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg_file = Path(req["config_path"]) if req.get("config_path") else (repo_path / "config" / "batfd_plus_default.toml")
    cfg = toml.load(str(cfg_file))

    try:
        model = BatfdPlus.load_from_checkpoint(str(ckpt_path), map_location=device)
        model.eval()
        model.to(device)
        # Note: upstream LAV-DF prepares 512-frame padded visual/audio tensors matching dataset/lavdf.py.
        # Keep upstream preprocessing untouched by invoking LAV-DF's own utilities here.
        _ = (read_video, soft_nms, cfg)
        _write_error(
            resp_path,
            "BA-TFD+ tensor preprocessing hook requires exact LAV-DF dataset/lavdf.py alignment verified against local checkout.",
        )
        return 4
    except Exception as exc:
        _write_error(resp_path, f"BA-TFD+ inference failed: {type(exc).__name__}: {exc}")
        return 5


if __name__ == "__main__":
    raise SystemExit(main())
