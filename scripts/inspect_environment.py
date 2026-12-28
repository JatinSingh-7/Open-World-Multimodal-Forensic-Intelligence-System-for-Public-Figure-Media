"""Hardware, Python, PyTorch/CUDA, FFmpeg/PyAV, and dependency inspector."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _run_cmd(args: list[str], timeout: int = 5) -> str:
    try:
        res = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
        out = (res.stdout or res.stderr).strip()
        return out if out else f"(exit {res.returncode}, empty output)"
    except FileNotFoundError:
        return "NOT FOUND"
    except Exception as exc:  # pragma: no cover
        return f"ERROR: {type(exc).__name__}: {exc}"


def _memory_info() -> dict[str, Any]:
    info: dict[str, Any] = {}
    if Path("/proc/meminfo").exists():
        raw: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                raw[parts[0].rstrip(":")] = int(parts[1])
        if "MemTotal" in raw:
            info["total_gb"] = round(raw["MemTotal"] / (1024 * 1024), 2)
        if "MemAvailable" in raw:
            info["available_gb"] = round(raw["MemAvailable"] / (1024 * 1024), 2)
    else:
        try:
            import psutil  # type: ignore

            vm = psutil.virtual_memory()
            info["total_gb"] = round(vm.total / (1024**3), 2)
            info["available_gb"] = round(vm.available / (1024**3), 2)
        except Exception:
            info["total_gb"] = None
            info["available_gb"] = None
    return info


def inspect_environment(repo_root: str | Path = ".") -> dict[str, Any]:
    root = Path(repo_root).resolve()
    disk = shutil.disk_usage(root)
    nvidia_smi = _run_cmd(["nvidia-smi"])
    ffmpeg_ver = _run_cmd(["ffmpeg", "-version"])
    ffprobe_ver = _run_cmd(["ffprobe", "-version"])

    torch_info: dict[str, Any] = {
        "installed": False,
        "version": None,
        "cuda_available": False,
        "cuda_version": None,
        "device_name": "CUDA unavailable",
    }
    try:
        import torch  # type: ignore

        cuda_ok = bool(torch.cuda.is_available())
        torch_info = {
            "installed": True,
            "version": torch.__version__,
            "cuda_available": cuda_ok,
            "cuda_version": getattr(torch.version, "cuda", None),
            "device_name": torch.cuda.get_device_name(0) if cuda_ok else "CUDA unavailable",
        }
    except ImportError:
        pass

    packages: dict[str, str | None] = {}
    for mod in (
        "av",
        "PIL",
        "pydantic",
        "fastapi",
        "starlette",
        "uvicorn",
        "click",
        "cryptography",
        "yaml",
        "numpy",
        "scipy",
        "sklearn",
        "torch",
        "torchvision",
        "torchaudio",
        "transformers",
        "timm",
        "cv2",
        "onnxruntime",
        "c2pa",
        "soundfile",
        "pytest",
        "httpx",
    ):
        try:
            m = __import__(mod)
            packages[mod] = str(getattr(m, "__version__", "installed"))
        except ImportError:
            packages[mod] = None

    hostname = socket.gethostname()
    is_remote = hostname in {"devbox"} or bool(os.getenv("ANTIGRAVITY_REMOTE"))
    if torch_info["cuda_available"]:
        runtime_class = "remote_gpu" if is_remote else "local_gpu"
    else:
        runtime_class = "remote_cpu" if is_remote else "local_cpu"

    return {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": hostname,
        "os": platform.platform(),
        "python_executable": sys.executable,
        "python_version": sys.version.replace("\n", " "),
        "cpu_count": os.cpu_count(),
        "memory": _memory_info(),
        "disk_total_gb": round(disk.total / (1024**3), 2),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "runtime_class": runtime_class,
        "nvidia_smi": nvidia_smi.splitlines()[0] if nvidia_smi else "NOT FOUND",
        "torch": torch_info,
        "ffmpeg_bin": ffmpeg_ver.splitlines()[0] if ffmpeg_ver else "NOT FOUND",
        "ffprobe_bin": ffprobe_ver.splitlines()[0] if ffprobe_ver else "NOT FOUND",
        "selected_device": "cuda" if torch_info["cuda_available"] else "cpu",
        "packages": packages,
        "checkpoint_files_present": sorted(
            str(p.relative_to(root))
            for p in (root / "artifacts" / "checkpoints").glob("*")
            if p.is_file()
        )
        if (root / "artifacts" / "checkpoints").exists()
        else [],
    }


def render_markdown_report(info: dict[str, Any]) -> str:
    pkg_rows = "\n".join(
        f"| `{name}` | {'YES (`' + ver + '`)' if ver else 'NO'} |"
        for name, ver in info["packages"].items()
    )
    ckpt_list = (
        "\n".join(f"- `{p}`" for p in info["checkpoint_files_present"])
        if info["checkpoint_files_present"]
        else "- None present (model checkpoints not downloaded in this runtime)."
    )
    gpu_note = (
        f"CUDA GPU verified (`{info['torch']['device_name']}`)"
        if info["torch"]["cuda_available"]
        else "No CUDA GPU available in this execution host. Do NOT run large backbone training here; use this host for repository engineering, preprocessing, CPU tests, and lightweight smoke verification."
    )
    return f"""# Environment Report

- **Checked at (UTC)**: `{info['checked_at_utc']}`
- **Hostname**: `{info['hostname']}`
- **OS**: `{info['os']}`
- **Runtime Classification**: `{info['runtime_class']}`
- **Selected PyTorch Device**: `{info['selected_device']}`

## Hardware & Media Tooling

| Check | Measured Result |
| --- | --- |
| `nvidia-smi` | `{info['nvidia_smi']}` |
| Python executable | `{info['python_executable']}` |
| Python version | `{info['python_version']}` |
| PyTorch installed | `{info['torch']['installed']}` |
| PyTorch version | `{info['torch']['version']}` |
| `torch.cuda.is_available()` | `{info['torch']['cuda_available']}` |
| CUDA device / runtime | `{info['torch']['device_name']}` (runtime: `{info['torch']['cuda_version']}`) |
| CPU cores | `{info['cpu_count']}` |
| RAM (total / available) | `{info['memory'].get('total_gb')} GiB` / `{info['memory'].get('available_gb')} GiB` |
| Disk (total / free) | `{info['disk_total_gb']} GiB` / `{info['disk_free_gb']} GiB` |
| `ffmpeg` binary | `{info['ffmpeg_bin']}` |
| `ffprobe` binary | `{info['ffprobe_bin']}` |

> **GPU Verification Note**: {gpu_note}
> This report reflects the actual execution host above, NOT the user's Windows 11 RTX 4050 (6 GB VRAM) laptop.

## Installed Python Packages (Key Checks)

| Package | Status |
| --- | --- |
{pkg_rows}

## Pretrained Checkpoints Present

{ckpt_list}

## Notes on PyAV & Media Decoding

- `av` (PyAV) bundles FFmpeg `libavcodec`/`libavformat`/`libavutil`/`libswscale`/`libswresample`, enabling deterministic timestamp-preserving video and audio decoding even when standalone `ffmpeg`/`ffprobe` binaries are absent.
- Standalone `ffmpeg`/`ffprobe` CLI binaries are recommended on the local Windows workstation for optional metadata inspection and external codec tooling.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect execution environment and write report.")
    parser.add_argument("--output", default="docs/environment_report.md", help="Markdown output path.")
    parser.add_argument("--json-output", default="", help="Optional JSON output path.")
    args = parser.parse_args()

    info = inspect_environment(".")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_markdown_report(info), encoding="utf-8")

    if args.json_output:
        jp = Path(args.json_output)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(info, indent=2), encoding="utf-8")

    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
