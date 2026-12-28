# Environment Report

- **Checked at (UTC)**: `2026-12-28T16:42:54.108068+00:00`
- **Hostname**: `devbox`
- **OS**: `Linux-6.18.65-x86_64-with-glibc2.39`
- **Runtime Classification**: `remote_cpu`
- **Selected PyTorch Device**: `cpu`

## Hardware & Media Tooling

| Check | Measured Result |
| --- | --- |
| `nvidia-smi` | `NOT FOUND` |
| Python executable | `/opt/pyenv/versions/3.12.16/bin/python3` |
| Python version | `3.12.16 (main, Nov 17 2026, 23:02:19) [GCC 13.3.0]` |
| PyTorch installed | `False` |
| PyTorch version | `None` |
| `torch.cuda.is_available()` | `False` |
| CUDA device / runtime | `CUDA unavailable` (runtime: `None`) |
| CPU cores | `4` |
| RAM (total / available) | `15.64 GiB` / `15.1 GiB` |
| Disk (total / free) | `97.87 GiB` / `84.84 GiB` |
| `ffmpeg` binary | `NOT FOUND` |
| `ffprobe` binary | `NOT FOUND` |

> **GPU Verification Note**: No CUDA GPU available in this execution host. Do NOT run large backbone training here; use this host for repository engineering, preprocessing, CPU tests, and lightweight smoke verification.
> This report reflects the actual execution host above, NOT the user's Windows 11 RTX 4050 (6 GB VRAM) laptop.

## Installed Python Packages (Key Checks)

| Package | Status |
| --- | --- |
| `av` | YES (`19.0.2`) |
| `PIL` | YES (`13.0.0`) |
| `pydantic` | YES (`2.14.3`) |
| `fastapi` | YES (`0.163.2`) |
| `starlette` | YES (`1.10.0`) |
| `uvicorn` | YES (`0.54.0`) |
| `click` | YES (`8.5.1`) |
| `cryptography` | YES (`50.0.2`) |
| `yaml` | NO |
| `numpy` | NO |
| `scipy` | NO |
| `sklearn` | NO |
| `torch` | NO |
| `torchvision` | NO |
| `torchaudio` | NO |
| `transformers` | NO |
| `timm` | NO |
| `cv2` | NO |
| `onnxruntime` | NO |
| `c2pa` | NO |
| `soundfile` | NO |
| `pytest` | NO |
| `httpx` | NO |

## Pretrained Checkpoints Present

- None present (model checkpoints not downloaded in this runtime).

## Notes on PyAV & Media Decoding

- `av` (PyAV) bundles FFmpeg `libavcodec`/`libavformat`/`libavutil`/`libswscale`/`libswresample`, enabling deterministic timestamp-preserving video and audio decoding even when standalone `ffmpeg`/`ffprobe` binaries are absent.
- Standalone `ffmpeg`/`ffprobe` CLI binaries are recommended on the local Windows workstation for optional metadata inspection and external codec tooling.
