"""Secure media intake validation, SHA-256 hashing, and immutable metadata recording."""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

try:
    import av  # type: ignore
except ImportError:  # pragma: no cover
    av = None

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aac"}

MediaKind = Literal["image", "video", "audio"]


class IntakeValidationError(ValueError):
    """Raised when an input file fails integrity, type, size, or duration validation."""


class IngestRecord(BaseModel):
    case_id: str
    original_path: str
    filename: str
    media_kind: MediaKind
    detected_format: str
    file_size_bytes: int
    sha256: str
    duration_seconds: float | None = None
    width: int | None = None
    height: int | None = None
    has_video_stream: bool = False
    has_audio_stream: bool = False
    ingested_at: str
    warnings: list[str] = Field(default_factory=list)


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _detect_magic_hint(header: bytes) -> str | None:
    if header.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if header.startswith(b"BM"):
        return "bmp"
    if header.startswith(b"RIFF") and header[8:12] == b"WEBP":
        return "webp"
    if header.startswith(b"RIFF") and header[8:12] == b"WAVE":
        return "wav"
    if header.startswith(b"fLaC"):
        return "flac"
    if header.startswith(b"OggS"):
        return "ogg"
    if header.startswith(b"ID3") or (len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0):
        return "mp3_or_aac"
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return "matroska_or_webm"
    if len(header) >= 12 and header[4:8] == b"ftyp":
        return "isobmff_mp4_mov"
    if header.startswith(b"RIFF") and header[8:12] == b"AVI ":
        return "avi"
    return None


class IntakeValidator:
    """Validates media files strictly without modifying the original input."""

    def __init__(
        self,
        max_file_size_mb: float = 500.0,
        max_duration_sec: float = 3600.0,
        allowed_image_extensions: set[str] | None = None,
        allowed_video_extensions: set[str] | None = None,
        allowed_audio_extensions: set[str] | None = None,
    ) -> None:
        self.max_file_size_bytes = int(max_file_size_mb * 1024 * 1024)
        self.max_duration_sec = float(max_duration_sec)
        self.image_exts = {e.lower() for e in (allowed_image_extensions or IMAGE_EXTENSIONS)}
        self.video_exts = {e.lower() for e in (allowed_video_extensions or VIDEO_EXTENSIONS)}
        self.audio_exts = {e.lower() for e in (allowed_audio_extensions or AUDIO_EXTENSIONS)}

    def validate(self, file_path: str | Path, case_id: str | None = None) -> IngestRecord:
        path = Path(file_path).resolve()
        if not path.exists() or not path.is_file():
            raise IntakeValidationError(f"File does not exist or is not a regular file: {path}")

        size = path.stat().st_size
        if size == 0:
            raise IntakeValidationError(f"File is empty: {path}")
        if size > self.max_file_size_bytes:
            raise IntakeValidationError(
                f"File exceeds max allowed size ({size} > {self.max_file_size_bytes} bytes)."
            )

        ext = path.suffix.lower()
        if ext in self.image_exts:
            media_kind: MediaKind = "image"
        elif ext in self.video_exts:
            media_kind = "video"
        elif ext in self.audio_exts:
            media_kind = "audio"
        else:
            raise IntakeValidationError(f"Unsupported file extension: '{ext}' for {path.name}")

        with path.open("rb") as fh:
            header = fh.read(32)
        magic_hint = _detect_magic_hint(header)
        warnings: list[str] = []
        if magic_hint is None:
            warnings.append("unrecognized_magic_header_relying_on_decoder")

        sha256 = compute_sha256(path)
        duration: float | None = None
        width: int | None = None
        height: int | None = None
        has_video = False
        has_audio = False
        detected_format = magic_hint or ext.lstrip(".")

        if media_kind == "image":
            try:
                with Image.open(path) as img:
                    img.verify()
                with Image.open(path) as img:
                    width, height = img.size
                    detected_format = (img.format or detected_format).lower()
                    has_video = True
                    duration = 0.0
            except Exception as exc:
                raise IntakeValidationError(f"Image decoder validation failed: {exc}") from exc
        else:
            if av is None:
                raise IntakeValidationError("PyAV (`av`) is required to validate video/audio containers.")
            try:
                with av.open(str(path), mode="r") as container:
                    detected_format = str(container.format.name or detected_format)
                    if container.duration is not None and container.duration > 0:
                        duration = round(float(container.duration) / float(av.time_base), 6)
                    for stream in container.streams:
                        if stream.type == "video" and not has_video:
                            # Skip attached album-art cover pics on audio files
                            if media_kind == "audio" and getattr(stream, "disposition", 0):
                                continue
                            has_video = True
                            width = int(getattr(stream.codec_context, "width", 0) or 0) or None
                            height = int(getattr(stream.codec_context, "height", 0) or 0) or None
                            if duration is None and stream.duration is not None and stream.time_base is not None:
                                duration = round(float(stream.duration * stream.time_base), 6)
                        elif stream.type == "audio":
                            has_audio = True
                            if duration is None and stream.duration is not None and stream.time_base is not None:
                                duration = round(float(stream.duration * stream.time_base), 6)
            except Exception as exc:
                raise IntakeValidationError(f"Container/decoder validation failed: {exc}") from exc

            if not has_video and not has_audio:
                raise IntakeValidationError(f"No decodable audio or video streams found in {path.name}")
            if media_kind == "video" and not has_video:
                warnings.append("video_extension_without_video_stream")
                media_kind = "audio"
            if media_kind == "audio" and not has_audio:
                raise IntakeValidationError(f"Audio file contains no decodable audio stream: {path.name}")
            if duration is not None and duration > self.max_duration_sec:
                raise IntakeValidationError(
                    f"Media duration ({duration:.2f}s) exceeds maximum ({self.max_duration_sec:.2f}s)."
                )
            if duration is None:
                warnings.append("container_duration_unavailable")

        return IngestRecord(
            case_id=case_id or str(uuid.uuid4()),
            original_path=str(path),
            filename=path.name,
            media_kind=media_kind,
            detected_format=detected_format,
            file_size_bytes=size,
            sha256=sha256,
            duration_seconds=duration,
            width=width,
            height=height,
            has_video_stream=has_video,
            has_audio_stream=has_audio,
            ingested_at=datetime.now(timezone.utc).isoformat(),
            warnings=warnings,
        )
