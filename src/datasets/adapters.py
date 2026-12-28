"""Dataset manifest adapters for official benchmarks (never bypassing access gates)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.datasets.manifest import ManifestRecord

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}


def build_asvspoof5_manifest(root_dir: str | Path, protocol_file: str | Path | None = None) -> list[ManifestRecord]:
    """Parse ASVspoof 5 protocol lines without modifying official speaker-disjoint splits."""
    root = Path(root_dir)
    if protocol_file is None:
        candidates = list(root.glob("*protocol*.txt")) + list(root.glob("**/ASVspoof5*.txt"))
        if not candidates:
            raise FileNotFoundError(f"No ASVspoof 5 protocol file found under {root}")
        protocol_path = candidates[0]
    else:
        protocol_path = Path(protocol_file)

    records: list[ManifestRecord] = []
    split_hint = protocol_path.stem.lower()
    official_split = (
        "train" if "train" in split_hint else "dev" if "dev" in split_hint else "eval" if "eval" in split_hint else None
    )
    for line in protocol_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        speaker_id, utt_id = parts[0], parts[1]
        label_str = parts[-1].lower()
        attack_id = parts[-2] if len(parts) >= 6 else None
        if label_str == "bonafide":
            label_audio: int | None = 0
            manip = None
        elif label_str == "spoof":
            label_audio = 1
            manip = "speech_spoof"
        else:
            label_audio = None
            manip = None
        flac_path = root / "flac" / f"{utt_id}.flac"
        wav_path = root / f"{utt_id}.wav"
        media = str(flac_path) if flac_path.exists() else (str(wav_path) if wav_path.exists() else str(flac_path))
        records.append(
            ManifestRecord(
                sample_id=f"asvspoof5:{utt_id}",
                dataset="asvspoof5",
                audio_path=media,
                media_path=media,
                label_video=None,
                label_visual=None,
                label_audio=label_audio,
                label_av=None,
                manipulation_type=manip,
                generator_id=attack_id if label_audio == 1 else None,
                source_video_id=utt_id,
                speaker_id=speaker_id,
                official_split=official_split,
                license_reference="ASVspoof5-CC-BY-NC-ND-4.0",
            )
        )
    return records


def build_lavdf_manifest(root_dir: str | Path, metadata_file: str | Path | None = None) -> list[ManifestRecord]:
    """Parse official ControlNet/LAV-DF metadata.json with fake_periods boundary labels."""
    root = Path(root_dir)
    meta_path = Path(metadata_file) if metadata_file else root / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"LAV-DF metadata.json not found at {meta_path}")
    items: list[dict[str, Any]] = json.loads(meta_path.read_text(encoding="utf-8"))
    records: list[ManifestRecord] = []
    for item in items:
        rel_file = str(item["file"])
        mod_v = item.get("modify_video")
        mod_a = item.get("modify_audio")
        fake_periods = item.get("fake_periods") or []
        n_fakes = item.get("n_fakes")
        is_fake = int(n_fakes > 0) if n_fakes is not None else (1 if fake_periods else None)
        seg_start = float(fake_periods[0][0]) if fake_periods else None
        seg_end = float(fake_periods[0][1]) if fake_periods else None
        original = item.get("original")
        source_id = str(original or rel_file).replace("\\", "/")
        records.append(
            ManifestRecord(
                sample_id=f"lav_df:{Path(rel_file).stem}",
                dataset="lav_df",
                media_path=str(root / rel_file),
                video_path=str(root / rel_file),
                audio_path=str(root / rel_file),
                label_video=is_fake,
                label_visual=int(bool(mod_v)) if mod_v is not None else None,
                label_audio=int(bool(mod_a)) if mod_a is not None else None,
                label_av=is_fake,
                manipulation_type=(
                    "av_localized" if (mod_v and mod_a) else "visual_localized" if mod_v else "audio_localized" if mod_a else None
                ),
                source_video_id=source_id,
                segment_start_sec=seg_start,
                segment_end_sec=seg_end,
                segments=[[float(s), float(e)] for s, e in fake_periods],
                duration_sec=float(item["duration"]) if item.get("duration") is not None else None,
                official_split=item.get("split"),
                license_reference="LAV-DF-CC-BY-NC-4.0",
            )
        )
    return records


def build_fakeavceleb_manifest(root_dir: str | Path, metadata_csv: str | Path | None = None) -> list[ManifestRecord]:
    """Parse FakeAVCeleb meta_data.csv preserving separate visual and audio labels."""
    root = Path(root_dir)
    csv_path = Path(metadata_csv) if metadata_csv else root / "meta_data.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"FakeAVCeleb meta_data.csv not found at {csv_path}")
    records: list[ManifestRecord] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            kind = str(row.get("type", "")).strip()
            lv = 1 if kind.startswith("FakeVideo") else (0 if kind.startswith("RealVideo") else None)
            la = 1 if kind.endswith("FakeAudio") else (0 if kind.endswith("RealAudio") else None)
            l_vid = int(bool(lv or la)) if (lv is not None and la is not None) else None
            rel_path = str(row.get("path", "")).strip()
            fname = str(row.get("filename", f"row_{idx}")).strip()
            full_path = str(root / rel_path / fname) if rel_path else str(root / fname)
            records.append(
                ManifestRecord(
                    sample_id=f"fakeavceleb:{row.get('source', idx)}:{Path(fname).stem}",
                    dataset="fakeavceleb",
                    media_path=full_path,
                    video_path=full_path,
                    audio_path=full_path,
                    label_video=l_vid,
                    label_visual=lv,
                    label_audio=la,
                    label_av=l_vid,
                    manipulation_type=kind or None,
                    generator_id=row.get("method") or None,
                    source_video_id=row.get("source") or None,
                    identity_id=row.get("source") or None,
                    speaker_id=row.get("source") or None,
                    license_reference="FakeAVCeleb-Research-Terms",
                )
            )
    return records


def build_df26_holdout_manifest(root_dir: str | Path) -> list[ManifestRecord]:
    """Scan DF26 directory strictly as final_holdout_only (never usable for train/val/calibration)."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"DF26 directory not found: {root}")
    records: list[ManifestRecord] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTS:
            continue
        rel_parts = [p.lower() for p in path.relative_to(root).parts]
        label_video: int | None = None
        generator_id: str | None = None
        if "real" in rel_parts:
            label_video = 0
        elif "fake" in rel_parts:
            label_video = 1
            if len(path.relative_to(root).parts) >= 3:
                generator_id = path.relative_to(root).parts[-2]
        records.append(
            ManifestRecord(
                sample_id=f"df26:{path.relative_to(root).as_posix()}",
                dataset="df26",
                media_path=str(path),
                video_path=str(path),
                label_video=label_video,
                generator_id=generator_id,
                source_video_id=path.stem,
                official_split="final_holdout_only",
                project_split="final_holdout",
                license_reference="DF26-Controlled-Eval-Only",
            )
        )
    return records


def build_generic_folder_manifest(
    root_dir: str | Path, dataset: str, license_reference: str
) -> list[ManifestRecord]:
    """Generic manifest builder for FaceForensics++, Celeb-DF v2, DF40, AV-Deepfake1M, SynthForensics."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    official_split = "final_holdout_only" if dataset.lower() == "df26" else None
    project_split = "final_holdout" if dataset.lower() == "df26" else None
    records: list[ManifestRecord] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext not in (VIDEO_EXTS | AUDIO_EXTS):
            continue
        parts_lower = [p.lower() for p in path.relative_to(root).parts]
        label: int | None = None
        if any(tok in parts_lower for tok in ("real", "original", "bonafide", "youtube-real", "celeb-real")):
            label = 0
        elif any(tok in parts_lower for tok in ("fake", "manipulated", "synthesis", "spoof", "celeb-synthesis")):
            label = 1
        records.append(
            ManifestRecord(
                sample_id=f"{dataset}:{path.relative_to(root).as_posix()}",
                dataset=dataset,
                media_path=str(path),
                video_path=str(path) if ext in VIDEO_EXTS else None,
                audio_path=str(path) if ext in AUDIO_EXTS else None,
                label_video=label if ext in VIDEO_EXTS else None,
                label_audio=label if ext in AUDIO_EXTS else None,
                source_video_id=path.stem.split("_")[0],
                official_split=official_split,
                project_split=project_split,
                license_reference=license_reference,
            )
        )
    return records


def build_dataset_manifest(
    dataset: str, root_dir: str | Path, metadata_file: str | Path | None = None
) -> list[ManifestRecord]:
    ds = dataset.lower().strip()
    if ds == "asvspoof5":
        return build_asvspoof5_manifest(root_dir, metadata_file)
    if ds == "lav_df":
        return build_lavdf_manifest(root_dir, metadata_file)
    if ds == "fakeavceleb":
        return build_fakeavceleb_manifest(root_dir, metadata_file)
    if ds == "df26":
        return build_df26_holdout_manifest(root_dir)
    license_map = {
        "faceforensics_pp": "FaceForensics++-Academic-Terms",
        "celeb_df_v2": "Celeb-DF-Research-License",
        "df40": "DF40-Base-Corpus-Terms",
        "av_deepfake1m": "AV-Deepfake1M-EULA-CC-BY-NC-4.0",
        "synthforensics": "SynthForensics-CC-BY-NC-4.0",
    }
    return build_generic_folder_manifest(root_dir, ds, license_map.get(ds, "VERIFY_LICENSE"))
