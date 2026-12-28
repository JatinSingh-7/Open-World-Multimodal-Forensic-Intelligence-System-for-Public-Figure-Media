"""Unified Click CLI for analysis, dataset prep, calibration, evaluation, and smoke demos."""

from __future__ import annotations

import json
from pathlib import Path

import click

from src.calibration.calibrator import TemperatureScaler, select_operating_thresholds
from src.datasets.adapters import build_dataset_manifest
from src.datasets.manifest import summarize_manifest, write_manifest_jsonl
from src.datasets.splitter import LeakageSafeSplitter
from src.evaluation.ablations import AblationSuiteRunner
from src.evaluation.reviewer_study import ReviewerStudyProtocol
from src.features.store import load_feature_records_jsonl
from src.fusion.network import FusionConfig
from src.pipeline.runner import ForensicPipeline
from src.reference.library import TrustedReferenceLibrary
from src.training.trainer import FusionTrainer, TrainRunConfig


@click.group()
def cli() -> None:
    """Open-World Multimodal Forensic Intelligence System CLI."""


@cli.command("analyze")
@click.argument("media_path", type=click.Path(exists=True))
@click.option("--output-dir", default=None, help="Output directory for report.json and report.html.")
@click.option("--profile", default=None, help="Threshold profile from configs/thresholds.yaml.")
@click.option("--public-figure", default=None, help="Optional public figure label for reference lookup.")
@click.option("--audio-track", default=0, type=int, help="Audio track index.")
@click.option("--mode", default="real_media_pipeline", help="Audit execution mode label.")
def analyze_cmd(
    media_path: str,
    output_dir: str | None,
    profile: str | None,
    public_figure: str | None,
    audio_track: int,
    mode: str,
) -> None:
    pipeline = ForensicPipeline(threshold_profile=profile)
    report, jp, hp = pipeline.analyze_file(
        media_path,
        output_dir=output_dir,
        audio_track_index=audio_track,
        public_figure_label=public_figure,
        execution_mode=mode,
    )
    click.echo(json.dumps({"case_id": report.case_id, "label": report.assessment.label, "json": str(jp), "html": str(hp)}, indent=2))


@cli.command("batch-analyze")
@click.argument("input_dir", type=click.Path(exists=True))
@click.option("--output-root", default="artifacts/reports/batch", help="Root folder for batch reports.")
def batch_analyze_cmd(input_dir: str, output_root: str) -> None:
    pipeline = ForensicPipeline()
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".mp4", ".mov", ".mkv", ".avi", ".webm", ".wav", ".flac", ".mp3"}
    results = []
    for p in sorted(Path(input_dir).rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            rep, jp, _ = pipeline.analyze_file(p, output_dir=Path(output_root) / p.stem)
            results.append({"file": str(p), "case_id": rep.case_id, "label": rep.assessment.label, "report": str(jp)})
    click.echo(json.dumps({"count": len(results), "cases": results}, indent=2))


@cli.command("prepare-datasets")
@click.option("--dataset", required=True, help="faceforensics_pp | celeb_df_v2 | df40 | asvspoof5 | fakeavceleb | lav_df | av_deepfake1m | synthforensics | df26")
@click.option("--input", "input_dir", required=True, type=click.Path(exists=True))
@click.option("--metadata", default=None, help="Optional protocol/metadata file path.")
@click.option("--output", required=True, help="Output manifest JSONL path.")
@click.option("--split/--no-split", default=True, help="Assign leakage-safe project splits.")
def prepare_datasets_cmd(dataset: str, input_dir: str, metadata: str | None, output: str, split: bool) -> None:
    records = build_dataset_manifest(dataset, input_dir, metadata)
    if split and dataset.lower() != "df26":
        splitter = LeakageSafeSplitter()
        records = splitter.split(records)
        splitter.verify_no_leakage(records)
    write_manifest_jsonl(records, output)
    click.echo(json.dumps(summarize_manifest(records), indent=2))


@cli.command("train-fusion")
@click.option("--train-features", required=True, type=click.Path(exists=True))
@click.option("--val-features", required=True, type=click.Path(exists=True))
@click.option("--output-dir", default="artifacts/checkpoints")
@click.option("--epochs", default=30, type=int)
@click.option("--allow-cpu", is_flag=True, help="Explicitly allow large CPU training run.")
def train_fusion_cmd(train_features: str, val_features: str, output_dir: str, epochs: int, allow_cpu: bool) -> None:
    tr = load_feature_records_jsonl(train_features)
    va = load_feature_records_jsonl(val_features)
    trainer = FusionTrainer(
        FusionConfig(),
        TrainRunConfig(output_dir=output_dir, epochs=epochs, allow_cpu_large_train=allow_cpu),
    )
    summary = trainer.train(tr, va)
    click.echo(json.dumps(summary, indent=2))


@cli.command("evaluate")
@click.option("--train-features", required=True, type=click.Path(exists=True))
@click.option("--val-features", required=True, type=click.Path(exists=True))
@click.option("--test-features", required=True, type=click.Path(exists=True))
@click.option("--output", required=True, help="JSON evaluation output path.")
def evaluate_cmd(train_features: str, val_features: str, test_features: str, output: str) -> None:
    tr = load_feature_records_jsonl(train_features)
    va = load_feature_records_jsonl(val_features)
    te = load_feature_records_jsonl(test_features)
    runner = AblationSuiteRunner()
    res = runner.run_all(tr, va, te)
    res["reviewer_study_protocol_demo"] = ReviewerStudyProtocol.run_simulated_demo(n_cases=16, seed=42)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    click.echo(json.dumps({"data_origin": res["data_origin"], "output": str(out)}, indent=2))


@cli.command("register-reference")
@click.option("--reference-id", required=True)
@click.option("--media-path", required=True, type=click.Path(exists=True))
@click.option("--source-url", required=True)
@click.option("--source-org", required=True)
@click.option("--public-figure", required=True)
@click.option("--license", "license_perm", required=True)
@click.option("--approved-by", required=True)
@click.option("--library", default="data/reference_library.json")
def register_reference_cmd(
    reference_id: str,
    media_path: str,
    source_url: str,
    source_org: str,
    public_figure: str,
    license_perm: str,
    approved_by: str,
    library: str,
) -> None:
    lib = TrustedReferenceLibrary(library)
    rec = lib.register(
        reference_id=reference_id,
        media_path=media_path,
        source_url=source_url,
        source_org=source_org,
        public_figure_label=public_figure,
        license_permission=license_perm,
        approved_by=approved_by,
        verification_status="APPROVED",
    )
    click.echo(rec.model_dump_json(indent=2))


@cli.command("calibrate")
@click.option("--logits-json", required=True, type=click.Path(exists=True), help='JSON file with {"logits": [...], "labels": [...]}.')
@click.option("--output", default="artifacts/checkpoints/fusion_calibration.json")
def calibrate_cmd(logits_json: str, output: str) -> None:
    data = json.loads(Path(logits_json).read_text(encoding="utf-8"))
    art = TemperatureScaler().fit(data["logits"], data["labels"], fit_split="calibration")
    art.save(output)
    probs = [art.calibrate_logit(z) for z in data["logits"]]
    thr = select_operating_thresholds(probs, data["labels"])
    click.echo(json.dumps({"calibration": art.model_dump(), "thresholds": thr}, indent=2))


if __name__ == "__main__":
    cli()
