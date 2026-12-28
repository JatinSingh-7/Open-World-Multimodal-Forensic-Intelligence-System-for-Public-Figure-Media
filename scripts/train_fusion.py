"""Train ReliabilityGatedFusionNet on real cached expert features (never synthetic fixtures)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.store import load_feature_records_jsonl
from src.fusion.network import FusionConfig
from src.training.trainer import FusionTrainer, TrainRunConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ReliabilityGatedFusionNet.")
    parser.add_argument("--train-features", required=True)
    parser.add_argument("--val-features", required=True)
    parser.add_argument("--output-dir", default="artifacts/checkpoints")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--temporal-encoder", choices=["gru", "transformer"], default="gru")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()

    tr = load_feature_records_jsonl(args.train_features)
    va = load_feature_records_jsonl(args.val_features)
    cfg = FusionConfig(latent_dim=args.latent_dim, temporal_encoder=args.temporal_encoder)
    tcfg = TrainRunConfig(
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        allow_cpu_large_train=args.allow_cpu,
    )
    summary = FusionTrainer(cfg, tcfg).train(tr, va)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
