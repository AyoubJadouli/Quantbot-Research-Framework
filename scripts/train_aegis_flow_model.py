#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from quantbot.ml.aegis_flow import AegisFlowTrainingConfig, train_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the AegisFlow competing-risk TCN.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("labs/checkpoints/aegis-flow-competing-risk.pt"),
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()
    config = AegisFlowTrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        hidden_channels=args.hidden_channels,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
    )
    try:
        metadata = train_dataset(args.dataset, args.out, config)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"training_blocked: {exc}") from exc
    print(json.dumps(metadata, indent=2, sort_keys=True), flush=True)
    print(f"checkpoint: {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
