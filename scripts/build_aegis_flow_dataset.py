#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from quantbot.ml.aegis_flow_dataset import AegisFlowDatasetConfig, build_dataset


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build competing-risk labels from AegisFlow L2 recordings."
    )
    parser.add_argument("recordings", nargs="+", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/processed/aegis-flow-training.npz"),
    )
    parser.add_argument("--sequence-length", type=int, default=120)
    parser.add_argument("--sample-stride-seconds", type=int, default=60)
    parser.add_argument("--minimum-observation-hours", type=float, default=24.0)
    args = parser.parse_args()
    config = AegisFlowDatasetConfig(
        sequence_length=args.sequence_length,
        sample_stride_seconds=args.sample_stride_seconds,
        minimum_observation_hours=args.minimum_observation_hours,
    )
    try:
        metadata = build_dataset(args.recordings, args.out, config)
    except ValueError as exc:
        raise SystemExit(f"dataset_not_ready: {exc}") from exc
    print(json.dumps(metadata, indent=2, sort_keys=True), flush=True)
    print(f"dataset: {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
