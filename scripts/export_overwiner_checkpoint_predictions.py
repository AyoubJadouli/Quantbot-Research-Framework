#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from quantbot.ml.overwiner_checkpoint_export import export_checkpoint_predictions


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export causal OverWiner predictions from a research-only checkpoint. "
            "Replays feature history from row zero; never uses future persisted state."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/processed/overwiner-15m-1m"),
    )
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--split", default="policy_validation")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chunk-length", type=int, default=2048)
    parser.add_argument("--torch-threads", type=int, default=8)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.torch_threads < 1:
        raise ValueError("torch thread count must be positive")
    torch.set_num_threads(args.torch_threads)
    torch.set_num_interop_threads(max(1, min(4, args.torch_threads)))
    evidence = export_checkpoint_predictions(
        checkpoint_path=args.checkpoint,
        dataset_dir=args.dataset_dir,
        split_file=args.split_file,
        split_name=args.split,
        output_path=args.out,
        chunk_length=args.chunk_length,
        device=torch.device("cpu"),
    )
    print(json.dumps(asdict(evidence), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
