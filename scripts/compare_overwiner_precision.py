#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from quantbot.ml.overwiner import OverWinerArrayStore
from quantbot.ml.overwiner_precision import compare_forecasts


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare aligned OverWiner forecasts on proper losses and "
            "pair-selection regret."
        )
    )
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/processed/overwiner-15m-1m"),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    return parser


def _load(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=False) as values:
        timestamps = np.asarray(values["timestamps_ns"], dtype=np.int64)
        outputs = {
            name: np.asarray(values[name])
            for name in (
                "mean_net_bps",
                "net_quantiles_bps",
                "p_positive",
                "p_net_ge_30",
            )
        }
    return timestamps, outputs


def main() -> int:
    args = _parser().parse_args()
    baseline_timestamps, baseline = _load(args.baseline)
    candidate_timestamps, candidate = _load(args.candidate)
    if not np.array_equal(baseline_timestamps, candidate_timestamps):
        raise ValueError("baseline and candidate timestamps must match exactly")

    store = OverWinerArrayStore.open(args.dataset_dir)
    indices = np.searchsorted(store.timestamps, baseline_timestamps)
    if bool(np.any(indices >= store.time_rows)) or not np.array_equal(
        store.timestamps[indices], baseline_timestamps
    ):
        raise ValueError("prediction timestamps are not present in the target store")
    targets = np.asarray(store.targets["terminal_net_bps"][indices], dtype=np.float32)
    mask = np.asarray(store.targets["label_mask"][indices], dtype=bool)
    comparison = compare_forecasts(
        timestamps_ns=baseline_timestamps,
        baseline=baseline,
        candidate=candidate,
        targets=targets,
        label_mask=mask,
        bootstrap_samples=args.bootstrap_samples,
    )
    payload = {
        "status": "development_comparison_only",
        "baseline": str(args.baseline),
        "candidate": str(args.candidate),
        "dataset_dir": str(args.dataset_dir),
        "period_start": str(baseline_timestamps[0].astype("datetime64[ns]")),
        "period_end_inclusive": str(baseline_timestamps[-1].astype("datetime64[ns]")),
        "rows": len(baseline_timestamps),
        "comparison": comparison,
        "operational_action": "NO_TRADE",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
