#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from quantbot.data.public_archive import load_spot_klines
from quantbot.ml.overwiner_opportunity_surface import (
    NearOptimalPointConfig,
    OpportunitySurfaceSchema,
    extract_near_optimal_opportunity_points,
    iter_opportunity_surface_target_chunks,
)
from quantbot.research.overwiner import DEFAULT_SYMBOLS


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate target-only anchor-plus-five opportunity points on public Spot candles."
        )
    )
    parser.add_argument("--start", default="2026-01-30T00:00:00Z")
    parser.add_argument("--end", default="2026-01-31T02:00:00Z")
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/raw/overwiner-15m-1m"),
    )
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--maximum-additional-points", type=int, default=5)
    parser.add_argument("--minimum-net-bps", type=float, default=0.0)
    parser.add_argument("--maximum-regret-bps", type=float, default=20.0)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("labs/results/overwiner-opportunity-points/smoke-summary.json"),
    )
    return parser


def _price_panel(
    *,
    symbols: tuple[str, ...],
    start: pd.Timestamp,
    end: pd.Timestamp,
    cache_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, object]]]:
    index = pd.date_range(start, end, freq="1min", inclusive="left")
    opens = np.full((len(index), len(symbols)), np.nan, dtype=np.float64)
    closes = np.full_like(opens, np.nan)
    availability = np.zeros_like(opens, dtype=bool)
    sources: list[dict[str, object]] = []
    for pair, symbol in enumerate(symbols):
        loaded = load_spot_klines(
            symbol=symbol,
            interval="1m",
            start=start,
            end=end,
            cache_dir=cache_dir,
        )
        frame = loaded.candles.set_index("timestamp").reindex(index)
        open_values = pd.to_numeric(frame["open"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        close_values = pd.to_numeric(frame["close"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        valid = np.isfinite(open_values) & np.isfinite(close_values)
        opens[:, pair] = open_values
        closes[:, pair] = close_values
        availability[:, pair] = valid
        sources.extend(
            {
                "symbol": symbol,
                "kind": item.kind,
                "period": item.period,
                "sha256": item.sha256,
                "cache_path": item.path,
            }
            for item in loaded.source_files
        )
    return (
        opens,
        closes,
        availability,
        index.to_numpy(dtype="datetime64[ns]").astype(np.int64),
        sources,
    )


def main() -> int:
    args = _parser().parse_args()
    symbols = tuple(str(value).upper() for value in args.symbols)
    if len(symbols) != 10 or len(set(symbols)) != 10:
        raise ValueError("opportunity-point evaluation requires ten unique symbols")
    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end)
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
    if end <= start:
        raise ValueError("end must be later than start")
    if args.chunk_size < 1:
        raise ValueError("chunk-size must be positive")

    schema = OpportunitySurfaceSchema()
    point_config = NearOptimalPointConfig(
        maximum_additional_points=args.maximum_additional_points,
        minimum_net_bps=args.minimum_net_bps,
        maximum_regret_bps=args.maximum_regret_bps,
    )
    opens, closes, availability, timestamps, sources = _price_panel(
        symbols=symbols,
        start=start,
        end=end,
        cache_dir=args.cache_dir,
    )

    count_histogram: Counter[int] = Counter()
    per_symbol_counts: dict[str, Counter[int]] = {
        symbol: Counter() for symbol in symbols
    }
    complete_pair_rows = 0
    anchor_returns: list[np.ndarray] = []
    retained_returns: list[np.ndarray] = []
    for surface in iter_opportunity_surface_target_chunks(
        open_prices=opens,
        close_prices=closes,
        availability=availability,
        timestamps=timestamps,
        chunk_size=args.chunk_size,
        schema=schema,
    ):
        points = extract_near_optimal_opportunity_points(surface, config=point_config)
        counts = points.valid_counts
        complete_pair_rows += int(surface.complete_surface_mask.sum())
        count_histogram.update(int(value) for value in counts.ravel())
        for pair, symbol in enumerate(symbols):
            per_symbol_counts[symbol].update(int(value) for value in counts[:, pair])
        nonempty = counts > 0
        if bool(nonempty.any()):
            anchor_returns.append(points.net_return_bps[..., 0][nonempty])
        if bool(points.valid_mask.any()):
            retained_returns.append(points.net_return_bps[points.valid_mask])

    anchors = (
        np.concatenate(anchor_returns).astype(np.float64)
        if anchor_returns
        else np.empty(0, dtype=np.float64)
    )
    retained = (
        np.concatenate(retained_returns).astype(np.float64)
        if retained_returns
        else np.empty(0, dtype=np.float64)
    )
    pair_rows = len(timestamps) * len(symbols)
    nonempty_pair_rows = pair_rows - count_histogram[0]
    additional_points = sum(max(count - 1, 0) * rows for count, rows in count_histogram.items())
    payload = {
        "status": "target_only_development_diagnostic",
        "authority": "no_pair_selection_no_runtime_action",
        "period_start": start.isoformat(),
        "period_end_exclusive": end.isoformat(),
        "symbols": list(symbols),
        "rows": len(timestamps),
        "pair_rows": pair_rows,
        "complete_pair_rows": complete_pair_rows,
        "nonempty_pair_rows": nonempty_pair_rows,
        "nonempty_fraction_of_complete": (
            nonempty_pair_rows / complete_pair_rows if complete_pair_rows else 0.0
        ),
        "count_histogram": {
            str(count): count_histogram[count] for count in range(point_config.point_capacity + 1)
        },
        "additional_points": additional_points,
        "average_additional_points_when_nonempty": (
            additional_points / nonempty_pair_rows if nonempty_pair_rows else 0.0
        ),
        "full_anchor_plus_five_fraction_when_nonempty": (
            count_histogram[point_config.point_capacity] / nonempty_pair_rows
            if nonempty_pair_rows
            else 0.0
        ),
        "anchor_net_bps": {
            "mean": float(np.mean(anchors)) if len(anchors) else None,
            "median": float(np.median(anchors)) if len(anchors) else None,
            "minimum": float(np.min(anchors)) if len(anchors) else None,
        },
        "retained_point_net_bps": {
            "mean": float(np.mean(retained)) if len(retained) else None,
            "median": float(np.median(retained)) if len(retained) else None,
            "minimum": float(np.min(retained)) if len(retained) else None,
        },
        "per_symbol_count_histogram": {
            symbol: {
                str(count): per_symbol_counts[symbol][count]
                for count in range(point_config.point_capacity + 1)
            }
            for symbol in symbols
        },
        "surface_schema": schema.metadata(),
        "point_config": point_config.metadata(),
        "source_files": sources,
        "important_limitations": [
            "Every point uses future prices and is a target/diagnostic, never a model input.",
            "Positive net includes 21 bps but still omits spread, slippage, and fill uncertainty.",
            "A profitable target set does not establish that a causal model can predict it.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
