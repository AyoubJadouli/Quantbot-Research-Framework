#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from quantbot.data.public_archive import PublicArchiveLoadResult, load_spot_klines
from quantbot.ml.overwiner import ONE_MINUTE_NS, PAIR_COUNT
from quantbot.ml.overwiner_set_target_store import (
    ACTION_CAPACITY,
    ACTION_INDEX_SENTINEL,
    OverWinerSetTargetStore,
    iter_direct_set_target_chunks,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build immutable target-only OverWiner anchor-plus-five action IDs from "
            "official public Spot archives. This command has no order path."
        )
    )
    parser.add_argument(
        "--base-store",
        type=Path,
        default=Path("data/processed/overwiner-15m-1m"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/raw/overwiner-15m-1m"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/processed/overwiner-15m-1m-set-v1"),
    )
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=10)
    return parser


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_base_contract(base_store: Path) -> tuple[np.ndarray, tuple[str, ...], dict[str, object]]:
    manifest_path = base_store / "array-manifest.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("base array manifest must be a JSON object")
    if int(raw.get("pair_count", -1)) != PAIR_COUNT:
        raise ValueError(f"base array store must contain exactly {PAIR_COUNT} pairs")
    symbols_raw = raw.get("symbols")
    if not isinstance(symbols_raw, list):
        raise ValueError("base array manifest symbols must be a list")
    symbols = tuple(str(symbol).strip().upper() for symbol in symbols_raw)
    if len(symbols) != PAIR_COUNT or len(set(symbols)) != PAIR_COUNT:
        raise ValueError(f"base array store must contain {PAIR_COUNT} unique symbols")
    timestamps = np.load(base_store / "timestamps.npy", mmap_mode="r", allow_pickle=False)
    if timestamps.ndim != 1 or timestamps.dtype != np.dtype("int64"):
        raise ValueError("base timestamps must be one-dimensional int64 UTC nanoseconds")
    if len(timestamps) < 1 or np.any(np.diff(timestamps) != ONE_MINUTE_NS):
        raise ValueError("base timestamps must be non-empty and exactly one-minute contiguous")
    time_rows = int(raw.get("time_rows", -1))
    if len(timestamps) != time_rows:
        raise ValueError("base timestamp rows do not match the array manifest")
    metadata: dict[str, object] = {
        "base_array_store": str(base_store),
        "base_array_manifest_sha256": _sha256_file(manifest_path),
        "base_timestamps_npy_sha256": _sha256_file(base_store / "timestamps.npy"),
    }
    return timestamps, symbols, metadata


def _load_archives(
    *,
    symbols: tuple[str, ...],
    start: pd.Timestamp,
    end: pd.Timestamp,
    cache_dir: Path,
    workers: int,
) -> dict[str, PublicArchiveLoadResult]:
    results: dict[str, PublicArchiveLoadResult] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(
                load_spot_klines,
                symbol=symbol,
                interval="1m",
                start=start,
                end=end,
                cache_dir=cache_dir,
            ): symbol
            for symbol in symbols
        }
        for future in as_completed(futures):
            symbol = futures[future]
            result = future.result()
            results[symbol] = result
            print(
                f"loaded {symbol}: rows={len(result.candles):,} "
                f"missing_days={len(result.missing_days)} files={len(result.source_files)}",
                flush=True,
            )
    return results


def _price_panel(
    *,
    symbols: tuple[str, ...],
    index: pd.DatetimeIndex,
    loads: dict[str, PublicArchiveLoadResult],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    opens = np.full((len(index), PAIR_COUNT), np.nan, dtype=np.float64)
    closes = np.full_like(opens, np.nan)
    availability = np.zeros_like(opens, dtype=bool)
    for pair, symbol in enumerate(symbols):
        frame = loads[symbol].candles.set_index("timestamp").reindex(index)
        open_values = pd.to_numeric(frame["open"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        close_values = pd.to_numeric(frame["close"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        valid = (
            np.isfinite(open_values)
            & np.isfinite(close_values)
            & (open_values > 0.0)
            & (close_values > 0.0)
        )
        opens[:, pair] = open_values
        closes[:, pair] = close_values
        availability[:, pair] = valid
    return opens, closes, availability


def main() -> int:
    args = _parser().parse_args()
    if args.chunk_size < 1:
        raise ValueError("chunk-size must be positive")
    if args.workers < 1:
        raise ValueError("workers must be positive")
    if args.out.exists():
        raise FileExistsError(
            f"immutable output already exists; choose a new --out path: {args.out}"
        )

    base_timestamps, symbols, base_metadata = _load_base_contract(args.base_store)
    start = pd.Timestamp(int(base_timestamps[0]), unit="ns", tz="UTC")
    # The target authority ends with the base period. No later archive row may
    # repair its final 68 incomplete labels.
    end = pd.Timestamp(int(base_timestamps[-1]), unit="ns", tz="UTC") + pd.Timedelta(
        minutes=1
    )
    index = pd.date_range(start, end, freq="1min", inclusive="left")
    expected_decision_timestamps = index.to_numpy(
        dtype="datetime64[ns]"
    ).astype(np.int64)
    if not np.array_equal(expected_decision_timestamps, base_timestamps):
        raise ValueError("public-price index does not align exactly with base decision timestamps")

    loads = _load_archives(
        symbols=symbols,
        start=start,
        end=end,
        cache_dir=args.cache_dir,
        workers=args.workers,
    )
    opens, closes, availability = _price_panel(
        symbols=symbols,
        index=index,
        loads=loads,
    )
    target_ids = np.full(
        (len(base_timestamps), PAIR_COUNT, ACTION_CAPACITY),
        ACTION_INDEX_SENTINEL,
        dtype=np.uint8,
    )
    target_valid = np.zeros((len(base_timestamps), PAIR_COUNT), dtype=bool)
    timestamps_ns = index.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    for chunk in iter_direct_set_target_chunks(
        open_prices=opens,
        close_prices=closes,
        availability=availability,
        timestamps=timestamps_ns,
        chunk_size=args.chunk_size,
        decision_count=len(base_timestamps),
    ):
        start_index = int(chunk.decision_indices[0]) if len(chunk.decision_indices) else 0
        stop_index = start_index + len(chunk.decision_indices)
        target_ids[start_index:stop_index] = chunk.acceptable_action_indices
        target_valid[start_index:stop_index] = chunk.target_valid
        print(
            f"generated decisions [{start_index:,}, {stop_index:,}) / "
            f"{len(base_timestamps):,}",
            flush=True,
        )
    if bool(target_valid[-68:].any()):
        raise RuntimeError("the final 68 base rows must remain target-invalid")

    source_files = {
        symbol: [asdict(source) for source in loads[symbol].source_files]
        for symbol in symbols
    }
    missing_days = {
        symbol: list(loads[symbol].missing_days)
        for symbol in symbols
        if loads[symbol].missing_days
    }
    provenance: dict[str, object] = {
        **base_metadata,
        "source": "official Binance public Spot one-minute kline archive",
        "source_base": "https://data.binance.vision/data/spot",
        "loaded_period": [start.isoformat(), end.isoformat()],
        "source_files": source_files,
        "missing_archive_days": missing_days,
        "builder_sha256": _sha256_file(Path(__file__)),
        "direct_generator_sha256": _sha256_file(
            Path("src/quantbot/ml/overwiner_set_target_store.py")
        ),
        "dense_oracle_sha256": _sha256_file(
            Path("src/quantbot/ml/overwiner_opportunity_surface.py")
        ),
    }
    store = OverWinerSetTargetStore.create(
        args.out,
        acceptable_action_indices=target_ids,
        target_valid=target_valid,
        open_prices=opens[: len(base_timestamps)].astype(np.float32),
        close_prices=closes[: len(base_timestamps)].astype(np.float32),
        timestamps=np.asarray(base_timestamps),
        symbols=symbols,
        provenance=provenance,
    )
    summary = {
        "status": "target_only_research_artifact",
        "authority": "no_pair_selection_no_runtime_action_no_order_path",
        "store": str(store.root),
        "time_rows": store.time_rows,
        "symbols": list(store.symbols),
        "histograms": store.manifest["histograms"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
