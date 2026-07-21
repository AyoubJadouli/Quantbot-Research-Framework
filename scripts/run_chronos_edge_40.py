#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import date, timedelta
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import accuracy_score

from quantbot.research.chronos_edge import (
    FEATURE_COLUMNS,
    ChronosEdgeConfig,
    backtest_predictions,
    build_long_dataset,
    predict_models,
    select_validation_threshold,
    train_models,
    validation_metrics,
)

BASE_URL = "https://data.binance.vision/data/spot"
INTERVAL = "5m"
KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trade_count",
    "taker_base",
    "taker_quote",
    "ignore",
]


def _month_starts(start: date, end: date) -> list[date]:
    cursor = start.replace(day=1)
    months: list[date] = []
    while cursor <= end:
        months.append(cursor)
        cursor = date(
            cursor.year + (cursor.month == 12),
            1 if cursor.month == 12 else cursor.month + 1,
            1,
        )
    return months


def _month_end(month: date) -> date:
    following = date(
        month.year + (month.month == 12),
        1 if month.month == 12 else month.month + 1,
        1,
    )
    return following - timedelta(days=1)


def _fetch_zip(url: str, path: Path) -> bytes | None:
    if path.exists():
        return path.read_bytes()
    response = requests.get(url, timeout=60)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return response.content


def _parse_zip(payload: bytes, symbol: str) -> pd.DataFrame:
    with ZipFile(BytesIO(payload)) as archive:
        member = next(name for name in archive.namelist() if name.endswith(".csv"))
        frame = pd.read_csv(archive.open(member), header=None, names=KLINE_COLUMNS)
    numeric_time = pd.to_numeric(frame["open_time"], errors="coerce")
    unit = "us" if numeric_time.dropna().median() > 100_000_000_000_000 else "ms"
    frame["timestamp"] = pd.to_datetime(numeric_time, unit=unit, utc=True)
    frame["symbol"] = symbol
    numeric_columns = ("open", "high", "low", "close", "volume", "quote_volume")
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame[["timestamp", "symbol", *numeric_columns]].dropna()


def _load_symbol(
    symbol: str,
    start: date,
    end: date,
    cache_dir: Path,
) -> tuple[str, pd.DataFrame, list[str], list[dict[str, object]]]:
    pieces: list[pd.DataFrame] = []
    missing_days: list[str] = []
    files: list[dict[str, object]] = []
    for month in _month_starts(start, end):
        month_name = f"{month.year:04d}-{month.month:02d}"
        filename = f"{symbol}-{INTERVAL}-{month_name}.zip"
        path = cache_dir / symbol / filename
        url = f"{BASE_URL}/monthly/klines/{symbol}/{INTERVAL}/{filename}"
        payload = _fetch_zip(url, path)
        if payload is not None:
            pieces.append(_parse_zip(payload, symbol))
            files.append({"path": str(path), "url": url, "sha256": sha256(payload).hexdigest()})
            continue
        day = max(start, month)
        final_day = min(end, _month_end(month))
        while day <= final_day:
            day_name = day.isoformat()
            filename = f"{symbol}-{INTERVAL}-{day_name}.zip"
            path = cache_dir / symbol / filename
            url = f"{BASE_URL}/daily/klines/{symbol}/{INTERVAL}/{filename}"
            payload = _fetch_zip(url, path)
            if payload is None:
                missing_days.append(day_name)
            else:
                pieces.append(_parse_zip(payload, symbol))
                files.append({"path": str(path), "url": url, "sha256": sha256(payload).hexdigest()})
            day += timedelta(days=1)
    if not pieces:
        return symbol, pd.DataFrame(), missing_days, files
    frame = pd.concat(pieces, ignore_index=True).drop_duplicates("timestamp")
    lower = pd.Timestamp(start, tz="UTC")
    upper = pd.Timestamp(end + timedelta(days=1), tz="UTC")
    frame = frame[(frame["timestamp"] >= lower) & (frame["timestamp"] < upper)]
    return symbol, frame.sort_values("timestamp").reset_index(drop=True), missing_days, files


def _period(
    frame: pd.DataFrame,
    start: str,
    end: str,
    purge_hours: int = 4,
) -> pd.DataFrame:
    lower = pd.Timestamp(start, tz="UTC")
    upper = pd.Timestamp(end, tz="UTC") - timedelta(hours=purge_hours)
    return frame[(frame["timestamp"] >= lower) & (frame["timestamp"] < upper)].copy()


def _candle_period(
    candles: dict[str, pd.DataFrame], start: str, end: str
) -> dict[str, pd.DataFrame]:
    lower = pd.Timestamp(start, tz="UTC")
    upper = pd.Timestamp(end, tz="UTC")
    return {
        symbol: frame[(frame["timestamp"] >= lower) & (frame["timestamp"] < upper)].copy()
        for symbol, frame in candles.items()
    }


def _choose_threshold(
    predictions: pd.DataFrame,
    candles: dict[str, pd.DataFrame],
    config: ChronosEdgeConfig,
) -> tuple[float, float | None, pd.DataFrame, dict[str, object], pd.DataFrame]:
    rows: list[dict[str, object]] = []
    results: dict[float, tuple[dict[str, object], pd.DataFrame]] = {}
    for threshold in [*np.round(np.arange(0.50, 0.951, 0.025), 3), 1.0]:
        summary, trades = backtest_predictions(predictions, candles, float(threshold), config)
        results[float(threshold)] = (summary, trades)
        rows.append(summary)
    frontier = pd.DataFrame(rows)
    selected, diagnostic_threshold = select_validation_threshold(frontier)
    summary, trades = results[selected]
    return selected, diagnostic_threshold, frontier, summary, trades


def _classification_metrics(
    models: dict[str, object], frame: pd.DataFrame, features: list[str]
) -> dict[str, object]:
    viable = frame[frame["oracle_viable"] == 1]
    if viable.empty:
        return {}
    x = viable[features]
    return {
        "horizon_accuracy_on_viable": float(
            accuracy_score(viable["oracle_horizon_bars"], models["horizon"].predict(x))
        ),
        "take_profit_accuracy_on_viable": float(
            accuracy_score(viable["oracle_tp_bps"], models["take_profit"].predict(x))
        ),
        "stop_loss_accuracy_on_viable": float(
            accuracy_score(viable["oracle_sl_bps"], models["stop_loss"].predict(x))
        ),
    }


def _buy_hold(candles: dict[str, pd.DataFrame]) -> dict[str, float]:
    returns = {
        symbol: (float(frame.iloc[-1]["close"]) / float(frame.iloc[0]["open"]) - 1.0) * 10_000.0
        for symbol, frame in candles.items()
        if not frame.empty
    }
    returns["equal_weight_bps"] = float(np.mean(list(returns.values()))) if returns else 0.0
    return returns


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train and backtest the research-only ChronosEdge 40 model."
    )
    parser.add_argument("--start", default="2025-03-01")
    parser.add_argument("--end", default="2026-06-30", help="Inclusive date.")
    parser.add_argument("--train-end", default="2026-03-01", help="Exclusive boundary.")
    parser.add_argument("--validation-end", default="2026-04-01", help="Exclusive boundary.")
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/chronos-edge-40/archive"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/chronos-edge-40-12m-1m-3m"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("labs/checkpoints/chronos-edge-40.joblib")
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-iter", type=int, default=180)
    args = parser.parse_args()

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    end_exclusive = (end + timedelta(days=1)).isoformat()
    if not args.start < args.train_end < args.validation_end < end_exclusive:
        raise SystemExit("expected start < train-end < validation-end < end+1day")

    frames: dict[str, pd.DataFrame] = {}
    missing: dict[str, list[str]] = {}
    source_files: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {
            executor.submit(_load_symbol, symbol, start, end, args.cache_dir): symbol
            for symbol in args.symbols
        }
        for future in as_completed(futures):
            symbol, frame, missing_days, files = future.result()
            if frame.empty:
                raise SystemExit(f"no data loaded for {symbol}")
            frames[symbol] = frame
            missing[symbol] = missing_days
            source_files.extend(files)
            print(
                f"loaded {symbol}: {len(frame):,} bars; missing_days={len(missing_days)}",
                flush=True,
            )

    config = ChronosEdgeConfig(max_iter=args.max_iter)
    candles = pd.concat(frames.values(), ignore_index=True)
    print(f"building causal features and interval labels for {len(candles):,} bars", flush=True)
    dataset = build_long_dataset(candles, config)
    symbol_features = [f"symbol_{symbol}" for symbol in sorted(frames)]
    features = [*FEATURE_COLUMNS, *symbol_features]
    train = _period(dataset, args.start, args.train_end)
    validation = _period(dataset, args.train_end, args.validation_end)
    test = _period(dataset, args.validation_end, end_exclusive)
    if min(len(train), len(validation), len(test)) == 0:
        raise SystemExit("one or more chronological splits are empty")

    print(
        f"training six heads: train={len(train):,} validation={len(validation):,} "
        f"test={len(test):,}",
        flush=True,
    )
    models = train_models(train, features, config)
    validation_predictions = predict_models(models, validation, features)
    validation_candles = _candle_period(frames, args.train_end, args.validation_end)
    (
        threshold,
        diagnostic_threshold,
        frontier,
        validation_backtest,
        validation_trades,
    ) = _choose_threshold(validation_predictions, validation_candles, config)
    print(f"validation selected threshold={threshold:.3f}", flush=True)

    test_predictions = predict_models(models, test, features)
    test_candles = _candle_period(frames, args.validation_end, end_exclusive)
    test_backtest, test_trades = backtest_predictions(
        test_predictions, test_candles, threshold, config
    )
    diagnostic_test_backtest: dict[str, object] | None = None
    diagnostic_test_trades = pd.DataFrame()
    if diagnostic_threshold is not None and diagnostic_threshold != threshold:
        diagnostic_test_backtest, diagnostic_test_trades = backtest_predictions(
            test_predictions, test_candles, diagnostic_threshold, config
        )
    metrics = validation_metrics(models, validation, features, config)
    metrics.update(_classification_metrics(models, validation, features))

    args.out.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "strategy": "ChronosEdge 40",
        "models": models,
        "feature_columns": features,
        "symbols": sorted(frames),
        "threshold": threshold,
        "config": asdict(config),
        "splits": {
            "train": [args.start, args.train_end],
            "validation": [args.train_end, args.validation_end],
            "test": [args.validation_end, end_exclusive],
            "purge_hours": 4,
        },
    }
    joblib.dump(artifact, args.checkpoint)

    manifest = {
        "source": "official Binance public Spot kline archive",
        "base_url": BASE_URL,
        "interval": INTERVAL,
        "requested_start": args.start,
        "requested_end_inclusive": args.end,
        "symbols": sorted(frames),
        "bars_by_symbol": {symbol: len(frame) for symbol, frame in frames.items()},
        "first_timestamp_by_symbol": {
            symbol: str(frame.iloc[0]["timestamp"]) for symbol, frame in frames.items()
        },
        "last_timestamp_by_symbol": {
            symbol: str(frame.iloc[-1]["timestamp"]) for symbol, frame in frames.items()
        },
        "missing_days_by_symbol": missing,
        "files": source_files,
    }
    summary = {
        "strategy": "ChronosEdge 40",
        "research_only": True,
        "guaranteed_profit": False,
        "config": asdict(config),
        "selected_validation_threshold": threshold,
        "best_active_validation_threshold": diagnostic_threshold,
        "selection_decision": (
            "NO_TRADE: no active threshold with at least 10 trades was profitable on validation"
            if threshold == 1.0
            else "active threshold passed validation profitability gate"
        ),
        "split_rows": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "viable_label_rate": {
            "train": float(train["oracle_viable"].mean()),
            "validation": float(validation["oracle_viable"].mean()),
            "test": float(test["oracle_viable"].mean()),
        },
        "validation_model_metrics": metrics,
        "validation_backtest": validation_backtest,
        "test_backtest": test_backtest,
        "diagnostic_test_at_best_active_validation_threshold": diagnostic_test_backtest,
        "test_buy_hold": _buy_hold(test_candles),
        "checkpoint": str(args.checkpoint),
        "data_manifest": str(args.out / "data-manifest.json"),
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    (args.out / "data-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    frontier.to_csv(args.out / "validation-threshold-frontier.csv", index=False)
    validation_trades.to_csv(args.out / "validation-trades.csv", index=False)
    test_trades.to_csv(args.out / "test-trades.csv", index=False)
    diagnostic_test_trades.to_csv(args.out / "diagnostic-active-test-trades.csv", index=False)
    validation_predictions.to_csv(args.out / "validation-predictions.csv.gz", index=False)
    test_predictions.to_csv(args.out / "test-predictions.csv.gz", index=False)
    print(json.dumps(summary, indent=2, sort_keys=True, default=str), flush=True)
    print(f"artifacts: {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
