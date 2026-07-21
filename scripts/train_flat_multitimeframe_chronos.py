#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path

import joblib
import pandas as pd

from quantbot.research.chronos_edge import (
    ChronosEdgeConfig,
    backtest_predictions,
    predict_models,
    train_models,
)
from quantbot.research.flat_multitimeframe import (
    FlatMultiTimeframeConfig,
    build_flat_multitimeframe_dataset,
)

try:
    from scripts.backtest_orderbook_stability_proxy import _load_symbol
    from scripts.run_chronos_edge_40 import _candle_period, _period
    from scripts.tune_chronos_edge_40 import (
        apply_output_profile,
        refine_threshold,
        search_output_profiles,
    )
except ModuleNotFoundError:
    from backtest_orderbook_stability_proxy import _load_symbol
    from run_chronos_edge_40 import _candle_period, _period
    from tune_chronos_edge_40 import (
        apply_output_profile,
        refine_threshold,
        search_output_profiles,
    )


def _load_minute_frame(
    symbol: str,
    start: date,
    end: date,
    cache_dir: Path,
) -> tuple[pd.DataFrame, list[str]]:
    _, indexed, missing = _load_symbol(symbol, start, end, cache_dir)
    if indexed.empty:
        return pd.DataFrame(), missing
    frame = indexed.reset_index().rename(columns={indexed.index.name or "index": "timestamp"})
    return frame, missing


def _monthly_results(
    predictions: pd.DataFrame,
    candles: dict[str, pd.DataFrame],
    profile: dict[str, object],
    config: ChronosEdgeConfig,
) -> pd.DataFrame:
    filtered = apply_output_profile(
        predictions,
        int(profile["max_tp_bps"]),
        int(profile["max_sl_bps"]),
        int(profile["max_horizon_minutes"]),
    )
    rows: list[dict[str, object]] = []
    for name, start, end in (
        ("april", "2026-04-01", "2026-05-01"),
        ("may", "2026-05-01", "2026-06-01"),
        ("june", "2026-06-01", "2026-07-01"),
    ):
        lower = pd.Timestamp(start, tz="UTC")
        upper = pd.Timestamp(end, tz="UTC")
        period_predictions = filtered[
            (filtered["timestamp"] >= lower) & (filtered["timestamp"] < upper)
        ]
        summary, _ = backtest_predictions(
            period_predictions,
            _candle_period(candles, start, end),
            float(profile["threshold"]),
            config,
        )
        rows.append({"period": name, **summary})
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train a flattened 1m-to-7d multi-timeframe ChronosEdge model."
    )
    parser.add_argument("--warmup-start", default="2024-09-01")
    parser.add_argument("--train-start", default="2025-03-01")
    parser.add_argument("--train-end", default="2026-03-01")
    parser.add_argument("--calibration-start", default="2026-04-01")
    parser.add_argument("--end", default="2026-06-30", help="Inclusive date.")
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("data/raw/flat-multitimeframe/archive-1m")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("labs/results/flat-multitimeframe-chronos")
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("labs/checkpoints/flat-multitimeframe-chronos-calibration.joblib"),
    )
    parser.add_argument("--max-iter", type=int, default=120)
    args = parser.parse_args()

    warmup_start = date.fromisoformat(args.warmup_start)
    end = date.fromisoformat(args.end)
    end_exclusive = (end + timedelta(days=1)).isoformat()
    chronos_config = ChronosEdgeConfig(max_iter=args.max_iter)
    flat_config = FlatMultiTimeframeConfig()
    datasets: list[pd.DataFrame] = []
    candle_frames: dict[str, pd.DataFrame] = {}
    feature_columns: list[str] | None = None
    missing_by_symbol: dict[str, list[str]] = {}

    for symbol in args.symbols:
        print(f"loading one-minute data for {symbol}", flush=True)
        minute_frame, missing = _load_minute_frame(symbol, warmup_start, end, args.cache_dir)
        if minute_frame.empty or missing:
            raise SystemExit(f"incomplete one-minute data for {symbol}: missing={missing}")
        print(
            f"building flattened features for {symbol}: {len(minute_frame):,} minutes", flush=True
        )
        dataset, candles, columns = build_flat_multitimeframe_dataset(
            minute_frame,
            symbol,
            chronos_config,
            flat_config,
        )
        datasets.append(dataset)
        candle_frames[symbol] = candles
        missing_by_symbol[symbol] = missing
        if feature_columns is None:
            feature_columns = columns
        elif columns != feature_columns:
            raise SystemExit("feature schema mismatch between symbols")
        del minute_frame
        print(f"built {symbol}: {len(dataset):,} decision rows", flush=True)

    if feature_columns is None:
        raise SystemExit("no feature columns built")
    data = pd.concat(datasets, ignore_index=True).sort_values(["timestamp", "symbol"])
    symbol_features: list[str] = []
    for symbol in sorted(args.symbols):
        column = f"symbol_{symbol}"
        data[column] = (data["symbol"] == symbol).astype("float32")
        symbol_features.append(column)
    model_features = [*feature_columns, *symbol_features]
    train = _period(data, args.train_start, args.train_end)
    calibration = _period(data, args.calibration_start, end_exclusive)
    if min(len(train), len(calibration)) == 0:
        raise SystemExit("train or calibration split is empty")
    print(
        f"training flat model: features={len(model_features)} train={len(train):,} "
        f"calibration={len(calibration):,}",
        flush=True,
    )
    models = train_models(train, model_features, chronos_config)
    predictions = predict_models(models, calibration, model_features)
    calibration_candles = _candle_period(candle_frames, args.calibration_start, end_exclusive)
    profile_grid, coarse_winner, _ = search_output_profiles(
        predictions, calibration_candles, chronos_config, "flat_multitimeframe"
    )
    threshold_grid, winner, winner_trades = refine_threshold(
        predictions,
        calibration_candles,
        chronos_config,
        coarse_winner,
    )
    monthly = _monthly_results(predictions, candle_frames, winner, chronos_config)

    args.out.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "strategy": "Flat Multi-Timeframe Chronos calibration candidate",
        "deployment_ready": False,
        "calibration_only": True,
        "holdout_available": False,
        "models": models,
        "feature_columns": model_features,
        "symbols": sorted(args.symbols),
        "output_profile": {
            "threshold": float(winner["threshold"]),
            "max_tp_bps": int(winner["max_tp_bps"]),
            "max_sl_bps": int(winner["max_sl_bps"]),
            "max_horizon_minutes": int(winner["max_horizon_minutes"]),
        },
        "chronos_config": asdict(chronos_config),
        "flat_config": asdict(flat_config),
    }
    joblib.dump(artifact, args.checkpoint)
    cache_files = sorted(args.cache_dir.glob("*.zip"))
    manifest = {
        "source": "official Binance public Spot one-minute kline archive",
        "warmup_start": args.warmup_start,
        "end_inclusive": args.end,
        "missing_days_by_symbol": missing_by_symbol,
        "feature_count": len(model_features),
        "files": [
            {
                "path": str(path),
                "size": path.stat().st_size,
                "sha256": sha256(path.read_bytes()).hexdigest(),
            }
            for path in cache_files
        ],
    }
    summary = {
        "strategy": "Flat Multi-Timeframe Chronos",
        "calibration_only": True,
        "deployment_ready": False,
        "holdout_available": False,
        "train_period": [args.train_start, args.train_end],
        "calibration_period": [args.calibration_start, end_exclusive],
        "train_rows": len(train),
        "calibration_rows": len(calibration),
        "market_feature_count": len(feature_columns),
        "total_feature_count": len(model_features),
        "winner": winner,
        "monthly": monthly.to_dict("records"),
        "checkpoint": str(args.checkpoint),
        "warning": "Selected on exposed April-June data; this is not out-of-sample evidence.",
    }
    profile_grid.to_csv(args.out / "output-profile-grid.csv", index=False)
    threshold_grid.to_csv(args.out / "threshold-fine-grid.csv", index=False)
    winner_trades.to_csv(args.out / "winner-trades.csv", index=False)
    monthly.to_csv(args.out / "winner-monthly.csv", index=False)
    predictions.to_csv(args.out / "calibration-predictions.csv.gz", index=False)
    (args.out / "feature-columns.json").write_text(
        json.dumps(model_features, indent=2) + "\n", encoding="utf-8"
    )
    (args.out / "data-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
