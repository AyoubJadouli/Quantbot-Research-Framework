#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

import joblib
import pandas as pd

from quantbot.research.chronos_edge import (
    FEATURE_COLUMNS,
    ChronosEdgeConfig,
    backtest_predictions,
    build_long_dataset,
    predict_models,
    train_models,
)

try:
    from scripts.run_chronos_edge_40 import _candle_period, _load_symbol, _period
except ModuleNotFoundError:
    from run_chronos_edge_40 import _candle_period, _load_symbol, _period


CALENDAR_FEATURES = {"hour_sin", "hour_cos", "day_sin", "day_cos"}
SHORT_TERM_FEATURES = {
    "return_1_bps",
    "return_3_bps",
    "return_6_bps",
    "return_12_bps",
    "volatility_6_bps",
    "volatility_12_bps",
    "volatility_24_bps",
    "range_6_bps",
    "range_12_bps",
    "range_24_bps",
    "position_12",
    "volume_z_12",
    "body_bps",
    "upper_wick_bps",
    "lower_wick_bps",
    "ema_12_distance_bps",
    "ema_cross_bps",
    "rsi_14",
}
RISK_REGIME_FEATURES = {
    "return_6_bps",
    "return_12_bps",
    "return_24_bps",
    "return_48_bps",
    "volatility_6_bps",
    "volatility_12_bps",
    "volatility_24_bps",
    "volatility_48_bps",
    "range_6_bps",
    "range_12_bps",
    "range_24_bps",
    "range_48_bps",
    "position_12",
    "position_48",
    "ema_12_distance_bps",
    "ema_48_distance_bps",
    "ema_cross_bps",
    "rsi_14",
}


def feature_variants(symbol_features: list[str]) -> dict[str, list[str]]:
    base = list(FEATURE_COLUMNS)
    return {
        "all": [*base, *symbol_features],
        "no_calendar": [feature for feature in base if feature not in CALENDAR_FEATURES]
        + symbol_features,
        "short_term": [feature for feature in base if feature in SHORT_TERM_FEATURES]
        + symbol_features,
        "risk_regime": [feature for feature in base if feature in RISK_REGIME_FEATURES]
        + symbol_features,
    }


def apply_output_profile(
    predictions: pd.DataFrame,
    max_tp_bps: int,
    max_sl_bps: int,
    max_horizon_minutes: int,
) -> pd.DataFrame:
    filtered = predictions.copy()
    allowed = (
        (filtered["predicted_tp_bps"] <= max_tp_bps)
        & (filtered["predicted_sl_bps"] <= max_sl_bps)
        & (filtered["predicted_horizon_minutes"] <= max_horizon_minutes)
    )
    filtered.loc[~allowed, "viability_probability"] = -1.0
    return filtered


def search_output_profiles(
    predictions: pd.DataFrame,
    candles: dict[str, pd.DataFrame],
    config: ChronosEdgeConfig,
    variant: str,
) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame]:
    rows: list[dict[str, object]] = []
    trades_by_key: dict[tuple[int, int, int, float], pd.DataFrame] = {}
    for max_tp, max_sl, max_horizon in itertools.product(
        (60, 80, 100), (40, 60, 80), (60, 120, 240)
    ):
        filtered = apply_output_profile(predictions, max_tp, max_sl, max_horizon)
        for threshold in (0.55, 0.575, 0.60, 0.625, 0.65, 0.675, 0.70, 0.725, 0.75):
            summary, trades = backtest_predictions(filtered, candles, threshold, config)
            key = (max_tp, max_sl, max_horizon, threshold)
            trades_by_key[key] = trades
            rows.append(
                {
                    "variant": variant,
                    "max_tp_bps": max_tp,
                    "max_sl_bps": max_sl,
                    "max_horizon_minutes": max_horizon,
                    **summary,
                }
            )
    grid = pd.DataFrame(rows)
    eligible = grid[grid["trades"] >= 10]
    if eligible.empty:
        best = grid.sort_values("trades", ascending=False).iloc[0].to_dict()
    else:
        best = (
            eligible.sort_values(
                ["total_return_bps", "max_drawdown_bps", "trades"],
                ascending=[False, True, False],
            )
            .iloc[0]
            .to_dict()
        )
    key = (
        int(best["max_tp_bps"]),
        int(best["max_sl_bps"]),
        int(best["max_horizon_minutes"]),
        float(best["threshold"]),
    )
    return grid, best, trades_by_key[key]


def refine_threshold(
    predictions: pd.DataFrame,
    candles: dict[str, pd.DataFrame],
    config: ChronosEdgeConfig,
    profile: dict[str, object],
) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame]:
    filtered = apply_output_profile(
        predictions,
        int(profile["max_tp_bps"]),
        int(profile["max_sl_bps"]),
        int(profile["max_horizon_minutes"]),
    )
    center = float(profile["threshold"])
    lower = max(0.5, center - 0.025)
    upper = min(0.95, center + 0.025)
    rows: list[dict[str, object]] = []
    trades_by_threshold: dict[float, pd.DataFrame] = {}
    steps = round((upper - lower) / 0.001)
    for step in range(steps + 1):
        threshold = round(lower + step * 0.001, 3)
        summary, trades = backtest_predictions(filtered, candles, threshold, config)
        rows.append(summary)
        trades_by_threshold[threshold] = trades
    grid = pd.DataFrame(rows)
    eligible = grid[grid["trades"] >= 10]
    best_threshold = eligible.sort_values(
        ["total_return_bps", "max_drawdown_bps", "trades"],
        ascending=[False, True, False],
    ).iloc[0]
    refined = {**profile, **best_threshold.to_dict()}
    threshold = float(best_threshold["threshold"])
    return grid, refined, trades_by_threshold[threshold]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Calibration-only ChronosEdge 40 input/output fine-tuning."
    )
    parser.add_argument("--start", default="2025-03-01")
    parser.add_argument("--train-end", default="2026-03-01")
    parser.add_argument("--calibration-start", default="2026-04-01")
    parser.add_argument("--end", default="2026-06-30", help="Inclusive date.")
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["all", "no_calendar", "short_term", "risk_regime"],
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/chronos-edge-40/archive"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/chronos-edge-40-finetuning"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("labs/checkpoints/chronos-edge-40-calibration-candidate.joblib"),
    )
    parser.add_argument("--max-iter", type=int, default=180)
    args = parser.parse_args()

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    end_exclusive = (end + timedelta(days=1)).isoformat()
    frames: dict[str, pd.DataFrame] = {}
    for symbol in args.symbols:
        _, frame, missing, _ = _load_symbol(symbol, start, end, args.cache_dir)
        if frame.empty or missing:
            raise SystemExit(f"incomplete cached data for {symbol}: missing={missing}")
        frames[symbol] = frame
        print(f"loaded {symbol}: {len(frame):,} bars", flush=True)

    config = ChronosEdgeConfig(max_iter=args.max_iter)
    dataset = build_long_dataset(pd.concat(frames.values(), ignore_index=True), config)
    train = _period(dataset, args.start, args.train_end)
    calibration = _period(dataset, args.calibration_start, end_exclusive)
    calibration_candles = _candle_period(frames, args.calibration_start, end_exclusive)
    symbol_features = [f"symbol_{symbol}" for symbol in sorted(frames)]
    variants = feature_variants(symbol_features)
    unknown = set(args.variants) - set(variants)
    if unknown:
        raise SystemExit(f"unknown variants: {sorted(unknown)}")

    args.out.mkdir(parents=True, exist_ok=True)
    all_grids: list[pd.DataFrame] = []
    candidates: list[dict[str, object]] = []
    trained: dict[str, tuple[dict[str, object], list[str], pd.DataFrame]] = {}
    for name in args.variants:
        features = variants[name]
        print(f"training variant={name} features={len(features)}", flush=True)
        models = train_models(train, features, config)
        predictions = predict_models(models, calibration, features)
        grid, best, trades = search_output_profiles(predictions, calibration_candles, config, name)
        all_grids.append(grid)
        candidates.append(best)
        trained[name] = (models, features, predictions)
        trades.to_csv(args.out / f"{name}-best-trades.csv", index=False)
        print(
            f"variant={name} best_return_bps={best['total_return_bps']:.2f} "
            f"trades={int(best['trades'])}",
            flush=True,
        )

    candidate_frame = pd.DataFrame(candidates).sort_values(
        ["total_return_bps", "max_drawdown_bps"], ascending=[False, True]
    )
    winner = candidate_frame.iloc[0].to_dict()
    winner_name = str(winner["variant"])
    winner_models, winner_features, winner_predictions = trained[winner_name]
    threshold_grid, winner, winner_trades = refine_threshold(
        winner_predictions,
        calibration_candles,
        config,
        winner,
    )

    deployment_ready = False
    artifact = {
        "strategy": "ChronosEdge 40 calibration candidate",
        "deployment_ready": deployment_ready,
        "calibration_only": True,
        "holdout_available": False,
        "models": winner_models,
        "feature_columns": winner_features,
        "symbols": sorted(frames),
        "output_profile": {
            "threshold": float(winner["threshold"]),
            "max_tp_bps": int(winner["max_tp_bps"]),
            "max_sl_bps": int(winner["max_sl_bps"]),
            "max_horizon_minutes": int(winner["max_horizon_minutes"]),
        },
        "config": asdict(config),
    }
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.checkpoint)
    summary = {
        "strategy": "ChronosEdge 40 fine-tuning",
        "calibration_only": True,
        "holdout_available": False,
        "deployment_ready": deployment_ready,
        "train_period": [args.start, args.train_end],
        "calibration_period": [args.calibration_start, end_exclusive],
        "train_rows": len(train),
        "calibration_rows": len(calibration),
        "winner": winner,
        "candidate_checkpoint": str(args.checkpoint),
        "warning": (
            "The winning input/output profile was selected on these same three months. "
            "Its return is calibration performance, not out-of-sample evidence."
        ),
    }
    pd.concat(all_grids, ignore_index=True).to_csv(args.out / "all-profile-grid.csv", index=False)
    candidate_frame.to_csv(args.out / "variant-winners.csv", index=False)
    threshold_grid.to_csv(args.out / "winner-threshold-fine-grid.csv", index=False)
    winner_trades.to_csv(args.out / "winner-trades.csv", index=False)
    winner_predictions.to_csv(args.out / "winner-predictions.csv.gz", index=False)
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
