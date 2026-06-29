from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantbot.research.all4one import All4OneConfig, _add_symbol_features_and_labels, build_all4one_dataset
from quantbot.research.volume_perturbation import load_compact_candles

from test_all4one_dl_cascade import (
    _build_candle_lookup,
    _equal_weight_hold_bps,
    _simulate_trades,
    _summarize_trades,
)


def _values(raw: str) -> list[float]:
    return [float(value.strip()) for value in raw.split(",") if value.strip()]


def _actual_rows(long_features: pd.DataFrame, config: All4OneConfig) -> pd.DataFrame:
    actual = long_features[
        [
            "timestamp",
            "symbol",
            "future_peak_net_bps",
            "future_trough_gross_bps",
            "dip_candidate",
            "ret_1h_bps",
            "ret_4h_bps",
            "x_drawdown_rank",
            "x_volatility_rank",
        ]
    ].copy()
    actual["high_mfe"] = (actual["future_peak_net_bps"] >= config.min_future_net_bps).astype(int)
    actual["stop_hit_risk"] = (actual["future_trough_gross_bps"] <= -config.stop_loss_bps).astype(int)
    actual["target_before_stop"] = (
        actual["dip_candidate"].astype(bool)
        & (actual["future_peak_net_bps"] >= config.min_future_net_bps)
        & (actual["future_trough_gross_bps"] >= -config.max_success_drawdown_bps)
    ).astype(int)
    return actual


def _prepare_candidates(predictions: pd.DataFrame, actual: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    pred = predictions.copy()
    pred["timestamp"] = pd.to_datetime(pred["timestamp"], utc=True)
    pred["predicted_symbol"] = pred["predicted_symbol"].astype(str)
    if "predicted_pair_max_probability" not in pred.columns:
        pair_max = np.zeros(len(pred), dtype=float)
        for symbol in symbols:
            column = f"is_max_{symbol}_probability"
            if column not in pred.columns:
                continue
            mask = pred["predicted_symbol"] == symbol
            pair_max[mask.to_numpy()] = pred.loc[mask, column].astype(float).to_numpy()
        pred["predicted_pair_max_probability"] = pair_max
    if "predicted_pair_blacklist_probability" not in pred.columns:
        pair_blacklist = np.zeros(len(pred), dtype=float)
        for symbol in symbols:
            column = f"is_blacklisted_{symbol}_probability"
            if column not in pred.columns:
                continue
            mask = pred["predicted_symbol"] == symbol
            pair_blacklist[mask.to_numpy()] = pred.loc[mask, column].astype(float).to_numpy()
        pred["predicted_pair_blacklist_probability"] = pair_blacklist
    actual = actual.copy()
    actual["timestamp"] = pd.to_datetime(actual["timestamp"], utc=True)
    merged = pred.merge(
        actual,
        left_on=["timestamp", "predicted_symbol"],
        right_on=["timestamp", "symbol"],
        how="inner",
        suffixes=("", "_actual"),
    )
    merged["high_mfe_probability"] = merged["predicted_pair_max_probability"].astype(float)
    merged["stop_hit_risk_probability"] = merged["predicted_pair_blacklist_probability"].astype(float)
    return merged.sort_values("timestamp").reset_index(drop=True)


def _accepted(
    candidates: pd.DataFrame,
    *,
    is_min_threshold: float,
    market_confidence_threshold: float,
    pair_max_threshold: float,
    blacklist_threshold: float,
    min_predicted_net_bps: float,
    exclude_symbols: set[str],
) -> pd.DataFrame:
    accepted = candidates[
        (candidates["is_min_probability"] >= is_min_threshold)
        & (candidates["market_confidence"] >= market_confidence_threshold)
        & (candidates["predicted_pair_max_probability"] >= pair_max_threshold)
        & (candidates["predicted_pair_blacklist_probability"] <= blacklist_threshold)
        & (candidates["predicted_peak_net_bps"] >= min_predicted_net_bps)
    ].copy()
    if exclude_symbols:
        accepted = accepted[~accepted["predicted_symbol"].astype(str).isin(exclude_symbols)].copy()
    return accepted.sort_values("timestamp").reset_index(drop=True)


def _score_frontier(
    candidates: pd.DataFrame,
    lookup: dict[str, pd.DataFrame],
    index_lookup: dict[str, dict[pd.Timestamp, int]],
    config: All4OneConfig,
    *,
    is_min_thresholds: list[float],
    market_confidence_thresholds: list[float],
    pair_max_thresholds: list[float],
    blacklist_thresholds: list[float],
    min_predicted_net_bps_values: list[float],
    exclude_symbols: set[str],
    min_fills: int,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    rows: list[dict[str, Any]] = []
    trades_by_profile: dict[str, pd.DataFrame] = {}
    for is_min_threshold in is_min_thresholds:
        for market_threshold in market_confidence_thresholds:
            for pair_max_threshold in pair_max_thresholds:
                for blacklist_threshold in blacklist_thresholds:
                    for min_predicted_net_bps in min_predicted_net_bps_values:
                        accepted = _accepted(
                            candidates,
                            is_min_threshold=is_min_threshold,
                            market_confidence_threshold=market_threshold,
                            pair_max_threshold=pair_max_threshold,
                            blacklist_threshold=blacklist_threshold,
                            min_predicted_net_bps=min_predicted_net_bps,
                            exclude_symbols=exclude_symbols,
                        )
                        if len(accepted) < min_fills:
                            continue
                        trades = _simulate_trades(
                            accepted,
                            lookup,
                            index_lookup,
                            config,
                            min_predicted_net_bps=min_predicted_net_bps,
                            dynamic_stop_mode="off",
                            min_dynamic_stop_bps=120.0,
                            max_dynamic_stop_probability=0.70,
                            no_move_exit_bars=0,
                            no_move_min_net_bps=0.0,
                            profit_protect_bars=0,
                            profit_protect_min_net_bps=0.0,
                            profit_protect_floor_net_bps=0.0,
                        )
                        summary = _summarize_trades(trades, config)
                        profile = (
                            f"min{is_min_threshold:.2f}_market{market_threshold:.2f}_"
                            f"max{pair_max_threshold:.2f}_blk{blacklist_threshold:.2f}_net{min_predicted_net_bps:.0f}"
                        )
                        trades_by_profile[profile] = trades
                        rows.append(
                            {
                                "profile": profile,
                                "is_min_threshold": is_min_threshold,
                                "market_confidence_threshold": market_threshold,
                                "predicted_pair_max_threshold": pair_max_threshold,
                                "max_pair_blacklist_probability": blacklist_threshold,
                                "min_predicted_net_bps": min_predicted_net_bps,
                                "candidate_rows": int(len(accepted)),
                                "candidate_label_win_precision": float(accepted["buy_signal"].mean())
                                if len(accepted)
                                else 0.0,
                                "candidate_target_before_stop_precision": float(accepted["target_before_stop"].mean())
                                if len(accepted)
                                else 0.0,
                                "candidate_stop_rate": float(accepted["stop_hit_risk"].mean()) if len(accepted) else 0.0,
                                "candidate_avg_blacklist_probability": float(
                                    accepted["predicted_pair_blacklist_probability"].mean()
                                )
                                if len(accepted)
                                else 0.0,
                                **summary,
                            }
                        )
    return pd.DataFrame(rows), trades_by_profile


def _best_rows(frontier: pd.DataFrame) -> dict[str, Any]:
    if frontier.empty:
        return {}
    viable = frontier[frontier["fills"] >= 5].copy()
    if viable.empty:
        viable = frontier.copy()
    return {
        "best_return": viable.sort_values(
            ["return_bps", "win_rate", "fills"],
            ascending=[False, False, False],
        )
        .head(1)
        .to_dict(orient="records")[0],
        "best_risk_adjusted": viable.assign(
            risk_score=(
                viable["return_bps"]
                - 0.35 * viable["realized_loss_bps"]
                - 120.0 * viable["stop_loss_count"]
                + 60.0 * viable["win_rate"]
            )
        )
        .sort_values(["risk_score", "return_bps", "win_rate"], ascending=[False, False, False])
        .head(1)
        .to_dict(orient="records")[0],
        "best_win_rate": viable[viable["return_bps"] > 0.0]
        .sort_values(["win_rate", "return_bps", "fills"], ascending=[False, False, False])
        .head(1)
        .to_dict(orient="records")[0]
        if bool((viable["return_bps"] > 0.0).any())
        else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen One4All blacklist predictions with paper-trade sweeps.")
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("labs/results/one4all_minmax_lstm_blacklist_2y_20260627/validation_predictions.csv"),
    )
    parser.add_argument("--out", type=Path, default=Path("labs/results/one4all_blacklist_trade_sweep_2y_20260627"))
    parser.add_argument("--is-min-thresholds", default="0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85")
    parser.add_argument("--market-confidence-thresholds", default="0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85")
    parser.add_argument("--pair-max-thresholds", default="0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95")
    parser.add_argument("--blacklist-thresholds", default="0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90,1.00")
    parser.add_argument("--min-predicted-net-bps-values", default="80,100,120,160,200")
    parser.add_argument("--min-fills", type=int, default=5)
    parser.add_argument("--exclude-symbols", default="")
    parser.add_argument("--roundtrip-fee-bps", type=float, default=20.0)
    parser.add_argument("--stop-loss-bps", type=float, default=260.0)
    parser.add_argument("--max-target-net-bps", type=float, default=260.0)
    parser.add_argument("--max-trades-per-day", type=int, default=8)
    args = parser.parse_args()

    config = replace(
        All4OneConfig(),
        min_buy_after_trough_bars=0,
        max_buy_after_trough_bars=1,
        min_future_net_bps=40.0,
        max_success_drawdown_bps=220.0,
        max_dip_distance_bps=30.0,
        stop_loss_bps=args.stop_loss_bps,
        roundtrip_fee_bps=args.roundtrip_fee_bps,
        min_exit_net_bps=min(_values(args.min_predicted_net_bps_values)),
        max_target_net_bps=args.max_target_net_bps,
        max_trades_per_day=args.max_trades_per_day,
    )
    predictions = pd.read_csv(args.predictions)
    candles = load_compact_candles(args.candle_dir, interval="5m")
    symbols = sorted(candles["symbol"].unique().tolist())
    prediction_start = pd.Timestamp(predictions["timestamp"].min()).tz_convert("UTC")
    prediction_end = pd.Timestamp(predictions["timestamp"].max()).tz_convert("UTC")
    warmup = pd.Timedelta(hours=config.dip_lookback_hours + 24)
    candles = candles[
        (candles["timestamp"] >= prediction_start - warmup)
        & (candles["timestamp"] <= prediction_end + pd.Timedelta(hours=config.peak_window_hours + 2))
    ].copy()
    _, long_features, _ = build_all4one_dataset(candles, config, symbols=symbols)
    featured_candles = pd.concat(
        [_add_symbol_features_and_labels(frame, config) for _, frame in candles.groupby("symbol", sort=False)],
        ignore_index=True,
    )
    lookup, index_lookup = _build_candle_lookup(featured_candles)
    actual = _actual_rows(long_features, config)
    candidates = _prepare_candidates(predictions, actual, symbols)
    exclude_symbols = {value.strip() for value in args.exclude_symbols.split(",") if value.strip()}
    frontier, trades_by_profile = _score_frontier(
        candidates,
        lookup,
        index_lookup,
        config,
        is_min_thresholds=_values(args.is_min_thresholds),
        market_confidence_thresholds=_values(args.market_confidence_thresholds),
        pair_max_thresholds=_values(args.pair_max_thresholds),
        blacklist_thresholds=_values(args.blacklist_thresholds),
        min_predicted_net_bps_values=_values(args.min_predicted_net_bps_values),
        exclude_symbols=exclude_symbols,
        min_fills=args.min_fills,
    )
    hold_bps = _equal_weight_hold_bps(featured_candles, prediction_start, prediction_end)
    if not frontier.empty:
        frontier["return_vs_equal_weight_hold_bps"] = frontier["return_bps"] - hold_bps
    best = _best_rows(frontier)
    args.out.mkdir(parents=True, exist_ok=True)
    frontier_path = args.out / "trade_threshold_frontier.csv"
    candidates_path = args.out / "scored_candidates.csv"
    frontier.to_csv(frontier_path, index=False)
    candidates.to_csv(candidates_path, index=False)
    trade_paths: dict[str, str] = {}
    for key, row in best.items():
        if not row:
            continue
        profile = str(row["profile"])
        trades = trades_by_profile.get(profile, pd.DataFrame())
        path = args.out / f"{key}_trades.csv"
        trades.to_csv(path, index=False)
        trade_paths[key] = str(path)
    summary = {
        "strategy": "one4all_blacklist_frozen_prediction_trade_sweep",
        "status": "research_only_paper_backtest",
        "config": asdict(config),
        "inputs": {
            "candle_dir": str(args.candle_dir),
            "predictions_csv": str(args.predictions),
            "exclude_symbols": sorted(exclude_symbols),
        },
        "split": {
            "validation_start": prediction_start.isoformat(),
            "validation_end": prediction_end.isoformat(),
            "candidate_rows": int(len(candidates)),
            "equal_weight_hold_bps": hold_bps,
        },
        "best": best,
        "artifacts": {
            "frontier_csv": str(frontier_path),
            "scored_candidates_csv": str(candidates_path),
            **trade_paths,
        },
        "note": "Research-only paper backtest from frozen One4All predictions; emits no broker-native orders.",
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"best": best, "summary": str(args.out / "summary.json")}, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
