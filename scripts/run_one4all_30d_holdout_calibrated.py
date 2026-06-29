from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, mean_absolute_error, precision_score

from quantbot.research.all4one import All4OneConfig, build_all4one_dataset
from quantbot.research.volume_perturbation import load_compact_candles

from train_all4one_multipair_lstm_best_min import _standardize
from train_one4all_first_touch_best_peak_lstm import (
    One4AllFirstTouchBestPeakLstm,
    _accepted_candidates,
    _build_prediction_frame,
    _equal_weight_hold_bps,
    _first_touch_labels,
    _full_predictions,
    _loader,
    _mean_pair_auc,
    _positive_weights,
    _safe_auc,
    _summarize_trades,
    _train,
    _window_positions,
)


@dataclass(frozen=True)
class SweepProfile:
    rank_col: str
    top_n: int
    stop_bps: float
    target_mode: str
    target_mult: float
    max_target_bps: float


@dataclass(frozen=True)
class CandleLookup:
    frames: dict[str, pd.DataFrame]
    indices: dict[str, dict[pd.Timestamp, int]]


def _utc(timestamp: Any) -> pd.Timestamp:
    ts = pd.Timestamp(timestamp)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _month_days(months: float) -> pd.Timedelta:
    return pd.Timedelta(days=30.4375 * months)


def _balanced_training_positions(
    positions: np.ndarray,
    market: np.ndarray,
    *,
    max_sequences: int | None,
    positive_fraction: float,
    seed: int,
) -> np.ndarray:
    if max_sequences is None or max_sequences <= 0 or len(positions) <= max_sequences:
        return positions
    rng = np.random.default_rng(seed)
    positive_positions = positions[market[positions] > 0.5]
    negative_positions = positions[market[positions] <= 0.5]
    target_positive = int(round(max_sequences * positive_fraction))
    target_positive = min(max(target_positive, 1), len(positive_positions), max_sequences)
    target_negative = min(max_sequences - target_positive, len(negative_positions))
    if target_negative < max_sequences - target_positive:
        target_positive = min(len(positive_positions), max_sequences - target_negative)
    if target_positive < max_sequences - target_negative:
        target_negative = min(len(negative_positions), max_sequences - target_positive)
    selected_positive = (
        rng.choice(positive_positions, size=target_positive, replace=False)
        if target_positive < len(positive_positions)
        else positive_positions
    )
    selected_negative = (
        rng.choice(negative_positions, size=target_negative, replace=False)
        if target_negative < len(negative_positions)
        else negative_positions
    )
    return np.sort(np.concatenate([selected_positive, selected_negative]))


def _add_rank_columns(candidates: pd.DataFrame, *, tail_penalty_bps: float) -> pd.DataFrame:
    frame = candidates.copy()
    if frame.empty:
        return frame
    tail_keep = np.clip(1.0 - frame["predicted_tail_loss_probability"].astype(float), 0.02, 1.0)
    positive_peak = np.clip(frame["predicted_peak_net_bps"].astype(float), 0.0, 300.0)
    expected_net = np.clip(frame["predicted_expected_net_bps"].astype(float), -250.0, 300.0)
    sell30 = frame["predicted_pair_sell30_probability"].astype(float)
    after_min = frame["predicted_pair_min_probability"].astype(float)
    pair_prob = frame["predicted_pair_probability"].astype(float)
    market = frame["market_confidence"].astype(float)
    frame["expected_tail_utility"] = expected_net - tail_penalty_bps * frame["predicted_tail_loss_probability"].astype(float)
    frame["peak_tail_utility"] = positive_peak - tail_penalty_bps * frame["predicted_tail_loss_probability"].astype(float)
    frame["sell_expected_tail_score"] = sell30 * (frame["expected_tail_utility"] + 250.0)
    frame["sell_peak_tail_score"] = sell30 * (frame["peak_tail_utility"] + 250.0)
    frame["after_min_sell30_score"] = after_min * sell30 * market
    frame["precision_stack_score"] = after_min * sell30 * pair_prob * market * tail_keep * (1.0 + positive_peak / 100.0)
    frame["outcome_quality_score"] = (
        frame["selected_pair_score"].astype(float)
        * np.clip((expected_net + 160.0) / 160.0, 0.05, 3.0)
        * tail_keep
    )
    return frame


def _sell30_outcome_entry_labels(
    actual_long: pd.DataFrame,
    dataset: pd.DataFrame,
    symbols: list[str],
    pair_peak: np.ndarray,
    pair_net: np.ndarray,
    *,
    tail_loss_bps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    timestamps = pd.to_datetime(dataset["timestamp"], utc=True)
    sell_frames: list[pd.Series] = []
    actual = actual_long.copy()
    actual["timestamp"] = pd.to_datetime(actual["timestamp"], utc=True)
    for symbol in symbols:
        symbol_frame = actual[actual["symbol"].astype(str) == symbol].set_index("timestamp")
        sell_frames.append(symbol_frame["first_touch_sell30"].astype(float).rename(symbol))
    pair_sell30 = pd.concat(sell_frames, axis=1).reindex(timestamps).fillna(0.0).to_numpy(np.float32)
    pair_min = pair_sell30.copy()
    pair_tail = (pair_net <= -float(tail_loss_bps)).astype(np.float32)
    market = (pair_sell30.max(axis=1) > 0.5).astype(np.float32)
    masked_peak = np.where(pair_sell30 > 0.5, pair_peak, -1.0e9)
    best_pair = masked_peak.argmax(axis=1).astype(np.int64)
    best_peak = np.where(market > 0.5, masked_peak[np.arange(len(masked_peak)), best_pair], 0.0).astype(np.float32)
    return pair_min, pair_sell30, pair_tail, market, best_pair, best_peak


def _profile_target_bps(row: Any, profile: SweepProfile, *, target_net_bps: float) -> float:
    if profile.target_mode == "fixed30":
        raw_target = target_net_bps
    elif profile.target_mode == "predicted_peak":
        raw_target = float(row.predicted_peak_net_bps) * profile.target_mult
    elif profile.target_mode == "predicted_expected":
        raw_target = float(row.predicted_expected_net_bps) * profile.target_mult
    elif profile.target_mode == "peak_expected_min":
        raw_target = min(
            float(row.predicted_peak_net_bps) * profile.target_mult,
            max(float(row.predicted_expected_net_bps), target_net_bps),
        )
    else:
        raise ValueError(f"unknown target mode: {profile.target_mode}")
    return float(min(max(raw_target, target_net_bps), profile.max_target_bps))


def _build_candle_lookup(candles: pd.DataFrame) -> CandleLookup:
    frames = {
        symbol: frame.sort_values("timestamp").reset_index(drop=True)
        for symbol, frame in candles.groupby("symbol", sort=False)
    }
    indices = {
        symbol: {pd.Timestamp(ts): idx for idx, ts in enumerate(frame["timestamp"].array)}
        for symbol, frame in frames.items()
    }
    return CandleLookup(frames=frames, indices=indices)


def _simulate_profile(
    candidates: pd.DataFrame,
    candle_lookup: CandleLookup,
    config: All4OneConfig,
    profile: SweepProfile,
    *,
    target_net_bps: float,
    rank_threshold: float | None = None,
) -> pd.DataFrame:
    if candidates.empty or profile.rank_col not in candidates.columns:
        return pd.DataFrame()
    if rank_threshold is None:
        selected = candidates.nlargest(profile.top_n, profile.rank_col)
    else:
        selected = candidates[candidates[profile.rank_col].astype(float) >= float(rank_threshold)]
    selected = selected.sort_values("timestamp").reset_index(drop=True)
    if selected.empty:
        return pd.DataFrame()

    sim_config = replace(config, stop_loss_bps=profile.stop_bps)
    cash = sim_config.starting_cash_usdt
    next_allowed_ts = pd.Timestamp.min.tz_localize("UTC")
    trades_by_day: dict[pd.Timestamp, int] = {}
    rows: list[dict[str, Any]] = []
    for row in selected.itertuples(index=False):
        ts = _utc(row.timestamp)
        if ts < next_allowed_ts:
            continue
        day = ts.floor("D")
        if trades_by_day.get(day, 0) >= sim_config.max_trades_per_day:
            continue
        symbol = str(row.predicted_symbol)
        frame = candle_lookup.frames.get(symbol)
        idx = candle_lookup.indices.get(symbol, {}).get(ts)
        if frame is None or idx is None or idx + sim_config.peak_window_bars >= len(frame):
            continue
        entry_price = float(frame.at[idx, "close"])
        trade_target_bps = _profile_target_bps(row, profile, target_net_bps=target_net_bps)
        target_price = entry_price * (1.0 + (trade_target_bps + sim_config.roundtrip_fee_bps) / 10000.0)
        stop_price = entry_price * (1.0 - sim_config.stop_loss_bps / 10000.0)
        exit_idx = idx + sim_config.peak_window_bars
        exit_price = float(frame.at[exit_idx, "close"])
        exit_ts = _utc(frame.at[exit_idx, "timestamp"])
        exit_reason = "timeout_close"
        net_bps = (exit_price / entry_price - 1.0) * 10000.0 - sim_config.roundtrip_fee_bps
        for future_idx in range(idx + 1, exit_idx + 1):
            if float(frame.at[future_idx, "low"]) <= stop_price:
                exit_price = stop_price
                exit_ts = _utc(frame.at[future_idx, "timestamp"])
                net_bps = -sim_config.stop_loss_bps - sim_config.roundtrip_fee_bps
                exit_reason = "stop_loss"
                break
            if float(frame.at[future_idx, "high"]) >= target_price:
                exit_price = target_price
                exit_ts = _utc(frame.at[future_idx, "timestamp"])
                net_bps = trade_target_bps
                exit_reason = "target_hit"
                break
        cash_before = cash
        cash = cash * (1.0 + net_bps / 10000.0)
        rows.append(
            {
                "entry_timestamp": ts,
                "exit_timestamp": exit_ts,
                "symbol": symbol,
                "entry_price": entry_price,
                "exit_price": float(exit_price),
                "rank_col": profile.rank_col,
                "rank_value": float(getattr(row, profile.rank_col)),
                "rank_threshold": rank_threshold,
                "profile_top_n": int(profile.top_n),
                "profile_stop_bps": float(profile.stop_bps),
                "profile_target_mode": profile.target_mode,
                "profile_target_mult": float(profile.target_mult),
                "buy_probability": float(row.buy_probability),
                "predicted_pair_sell30_probability": float(row.predicted_pair_sell30_probability),
                "predicted_pair_min_probability": float(row.predicted_pair_min_probability),
                "predicted_pair_probability": float(row.predicted_pair_probability),
                "predicted_peak_net_bps": float(row.predicted_peak_net_bps),
                "predicted_expected_net_bps": float(row.predicted_expected_net_bps),
                "predicted_tail_loss_probability": float(row.predicted_tail_loss_probability),
                "target_net_bps": float(trade_target_bps),
                "actual_can_sell30": int(row.first_touch_sell30),
                "actual_first_touch_30_net_bps": float(row.first_touch_30_net_bps),
                "actual_first_touch_30_reason": str(row.first_touch_30_reason),
                "actual_future_peak_net_bps": float(row.future_raw_peak_net_bps),
                "actual_future_trough_gross_bps": float(row.future_trough_gross_bps),
                "net_bps": float(net_bps),
                "return_usdt": float(cash - cash_before),
                "cash_before_usdt": float(cash_before),
                "cash_after_usdt": float(cash),
                "exit_reason": exit_reason,
                "is_win": bool(net_bps > 0.0),
            }
        )
        next_allowed_ts = exit_ts
        trades_by_day[day] = trades_by_day.get(day, 0) + 1
    trades = pd.DataFrame(rows)
    if trades.empty:
        trades["cum_net_bps"] = []
    else:
        trades["cum_net_bps"] = ((trades["cash_after_usdt"] / sim_config.starting_cash_usdt) - 1.0) * 10000.0
    return trades


def _rank_threshold(candidates: pd.DataFrame, rank_col: str, top_n: int) -> float | None:
    if candidates.empty or rank_col not in candidates.columns:
        return None
    ranked = candidates.sort_values(rank_col, ascending=False).head(top_n)
    if ranked.empty:
        return None
    return float(ranked[rank_col].min())


def _rank_threshold_cache(candidates: pd.DataFrame, profiles: list[SweepProfile]) -> dict[tuple[str, int], float | None]:
    cache: dict[tuple[str, int], float | None] = {}
    for rank_col in sorted({profile.rank_col for profile in profiles}):
        top_ns = sorted({profile.top_n for profile in profiles if profile.rank_col == rank_col})
        if candidates.empty or rank_col not in candidates.columns:
            for top_n in top_ns:
                cache[(rank_col, top_n)] = None
            continue
        ranked = candidates[rank_col].sort_values(ascending=False).reset_index(drop=True)
        if ranked.empty:
            for top_n in top_ns:
                cache[(rank_col, top_n)] = None
            continue
        for top_n in top_ns:
            cache[(rank_col, top_n)] = float(ranked.iloc[min(top_n, len(ranked)) - 1])
    return cache


def _profile_row(
    profile: SweepProfile,
    trades: pd.DataFrame,
    config: All4OneConfig,
    *,
    rank_threshold: float | None,
    period_days: float,
    prefix: str,
) -> dict[str, Any]:
    summary = _summarize_trades(trades, replace(config, stop_loss_bps=profile.stop_bps))
    return {
        "period": prefix,
        "rank_col": profile.rank_col,
        "top_n": int(profile.top_n),
        "rank_threshold": rank_threshold,
        "stop_bps": float(profile.stop_bps),
        "target_mode": profile.target_mode,
        "target_mult": float(profile.target_mult),
        "max_target_bps": float(profile.max_target_bps),
        "period_days": float(period_days),
        "fills_per_calendar_day": float(summary["fills"] / max(period_days, 1.0)),
        **summary,
    }


def _make_profiles(args: argparse.Namespace) -> list[SweepProfile]:
    if args.quick_profile_grid:
        rank_cols = ["selected_pair_score", "outcome_quality_score", "precision_stack_score"]
        top_ns = [25, 75, 150, 300]
        fixed_stops = [120.0, 80.0]
        predicted_stops = [120.0, 80.0]
        target_mults = [0.65, 1.00]
    else:
        rank_cols = [
            "selected_pair_score",
            "outcome_quality_score",
            "precision_stack_score",
            "sell_expected_tail_score",
            "sell_peak_tail_score",
            "expected_tail_utility",
            "peak_tail_utility",
            "predicted_expected_net_bps",
            "predicted_pair_sell30_probability",
        ]
        top_ns = [25, 50, 75, 100, 150, 200, 300, 500, 800, 1200, 2000, 4000]
        fixed_stops = [10000.0, 180.0, 140.0, 120.0, 100.0, 80.0, 60.0]
        predicted_stops = [180.0, 140.0, 120.0, 100.0, 80.0, 60.0]
        target_mults = [0.35, 0.50, 0.65, 0.80, 1.00]
    profiles: list[SweepProfile] = []
    for rank_col in rank_cols:
        for top_n in top_ns:
            for stop_bps in fixed_stops:
                profiles.append(
                    SweepProfile(
                        rank_col=rank_col,
                        top_n=top_n,
                        stop_bps=stop_bps,
                        target_mode="fixed30",
                        target_mult=1.0,
                        max_target_bps=args.max_execution_target_bps,
                    )
                )
            for stop_bps in predicted_stops:
                for target_mult in target_mults:
                    profiles.append(
                        SweepProfile(
                            rank_col=rank_col,
                            top_n=top_n,
                            stop_bps=stop_bps,
                            target_mode="predicted_peak",
                            target_mult=target_mult,
                            max_target_bps=args.max_execution_target_bps,
                        )
                    )
    return profiles


def _select_profiles(
    calibration_results: pd.DataFrame,
    *,
    min_calibration_fills: int,
    max_profiles: int,
) -> pd.DataFrame:
    if calibration_results.empty:
        return calibration_results
    frame = calibration_results.copy()
    frame["wins_gt_losses"] = frame["wins"] > frame["losses"]
    frame["positive_return"] = frame["return_bps"] > 0.0
    qualifying = frame[
        (frame["fills"] >= min_calibration_fills)
        & frame["wins_gt_losses"]
        & frame["positive_return"]
    ].copy()
    if qualifying.empty:
        qualifying = frame[(frame["fills"] >= min_calibration_fills) & frame["positive_return"]].copy()
    if qualifying.empty:
        qualifying = frame[frame["positive_return"]].copy()
    if qualifying.empty:
        qualifying = frame.copy()
    qualifying = qualifying.sort_values(
        ["return_bps", "win_rate", "fills", "worst_trade_bps"],
        ascending=[False, False, False, False],
    )
    selected = qualifying.head(max_profiles).copy()
    selected["selection_reason"] = "calibration_ranked"
    if len(selected):
        selected.iloc[0, selected.columns.get_loc("selection_reason")] = "primary_calibration_profile"
    return selected


def _jsonify(row: pd.Series | dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    items = row.to_dict() if isinstance(row, pd.Series) else dict(row)
    out: dict[str, Any] = {}
    for key, value in items.items():
        if isinstance(value, (np.integer,)):
            out[key] = int(value)
        elif isinstance(value, (np.floating,)):
            out[key] = float(value)
        elif isinstance(value, pd.Timestamp):
            out[key] = value.isoformat()
        else:
            out[key] = value
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Research-only One4All 12m train / 3m calibration / 30d holdout backtest."
    )
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/one4all_30d_holdout_calibrated_20260629"))
    parser.add_argument("--train-months", type=float, default=12.0)
    parser.add_argument("--calibration-months", type=float, default=3.0)
    parser.add_argument("--backtest-days", type=float, default=30.0)
    parser.add_argument("--symbol-limit", type=int, default=10)
    parser.add_argument("--lookback-bars", type=int, default=96)
    parser.add_argument("--window-hours", type=float, default=4.0)
    parser.add_argument("--min-buy-after-trough-bars", type=int, default=1)
    parser.add_argument("--max-buy-after-trough-bars", type=int, default=12)
    parser.add_argument("--max-dip-distance-bps", type=float, default=70.0)
    parser.add_argument("--target-net-bps", type=float, default=30.0)
    parser.add_argument("--entry-label-mode", choices=("after_min", "sell30_outcome"), default="after_min")
    parser.add_argument("--label-stop-loss-bps", type=float, default=10000.0)
    parser.add_argument("--tail-loss-bps", type=float, default=80.0)
    parser.add_argument("--tail-penalty-bps", type=float, default=160.0)
    parser.add_argument("--max-execution-target-bps", type=float, default=180.0)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--lstm-layers", type=int, default=3)
    parser.add_argument("--ffn-width", type=int, default=192)
    parser.add_argument("--ffn-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.00045)
    parser.add_argument("--max-train-sequences", type=int, default=50000)
    parser.add_argument("--min-positive-fraction", type=float, default=0.58)
    parser.add_argument("--pair-min-loss-weight", type=float, default=0.30)
    parser.add_argument("--pair-sell-loss-weight", type=float, default=1.25)
    parser.add_argument("--pair-net-loss-weight", type=float, default=0.80)
    parser.add_argument("--pair-tail-loss-weight", type=float, default=1.60)
    parser.add_argument("--best-pair-loss-weight", type=float, default=0.60)
    parser.add_argument("--market-loss-weight", type=float, default=0.70)
    parser.add_argument("--pair-peak-loss-weight", type=float, default=0.15)
    parser.add_argument("--best-peak-loss-weight", type=float, default=0.10)
    parser.add_argument("--gate-min-pair-min-probability", type=float, default=0.25)
    parser.add_argument("--gate-min-pair-sell30-probability", type=float, default=0.25)
    parser.add_argument("--gate-min-market-confidence", type=float, default=0.25)
    parser.add_argument("--gate-min-pair-probability", type=float, default=0.01)
    parser.add_argument("--gate-min-pair-score", type=float, default=0.0)
    parser.add_argument("--gate-min-predicted-peak-net-bps", type=float, default=0.0)
    parser.add_argument("--gate-min-predicted-expected-net-bps", type=float, default=-999.0)
    parser.add_argument("--gate-max-tail-loss-probability", type=float, default=1.0)
    parser.add_argument("--target-trades-per-day", type=float, default=2.0)
    parser.add_argument("--max-trades-per-day", type=int, default=24)
    parser.add_argument("--selected-profile-count", type=int, default=25)
    parser.add_argument("--quick-profile-grid", action="store_true")
    parser.add_argument("--seed", type=int, default=20260629)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    config = replace(
        All4OneConfig(),
        train_months=args.train_months,
        validation_months=args.backtest_days / 30.4375,
        calibration_months=args.calibration_months,
        dip_lookback_hours=args.window_hours,
        peak_window_hours=args.window_hours,
        min_buy_after_trough_bars=args.min_buy_after_trough_bars,
        max_buy_after_trough_bars=args.max_buy_after_trough_bars,
        max_dip_distance_bps=args.max_dip_distance_bps,
        min_future_net_bps=args.target_net_bps,
        stop_loss_bps=args.label_stop_loss_bps,
        min_exit_net_bps=args.target_net_bps,
        max_target_net_bps=args.max_execution_target_bps,
        max_success_drawdown_bps=args.label_stop_loss_bps,
        max_trades_per_day=args.max_trades_per_day,
        seed=args.seed,
    )

    candles_all = load_compact_candles(args.candle_dir, interval="5m")
    candles_all["timestamp"] = pd.to_datetime(candles_all["timestamp"], utc=True)
    candles_all["symbol"] = candles_all["symbol"].astype(str).str.upper()
    symbols = sorted(candles_all["symbol"].unique().tolist())
    if args.symbol_limit > 0:
        symbols = symbols[: args.symbol_limit]
    if len(symbols) != 10:
        raise SystemExit(f"expected exactly 10 symbols, found {len(symbols)}: {symbols}")

    data_end = _utc(candles_all["timestamp"].max())
    holdout_start = data_end - pd.Timedelta(days=args.backtest_days)
    calibration_start = holdout_start - _month_days(args.calibration_months)
    train_start = calibration_start - _month_days(args.train_months)
    warmup = pd.Timedelta(hours=args.window_hours + 24)
    candles = candles_all[
        (candles_all["symbol"].isin(symbols))
        & (candles_all["timestamp"] >= train_start - warmup)
        & (candles_all["timestamp"] <= data_end)
    ].copy()
    if candles.empty:
        raise SystemExit("no candles in requested split")

    dataset, long_features, feature_columns = build_all4one_dataset(candles, config, symbols=symbols)
    dataset = dataset.sort_values("timestamp").reset_index(drop=True)
    dataset["timestamp"] = pd.to_datetime(dataset["timestamp"], utc=True)
    pair_min, pair_sell30, pair_peak, pair_net, pair_tail, market, best_pair, best_peak, actual_long = _first_touch_labels(
        candles,
        long_features,
        dataset,
        symbols,
        config,
        target_net_bps=args.target_net_bps,
        tail_loss_bps=args.tail_loss_bps,
    )
    if args.entry_label_mode == "sell30_outcome":
        pair_min, pair_sell30, pair_tail, market, best_pair, best_peak = _sell30_outcome_entry_labels(
            actual_long,
            dataset,
            symbols,
            pair_peak,
            pair_net,
            tail_loss_bps=args.tail_loss_bps,
        )

    feature_matrix = dataset[feature_columns].astype(np.float32).to_numpy()
    train_positions = _window_positions(dataset, start=train_start, end=calibration_start, lookback_bars=args.lookback_bars)
    calibration_positions = _window_positions(
        dataset,
        start=calibration_start,
        end=holdout_start,
        lookback_bars=args.lookback_bars,
    )
    holdout_positions = _window_positions(
        dataset,
        start=holdout_start,
        end=data_end,
        lookback_bars=args.lookback_bars,
        inclusive_end=True,
    )
    score_positions = np.sort(np.concatenate([calibration_positions, holdout_positions]))
    if len(train_positions) < 500 or len(calibration_positions) < 100 or len(holdout_positions) < 100:
        raise SystemExit(
            "not enough sequence rows: "
            f"train={len(train_positions)} calibration={len(calibration_positions)} holdout={len(holdout_positions)}"
        )
    selected_train_positions = _balanced_training_positions(
        train_positions,
        market,
        max_sequences=args.max_train_sequences,
        positive_fraction=args.min_positive_fraction,
        seed=args.seed,
    )
    standardized, scaler = _standardize(feature_matrix[selected_train_positions], feature_matrix)
    market_positive = max(1.0, float(market[selected_train_positions].sum()))
    market_negative = max(1.0, float(len(selected_train_positions) - market[selected_train_positions].sum()))

    model = One4AllFirstTouchBestPeakLstm(
        standardized.shape[1],
        len(symbols),
        hidden_size=args.hidden_size,
        lstm_layers=args.lstm_layers,
        ffn_width=args.ffn_width,
        ffn_layers=args.ffn_layers,
        dropout=args.dropout,
    )
    _train(
        model,
        _loader(
            standardized,
            pair_min,
            pair_sell30,
            pair_peak,
            pair_net,
            pair_tail,
            market,
            best_pair,
            best_peak,
            selected_train_positions,
            lookback_bars=args.lookback_bars,
            batch_size=args.batch_size,
            shuffle=True,
        ),
        pair_min_weights=_positive_weights(pair_min, selected_train_positions),
        pair_sell_weights=_positive_weights(pair_sell30, selected_train_positions),
        pair_tail_weights=_positive_weights(pair_tail, selected_train_positions),
        market_positive_weight=market_negative / market_positive,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        pair_min_loss_weight=args.pair_min_loss_weight,
        pair_sell_loss_weight=args.pair_sell_loss_weight,
        pair_net_loss_weight=args.pair_net_loss_weight,
        pair_tail_loss_weight=args.pair_tail_loss_weight,
        best_pair_loss_weight=args.best_pair_loss_weight,
        market_loss_weight=args.market_loss_weight,
        pair_peak_loss_weight=args.pair_peak_loss_weight,
        best_peak_loss_weight=args.best_peak_loss_weight,
    )

    predictions_full = _full_predictions(
        model,
        standardized,
        (pair_min, pair_sell30, pair_peak, pair_net, pair_tail, market, best_pair, best_peak),
        score_positions,
        lookback_bars=args.lookback_bars,
        batch_size=args.batch_size,
    )
    calibration_predictions = _build_prediction_frame(
        dataset,
        calibration_positions,
        symbols,
        predictions_full,
        pair_min,
        pair_sell30,
        pair_peak,
        pair_net,
        pair_tail,
        market,
        best_pair,
        best_peak,
    )
    holdout_predictions = _build_prediction_frame(
        dataset,
        holdout_positions,
        symbols,
        predictions_full,
        pair_min,
        pair_sell30,
        pair_peak,
        pair_net,
        pair_tail,
        market,
        best_pair,
        best_peak,
    )
    calibration_candidates = _add_rank_columns(
        _accepted_candidates(
            calibration_predictions,
            actual_long,
            min_pair_min_probability=args.gate_min_pair_min_probability,
            min_pair_sell30_probability=args.gate_min_pair_sell30_probability,
            min_market_confidence=args.gate_min_market_confidence,
            min_pair_probability=args.gate_min_pair_probability,
            min_pair_score=args.gate_min_pair_score,
            min_predicted_peak_net_bps=args.gate_min_predicted_peak_net_bps,
            min_predicted_expected_net_bps=args.gate_min_predicted_expected_net_bps,
            max_tail_loss_probability=args.gate_max_tail_loss_probability,
        ),
        tail_penalty_bps=args.tail_penalty_bps,
    )
    holdout_candidates = _add_rank_columns(
        _accepted_candidates(
            holdout_predictions,
            actual_long,
            min_pair_min_probability=args.gate_min_pair_min_probability,
            min_pair_sell30_probability=args.gate_min_pair_sell30_probability,
            min_market_confidence=args.gate_min_market_confidence,
            min_pair_probability=args.gate_min_pair_probability,
            min_pair_score=args.gate_min_pair_score,
            min_predicted_peak_net_bps=args.gate_min_predicted_peak_net_bps,
            min_predicted_expected_net_bps=args.gate_min_predicted_expected_net_bps,
            max_tail_loss_probability=args.gate_max_tail_loss_probability,
        ),
        tail_penalty_bps=args.tail_penalty_bps,
    )

    calibration_days = max((holdout_start - calibration_start).total_seconds() / 86400.0, 1.0)
    holdout_days = max((data_end - holdout_start).total_seconds() / 86400.0, 1.0)
    min_calibration_fills = int(np.ceil(args.target_trades_per_day * calibration_days))
    min_holdout_fills = int(np.ceil(args.target_trades_per_day * holdout_days))
    profile_rows: list[dict[str, Any]] = []
    profiles = _make_profiles(args)
    candle_lookup = _build_candle_lookup(candles)
    thresholds = _rank_threshold_cache(calibration_candidates, profiles)
    for profile in profiles:
        threshold = thresholds[(profile.rank_col, profile.top_n)]
        trades = _simulate_profile(
            calibration_candidates,
            candle_lookup,
            config,
            profile,
            target_net_bps=args.target_net_bps,
            rank_threshold=threshold,
        )
        profile_rows.append(
            _profile_row(
                profile,
                trades,
                config,
                rank_threshold=threshold,
                period_days=calibration_days,
                prefix="calibration",
            )
        )
    calibration_results = pd.DataFrame(profile_rows)
    selected_profiles = _select_profiles(
        calibration_results,
        min_calibration_fills=min_calibration_fills,
        max_profiles=args.selected_profile_count,
    )

    holdout_rows: list[dict[str, Any]] = []
    holdout_trades_by_profile: dict[str, pd.DataFrame] = {}
    for idx, selected in selected_profiles.reset_index(drop=True).iterrows():
        profile = SweepProfile(
            rank_col=str(selected["rank_col"]),
            top_n=int(selected["top_n"]),
            stop_bps=float(selected["stop_bps"]),
            target_mode=str(selected["target_mode"]),
            target_mult=float(selected["target_mult"]),
            max_target_bps=float(selected["max_target_bps"]),
        )
        threshold = float(selected["rank_threshold"]) if pd.notna(selected["rank_threshold"]) else None
        trades = _simulate_profile(
            holdout_candidates,
            candle_lookup,
            config,
            profile,
            target_net_bps=args.target_net_bps,
            rank_threshold=threshold,
        )
        profile_key = f"profile_{idx:02d}"
        holdout_trades_by_profile[profile_key] = trades
        row = _profile_row(
            profile,
            trades,
            config,
            rank_threshold=threshold,
            period_days=holdout_days,
            prefix="holdout",
        )
        row["profile_key"] = profile_key
        row["calibration_return_bps"] = float(selected["return_bps"])
        row["calibration_fills"] = int(selected["fills"])
        row["calibration_wins"] = int(selected["wins"])
        row["calibration_losses"] = int(selected["losses"])
        row["calibration_win_rate"] = float(selected["win_rate"])
        row["selection_reason"] = str(selected["selection_reason"])
        holdout_rows.append(row)
    holdout_results = pd.DataFrame(holdout_rows)
    primary_holdout = holdout_results.iloc[0] if len(holdout_results) else None
    primary_key = str(primary_holdout["profile_key"]) if primary_holdout is not None else None
    primary_trades = holdout_trades_by_profile.get(primary_key, pd.DataFrame()) if primary_key else pd.DataFrame()

    calibration_market = market[calibration_positions]
    holdout_market = market[holdout_positions]
    calibration_best_pair = best_pair[calibration_positions]
    holdout_best_pair = best_pair[holdout_positions]
    calibration_predicted_best_pair = predictions_full["best_pair_prediction"][calibration_positions].astype(int)
    holdout_predicted_best_pair = predictions_full["best_pair_prediction"][holdout_positions].astype(int)
    calibration_positive_mask = calibration_market > 0.5
    holdout_positive_mask = holdout_market > 0.5

    args.out.mkdir(parents=True, exist_ok=True)
    model_dir = args.out / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "first_touch_best_peak_lstm.pt")
    joblib.dump(scaler, model_dir / "scaler.joblib")
    calibration_predictions.to_csv(args.out / "calibration_predictions.csv", index=False)
    holdout_predictions.to_csv(args.out / "holdout_predictions.csv", index=False)
    calibration_candidates.to_csv(args.out / "calibration_candidates.csv", index=False)
    holdout_candidates.to_csv(args.out / "holdout_candidates.csv", index=False)
    calibration_results.to_csv(args.out / "calibration_profile_sweep.csv", index=False)
    selected_profiles.to_csv(args.out / "selected_calibration_profiles.csv", index=False)
    holdout_results.to_csv(args.out / "holdout_profile_results.csv", index=False)
    primary_trades.to_csv(args.out / "primary_holdout_trades.csv", index=False)
    for profile_key, trades in holdout_trades_by_profile.items():
        trades.to_csv(args.out / f"{profile_key}_holdout_trades.csv", index=False)

    holdout_hold_bps = _equal_weight_hold_bps(candles, holdout_start, data_end)
    calibration_hold_bps = _equal_weight_hold_bps(candles, calibration_start, holdout_start)
    primary_summary = _jsonify(primary_holdout)
    promoted = bool(
        primary_holdout is not None
        and float(primary_holdout["return_bps"]) > 0.0
        and int(primary_holdout["fills"]) >= min_holdout_fills
        and int(primary_holdout["wins"]) > int(primary_holdout["losses"])
    )
    summary = {
        "strategy": "one4all_30d_holdout_calibrated_after_min_outcome_heads",
        "status": "research_only_paper_backtest" if not promoted else "research_candidate_needs_walkforward_confirmation",
        "safety": "No broker-native requests or Binance mainnet order path; paper simulator only.",
        "selection_protocol": (
            "Train on the 12 months before calibration, choose rank thresholds/execution profiles only on the "
            "3-month calibration slice, then apply frozen profile parameters to the latest 30-day holdout."
        ),
        "promotion_check": {
            "requires_positive_holdout_return": True,
            "requires_holdout_fills_at_least": min_holdout_fills,
            "requires_holdout_wins_greater_than_losses": True,
            "passed": promoted,
        },
        "config": asdict(config),
        "split": {
            "data_end": data_end.isoformat(),
            "train_start": train_start.isoformat(),
            "calibration_start": calibration_start.isoformat(),
            "holdout_start": holdout_start.isoformat(),
            "holdout_end": data_end.isoformat(),
            "train_rows_uncapped": int(len(train_positions)),
            "train_rows_selected": int(len(selected_train_positions)),
            "calibration_rows": int(len(calibration_positions)),
            "holdout_rows": int(len(holdout_positions)),
            "calibration_days": float(calibration_days),
            "holdout_days": float(holdout_days),
            "min_calibration_fills_for_two_per_day": min_calibration_fills,
            "min_holdout_fills_for_two_per_day": min_holdout_fills,
            "train_market_good_rate": float(market[selected_train_positions].mean()),
            "calibration_market_good_rate": float(calibration_market.mean()),
            "holdout_market_good_rate": float(holdout_market.mean()),
            "train_pair_sell30_rate": float(pair_sell30[selected_train_positions].mean()),
            "calibration_pair_sell30_rate": float(pair_sell30[calibration_positions].mean()),
            "holdout_pair_sell30_rate": float(pair_sell30[holdout_positions].mean()),
        },
        "architecture": {
            "symbols": symbols,
            "input_channels": int(standardized.shape[1]),
            "lookback_bars": args.lookback_bars,
            "lookback_minutes": args.lookback_bars * config.interval_minutes,
            "hidden_size": args.hidden_size,
            "lstm_layers": args.lstm_layers,
            "ffn_width": args.ffn_width,
            "ffn_layers": args.ffn_layers,
            "dropout": args.dropout,
            "epochs": args.epochs,
            "target_net_bps": args.target_net_bps,
            "label_stop_loss_bps": args.label_stop_loss_bps,
            "tail_loss_bps": args.tail_loss_bps,
            "entry_label_mode": args.entry_label_mode,
            "entry_label": "after_min_candidate" if args.entry_label_mode == "after_min" else "first_touch_sell30_all_bars",
        },
        "gates": {
            "min_pair_min_probability": args.gate_min_pair_min_probability,
            "min_pair_sell30_probability": args.gate_min_pair_sell30_probability,
            "min_market_confidence": args.gate_min_market_confidence,
            "min_pair_probability": args.gate_min_pair_probability,
            "min_pair_score": args.gate_min_pair_score,
            "min_predicted_peak_net_bps": args.gate_min_predicted_peak_net_bps,
            "min_predicted_expected_net_bps": args.gate_min_predicted_expected_net_bps,
            "max_tail_loss_probability": args.gate_max_tail_loss_probability,
        },
        "calibration_metrics": {
            "market_auc": _safe_auc(calibration_market.astype(int), predictions_full["market_probability"][calibration_positions]),
            "market_precision_at_050": float(
                precision_score(
                    calibration_market.astype(int),
                    (predictions_full["market_probability"][calibration_positions] >= 0.5).astype(int),
                    zero_division=0,
                )
            ),
            "pair_min_mean_auc": _mean_pair_auc(pair_min[calibration_positions], predictions_full["pair_min_probability"][calibration_positions]),
            "pair_sell30_mean_auc": _mean_pair_auc(pair_sell30[calibration_positions], predictions_full["pair_sell30_probability"][calibration_positions]),
            "pair_tail_mean_auc": _mean_pair_auc(pair_tail[calibration_positions], predictions_full["pair_tail_probability"][calibration_positions]),
            "best_pair_accuracy_on_market_good": float(
                accuracy_score(calibration_best_pair[calibration_positive_mask], calibration_predicted_best_pair[calibration_positive_mask])
            )
            if bool(calibration_positive_mask.any())
            else 0.0,
            "pair_peak_mae_bps": float(
                mean_absolute_error(
                    pair_peak[calibration_positions].reshape(-1),
                    predictions_full["pair_peak_prediction"][calibration_positions].reshape(-1),
                )
            ),
            "pair_expected_net_mae_bps": float(
                mean_absolute_error(
                    pair_net[calibration_positions].reshape(-1),
                    predictions_full["pair_net_prediction"][calibration_positions].reshape(-1),
                )
            ),
            "candidate_rows": int(len(calibration_candidates)),
            "candidate_can_sell30_precision": float(calibration_candidates["first_touch_sell30"].mean())
            if len(calibration_candidates)
            else 0.0,
            "candidate_tail_loss_rate": float(calibration_candidates["tail_loss"].mean()) if len(calibration_candidates) else 0.0,
            "equal_weight_hold_bps": calibration_hold_bps,
        },
        "holdout_metrics": {
            "market_auc": _safe_auc(holdout_market.astype(int), predictions_full["market_probability"][holdout_positions]),
            "market_precision_at_050": float(
                precision_score(
                    holdout_market.astype(int),
                    (predictions_full["market_probability"][holdout_positions] >= 0.5).astype(int),
                    zero_division=0,
                )
            ),
            "pair_min_mean_auc": _mean_pair_auc(pair_min[holdout_positions], predictions_full["pair_min_probability"][holdout_positions]),
            "pair_sell30_mean_auc": _mean_pair_auc(pair_sell30[holdout_positions], predictions_full["pair_sell30_probability"][holdout_positions]),
            "pair_tail_mean_auc": _mean_pair_auc(pair_tail[holdout_positions], predictions_full["pair_tail_probability"][holdout_positions]),
            "best_pair_accuracy_on_market_good": float(
                accuracy_score(holdout_best_pair[holdout_positive_mask], holdout_predicted_best_pair[holdout_positive_mask])
            )
            if bool(holdout_positive_mask.any())
            else 0.0,
            "pair_peak_mae_bps": float(
                mean_absolute_error(
                    pair_peak[holdout_positions].reshape(-1),
                    predictions_full["pair_peak_prediction"][holdout_positions].reshape(-1),
                )
            ),
            "pair_expected_net_mae_bps": float(
                mean_absolute_error(
                    pair_net[holdout_positions].reshape(-1),
                    predictions_full["pair_net_prediction"][holdout_positions].reshape(-1),
                )
            ),
            "candidate_rows": int(len(holdout_candidates)),
            "candidate_can_sell30_precision": float(holdout_candidates["first_touch_sell30"].mean()) if len(holdout_candidates) else 0.0,
            "candidate_tail_loss_rate": float(holdout_candidates["tail_loss"].mean()) if len(holdout_candidates) else 0.0,
            "equal_weight_hold_bps": holdout_hold_bps,
        },
        "primary_profile": primary_summary,
        "primary_holdout_return_vs_equal_weight_hold_bps": (
            float(primary_holdout["return_bps"] - holdout_hold_bps) if primary_holdout is not None else None
        ),
        "best_calibration_profile": _jsonify(
            calibration_results.sort_values("return_bps", ascending=False).iloc[0] if len(calibration_results) else None
        ),
        "best_holdout_observed_among_calibration_selected": _jsonify(
            holdout_results.sort_values("return_bps", ascending=False).iloc[0] if len(holdout_results) else None
        ),
        "artifacts": {
            "summary_json": str(args.out / "summary.json"),
            "calibration_profile_sweep_csv": str(args.out / "calibration_profile_sweep.csv"),
            "selected_calibration_profiles_csv": str(args.out / "selected_calibration_profiles.csv"),
            "holdout_profile_results_csv": str(args.out / "holdout_profile_results.csv"),
            "primary_holdout_trades_csv": str(args.out / "primary_holdout_trades.csv"),
            "calibration_predictions_csv": str(args.out / "calibration_predictions.csv"),
            "holdout_predictions_csv": str(args.out / "holdout_predictions.csv"),
            "calibration_candidates_csv": str(args.out / "calibration_candidates.csv"),
            "holdout_candidates_csv": str(args.out / "holdout_candidates.csv"),
            "models_dir": str(model_dir),
        },
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(
        json.dumps(
            {
                "summary": str(args.out / "summary.json"),
                "split": summary["split"],
                "promotion_check": summary["promotion_check"],
                "primary_profile": summary["primary_profile"],
                "holdout_hold_bps": holdout_hold_bps,
                "best_holdout_observed_among_calibration_selected": summary["best_holdout_observed_among_calibration_selected"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
