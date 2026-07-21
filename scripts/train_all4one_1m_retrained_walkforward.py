#!/usr/bin/env python3
"""Retrain an execution-consistent 1m OHLCV All4One-style cross-pair model.

This is research-only.  It ranks one-minute cross-pair candidates, selects one
candidate per decision timestamp, and simulates a single spot position.  It
does not create broker-native requests and has no Binance order path.

Chronology:
    train -> three-month validation/threshold selection -> latest-month holdout

The model uses only completed OHLCV-derived indicators at the decision minute.
Labels use the next-minute open and a first-touch target/stop path so the label
matches the paper execution model more closely than the historical future-peak
label used by the old All4One min-loss campaign.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import date, timedelta
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

try:
    from scripts.backtest_orderbook_stability_proxy import _load_symbol
except ModuleNotFoundError:  # pragma: no cover - direct script invocation fallback
    from backtest_orderbook_stability_proxy import _load_symbol


@dataclass(frozen=True)
class RetrainConfig:
    train_months: int = 12
    validation_months: int = 3
    holdout_months: int = 1
    horizon_minutes: int = 60
    target_gross_bps: float = 50.0
    stop_loss_gross_bps: float = 100.0
    roundtrip_fee_bps: float = 20.0
    max_dip_distance_bps: float = 75.0
    max_train_rows: int = 300_000
    max_iter: int = 120
    learning_rate: float = 0.05
    max_leaf_nodes: int = 31
    l2_regularization: float = 1.0
    seed: int = 20260708


FEATURE_COLUMNS = [
    "ret_1m_bps",
    "ret_5m_bps",
    "ret_15m_bps",
    "ret_60m_bps",
    "ret_240m_bps",
    "ret_1440m_bps",
    "range_1m_bps",
    "range_15m_bps",
    "range_60m_bps",
    "atr_14_bps",
    "atr_60_bps",
    "rsi_14",
    "rsi_60",
    "ema_gap_12_60_bps",
    "macd_hist_bps",
    "bollinger_z_60",
    "realized_vol_15_bps",
    "realized_vol_60_bps",
    "volume_z_60",
    "volume_z_240",
    "dist_low_240_bps",
    "dist_high_240_bps",
    "position_240",
    "market_ret_60_bps",
    "market_ret_240_bps",
    "market_breadth_60",
    "ret_60_rank",
    "ret_240_rank",
    "volume_z_240_rank",
    "dist_low_240_rank",
]


def _rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / window, adjust=False).mean()
    relative = gain / loss.replace(0.0, np.nan)
    return (100.0 - 100.0 / (1.0 + relative)).fillna(50.0)


def _add_symbol_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.sort_values("timestamp").reset_index(drop=True).copy()
    close = out["close"].astype("float64")
    high = out["high"].astype("float64")
    low = out["low"].astype("float64")
    volume = out["volume"].astype("float64")
    previous_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()], axis=1
    ).max(axis=1)

    for minutes in (1, 5, 15, 60, 240, 1440):
        out[f"ret_{minutes}m_bps"] = (close / close.shift(minutes) - 1.0) * 10_000.0
    for minutes in (1, 15, 60):
        out[f"range_{minutes}m_bps"] = (
            high.rolling(minutes, min_periods=minutes).max()
            / low.rolling(minutes, min_periods=minutes).min()
            - 1.0
        ) * 10_000.0

    out["atr_14_bps"] = true_range.ewm(alpha=1.0 / 14, adjust=False).mean() / close * 10_000.0
    out["atr_60_bps"] = true_range.rolling(60, min_periods=60).mean() / close * 10_000.0
    out["rsi_14"] = _rsi(close, 14)
    out["rsi_60"] = _rsi(close, 60)
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    ema_60 = close.ewm(span=60, adjust=False).mean()
    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    out["ema_gap_12_60_bps"] = (ema_12 / ema_60 - 1.0) * 10_000.0
    out["macd_hist_bps"] = (macd - macd_signal) / close * 10_000.0
    mean_60 = close.rolling(60, min_periods=60).mean()
    std_60 = close.rolling(60, min_periods=60).std().replace(0.0, np.nan)
    out["bollinger_z_60"] = (close - mean_60) / std_60
    returns = close.pct_change()
    out["realized_vol_15_bps"] = returns.rolling(15, min_periods=15).std() * 10_000.0
    out["realized_vol_60_bps"] = returns.rolling(60, min_periods=60).std() * 10_000.0
    for minutes in (60, 240):
        volume_mean = volume.rolling(minutes, min_periods=minutes).mean()
        volume_std = volume.rolling(minutes, min_periods=minutes).std().replace(0.0, np.nan)
        out[f"volume_z_{minutes}"] = (volume - volume_mean) / volume_std
    rolling_low = low.rolling(240, min_periods=240).min()
    rolling_high = high.rolling(240, min_periods=240).max()
    span = (rolling_high - rolling_low).replace(0.0, np.nan)
    out["dist_low_240_bps"] = (close / rolling_low - 1.0) * 10_000.0
    out["dist_high_240_bps"] = (close / rolling_high - 1.0) * 10_000.0
    out["position_240"] = (close - rolling_low) / span
    return out


def _add_cross_pair_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    grouped = out.groupby("timestamp", sort=False)
    rank_names = {
        "ret_60m_bps": "ret_60_rank",
        "ret_240m_bps": "ret_240_rank",
        "volume_z_240": "volume_z_240_rank",
        "dist_low_240_bps": "dist_low_240_rank",
    }
    for column, destination in rank_names.items():
        out[destination] = grouped[column].rank(pct=True, method="average")
    out["market_ret_60_bps"] = grouped["ret_60m_bps"].transform("mean")
    out["market_ret_240_bps"] = grouped["ret_240m_bps"].transform("mean")
    out["market_breadth_60"] = grouped["ret_60m_bps"].transform(lambda values: (values > 0.0).mean())
    return out


def _first_touch_labels(frame: pd.DataFrame, config: RetrainConfig) -> pd.DataFrame:
    out = frame.copy()
    n = len(out)
    horizon = config.horizon_minutes
    entry_index = np.arange(n, dtype=np.int64) + 1
    valid = entry_index + horizon - 1 < n
    entry = np.full(n, np.nan, dtype="float64")
    entry[valid] = out["open"].to_numpy(dtype="float64")[entry_index[valid]]
    target = entry * (1.0 + config.target_gross_bps / 10_000.0)
    stop = entry * (1.0 - config.stop_loss_gross_bps / 10_000.0)
    first_target = np.full(n, horizon + 1, dtype=np.int16)
    first_stop = np.full(n, horizon + 1, dtype=np.int16)
    highs = out["high"].to_numpy(dtype="float64")
    lows = out["low"].to_numpy(dtype="float64")
    for offset in range(horizon):
        indices = np.minimum(entry_index + offset, n - 1)
        active = valid & (first_target == horizon + 1)
        hit = active & (highs[indices] >= target)
        first_target[hit] = offset
        active = valid & (first_stop == horizon + 1)
        hit = active & (lows[indices] <= stop)
        first_stop[hit] = offset
    target_first = valid & (first_target < first_stop)
    stop_first = valid & (first_stop <= horizon) & (first_stop <= first_target)
    timeout_index = np.minimum(entry_index + horizon - 1, n - 1)
    timeout_net = np.full(n, np.nan, dtype="float64")
    timeout_net[valid] = (
        out["close"].to_numpy(dtype="float64")[timeout_index[valid]] / entry[valid] - 1.0
    ) * 10_000.0 - config.roundtrip_fee_bps
    realized = timeout_net.copy()
    realized[target_first] = config.target_gross_bps - config.roundtrip_fee_bps
    realized[stop_first] = -config.stop_loss_gross_bps - config.roundtrip_fee_bps
    out["label_valid"] = valid
    out["entry_price"] = entry
    out["target_first"] = target_first
    out["stop_first"] = stop_first
    out["good_trade"] = target_first.astype(np.int8)
    out["realized_label_net_bps"] = realized
    out["label_end"] = out["timestamp"] + pd.to_timedelta(horizon, unit="min")
    return out


def _load_data(
    symbols: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    cache_dir: Path,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for symbol in symbols:
        print(f"loading {symbol} 1m archives", flush=True)
        _, frame, missing = _load_symbol(symbol, start.date(), (end - pd.Timedelta(minutes=1)).date(), cache_dir)
        if missing:
            raise RuntimeError(f"missing 1m archive days for {symbol}: {missing[:5]}")
        if frame.empty:
            raise RuntimeError(f"no 1m data loaded for {symbol}")
        frame = frame.reset_index()
        if "timestamp" not in frame.columns:
            frame = frame.rename(columns={frame.columns[0]: "timestamp"})
        frame["symbol"] = symbol
        frames.append(frame[["timestamp", "symbol", "open", "high", "low", "close", "volume"]])
        print(f"loaded {symbol}: {len(frame):,} rows", flush=True)
    return pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"]).reset_index(drop=True)


def _build_dataset(raw: pd.DataFrame, config: RetrainConfig, symbols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    frames = [_first_touch_labels(_add_symbol_indicators(group), config) for _, group in raw.groupby("symbol")]
    data = pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    data = _add_cross_pair_features(data)
    for symbol in symbols:
        column = f"symbol_{symbol}"
        data[column] = (data["symbol"] == symbol).astype("float32")
    model_features = [*FEATURE_COLUMNS, *(f"symbol_{symbol}" for symbol in symbols)]
    data[model_features] = data[model_features].replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=model_features + ["realized_label_net_bps"]).reset_index(drop=True)
    return data, model_features


def _sample_training_rows(frame: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    if len(frame) <= max_rows:
        return frame
    rng = np.random.default_rng(seed)
    positives = frame[frame["good_trade"] == 1]
    negatives = frame[frame["good_trade"] == 0]
    positive_budget = min(len(positives), max_rows // 2)
    negative_budget = max_rows - positive_budget
    if len(negatives) < negative_budget:
        negative_budget = len(negatives)
        positive_budget = min(len(positives), max_rows - negative_budget)
    pos = positives.iloc[np.sort(rng.choice(len(positives), positive_budget, replace=False))]
    neg = negatives.iloc[np.sort(rng.choice(len(negatives), negative_budget, replace=False))]
    return pd.concat([pos, neg], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _fit_model(frame: pd.DataFrame, features: list[str], config: RetrainConfig) -> HistGradientBoostingClassifier:
    sampled = _sample_training_rows(frame, config.max_train_rows, config.seed)
    model = HistGradientBoostingClassifier(
        max_iter=config.max_iter,
        learning_rate=config.learning_rate,
        max_leaf_nodes=config.max_leaf_nodes,
        l2_regularization=config.l2_regularization,
        random_state=config.seed,
    )
    model.fit(sampled[features].astype("float32"), sampled["good_trade"].astype(int))
    return model


def _predict(model: HistGradientBoostingClassifier, frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = frame[["timestamp", "symbol", "open", "high", "low", "close", "entry_price", "dist_low_240_bps", "label_end", "realized_label_net_bps"]].copy()
    out["good_trade_probability"] = model.predict_proba(frame[features].astype("float32"))[:, 1]
    return out.sort_values(["timestamp", "symbol"]).reset_index(drop=True)


def _select_candidates(
    predictions: pd.DataFrame,
    threshold: float,
    config: RetrainConfig,
    force_one_trade_per_day: bool,
    legacy_noncausal_daily_replay: bool = False,
) -> pd.DataFrame:
    eligible = predictions[
        (predictions["good_trade_probability"] >= threshold)
        & (predictions["dist_low_240_bps"] <= config.max_dip_distance_bps)
    ].copy()
    if not force_one_trade_per_day:
        return eligible.sort_values(
            ["timestamp", "good_trade_probability"], ascending=[True, False]
        ).drop_duplicates("timestamp")
    if not legacy_noncausal_daily_replay:
        # Causal coverage mode: take the first normal candidate observed after
        # 02:00 UTC.  If none appears by 23:00 UTC, take the highest score at
        # the current 23:00 candle.  Scanning the whole day and taking its
        # maximum would use future candles to choose the decision timestamp.
        all_candidates = predictions.copy()
        all_candidates["utc_day"] = all_candidates["timestamp"].dt.floor("D")
        eligible["utc_day"] = eligible["timestamp"].dt.floor("D")
        selected: list[pd.Series] = []
        for day, day_rows in all_candidates.groupby("utc_day", sort=True):
            observed = day_rows[
                (day_rows["timestamp"] >= day + pd.Timedelta(hours=2))
                & (day_rows["timestamp"] <= day + pd.Timedelta(hours=23))
            ].sort_values("timestamp")
            normal = eligible[
                (eligible["utc_day"] == day)
                & (eligible["timestamp"] >= day + pd.Timedelta(hours=2))
                & (eligible["timestamp"] <= day + pd.Timedelta(hours=23))
            ].sort_values("timestamp")
            if not normal.empty:
                selected.append(normal.iloc[0])
            elif not observed.empty:
                cutoff = observed[observed["timestamp"] == observed["timestamp"].max()]
                selected.append(cutoff.sort_values("good_trade_probability", ascending=False).iloc[0])
        if not selected:
            return pd.DataFrame(columns=predictions.columns)
        return pd.DataFrame(selected).drop(columns=["utc_day"], errors="ignore").sort_values("timestamp")
    # Explicit legacy replay for historical artifacts only.  This scans the
    # full day and is not a valid causal live decision rule.
    all_candidates = predictions.copy()
    all_candidates["utc_day"] = all_candidates["timestamp"].dt.floor("D")
    eligible["utc_day"] = eligible["timestamp"].dt.floor("D")
    selected: list[pd.Series] = []
    for day, day_rows in all_candidates.groupby("utc_day", sort=True):
        normal = eligible[eligible["utc_day"] == day]
        pool = normal if not normal.empty else day_rows
        after_open = pool[pool["timestamp"] >= day + pd.Timedelta(hours=2)]
        pool = after_open if not after_open.empty else pool
        if not pool.empty:
            selected.append(pool.sort_values("good_trade_probability", ascending=False).iloc[0])
    if not selected:
        return pd.DataFrame(columns=predictions.columns)
    return pd.DataFrame(selected).drop(columns=["utc_day"], errors="ignore").sort_values("timestamp")


def _simulate(
    predictions: pd.DataFrame,
    raw: pd.DataFrame,
    threshold: float,
    config: RetrainConfig,
    fee_bps: float | None = None,
    force_one_trade_per_day: bool = False,
    legacy_noncausal_daily_replay: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame]:
    fee = config.roundtrip_fee_bps if fee_bps is None else fee_bps
    selected = _select_candidates(predictions, threshold, config, force_one_trade_per_day, legacy_noncausal_daily_replay)
    if selected.empty:
        return {"starting_cash": 100.0, "ending_cash": 100.0, "return_bps": 0.0, "fills": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "max_drawdown_bps": 0.0}, pd.DataFrame()
    selected = selected.sort_values(["timestamp", "good_trade_probability"], ascending=[True, False]).drop_duplicates("timestamp")
    lookup = {symbol: group.sort_values("timestamp").reset_index(drop=True) for symbol, group in raw.groupby("symbol")}
    indices = {symbol: {ts: idx for idx, ts in enumerate(group["timestamp"])} for symbol, group in lookup.items()}
    cash = 100.0
    next_available = pd.Timestamp.min.tz_localize("UTC")
    rows: list[dict[str, Any]] = []
    for row in selected.itertuples(index=False):
        decision = pd.Timestamp(row.timestamp)
        if decision < next_available:
            continue
        frame = lookup[str(row.symbol)]
        idx = indices[str(row.symbol)].get(decision)
        if idx is None or idx + config.horizon_minutes >= len(frame):
            continue
        entry_idx = idx + 1
        entry = float(frame.at[entry_idx, "open"])
        target = entry * (1.0 + config.target_gross_bps / 10_000.0)
        stop = entry * (1.0 - config.stop_loss_gross_bps / 10_000.0)
        exit_idx = min(entry_idx + config.horizon_minutes - 1, len(frame) - 1)
        reason = "timeout"
        exit_price = float(frame.at[exit_idx, "close"])
        for future_idx in range(entry_idx, exit_idx + 1):
            if float(frame.at[future_idx, "low"]) <= stop:
                exit_idx = future_idx
                exit_price = stop
                reason = "stop"
                break
            if float(frame.at[future_idx, "high"]) >= target:
                exit_idx = future_idx
                exit_price = target
                reason = "target"
                break
        gross = (exit_price / entry - 1.0) * 10_000.0
        net = gross - fee
        before = cash
        cash *= 1.0 + net / 10_000.0
        exit_ts = pd.Timestamp(frame.at[exit_idx, "timestamp"])
        rows.append({"entry_timestamp": frame.at[entry_idx, "timestamp"], "exit_timestamp": exit_ts, "symbol": row.symbol, "decision_timestamp": decision, "entry_price": entry, "exit_price": exit_price, "probability": float(row.good_trade_probability), "net_bps": net, "reason": reason, "cash_before": before, "cash_after": cash, "is_win": net > 0.0})
        next_available = exit_ts
    trades = pd.DataFrame(rows)
    if trades.empty:
        return {"starting_cash": 100.0, "ending_cash": 100.0, "return_bps": 0.0, "fills": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "max_drawdown_bps": 0.0}, trades
    equity = trades["cash_after"]
    drawdown = (equity / equity.cummax() - 1.0) * 10_000.0
    wins = int(trades["is_win"].sum())
    summary = {"starting_cash": 100.0, "ending_cash": float(cash), "return_bps": float((cash - 100.0) * 100.0), "fills": int(len(trades)), "trade_days": int(trades["decision_timestamp"].dt.floor("D").nunique()), "wins": wins, "losses": int(len(trades) - wins), "win_rate": float(wins / len(trades)), "avg_net_bps": float(trades["net_bps"].mean()), "max_drawdown_bps": float(drawdown.min()), "exit_reasons": trades["reason"].value_counts().to_dict()}
    return summary, trades


def _period(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return frame[(frame["timestamp"] >= start) & (frame["timestamp"] < end) & (frame["label_end"] < end)].copy()


def _monthly_summaries(predictions: pd.DataFrame, raw: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, threshold: float, config: RetrainConfig, force_one_trade_per_day: bool = False, legacy_noncausal_daily_replay: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cursor = start
    while cursor < end:
        upper = min(cursor + pd.DateOffset(months=1), end)
        summary, _ = _simulate(_period(predictions, cursor, upper), raw, threshold, config, force_one_trade_per_day=force_one_trade_per_day, legacy_noncausal_daily_replay=legacy_noncausal_daily_replay)
        rows.append({"period_start": cursor.isoformat(), "period_end": upper.isoformat(), **summary})
        cursor = upper
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Research-only 1m OHLCV All4One-style retraining and latest-month holdout.")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/flat-multitimeframe/archive-1m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one-1m-retrained-latest-month-20260708"))
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    parser.add_argument("--train-months", type=int, default=12)
    parser.add_argument("--validation-months", type=int, default=3)
    parser.add_argument("--holdout-months", type=int, default=1)
    parser.add_argument("--max-train-rows", type=int, default=300_000)
    parser.add_argument("--max-iter", type=int, default=120)
    parser.add_argument("--force-one-trade-per-day", action="store_true", help="Paper-only coverage stress: force one buy/sell cycle per UTC day using the highest-scoring fallback candidate.")
    parser.add_argument("--legacy-noncausal-daily-replay", action="store_true", help="Reproduce historical full-day maximum-score artifacts; invalid for causal strategy evaluation.")
    parser.add_argument("--selection-fee-bps", type=float, default=31.0, help="Fee used to select the validation threshold; reports still include 20/31/51 bps stress.")
    args = parser.parse_args()
    symbols = [s.upper() for s in args.symbols]
    config = RetrainConfig(train_months=args.train_months, validation_months=args.validation_months, holdout_months=args.holdout_months, max_train_rows=args.max_train_rows, max_iter=args.max_iter)

    latest_end = pd.Timestamp("2026-07-01", tz="UTC")
    holdout_start = latest_end - pd.DateOffset(months=config.holdout_months)
    validation_start = holdout_start - pd.DateOffset(months=config.validation_months)
    train_start = validation_start - pd.DateOffset(months=config.train_months)
    load_start = train_start - pd.Timedelta(minutes=1500)
    raw = _load_data(symbols, load_start, latest_end, args.cache_dir)
    data, features = _build_dataset(raw, config, symbols)
    train = _period(data, train_start, validation_start)
    validation = _period(data, validation_start, holdout_start)
    if len(train) < 1_000 or len(validation) < 1_000:
        raise RuntimeError(f"insufficient split rows train={len(train)} validation={len(validation)}")
    print(f"train={len(train):,} validation={len(validation):,} holdout_start={holdout_start.date()}", flush=True)
    model = _fit_model(train, features, config)
    validation_predictions = _predict(model, validation, features)
    threshold_rows: list[dict[str, Any]] = []
    for threshold in np.arange(0.50, 0.951, 0.05):
        result, _ = _simulate(validation_predictions, raw, float(threshold), config, fee_bps=args.selection_fee_bps, force_one_trade_per_day=args.force_one_trade_per_day, legacy_noncausal_daily_replay=args.legacy_noncausal_daily_replay)
        threshold_rows.append({"threshold": float(threshold), **result})
    threshold_table = pd.DataFrame(threshold_rows)
    eligible_thresholds = threshold_table[threshold_table["fills"] >= 10]
    chosen = (eligible_thresholds if not eligible_thresholds.empty else threshold_table).sort_values(["return_bps", "fills"], ascending=[False, False]).iloc[0]
    threshold = float(chosen["threshold"])
    print(f"selected validation threshold={threshold:.2f} return={chosen['return_bps']:.2f}bps fills={int(chosen['fills'])}", flush=True)

    final_train = data[(data["timestamp"] >= train_start) & (data["timestamp"] < holdout_start) & (data["label_end"] < holdout_start)].copy()
    final_model = _fit_model(final_train, features, config)
    holdout = _period(data, holdout_start, latest_end)
    holdout_predictions = _predict(final_model, holdout, features)
    validation_summary, validation_trades = _simulate(validation_predictions, raw, threshold, config, force_one_trade_per_day=args.force_one_trade_per_day, legacy_noncausal_daily_replay=args.legacy_noncausal_daily_replay)
    holdout_summary, holdout_trades = _simulate(holdout_predictions, raw, threshold, config, force_one_trade_per_day=args.force_one_trade_per_day, legacy_noncausal_daily_replay=args.legacy_noncausal_daily_replay)
    stress: list[dict[str, Any]] = []
    for fee in (20.0, 31.0, 51.0):
        result, _ = _simulate(holdout_predictions, raw, threshold, config, fee_bps=fee, force_one_trade_per_day=args.force_one_trade_per_day, legacy_noncausal_daily_replay=args.legacy_noncausal_daily_replay)
        stress.append({"roundtrip_fee_bps": fee, **result})
    try:
        validation_auc = float(roc_auc_score(validation["good_trade"], model.predict_proba(validation[features])[:, 1]))
        validation_ap = float(average_precision_score(validation["good_trade"], model.predict_proba(validation[features])[:, 1]))
    except ValueError:
        validation_auc = None
        validation_ap = None
    args.out.mkdir(parents=True, exist_ok=True)
    threshold_table.to_csv(args.out / "validation_thresholds.csv", index=False)
    validation_predictions.to_csv(args.out / "validation_predictions.csv", index=False)
    holdout_predictions.to_csv(args.out / "holdout_predictions.csv", index=False)
    validation_trades.to_csv(args.out / "validation_trades.csv", index=False)
    holdout_trades.to_csv(args.out / "holdout_trades.csv", index=False)
    pd.DataFrame(_monthly_summaries(validation_predictions, raw, validation_start, holdout_start, threshold, config, args.force_one_trade_per_day, args.legacy_noncausal_daily_replay) + _monthly_summaries(holdout_predictions, raw, holdout_start, latest_end, threshold, config, args.force_one_trade_per_day, args.legacy_noncausal_daily_replay)).to_csv(args.out / "monthly_summaries.csv", index=False)
    joblib.dump(final_model, args.out / "model.joblib")
    (args.out / "feature_manifest.json").write_text(json.dumps({"features": features, "symbols": symbols, "indicator_source": "1m OHLCV only"}, indent=2) + "\n", encoding="utf-8")
    summary = {
        "strategy": "all4one_1m_ohlcv_execution_consistent_retrain",
        "status": "RESEARCH_ONLY_NO_TRADE",
        "operational_action": "NO_TRADE",
        "paper_research_action": "FORCE_ONE_TRADE_PER_UTC_DAY" if args.force_one_trade_per_day else "GATED_CANDIDATES",
        "trade_authorized": False,
        "data_source": str(args.cache_dir),
        "symbols": symbols,
        "split": {"train_start": train_start.isoformat(), "validation_start": validation_start.isoformat(), "holdout_start": holdout_start.isoformat(), "holdout_end": latest_end.isoformat(), "train_rows": len(train), "validation_rows": len(validation), "final_train_rows": len(final_train), "holdout_rows": len(holdout)},
        "config": asdict(config),
        "model": {"class": type(final_model).__name__, "feature_count": len(features), "validation_auc": validation_auc, "validation_average_precision": validation_ap},
        "selected_validation_threshold": threshold,
        "selection_fee_bps": args.selection_fee_bps,
        "force_one_trade_per_day": args.force_one_trade_per_day,
        "legacy_noncausal_daily_replay": args.legacy_noncausal_daily_replay,
        "daily_selection_rule": "legacy_full_day_maximum" if args.legacy_noncausal_daily_replay else ("first_eligible_after_02_or_23utc_fallback" if args.force_one_trade_per_day else "gated_timestamp_maximum"),
        "validation": validation_summary,
        "latest_month_holdout": holdout_summary,
        "latest_month_fee_stress": stress,
        "monthly_artifact": "monthly_summaries.csv",
        "limitations": ["Three-symbol local 1m archive universe, not the old ten-pair universe.", "OHLCV candle fills omit spread, latency, slippage, queue priority, and partial fills.", "Threshold is selected on the three-month validation interval; latest month remains untouched for final model scoring.", "No result grants paper, testnet, mainnet, or broker authority."],
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
