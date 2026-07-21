#!/usr/bin/env python3
"""Mandatory-daily fixed-time All4One 1m research campaign.

Every candidate policy makes one paper round trip per UTC day.  The model is
trained only on rows at its fixed decision hour, so the daily action is causal
and does not select an entry timestamp by scanning future candles.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

try:
    from scripts.train_all4one_1m_retrained_walkforward import FEATURE_COLUMNS, RetrainConfig, _add_cross_pair_features, _add_symbol_indicators, _first_touch_labels, _load_data, _period
except ModuleNotFoundError:  # pragma: no cover - direct script invocation fallback
    from train_all4one_1m_retrained_walkforward import FEATURE_COLUMNS, RetrainConfig, _add_cross_pair_features, _add_symbol_indicators, _first_touch_labels, _load_data, _period


@dataclass(frozen=True)
class ExitVariant:
    name: str
    horizon_minutes: int
    target_gross_bps: float
    stop_loss_gross_bps: float


HOURS = (8, 10, 12, 14, 16, 18, 20, 22)
EXIT_VARIANTS = (
    ExitVariant("target50_stop100_h60", 60, 50.0, 100.0),
    ExitVariant("target50_stop120_h90", 90, 50.0, 120.0),
    ExitVariant("target60_stop100_h60", 60, 60.0, 100.0),
    ExitVariant("target70_stop120_h90", 90, 70.0, 120.0),
)
_LOOKUP_CACHE: tuple[int, dict[str, pd.DataFrame], dict[str, dict[pd.Timestamp, int]]] | None = None


def _fit(frame: pd.DataFrame, features: list[str], config: RetrainConfig) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        max_iter=config.max_iter,
        learning_rate=config.learning_rate,
        max_leaf_nodes=15,
        l2_regularization=3.0,
        random_state=config.seed,
    )
    model.fit(frame[features].astype("float32"), frame["good_trade"].astype(int))
    return model


def _predict(model: HistGradientBoostingClassifier, frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = frame[["timestamp", "symbol", "entry_price", "label_end"]].copy()
    out["good_trade_probability"] = model.predict_proba(frame[features].astype("float32"))[:, 1]
    return out.sort_values(["timestamp", "symbol"]).reset_index(drop=True)


def _label_fixed_rows(frame: pd.DataFrame, config: RetrainConfig, hour: int) -> pd.DataFrame:
    """Build first-touch labels only for one UTC decision hour."""
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    timestamps = frame["timestamp"]
    candidate_indices = np.flatnonzero((timestamps.dt.hour.to_numpy() == hour) & (timestamps.dt.minute.to_numpy() == 0))
    horizon = config.horizon_minutes
    entry_indices = candidate_indices + 1
    valid = entry_indices + horizon - 1 < len(frame)
    entries = np.full(len(candidate_indices), np.nan, dtype="float64")
    entries[valid] = frame["open"].to_numpy(dtype="float64")[entry_indices[valid]]
    targets = entries * (1.0 + config.target_gross_bps / 10_000.0)
    stops = entries * (1.0 - config.stop_loss_gross_bps / 10_000.0)
    first_target = np.full(len(candidate_indices), horizon + 1, dtype=np.int16)
    first_stop = np.full(len(candidate_indices), horizon + 1, dtype=np.int16)
    highs = frame["high"].to_numpy(dtype="float64")
    lows = frame["low"].to_numpy(dtype="float64")
    for offset in range(horizon):
        future_indices = np.minimum(entry_indices + offset, len(frame) - 1)
        active = valid & (first_target == horizon + 1)
        first_target[active & (highs[future_indices] >= targets)] = offset
        active = valid & (first_stop == horizon + 1)
        first_stop[active & (lows[future_indices] <= stops)] = offset
    target_first = valid & (first_target < first_stop)
    stop_first = valid & (first_stop <= horizon) & (first_stop <= first_target)
    timeout_indices = np.minimum(entry_indices + horizon - 1, len(frame) - 1)
    realized = np.full(len(candidate_indices), np.nan, dtype="float64")
    realized[valid] = (frame["close"].to_numpy(dtype="float64")[timeout_indices[valid]] / entries[valid] - 1.0) * 10_000.0 - config.roundtrip_fee_bps
    realized[target_first] = config.target_gross_bps - config.roundtrip_fee_bps
    realized[stop_first] = -config.stop_loss_gross_bps - config.roundtrip_fee_bps
    out = frame.iloc[candidate_indices].copy()
    out["label_valid"] = valid
    out["entry_price"] = entries
    out["good_trade"] = target_first.astype(np.int8)
    out["realized_label_net_bps"] = realized
    out["label_end"] = out["timestamp"] + pd.to_timedelta(horizon, unit="min")
    return out


def _simulate(predictions: pd.DataFrame, raw: pd.DataFrame, config: RetrainConfig, fee_bps: float) -> tuple[dict[str, Any], pd.DataFrame]:
    selected = predictions.copy()
    selected["utc_day"] = selected["timestamp"].dt.floor("D")
    selected = selected.sort_values(["utc_day", "good_trade_probability", "symbol"], ascending=[True, False, True]).drop_duplicates("utc_day")
    global _LOOKUP_CACHE
    if _LOOKUP_CACHE is None or _LOOKUP_CACHE[0] != id(raw):
        lookup = {symbol: group.sort_values("timestamp").reset_index(drop=True) for symbol, group in raw.groupby("symbol")}
        indices = {symbol: {ts: idx for idx, ts in enumerate(group["timestamp"])} for symbol, group in lookup.items()}
        _LOOKUP_CACHE = (id(raw), lookup, indices)
    else:
        _, lookup, indices = _LOOKUP_CACHE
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
                exit_idx, exit_price, reason = future_idx, stop, "stop"
                break
            if float(frame.at[future_idx, "high"]) >= target:
                exit_idx, exit_price, reason = future_idx, target, "target"
                break
        net = (exit_price / entry - 1.0) * 10_000.0 - fee_bps
        before = cash
        cash *= 1.0 + net / 10_000.0
        exit_ts = pd.Timestamp(frame.at[exit_idx, "timestamp"])
        rows.append({"entry_timestamp": frame.at[entry_idx, "timestamp"], "exit_timestamp": exit_ts, "symbol": row.symbol, "decision_timestamp": decision, "probability": float(row.good_trade_probability), "net_bps": net, "reason": reason, "cash_before": before, "cash_after": cash, "is_win": net > 0.0})
        next_available = exit_ts
    trades = pd.DataFrame(rows)
    if trades.empty:
        return {"starting_cash": 100.0, "ending_cash": 100.0, "return_bps": 0.0, "fills": 0, "trade_days": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "avg_net_bps": 0.0, "max_drawdown_bps": 0.0}, trades
    equity = trades["cash_after"]
    drawdown = (equity / equity.cummax() - 1.0) * 10_000.0
    wins = int(trades["is_win"].sum())
    return {"starting_cash": 100.0, "ending_cash": float(cash), "return_bps": float((cash - 100.0) * 100.0), "fills": int(len(trades)), "trade_days": int(trades["decision_timestamp"].dt.floor("D").nunique()), "wins": wins, "losses": int(len(trades) - wins), "win_rate": float(wins / len(trades)), "avg_net_bps": float(trades["net_bps"].mean()), "max_drawdown_bps": float(drawdown.min()), "exit_reasons": trades["reason"].value_counts().to_dict()}, trades


def main() -> int:
    parser = argparse.ArgumentParser(description="Research-only mandatory daily fixed-time All4One 1m campaign.")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/flat-multitimeframe/archive-1m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one-1m-mandatory-daily-fixed-time-20260708"))
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    args = parser.parse_args()
    symbols = [s.upper() for s in args.symbols]
    latest_end = pd.Timestamp("2026-07-01", tz="UTC")
    holdout_start = latest_end - pd.DateOffset(months=3)
    validation_start = holdout_start - pd.DateOffset(months=1)
    train_start = validation_start - pd.DateOffset(months=12)
    raw = _load_data(symbols, train_start - pd.Timedelta(minutes=1500), latest_end, args.cache_dir)
    feature_frames = [_add_symbol_indicators(group) for _, group in raw.groupby("symbol")]
    feature_data = _add_cross_pair_features(pd.concat(feature_frames, ignore_index=True).sort_values(["timestamp", "symbol"]).reset_index(drop=True))
    for symbol in symbols:
        feature_data[f"symbol_{symbol}"] = (feature_data["symbol"] == symbol).astype("float32")
    features = [*FEATURE_COLUMNS, *(f"symbol_{symbol}" for symbol in symbols)]
    feature_data[features] = feature_data[features].replace([float("inf"), float("-inf")], pd.NA)
    summaries: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    for hour in HOURS:
        for exit_variant in EXIT_VARIANTS:
            config = RetrainConfig(train_months=12, validation_months=1, holdout_months=3, horizon_minutes=exit_variant.horizon_minutes, target_gross_bps=exit_variant.target_gross_bps, stop_loss_gross_bps=exit_variant.stop_loss_gross_bps)
            labeled_frames = [_label_fixed_rows(group, config, hour) for _, group in feature_data.groupby("symbol")]
            data = pd.concat(labeled_frames, ignore_index=True).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
            data = data.dropna(subset=features + ["realized_label_net_bps"]).reset_index(drop=True)
            data = data[(data["timestamp"].dt.hour == hour) & (data["timestamp"].dt.minute == 0)].copy()
            train = _period(data, train_start, validation_start)
            validation = _period(data, validation_start, holdout_start)
            holdout = _period(data, holdout_start, latest_end)
            model = _fit(train, features, config)
            validation_predictions = _predict(model, validation, features)
            validation_result, _ = _simulate(validation_predictions, raw, config, 31.0)
            final_train = data[(data["timestamp"] >= train_start) & (data["timestamp"] < holdout_start) & (data["label_end"] < holdout_start)]
            final_model = _fit(final_train, features, config)
            holdout_predictions = _predict(final_model, holdout, features)
            holdout_costs = {str(fee): _simulate(holdout_predictions, raw, config, fee)[0] for fee in (20.0, 31.0, 51.0)}
            item = {"hour_utc": hour, "exit_variant": exit_variant.name, "config": asdict(config), "train_rows": len(train), "validation_rows": len(validation), "holdout_rows": len(holdout), "validation_31bps": validation_result, "holdout_fee_stress": holdout_costs}
            summaries.append(item)
            selection_key = (validation_result["return_bps"], validation_result["avg_net_bps"], validation_result["fills"])
            if selected is None or selection_key > selected["selection_key"]:
                selected = {"selection_key": selection_key, "hour": hour, "variant": exit_variant.name, "config": config, "features": features, "model": final_model, "predictions": holdout_predictions, "holdout_costs": holdout_costs}
            print(f"hour={hour:02d} variant={exit_variant.name} validation31={validation_result['return_bps']:.2f}bps holdout31={holdout_costs['31.0']['return_bps']:.2f}bps", flush=True)
    if selected is None:
        raise RuntimeError("no mandatory daily candidate completed")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "variant_summaries.json").write_text(json.dumps(summaries, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    for fee in (20.0, 31.0, 51.0):
        _, trades = _simulate(selected["predictions"], raw, selected["config"], fee)
        trades.to_csv(args.out / f"holdout_trades_{int(fee)}bps.csv", index=False)
    joblib.dump(selected["model"], args.out / "model.joblib")
    summary = {"strategy": "all4one_1m_mandatory_daily_fixed_time", "status": "RESEARCH_ONLY_MANDATORY_ACTION", "research_action": "MANDATORY_ONE_TRADE_PER_UTC_DAY", "operational_action": "NO_TRADE", "trade_authorized": False, "selected_by": "best March validation return at 31 bps", "selected_hour_utc": selected["hour"], "selected_exit_variant": selected["variant"], "selected_validation_score": selected["selection_key"], "selected_holdout_fee_stress": selected["holdout_costs"], "split": {"train_start": train_start.isoformat(), "validation_start": validation_start.isoformat(), "holdout_start": holdout_start.isoformat(), "holdout_end": latest_end.isoformat()}, "symbols": symbols, "candidate_count": len(summaries), "limitations": ["Three-symbol local 1m archive universe.", "Every policy is forced to trade once per day; this measures mandatory activity, not abstention quality.", "OHLCV fills omit spread, latency, slippage, queue priority, and partial fills.", "Selection is validation-frozen; April-June is not used to choose the candidate.", "No result grants paper, testnet, mainnet, or broker authority."], "artifacts": {"variant_summaries": "variant_summaries.json"}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
