#!/usr/bin/env python3
"""Causal expected-net refinement campaign for the 1m All4One paper strategy.

This research-only runner keeps the original cross-pair OHLCV idea and daily
paper-coverage rule, but changes the model target from binary target-hit
classification to realized net-basis-point regression.  Model/threshold
selection happens on the validation month at the conservative 31 bps fee;
the latest three months are scored only after that choice is frozen.

No broker-native requests or order paths are created.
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
from sklearn.ensemble import HistGradientBoostingRegressor

try:
    from scripts.train_all4one_1m_retrained_walkforward import (
        RetrainConfig,
        _build_dataset,
        _load_data,
        _period,
    )
except ModuleNotFoundError:  # pragma: no cover - direct script invocation fallback
    from train_all4one_1m_retrained_walkforward import (
        RetrainConfig,
        _build_dataset,
        _load_data,
        _period,
    )


@dataclass(frozen=True)
class Variant:
    name: str
    horizon_minutes: int
    target_gross_bps: float
    stop_loss_gross_bps: float


VARIANTS = (
    Variant("net_50_100_60", 60, 50.0, 100.0),
    Variant("net_60_100_60", 60, 60.0, 100.0),
    Variant("net_60_120_90", 90, 60.0, 120.0),
    Variant("net_70_120_90", 90, 70.0, 120.0),
)


def _sample_regression_rows(frame: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    """Sample target quantiles evenly so rare wins/losses remain represented."""
    if len(frame) <= max_rows:
        return frame
    rng = np.random.default_rng(seed)
    ranks = frame["realized_label_net_bps"].rank(method="first").to_numpy()
    buckets = np.minimum((ranks / len(frame) * 20).astype(int), 19)
    selected: list[int] = []
    budget = max_rows // 20
    for bucket in range(20):
        positions = np.flatnonzero(buckets == bucket)
        take = min(len(positions), budget)
        if take:
            selected.extend(rng.choice(positions, take, replace=False).tolist())
    if len(selected) < max_rows:
        remaining = np.setdiff1d(np.arange(len(frame)), np.asarray(selected, dtype=int))
        selected.extend(rng.choice(remaining, max_rows - len(selected), replace=False).tolist())
    return frame.iloc[np.sort(np.asarray(selected, dtype=int))].reset_index(drop=True)


def _fit_regressor(frame: pd.DataFrame, features: list[str], config: RetrainConfig) -> HistGradientBoostingRegressor:
    sampled = _sample_regression_rows(frame, config.max_train_rows, config.seed)
    model = HistGradientBoostingRegressor(
        max_iter=config.max_iter,
        learning_rate=config.learning_rate,
        max_leaf_nodes=config.max_leaf_nodes,
        l2_regularization=config.l2_regularization,
        random_state=config.seed,
        loss="squared_error",
    )
    model.fit(sampled[features].astype("float32"), sampled["realized_label_net_bps"].astype("float32"))
    return model


def _predict(model: HistGradientBoostingRegressor, frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = frame[["timestamp", "symbol", "open", "high", "low", "close", "entry_price", "dist_low_240_bps", "label_end", "realized_label_net_bps"]].copy()
    out["expected_net_bps"] = model.predict(frame[features].astype("float32"))
    return out.sort_values(["timestamp", "symbol"]).reset_index(drop=True)


def _select_daily(predictions: pd.DataFrame, minimum_score: float, max_dip_distance_bps: float) -> pd.DataFrame:
    """Select one model-ranked candidate per UTC day, with explicit fallback."""
    all_candidates = predictions.copy()
    all_candidates["utc_day"] = all_candidates["timestamp"].dt.floor("D")
    eligible = all_candidates[
        (all_candidates["expected_net_bps"] >= minimum_score)
        & (all_candidates["dist_low_240_bps"] <= max_dip_distance_bps)
    ]
    selected: list[pd.Series] = []
    for day, day_rows in all_candidates.groupby("utc_day", sort=True):
        normal = eligible[eligible["utc_day"] == day]
        pool = normal if not normal.empty else day_rows
        after_open = pool[pool["timestamp"] >= day + pd.Timedelta(hours=2)]
        pool = after_open if not after_open.empty else pool
        if not pool.empty:
            selected.append(pool.sort_values(["expected_net_bps", "timestamp"], ascending=[False, True]).iloc[0])
    if not selected:
        return pd.DataFrame(columns=predictions.columns)
    return pd.DataFrame(selected).drop(columns=["utc_day"], errors="ignore").sort_values("timestamp")


def _simulate(predictions: pd.DataFrame, raw: pd.DataFrame, minimum_score: float, config: RetrainConfig, fee_bps: float) -> tuple[dict[str, Any], pd.DataFrame]:
    selected = _select_daily(predictions, minimum_score, config.max_dip_distance_bps)
    if selected.empty:
        return {"starting_cash": 100.0, "ending_cash": 100.0, "return_bps": 0.0, "fills": 0, "trade_days": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "avg_net_bps": 0.0, "max_drawdown_bps": 0.0}, pd.DataFrame()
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
                exit_idx, exit_price, reason = future_idx, stop, "stop"
                break
            if float(frame.at[future_idx, "high"]) >= target:
                exit_idx, exit_price, reason = future_idx, target, "target"
                break
        gross = (exit_price / entry - 1.0) * 10_000.0
        net = gross - fee_bps
        before = cash
        cash *= 1.0 + net / 10_000.0
        exit_ts = pd.Timestamp(frame.at[exit_idx, "timestamp"])
        rows.append({"entry_timestamp": frame.at[entry_idx, "timestamp"], "exit_timestamp": exit_ts, "symbol": row.symbol, "decision_timestamp": decision, "entry_price": entry, "exit_price": exit_price, "expected_net_bps": float(row.expected_net_bps), "net_bps": net, "reason": reason, "cash_before": before, "cash_after": cash, "is_win": net > 0.0})
        next_available = exit_ts
    trades = pd.DataFrame(rows)
    if trades.empty:
        return {"starting_cash": 100.0, "ending_cash": 100.0, "return_bps": 0.0, "fills": 0, "trade_days": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "avg_net_bps": 0.0, "max_drawdown_bps": 0.0}, trades
    equity = trades["cash_after"]
    drawdown = (equity / equity.cummax() - 1.0) * 10_000.0
    wins = int(trades["is_win"].sum())
    summary = {"starting_cash": 100.0, "ending_cash": float(cash), "return_bps": float((cash - 100.0) * 100.0), "fills": int(len(trades)), "trade_days": int(trades["decision_timestamp"].dt.floor("D").nunique()), "wins": wins, "losses": int(len(trades) - wins), "win_rate": float(wins / len(trades)), "avg_net_bps": float(trades["net_bps"].mean()), "max_drawdown_bps": float(drawdown.min()), "exit_reasons": trades["reason"].value_counts().to_dict()}
    return summary, trades


def _score_threshold(predictions: pd.DataFrame, raw: pd.DataFrame, config: RetrainConfig, thresholds: list[float]) -> tuple[float, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        result, _ = _simulate(predictions, raw, threshold, config, fee_bps=31.0)
        rows.append({"minimum_expected_net_bps": threshold, **result})
    table = pd.DataFrame(rows)
    chosen = table.sort_values(["return_bps", "avg_net_bps", "fills"], ascending=[False, False, False]).iloc[0]
    return float(chosen["minimum_expected_net_bps"]), table


def main() -> int:
    parser = argparse.ArgumentParser(description="Research-only expected-net All4One 1m refinement campaign.")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/flat-multitimeframe/archive-1m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one-1m-expected-net-refinement-20260708"))
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    parser.add_argument("--max-train-rows", type=int, default=300_000)
    parser.add_argument("--max-iter", type=int, default=120)
    args = parser.parse_args()
    symbols = [s.upper() for s in args.symbols]
    latest_end = pd.Timestamp("2026-07-01", tz="UTC")
    holdout_start = latest_end - pd.DateOffset(months=3)
    validation_start = holdout_start - pd.DateOffset(months=1)
    train_start = validation_start - pd.DateOffset(months=12)
    raw = _load_data(symbols, train_start - pd.Timedelta(minutes=1500), latest_end, args.cache_dir)
    thresholds = [-30.0, -20.0, -10.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0]
    all_summaries: list[dict[str, Any]] = []
    all_thresholds: list[pd.DataFrame] = []
    selected_payload: dict[str, Any] | None = None
    for variant in VARIANTS:
        config = RetrainConfig(train_months=12, validation_months=1, holdout_months=3, horizon_minutes=variant.horizon_minutes, target_gross_bps=variant.target_gross_bps, stop_loss_gross_bps=variant.stop_loss_gross_bps, max_train_rows=args.max_train_rows, max_iter=args.max_iter)
        data, features = _build_dataset(raw, config, symbols)
        train = _period(data, train_start, validation_start)
        validation = _period(data, validation_start, holdout_start)
        holdout = _period(data, holdout_start, latest_end)
        model = _fit_regressor(train, features, config)
        validation_predictions = _predict(model, validation, features)
        minimum_score, threshold_table = _score_threshold(validation_predictions, raw, config, thresholds)
        final_train = data[(data["timestamp"] >= train_start) & (data["timestamp"] < holdout_start) & (data["label_end"] < holdout_start)].copy()
        final_model = _fit_regressor(final_train, features, config)
        holdout_predictions = _predict(final_model, holdout, features)
        validation_costs = {str(fee): _simulate(validation_predictions, raw, minimum_score, config, fee_bps=fee)[0] for fee in (20.0, 31.0, 51.0)}
        holdout_costs = {str(fee): _simulate(holdout_predictions, raw, minimum_score, config, fee_bps=fee)[0] for fee in (20.0, 31.0, 51.0)}
        summary = {"variant": variant.name, "config": asdict(config), "minimum_expected_net_bps": minimum_score, "train_rows": len(train), "validation_rows": len(validation), "holdout_rows": len(holdout), "validation": validation_costs, "holdout": holdout_costs, "features": len(features), "model": type(final_model).__name__}
        all_summaries.append(summary)
        threshold_table.insert(0, "variant", variant.name)
        all_thresholds.append(threshold_table)
        validation_score = validation_costs["31.0"]["return_bps"]
        if selected_payload is None or validation_score > selected_payload["validation_score"]:
            selected_payload = {"validation_score": validation_score, "variant": variant.name, "config": config, "features": features, "model": final_model, "holdout_predictions": holdout_predictions, "holdout": holdout_costs, "minimum_score": minimum_score}
        print(f"{variant.name}: validation31={validation_score:.2f}bps threshold={minimum_score:.1f} holdout31={holdout_costs['31.0']['return_bps']:.2f}bps", flush=True)
    if selected_payload is None:
        raise RuntimeError("no refinement variant completed")
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_summaries).to_json(args.out / "variant_summaries.json", orient="records", indent=2)
    pd.concat(all_thresholds, ignore_index=True).to_csv(args.out / "validation_thresholds.csv", index=False)
    selected = selected_payload
    selected_trades_by_fee: dict[str, pd.DataFrame] = {}
    for fee in (20.0, 31.0, 51.0):
        _, selected_trades_by_fee[str(fee)] = _simulate(selected["holdout_predictions"], raw, selected["minimum_score"], selected["config"], fee_bps=fee)
        selected_trades_by_fee[str(fee)].to_csv(args.out / f"holdout_trades_{int(fee)}bps.csv", index=False)
    selected["holdout_predictions"].to_csv(args.out / "holdout_predictions.csv", index=False)
    joblib.dump(selected["model"], args.out / "model.joblib")
    summary = {"strategy": "all4one_1m_expected_net_refinement", "status": "RESEARCH_ONLY_NO_TRADE", "operational_action": "NO_TRADE", "paper_research_action": "FORCE_ONE_TRADE_PER_UTC_DAY", "trade_authorized": False, "selected_by": "best validation return at 31 bps round-trip cost", "selected_variant": selected["variant"], "selected_minimum_expected_net_bps": selected["minimum_score"], "selected_holdout_fee_stress": selected["holdout"], "variants": all_summaries, "split": {"train_start": train_start.isoformat(), "validation_start": validation_start.isoformat(), "holdout_start": holdout_start.isoformat(), "holdout_end": latest_end.isoformat()}, "symbols": symbols, "limitations": ["Three-symbol local 1m archive universe.", "OHLCV candle fills omit spread, latency, slippage, queue priority, and partial fills.", "All candidate variants are selected using March 2026 validation at 31 bps; April-June remains the reported holdout.", "Forced daily fallback can trade a weak candidate when no gated candidate exists.", "No result grants paper, testnet, mainnet, or broker authority."], "artifacts": {"variant_summaries": "variant_summaries.json", "validation_thresholds": "validation_thresholds.csv", "holdout_predictions": "holdout_predictions.csv"}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
