#!/usr/bin/env python3
"""Long-horizon mandatory-daily All4One 1m campaign."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

try:
    from scripts.optimize_all4one_1m_mandatory_daily import _fit, _label_fixed_rows, _predict, _simulate
    from scripts.train_all4one_1m_retrained_walkforward import FEATURE_COLUMNS, RetrainConfig, _add_cross_pair_features, _add_symbol_indicators, _load_data, _period
except ModuleNotFoundError:  # pragma: no cover - direct script invocation fallback
    from optimize_all4one_1m_mandatory_daily import _fit, _label_fixed_rows, _predict, _simulate
    from train_all4one_1m_retrained_walkforward import FEATURE_COLUMNS, RetrainConfig, _add_cross_pair_features, _add_symbol_indicators, _load_data, _period


@dataclass(frozen=True)
class LongExit:
    name: str
    horizon_minutes: int
    target_gross_bps: float
    stop_loss_gross_bps: float


HOURS = (0, 4, 8, 12, 16, 20)
EXITS = (
    LongExit("target80_stop120_h2", 120, 80.0, 120.0),
    LongExit("target100_stop150_h4", 240, 100.0, 150.0),
    LongExit("target150_stop200_h4", 240, 150.0, 200.0),
    LongExit("target150_stop200_h8", 480, 150.0, 200.0),
    LongExit("target200_stop250_h8", 480, 200.0, 250.0),
    LongExit("target240_stop300_h12", 720, 240.0, 300.0),
)


def _monthly(trades: pd.DataFrame) -> list[dict[str, Any]]:
    if trades.empty:
        return []
    work = trades.copy()
    work["month"] = work["decision_timestamp"].dt.to_period("M").astype(str)
    rows: list[dict[str, Any]] = []
    for month, group in work.groupby("month", sort=True):
        cash = 100.0
        peak = 100.0
        max_drawdown = 0.0
        for net in group["net_bps"]:
            cash *= 1.0 + float(net) / 10_000.0
            peak = max(peak, cash)
            max_drawdown = min(max_drawdown, (cash / peak - 1.0) * 10_000.0)
        rows.append({"month": month, "return_bps": (cash - 100.0) * 100.0, "fills": len(group), "wins": int(group["is_win"].sum()), "losses": int((~group["is_win"]).sum()), "avg_net_bps": float(group["net_bps"].mean()), "max_drawdown_bps": max_drawdown})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Research-only long-horizon mandatory daily campaign.")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/flat-multitimeframe/archive-1m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one-1m-mandatory-long-horizon-20260709"))
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    args = parser.parse_args()
    symbols = [symbol.upper() for symbol in args.symbols]
    latest_end = pd.Timestamp("2026-07-01", tz="UTC")
    holdout_start = pd.Timestamp("2026-04-01", tz="UTC")
    validation_start = pd.Timestamp("2026-01-01", tz="UTC")
    train_start = pd.Timestamp("2025-03-01", tz="UTC")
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
        for exit_spec in EXITS:
            config = RetrainConfig(train_months=10, validation_months=3, holdout_months=3, horizon_minutes=exit_spec.horizon_minutes, target_gross_bps=exit_spec.target_gross_bps, stop_loss_gross_bps=exit_spec.stop_loss_gross_bps)
            data = pd.concat([_label_fixed_rows(group, config, hour) for _, group in feature_data.groupby("symbol")], ignore_index=True).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
            data = data.dropna(subset=features + ["realized_label_net_bps"]).reset_index(drop=True)
            train = _period(data, train_start, validation_start)
            validation = _period(data, validation_start, holdout_start)
            holdout = _period(data, holdout_start, latest_end)
            model = _fit(train, features, config)
            validation_predictions = _predict(model, validation, features)
            validation_result, validation_trades = _simulate(validation_predictions, raw, config, 31.0)
            final_train = data[(data["timestamp"] >= train_start) & (data["timestamp"] < holdout_start) & (data["label_end"] < holdout_start)]
            final_model = _fit(final_train, features, config)
            holdout_predictions = _predict(final_model, holdout, features)
            holdout_costs: dict[str, Any] = {}
            holdout_trades: dict[str, pd.DataFrame] = {}
            for fee in (20.0, 31.0, 51.0):
                holdout_costs[str(fee)], holdout_trades[str(fee)] = _simulate(holdout_predictions, raw, config, fee)
            item = {"hour_utc": hour, "exit": exit_spec.name, "config": asdict(config), "validation_31bps": validation_result, "validation_monthly_31bps": _monthly(validation_trades), "holdout_fee_stress": holdout_costs}
            summaries.append(item)
            key = (validation_result["return_bps"], validation_result["avg_net_bps"], validation_result["fills"])
            if selected is None or key > selected["key"]:
                selected = {"key": key, "hour": hour, "exit": exit_spec.name, "config": config, "model": final_model, "predictions": holdout_predictions, "costs": holdout_costs, "trades": holdout_trades}
            print(f"hour={hour:02d} exit={exit_spec.name} validation31={validation_result['return_bps']:.2f}bps holdout31={holdout_costs['31.0']['return_bps']:.2f}bps", flush=True)
    if selected is None:
        raise RuntimeError("no long-horizon candidate completed")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "variant_summaries.json").write_text(json.dumps(summaries, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    for fee, trades in selected["trades"].items():
        trades.to_csv(args.out / f"holdout_trades_{int(float(fee))}bps.csv", index=False)
    joblib.dump(selected["model"], args.out / "model.joblib")
    summary = {"strategy": "all4one_1m_mandatory_long_horizon", "status": "RESEARCH_ONLY_MANDATORY_ACTION", "research_action": "MANDATORY_ONE_TRADE_PER_UTC_DAY", "operational_action": "NO_TRADE", "trade_authorized": False, "selected_by": "best January-March validation return at 31 bps", "selected_hour_utc": selected["hour"], "selected_exit": selected["exit"], "selected_validation_score": selected["key"], "selected_holdout_fee_stress": selected["costs"], "selected_holdout_monthly_31bps": _monthly(selected["trades"]["31.0"]), "candidate_count": len(summaries), "split": {"train_start": train_start.isoformat(), "validation_start": validation_start.isoformat(), "holdout_start": holdout_start.isoformat(), "holdout_end": latest_end.isoformat()}, "symbols": symbols, "limitations": ["Three-symbol local 1m archive universe.", "Every candidate executes once per UTC day; there is no abstention branch.", "OHLCV touch fills omit spread, latency, slippage, queue priority, and partial fills.", "Candidate selection uses January-March only; April-June remains the holdout.", "No result grants paper, testnet, mainnet, or broker authority."], "artifacts": {"variant_summaries": "variant_summaries.json"}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
