#!/usr/bin/env python3
"""Fixed-time corrected realized-net regression for mandatory daily trading research."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from scripts.optimize_all4one_1m_mandatory_daily import _label_fixed_rows, _simulate
    from scripts.optimize_all4one_1m_mandatory_long_horizon import EXITS, HOURS, _monthly
    from scripts.train_all4one_1m_retrained_walkforward import FEATURE_COLUMNS, RetrainConfig, _add_cross_pair_features, _add_symbol_indicators, _load_data, _period
except ModuleNotFoundError:  # pragma: no cover - direct script invocation fallback
    from optimize_all4one_1m_mandatory_daily import _label_fixed_rows, _simulate
    from optimize_all4one_1m_mandatory_long_horizon import EXITS, HOURS, _monthly
    from train_all4one_1m_retrained_walkforward import FEATURE_COLUMNS, RetrainConfig, _add_cross_pair_features, _add_symbol_indicators, _load_data, _period


def _model(name: str, seed: int):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=100.0))
    if name == "hgb":
        return HistGradientBoostingRegressor(max_iter=120, learning_rate=0.04, max_leaf_nodes=7, l2_regularization=10.0, random_state=seed)
    if name == "extra_trees":
        return ExtraTreesRegressor(n_estimators=200, max_depth=6, min_samples_leaf=15, max_features=0.7, random_state=seed, n_jobs=-1)
    raise ValueError(name)


def _predict(model, frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = frame[["timestamp", "symbol", "entry_price", "label_end"]].copy()
    out["good_trade_probability"] = model.predict(frame[features].astype("float32"))
    return out.sort_values(["timestamp", "symbol"]).reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Research-only mandatory fixed-time net regression.")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/flat-multitimeframe/archive-1m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one-1m-mandatory-fixed-net-20260709"))
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    args = parser.parse_args()
    symbols = [symbol.upper() for symbol in args.symbols]
    train_start = pd.Timestamp("2025-03-01", tz="UTC")
    validation_start = pd.Timestamp("2026-01-01", tz="UTC")
    holdout_start = pd.Timestamp("2026-04-01", tz="UTC")
    latest_end = pd.Timestamp("2026-07-01", tz="UTC")
    raw = _load_data(symbols, train_start - pd.Timedelta(minutes=1500), latest_end, args.cache_dir)
    feature_data = _add_cross_pair_features(pd.concat([_add_symbol_indicators(group) for _, group in raw.groupby("symbol")], ignore_index=True).sort_values(["timestamp", "symbol"]).reset_index(drop=True))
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
            final_train = data[(data["timestamp"] >= train_start) & (data["timestamp"] < holdout_start) & (data["label_end"] < holdout_start)]
            for model_name in ("ridge", "hgb", "extra_trees"):
                model = _model(model_name, config.seed)
                model.fit(train[features].astype("float32"), train["realized_label_net_bps"].astype("float32"))
                validation_predictions = _predict(model, validation, features)
                validation_result, validation_trades = _simulate(validation_predictions, raw, config, 31.0)
                final_model = _model(model_name, config.seed)
                final_model.fit(final_train[features].astype("float32"), final_train["realized_label_net_bps"].astype("float32"))
                holdout_predictions = _predict(final_model, holdout, features)
                holdout_costs: dict[str, Any] = {}
                holdout_trades: dict[str, pd.DataFrame] = {}
                for fee in (20.0, 31.0, 51.0):
                    holdout_costs[str(fee)], holdout_trades[str(fee)] = _simulate(holdout_predictions, raw, config, fee)
                item = {"hour_utc": hour, "exit": exit_spec.name, "model": model_name, "config": asdict(config), "validation_31bps": validation_result, "validation_monthly_31bps": _monthly(validation_trades), "holdout_fee_stress": holdout_costs}
                summaries.append(item)
                key = (validation_result["return_bps"], validation_result["avg_net_bps"], validation_result["fills"])
                if selected is None or key > selected["key"]:
                    selected = {"key": key, "hour": hour, "exit": exit_spec.name, "model_name": model_name, "config": config, "model": final_model, "costs": holdout_costs, "trades": holdout_trades}
                print(f"hour={hour:02d} exit={exit_spec.name} model={model_name} validation31={validation_result['return_bps']:.2f}bps holdout31={holdout_costs['31.0']['return_bps']:.2f}bps", flush=True)
    if selected is None:
        raise RuntimeError("no fixed-net candidate completed")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "variant_summaries.json").write_text(json.dumps(summaries, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    for fee, trades in selected["trades"].items():
        trades.to_csv(args.out / f"holdout_trades_{int(float(fee))}bps.csv", index=False)
    joblib.dump(selected["model"], args.out / "model.joblib")
    summary = {"strategy": "all4one_1m_mandatory_fixed_net", "status": "RESEARCH_ONLY_MANDATORY_ACTION", "research_action": "MANDATORY_ONE_TRADE_PER_UTC_DAY", "operational_action": "NO_TRADE", "trade_authorized": False, "selected_by": "best January-March validation return at 31 bps", "selected_hour_utc": selected["hour"], "selected_exit": selected["exit"], "selected_model": selected["model_name"], "selected_config": asdict(selected["config"]), "selected_validation_score": selected["key"], "selected_holdout_fee_stress": selected["costs"], "selected_holdout_monthly_31bps": _monthly(selected["trades"]["31.0"]), "candidate_count": len(summaries), "split": {"train_start": train_start.isoformat(), "validation_start": validation_start.isoformat(), "holdout_start": holdout_start.isoformat(), "holdout_end": latest_end.isoformat()}, "symbols": symbols, "limitations": ["Three-symbol local 1m archive universe.", "Every candidate executes once per UTC day with no abstention.", "Corrected no-touch outcomes remain timeouts in realized-net labels.", "OHLCV touch fills omit spread, latency, slippage, queue priority, and partial fills.", "No result grants paper, testnet, mainnet, or broker authority."], "artifacts": {"variant_summaries": "variant_summaries.json"}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
