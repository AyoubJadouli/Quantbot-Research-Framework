#!/usr/bin/env python3
"""Shared ten-pair fixed-time realized-net ranker."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    from scripts.optimize_all4one_1m_mandatory_daily import _label_fixed_rows
    from scripts.optimize_all4one_1m_mandatory_online_selector import _monthly, _summarize
    from scripts.optimize_all4one_1m_mandatory_ranker_10pair import EXITS, HOURS, RANK_FEATURES, SYMBOLS, _load_one
    from scripts.train_all4one_1m_retrained_walkforward import RetrainConfig, _add_cross_pair_features, _add_symbol_indicators
except ModuleNotFoundError:  # pragma: no cover - direct script invocation fallback
    from optimize_all4one_1m_mandatory_daily import _label_fixed_rows
    from optimize_all4one_1m_mandatory_online_selector import _monthly, _summarize
    from optimize_all4one_1m_mandatory_ranker_10pair import EXITS, HOURS, RANK_FEATURES, SYMBOLS, _load_one
    from train_all4one_1m_retrained_walkforward import RetrainConfig, _add_cross_pair_features, _add_symbol_indicators


def _model(name: str, seed: int):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=100.0))
    if name == "hgb":
        return HistGradientBoostingRegressor(max_iter=140, learning_rate=0.04, max_leaf_nodes=15, l2_regularization=10.0, random_state=seed)
    if name == "extra_trees":
        return ExtraTreesRegressor(n_estimators=400, max_depth=8, min_samples_leaf=20, max_features=0.7, random_state=seed, n_jobs=-1)
    raise ValueError(name)


def _rank(model, frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    ranked = frame.copy()
    ranked["predicted_net_bps"] = model.predict(frame[features].astype("float32"))
    return ranked.sort_values(["timestamp", "predicted_net_bps", "symbol"], ascending=[True, False, True]).drop_duplicates("timestamp").reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Research-only mandatory ten-pair net regression.")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/overwiner-15m-1m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one-1m-mandatory-net-10pair-20260709"))
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    symbols = sorted(SYMBOLS)
    train_start = pd.Timestamp("2025-03-01", tz="UTC")
    validation_start = pd.Timestamp("2026-01-01", tz="UTC")
    holdout_start = pd.Timestamp("2026-04-01", tz="UTC")
    latest_end = pd.Timestamp("2026-07-01", tz="UTC")
    raw_by_symbol: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(_load_one, symbol, train_start - pd.Timedelta(days=2), latest_end, args.cache_dir): symbol for symbol in symbols}
        for future in as_completed(futures):
            symbol, frame = future.result()
            raw_by_symbol[symbol] = frame
            print(f"loaded {symbol}: {len(frame):,} rows", flush=True)
    fixed_features: list[pd.DataFrame] = []
    for symbol in symbols:
        enriched = _add_symbol_indicators(raw_by_symbol[symbol])
        fixed_features.append(enriched[(enriched["timestamp"].dt.hour.isin(HOURS)) & (enriched["timestamp"].dt.minute == 0)])
    feature_data = _add_cross_pair_features(pd.concat(fixed_features, ignore_index=True).sort_values(["timestamp", "symbol"]).reset_index(drop=True))
    for symbol in symbols:
        feature_data[f"symbol_{symbol}"] = (feature_data["symbol"] == symbol).astype("float32")
    features = [*RANK_FEATURES, *(f"symbol_{symbol}" for symbol in symbols)]
    feature_data[features] = feature_data[features].replace([float("inf"), float("-inf")], pd.NA)
    summaries: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    for hour in HOURS:
        for exit_spec in EXITS:
            config = RetrainConfig(train_months=10, validation_months=3, holdout_months=3, horizon_minutes=240, target_gross_bps=exit_spec.target_gross_bps, stop_loss_gross_bps=exit_spec.stop_loss_gross_bps)
            labels = pd.concat([_label_fixed_rows(raw_by_symbol[symbol], config, hour) for symbol in symbols], ignore_index=True)
            labels = labels[["timestamp", "symbol", "entry_price", "label_end", "realized_label_net_bps", "label_valid"]]
            data = feature_data[feature_data["timestamp"].dt.hour == hour].merge(labels, on=["timestamp", "symbol"], how="inner", suffixes=("", "_label"))
            data = data[data["label_valid"]].dropna(subset=features + ["realized_label_net_bps"]).reset_index(drop=True)
            train = data[(data["timestamp"] >= train_start) & (data["timestamp"] < validation_start) & (data["label_end"] < validation_start)]
            validation = data[(data["timestamp"] >= validation_start) & (data["timestamp"] < holdout_start) & (data["label_end"] < holdout_start)]
            final_train = data[(data["timestamp"] >= train_start) & (data["timestamp"] < holdout_start) & (data["label_end"] < holdout_start)]
            holdout = data[(data["timestamp"] >= holdout_start) & (data["timestamp"] < latest_end) & (data["label_end"] < latest_end)]
            for model_name in ("ridge", "hgb", "extra_trees"):
                model = _model(model_name, config.seed)
                model.fit(train[features].astype("float32"), train["realized_label_net_bps"].astype("float32"))
                validation_selected = _rank(model, validation, features)
                validation_result, _ = _summarize(validation_selected, 31.0)
                final_model = _model(model_name, config.seed)
                final_model.fit(final_train[features].astype("float32"), final_train["realized_label_net_bps"].astype("float32"))
                holdout_selected = _rank(final_model, holdout, features)
                holdout_costs: dict[str, Any] = {}
                holdout_trades: dict[str, pd.DataFrame] = {}
                for fee in (20.0, 31.0, 51.0):
                    holdout_costs[str(fee)], holdout_trades[str(fee)] = _summarize(holdout_selected, fee)
                item = {"hour_utc": hour, "exit": exit_spec.name, "model": model_name, "config": asdict(config), "validation_31bps": validation_result, "holdout_fee_stress": holdout_costs}
                summaries.append(item)
                key = (validation_result["return_bps"], validation_result["avg_net_bps"], validation_result["fills"])
                if selected is None or key > selected["key"]:
                    selected = {"key": key, "hour": hour, "exit": exit_spec.name, "model_name": model_name, "model": final_model, "costs": holdout_costs, "trades": holdout_trades}
                print(f"hour={hour:02d} exit={exit_spec.name} model={model_name} validation31={validation_result['return_bps']:.2f}bps holdout31={holdout_costs['31.0']['return_bps']:.2f}bps", flush=True)
    if selected is None:
        raise RuntimeError("no ten-pair net candidate completed")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "variant_summaries.json").write_text(json.dumps(summaries, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    for fee, trades in selected["trades"].items():
        trades.to_csv(args.out / f"holdout_trades_{int(float(fee))}bps.csv", index=False)
    joblib.dump(selected["model"], args.out / "model.joblib")
    summary = {"strategy": "all4one_1m_mandatory_net_10pair", "status": "RESEARCH_ONLY_MANDATORY_ACTION", "research_action": "MANDATORY_ONE_TRADE_PER_UTC_DAY", "operational_action": "NO_TRADE", "trade_authorized": False, "selected_by": "best January-March validation return at 31 bps", "selected_hour_utc": selected["hour"], "selected_exit": selected["exit"], "selected_model": selected["model_name"], "selected_validation_score": selected["key"], "selected_holdout_fee_stress": selected["costs"], "selected_holdout_monthly_31bps": _monthly(selected["trades"]["31.0"]), "candidate_count": len(summaries), "split": {"train_start": train_start.isoformat(), "validation_start": validation_start.isoformat(), "holdout_start": holdout_start.isoformat(), "holdout_end": latest_end.isoformat()}, "symbols": symbols, "limitations": ["Every policy executes once daily with no abstention.", "Corrected no-touch outcomes remain timeouts.", "OHLCV touch fills omit spread, latency, slippage, queue priority, and partial fills.", "No result grants paper, testnet, mainnet, or broker authority."], "artifacts": {"variant_summaries": "variant_summaries.json"}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
