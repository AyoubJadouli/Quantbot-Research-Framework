#!/usr/bin/env python3
"""Mandatory-daily classifier-label refinement.

Compares target-first labels with an economically positive label at the
31-bps selection cost. Every policy selects exactly one fixed-hour paper trade
per day; no abstention branch exists in the research simulator.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

try:
    from scripts.optimize_all4one_1m_mandatory_daily import HOURS, _label_fixed_rows, _simulate
    from scripts.train_all4one_1m_retrained_walkforward import FEATURE_COLUMNS, RetrainConfig, _add_cross_pair_features, _add_symbol_indicators, _load_data, _period
except ModuleNotFoundError:  # pragma: no cover - direct script invocation fallback
    from optimize_all4one_1m_mandatory_daily import HOURS, _label_fixed_rows, _simulate
    from train_all4one_1m_retrained_walkforward import FEATURE_COLUMNS, RetrainConfig, _add_cross_pair_features, _add_symbol_indicators, _load_data, _period


def _fit(frame: pd.DataFrame, features: list[str], label_column: str, seed: int) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=3.0, random_state=seed)
    model.fit(frame[features].astype("float32"), frame[label_column].astype(int))
    return model


def _predict(model: HistGradientBoostingClassifier, frame: pd.DataFrame, features: list[str], inverse: bool) -> pd.DataFrame:
    out = frame[["timestamp", "symbol", "entry_price", "label_end"]].copy()
    probability = model.predict_proba(frame[features].astype("float32"))[:, 1]
    out["good_trade_probability"] = 1.0 - probability if inverse else probability
    return out.sort_values(["timestamp", "symbol"]).reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Research-only mandatory daily economic-label campaign.")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/flat-multitimeframe/archive-1m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one-1m-mandatory-economic-label-20260708"))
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
    config = RetrainConfig(train_months=12, validation_months=1, holdout_months=3, horizon_minutes=60, target_gross_bps=50.0, stop_loss_gross_bps=100.0)
    summaries: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    for hour in HOURS:
        for label_mode in ("target_first", "positive_at_31bps"):
            for inverse in (False, True):
                labeled_frames = [_label_fixed_rows(group, config, hour) for _, group in feature_data.groupby("symbol")]
                data = pd.concat(labeled_frames, ignore_index=True).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
                data = data.dropna(subset=features + ["realized_label_net_bps"]).reset_index(drop=True)
                label_column = "good_trade" if label_mode == "target_first" else "positive_at_31bps"
                data[label_column] = (data["realized_label_net_bps"] > 11.0).astype("int8") if label_mode == "positive_at_31bps" else data["good_trade"]
                train = _period(data, train_start, validation_start)
                validation = _period(data, validation_start, holdout_start)
                holdout = _period(data, holdout_start, latest_end)
                model = _fit(train, features, label_column, config.seed)
                validation_predictions = _predict(model, validation, features, inverse)
                validation_result, _ = _simulate(validation_predictions, raw, config, 31.0)
                final_train = data[(data["timestamp"] >= train_start) & (data["timestamp"] < holdout_start) & (data["label_end"] < holdout_start)]
                final_model = _fit(final_train, features, label_column, config.seed)
                holdout_predictions = _predict(final_model, holdout, features, inverse)
                holdout_costs = {str(fee): _simulate(holdout_predictions, raw, config, fee)[0] for fee in (20.0, 31.0, 51.0)}
                item = {"hour_utc": hour, "label_mode": label_mode, "inverse_ranking": inverse, "train_rows": len(train), "validation_rows": len(validation), "holdout_rows": len(holdout), "validation_31bps": validation_result, "holdout_fee_stress": holdout_costs}
                summaries.append(item)
                selection_key = (validation_result["return_bps"], validation_result["avg_net_bps"], validation_result["fills"])
                if selected is None or selection_key > selected["selection_key"]:
                    selected = {"selection_key": selection_key, "hour": hour, "label_mode": label_mode, "inverse": inverse, "model": final_model, "predictions": holdout_predictions, "holdout_costs": holdout_costs}
                print(f"hour={hour:02d} label={label_mode} inverse={inverse} validation31={validation_result['return_bps']:.2f}bps holdout31={holdout_costs['31.0']['return_bps']:.2f}bps", flush=True)
    if selected is None:
        raise RuntimeError("no economic-label candidate completed")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "variant_summaries.json").write_text(json.dumps(summaries, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    config_path = args.out / "selected_config.json"
    config_path.write_text(json.dumps({"hour_utc": selected["hour"], "label_mode": selected["label_mode"], "inverse_ranking": selected["inverse"], "roundtrip_fee_bps_for_label": 31.0}, indent=2) + "\n", encoding="utf-8")
    for fee in (20.0, 31.0, 51.0):
        _, trades = _simulate(selected["predictions"], raw, config, fee)
        trades.to_csv(args.out / f"holdout_trades_{int(fee)}bps.csv", index=False)
    joblib.dump(selected["model"], args.out / "model.joblib")
    summary = {"strategy": "all4one_1m_mandatory_economic_label", "status": "RESEARCH_ONLY_MANDATORY_ACTION", "research_action": "MANDATORY_ONE_TRADE_PER_UTC_DAY", "operational_action": "NO_TRADE", "trade_authorized": False, "selected_by": "best March validation return at 31 bps", "selected_hour_utc": selected["hour"], "selected_label_mode": selected["label_mode"], "selected_inverse_ranking": selected["inverse"], "selected_validation_score": selected["selection_key"], "selected_holdout_fee_stress": selected["holdout_costs"], "candidate_count": len(summaries), "split": {"train_start": train_start.isoformat(), "validation_start": validation_start.isoformat(), "holdout_start": holdout_start.isoformat(), "holdout_end": latest_end.isoformat()}, "symbols": symbols, "limitations": ["Three-symbol local 1m archive universe.", "Every policy is forced to trade once per day; no abstention quality is measured.", "OHLCV fills omit spread, latency, slippage, queue priority, and partial fills.", "Positive label uses realized-label net bps adjusted from the 20-bps label to an 11-bps gross threshold for 31-bps costs.", "No result grants paper, testnet, mainnet, or broker authority."], "artifacts": {"variant_summaries": "variant_summaries.json", "selected_config": "selected_config.json"}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
