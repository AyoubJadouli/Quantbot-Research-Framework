#!/usr/bin/env python3
"""Direct best-symbol ranker for mandatory-daily 1m research."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from scripts.optimize_all4one_1m_mandatory_daily import _label_fixed_rows, _simulate
    from scripts.optimize_all4one_1m_mandatory_long_horizon import _monthly
    from scripts.train_all4one_1m_retrained_walkforward import FEATURE_COLUMNS, RetrainConfig, _add_cross_pair_features, _add_symbol_indicators, _load_data
except ModuleNotFoundError:  # pragma: no cover - direct script invocation fallback
    from optimize_all4one_1m_mandatory_daily import _label_fixed_rows, _simulate
    from optimize_all4one_1m_mandatory_long_horizon import _monthly
    from train_all4one_1m_retrained_walkforward import FEATURE_COLUMNS, RetrainConfig, _add_cross_pair_features, _add_symbol_indicators, _load_data


@dataclass(frozen=True)
class RankExit:
    name: str
    horizon_minutes: int
    target_gross_bps: float
    stop_loss_gross_bps: float


HOURS = (0, 4, 8, 12, 16, 20)
EXITS = (
    RankExit("target50_stop100_h1", 60, 50.0, 100.0),
    RankExit("target80_stop120_h2", 120, 80.0, 120.0),
    RankExit("target100_stop150_h4", 240, 100.0, 150.0),
    RankExit("target150_stop200_h4", 240, 150.0, 200.0),
)


def _model(name: str, seed: int):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000, random_state=seed))
    if name == "hgb":
        return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.04, max_leaf_nodes=7, l2_regularization=10.0, random_state=seed)
    if name == "extra_trees":
        return ExtraTreesClassifier(n_estimators=300, max_depth=6, min_samples_leaf=10, max_features=0.7, random_state=seed, n_jobs=-1)
    raise ValueError(name)


def _matrix(data: pd.DataFrame, features: list[str], symbols: list[str]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[pd.Timestamp, pd.DataFrame]]:
    vectors: list[np.ndarray] = []
    labels: list[int] = []
    timestamps: list[pd.Timestamp] = []
    groups: dict[pd.Timestamp, pd.DataFrame] = {}
    for timestamp, group in data.groupby("timestamp", sort=True):
        ordered = group.set_index("symbol").reindex(symbols)
        if ordered[features + ["realized_label_net_bps"]].isna().any().any():
            continue
        vectors.append(ordered[features].to_numpy(dtype="float32").reshape(-1))
        labels.append(int(np.argmax(ordered["realized_label_net_bps"].to_numpy(dtype="float64"))))
        ts = pd.Timestamp(timestamp)
        timestamps.append(ts)
        groups[ts] = group.copy()
    columns = [f"{symbol}__{feature}" for symbol in symbols for feature in features]
    return pd.DataFrame(vectors, columns=columns), np.asarray(labels, dtype=int), np.asarray(timestamps, dtype=object), groups


def _selected_predictions(model, matrix: pd.DataFrame, timestamps: np.ndarray, groups: dict[pd.Timestamp, pd.DataFrame], symbols: list[str]) -> pd.DataFrame:
    classes = model.predict(matrix)
    probabilities = model.predict_proba(matrix)
    rows: list[pd.Series] = []
    for index, (timestamp, class_index) in enumerate(zip(timestamps, classes, strict=True)):
        symbol = symbols[int(class_index)]
        row = groups[pd.Timestamp(timestamp)]
        row = row[row["symbol"] == symbol].iloc[0].copy()
        row["good_trade_probability"] = float(probabilities[index].max())
        rows.append(row)
    return pd.DataFrame(rows)[["timestamp", "symbol", "entry_price", "label_end", "good_trade_probability"]]


def _oracle_predictions(labels: np.ndarray, timestamps: np.ndarray, groups: dict[pd.Timestamp, pd.DataFrame], symbols: list[str]) -> pd.DataFrame:
    rows: list[pd.Series] = []
    for timestamp, class_index in zip(timestamps, labels, strict=True):
        row = groups[pd.Timestamp(timestamp)]
        row = row[row["symbol"] == symbols[int(class_index)]].iloc[0].copy()
        row["good_trade_probability"] = 1.0
        rows.append(row)
    return pd.DataFrame(rows)[["timestamp", "symbol", "entry_price", "label_end", "good_trade_probability"]]


def main() -> int:
    parser = argparse.ArgumentParser(description="Research-only mandatory daily best-symbol ranker.")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/flat-multitimeframe/archive-1m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one-1m-mandatory-ranker-20260709"))
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    args = parser.parse_args()
    symbols = sorted(symbol.upper() for symbol in args.symbols)
    train_start = pd.Timestamp("2025-03-01", tz="UTC")
    validation_start = pd.Timestamp("2026-01-01", tz="UTC")
    holdout_start = pd.Timestamp("2026-04-01", tz="UTC")
    latest_end = pd.Timestamp("2026-07-01", tz="UTC")
    raw = _load_data(symbols, train_start - pd.Timedelta(minutes=1500), latest_end, args.cache_dir)
    feature_data = _add_cross_pair_features(pd.concat([_add_symbol_indicators(group) for _, group in raw.groupby("symbol")], ignore_index=True).sort_values(["timestamp", "symbol"]).reset_index(drop=True))
    feature_data[FEATURE_COLUMNS] = feature_data[FEATURE_COLUMNS].replace([float("inf"), float("-inf")], pd.NA)
    summaries: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    oracle_rows: list[dict[str, Any]] = []
    for hour in HOURS:
        for exit_spec in EXITS:
            config = RetrainConfig(train_months=10, validation_months=3, holdout_months=3, horizon_minutes=exit_spec.horizon_minutes, target_gross_bps=exit_spec.target_gross_bps, stop_loss_gross_bps=exit_spec.stop_loss_gross_bps)
            data = pd.concat([_label_fixed_rows(group, config, hour) for _, group in feature_data.groupby("symbol")], ignore_index=True).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
            data = data.dropna(subset=FEATURE_COLUMNS + ["realized_label_net_bps"]).reset_index(drop=True)
            matrix, labels, timestamps, groups = _matrix(data, FEATURE_COLUMNS, symbols)
            timestamp_index = pd.DatetimeIndex(timestamps)
            train_mask = (timestamp_index >= train_start) & (timestamp_index < validation_start) & (timestamp_index + pd.Timedelta(minutes=config.horizon_minutes) < validation_start)
            validation_mask = (timestamp_index >= validation_start) & (timestamp_index < holdout_start) & (timestamp_index + pd.Timedelta(minutes=config.horizon_minutes) < holdout_start)
            final_train_mask = (timestamp_index >= train_start) & (timestamp_index < holdout_start) & (timestamp_index + pd.Timedelta(minutes=config.horizon_minutes) < holdout_start)
            holdout_mask = (timestamp_index >= holdout_start) & (timestamp_index < latest_end) & (timestamp_index + pd.Timedelta(minutes=config.horizon_minutes) < latest_end)
            oracle_predictions = _oracle_predictions(labels[holdout_mask], timestamps[holdout_mask], groups, symbols)
            oracle_result, _ = _simulate(oracle_predictions, raw, config, 31.0)
            oracle_rows.append({"hour_utc": hour, "exit": exit_spec.name, "holdout_oracle_31bps": oracle_result})
            for model_name in ("logistic", "hgb", "extra_trees"):
                model = _model(model_name, config.seed)
                model.fit(matrix.loc[train_mask], labels[train_mask])
                validation_predictions = _selected_predictions(model, matrix.loc[validation_mask], timestamps[validation_mask], groups, symbols)
                validation_result, validation_trades = _simulate(validation_predictions, raw, config, 31.0)
                final_model = _model(model_name, config.seed)
                final_model.fit(matrix.loc[final_train_mask], labels[final_train_mask])
                holdout_predictions = _selected_predictions(final_model, matrix.loc[holdout_mask], timestamps[holdout_mask], groups, symbols)
                holdout_costs: dict[str, Any] = {}
                holdout_trades: dict[str, pd.DataFrame] = {}
                for fee in (20.0, 31.0, 51.0):
                    holdout_costs[str(fee)], holdout_trades[str(fee)] = _simulate(holdout_predictions, raw, config, fee)
                item = {"hour_utc": hour, "exit": exit_spec.name, "model": model_name, "config": asdict(config), "validation_31bps": validation_result, "holdout_fee_stress": holdout_costs}
                summaries.append(item)
                key = (validation_result["return_bps"], validation_result["avg_net_bps"], validation_result["fills"])
                if selected is None or key > selected["key"]:
                    selected = {"key": key, "hour": hour, "exit": exit_spec.name, "model_name": model_name, "config": config, "model": final_model, "costs": holdout_costs, "trades": holdout_trades, "oracle": oracle_result}
                print(f"hour={hour:02d} exit={exit_spec.name} model={model_name} validation31={validation_result['return_bps']:.2f}bps holdout31={holdout_costs['31.0']['return_bps']:.2f}bps oracle31={oracle_result['return_bps']:.2f}bps", flush=True)
    if selected is None:
        raise RuntimeError("no ranker candidate completed")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "variant_summaries.json").write_text(json.dumps(summaries, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    (args.out / "oracle_ceiling.json").write_text(json.dumps(oracle_rows, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    for fee, trades in selected["trades"].items():
        trades.to_csv(args.out / f"holdout_trades_{int(float(fee))}bps.csv", index=False)
    joblib.dump(selected["model"], args.out / "model.joblib")
    summary = {"strategy": "all4one_1m_mandatory_daily_ranker", "status": "RESEARCH_ONLY_MANDATORY_ACTION", "research_action": "MANDATORY_ONE_TRADE_PER_UTC_DAY", "operational_action": "NO_TRADE", "trade_authorized": False, "selected_by": "best January-March validation return at 31 bps", "selected_hour_utc": selected["hour"], "selected_exit": selected["exit"], "selected_model": selected["model_name"], "selected_validation_score": selected["key"], "selected_holdout_fee_stress": selected["costs"], "selected_holdout_monthly_31bps": _monthly(selected["trades"]["31.0"]), "corresponding_noncausal_oracle_31bps": selected["oracle"], "candidate_count": len(summaries), "split": {"train_start": train_start.isoformat(), "validation_start": validation_start.isoformat(), "holdout_start": holdout_start.isoformat(), "holdout_end": latest_end.isoformat()}, "symbols": symbols, "limitations": ["Three-symbol local 1m archive universe.", "Every policy executes once per UTC day with no abstention.", "Oracle ceiling uses future outcomes and is diagnostic only.", "OHLCV touch fills omit spread, latency, slippage, queue priority, and partial fills.", "No result grants paper, testnet, mainnet, or broker authority."], "artifacts": {"variant_summaries": "variant_summaries.json", "oracle_ceiling": "oracle_ceiling.json"}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
