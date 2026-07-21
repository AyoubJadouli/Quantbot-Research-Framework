#!/usr/bin/env python3
"""Ten-pair fixed-time best-symbol ranker for mandatory daily research."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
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

from quantbot.data.public_archive import load_spot_klines

try:
    from scripts.optimize_all4one_1m_mandatory_daily import _label_fixed_rows
    from scripts.optimize_all4one_1m_mandatory_online_selector import _monthly, _summarize
    from scripts.train_all4one_1m_retrained_walkforward import RetrainConfig, _add_cross_pair_features, _add_symbol_indicators
except ModuleNotFoundError:  # pragma: no cover - direct script invocation fallback
    from optimize_all4one_1m_mandatory_daily import _label_fixed_rows
    from optimize_all4one_1m_mandatory_online_selector import _monthly, _summarize
    from train_all4one_1m_retrained_walkforward import RetrainConfig, _add_cross_pair_features, _add_symbol_indicators


SYMBOLS = ("ADAUSDT", "AVAXUSDT", "BNBUSDT", "BTCUSDT", "DOGEUSDT", "ETHUSDT", "SHIBUSDT", "SOLUSDT", "TRXUSDT", "XRPUSDT")
HOURS = (8, 12, 16)
RANK_FEATURES = (
    "ret_5m_bps", "ret_15m_bps", "ret_60m_bps", "ret_240m_bps", "ret_1440m_bps",
    "range_60m_bps", "atr_60_bps", "rsi_14", "rsi_60", "ema_gap_12_60_bps",
    "bollinger_z_60", "realized_vol_60_bps", "volume_z_60", "volume_z_240",
    "dist_low_240_bps", "position_240", "market_ret_60_bps", "market_ret_240_bps",
    "market_breadth_60", "ret_60_rank", "ret_240_rank", "volume_z_240_rank",
)


@dataclass(frozen=True)
class ExitSpec:
    name: str
    target_gross_bps: float
    stop_loss_gross_bps: float


EXITS = (ExitSpec("target100_stop150_h4", 100.0, 150.0), ExitSpec("target150_stop200_h4", 150.0, 200.0))


def _load_one(symbol: str, start: pd.Timestamp, end: pd.Timestamp, cache_dir: Path) -> tuple[str, pd.DataFrame]:
    result = load_spot_klines(symbol=symbol, interval="1m", start=start, end=end, cache_dir=cache_dir)
    if result.missing_days:
        raise RuntimeError(f"missing 1m days for {symbol}: {result.missing_days[:5]}")
    return symbol, result.candles[["timestamp", "symbol", "open", "high", "low", "close", "volume"]].copy()


def _model(name: str, seed: int):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=1500, class_weight="balanced", random_state=seed))
    if name == "hgb":
        return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.04, max_leaf_nodes=7, l2_regularization=15.0, random_state=seed)
    if name == "extra_trees":
        return ExtraTreesClassifier(n_estimators=400, max_depth=5, min_samples_leaf=8, max_features=0.5, class_weight="balanced", random_state=seed, n_jobs=-1)
    raise ValueError(name)


def _fit_model(model, name: str, matrix: pd.DataFrame, targets: np.ndarray):
    if name == "hgb":
        classes, counts = np.unique(targets, return_counts=True)
        class_weights = {int(label): len(targets) / (len(classes) * int(count)) for label, count in zip(classes, counts, strict=True)}
        sample_weight = np.asarray([class_weights[int(label)] for label in targets], dtype="float64")
        model.fit(matrix, targets, sample_weight=sample_weight)
    else:
        model.fit(matrix, targets)
    return model


def _matrix(data: pd.DataFrame, symbols: list[str]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[pd.Timestamp, pd.DataFrame]]:
    vectors: list[np.ndarray] = []
    labels: list[int] = []
    timestamps: list[pd.Timestamp] = []
    groups: dict[pd.Timestamp, pd.DataFrame] = {}
    for timestamp, group in data.groupby("timestamp", sort=True):
        ordered = group.set_index("symbol").reindex(symbols)
        if ordered[list(RANK_FEATURES) + ["realized_label_net_bps"]].isna().any().any():
            continue
        vectors.append(ordered[list(RANK_FEATURES)].to_numpy(dtype="float32").reshape(-1))
        labels.append(int(np.argmax(ordered["realized_label_net_bps"].to_numpy(dtype="float64"))))
        ts = pd.Timestamp(timestamp)
        timestamps.append(ts)
        groups[ts] = group.copy()
    columns = [f"{symbol}__{feature}" for symbol in symbols for feature in RANK_FEATURES]
    return pd.DataFrame(vectors, columns=columns), np.asarray(labels), np.asarray(timestamps, dtype=object), groups


def _choose(model, matrix: pd.DataFrame, timestamps: np.ndarray, groups: dict[pd.Timestamp, pd.DataFrame], symbols: list[str]) -> pd.DataFrame:
    classes = model.predict(matrix)
    rows: list[pd.Series] = []
    for timestamp, class_index in zip(timestamps, classes, strict=True):
        group = groups[pd.Timestamp(timestamp)]
        rows.append(group[group["symbol"] == symbols[int(class_index)]].iloc[0])
    return pd.DataFrame(rows).reset_index(drop=True)


def _oracle(labels: np.ndarray, timestamps: np.ndarray, groups: dict[pd.Timestamp, pd.DataFrame], symbols: list[str]) -> pd.DataFrame:
    rows: list[pd.Series] = []
    for timestamp, class_index in zip(timestamps, labels, strict=True):
        group = groups[pd.Timestamp(timestamp)]
        rows.append(group[group["symbol"] == symbols[int(class_index)]].iloc[0])
    return pd.DataFrame(rows).reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Research-only ten-pair mandatory daily ranker.")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/overwiner-15m-1m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one-1m-mandatory-ranker-10pair-20260709"))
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
    feature_data[list(RANK_FEATURES)] = feature_data[list(RANK_FEATURES)].replace([float("inf"), float("-inf")], pd.NA)
    summaries: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    for hour in HOURS:
        for exit_spec in EXITS:
            config = RetrainConfig(train_months=10, validation_months=3, holdout_months=3, horizon_minutes=240, target_gross_bps=exit_spec.target_gross_bps, stop_loss_gross_bps=exit_spec.stop_loss_gross_bps)
            labels = pd.concat([_label_fixed_rows(raw_by_symbol[symbol], config, hour) for symbol in symbols], ignore_index=True)
            labels = labels[["timestamp", "symbol", "entry_price", "label_end", "realized_label_net_bps", "label_valid"]]
            data = feature_data[(feature_data["timestamp"].dt.hour == hour)].merge(labels, on=["timestamp", "symbol"], how="inner", suffixes=("", "_label"))
            data = data[data["label_valid"]].dropna(subset=list(RANK_FEATURES) + ["realized_label_net_bps"]).reset_index(drop=True)
            matrix, targets, timestamps, groups = _matrix(data, symbols)
            timestamp_index = pd.DatetimeIndex(timestamps)
            train_mask = (timestamp_index >= train_start) & (timestamp_index < validation_start) & (timestamp_index + pd.Timedelta(hours=4) < validation_start)
            validation_mask = (timestamp_index >= validation_start) & (timestamp_index < holdout_start) & (timestamp_index + pd.Timedelta(hours=4) < holdout_start)
            final_train_mask = (timestamp_index >= train_start) & (timestamp_index < holdout_start) & (timestamp_index + pd.Timedelta(hours=4) < holdout_start)
            holdout_mask = (timestamp_index >= holdout_start) & (timestamp_index < latest_end) & (timestamp_index + pd.Timedelta(hours=4) < latest_end)
            oracle_selected = _oracle(targets[holdout_mask], timestamps[holdout_mask], groups, symbols)
            oracle_result, _ = _summarize(oracle_selected, 31.0)
            oracle_rows.append({"hour_utc": hour, "exit": exit_spec.name, "holdout_oracle_31bps": oracle_result})
            for model_name in ("logistic", "hgb", "extra_trees"):
                model = _model(model_name, config.seed)
                _fit_model(model, model_name, matrix.loc[train_mask], targets[train_mask])
                validation_selected = _choose(model, matrix.loc[validation_mask], timestamps[validation_mask], groups, symbols)
                validation_result, _ = _summarize(validation_selected, 31.0)
                final_model = _model(model_name, config.seed)
                _fit_model(final_model, model_name, matrix.loc[final_train_mask], targets[final_train_mask])
                holdout_selected = _choose(final_model, matrix.loc[holdout_mask], timestamps[holdout_mask], groups, symbols)
                holdout_costs: dict[str, Any] = {}
                holdout_trades: dict[str, pd.DataFrame] = {}
                for fee in (20.0, 31.0, 51.0):
                    holdout_costs[str(fee)], holdout_trades[str(fee)] = _summarize(holdout_selected, fee)
                item = {"hour_utc": hour, "exit": exit_spec.name, "model": model_name, "config": asdict(config), "validation_31bps": validation_result, "holdout_fee_stress": holdout_costs}
                summaries.append(item)
                key = (validation_result["return_bps"], validation_result["avg_net_bps"], validation_result["fills"])
                if selected is None or key > selected["key"]:
                    selected = {"key": key, "hour": hour, "exit": exit_spec.name, "model_name": model_name, "model": final_model, "costs": holdout_costs, "trades": holdout_trades, "oracle": oracle_result}
                print(f"hour={hour:02d} exit={exit_spec.name} model={model_name} validation31={validation_result['return_bps']:.2f}bps holdout31={holdout_costs['31.0']['return_bps']:.2f}bps oracle31={oracle_result['return_bps']:.2f}bps", flush=True)
    if selected is None:
        raise RuntimeError("no ten-pair ranker completed")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "variant_summaries.json").write_text(json.dumps(summaries, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    (args.out / "oracle_ceiling.json").write_text(json.dumps(oracle_rows, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    for fee, trades in selected["trades"].items():
        trades.to_csv(args.out / f"holdout_trades_{int(float(fee))}bps.csv", index=False)
    joblib.dump(selected["model"], args.out / "model.joblib")
    summary = {"strategy": "all4one_1m_mandatory_ranker_10pair", "status": "RESEARCH_ONLY_MANDATORY_ACTION", "research_action": "MANDATORY_ONE_TRADE_PER_UTC_DAY", "operational_action": "NO_TRADE", "trade_authorized": False, "class_balance": "inverse_frequency", "selected_by": "best January-March validation return at 31 bps", "selected_hour_utc": selected["hour"], "selected_exit": selected["exit"], "selected_model": selected["model_name"], "selected_validation_score": selected["key"], "selected_holdout_fee_stress": selected["costs"], "selected_holdout_monthly_31bps": _monthly(selected["trades"]["31.0"]), "corresponding_noncausal_oracle_31bps": selected["oracle"], "candidate_count": len(summaries), "split": {"train_start": train_start.isoformat(), "validation_start": validation_start.isoformat(), "holdout_start": holdout_start.isoformat(), "holdout_end": latest_end.isoformat()}, "symbols": symbols, "limitations": ["Oracle ceiling is future-aware and diagnostic only.", "Every policy executes once daily with no abstention.", "OHLCV touch fills omit spread, latency, slippage, queue priority, and partial fills.", "No result grants paper, testnet, mainnet, or broker authority."], "artifacts": {"variant_summaries": "variant_summaries.json", "oracle_ceiling": "oracle_ceiling.json"}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
