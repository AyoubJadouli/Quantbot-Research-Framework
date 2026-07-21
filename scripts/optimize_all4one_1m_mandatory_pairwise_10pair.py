#!/usr/bin/env python3
"""Pairwise ten-symbol ranker for mandatory-daily 1m research."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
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
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1500, random_state=seed))
    if name == "hgb":
        return HistGradientBoostingClassifier(max_iter=140, learning_rate=0.04, max_leaf_nodes=15, l2_regularization=10.0, random_state=seed)
    if name == "extra_trees":
        return ExtraTreesClassifier(n_estimators=400, max_depth=8, min_samples_leaf=20, max_features=0.7, random_state=seed, n_jobs=-1)
    raise ValueError(name)


def _pairwise_training(data: pd.DataFrame, symbols: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    rows: list[np.ndarray] = []
    targets: list[int] = []
    for _, group in data.groupby("timestamp", sort=True):
        ordered = group.set_index("symbol").reindex(symbols)
        if ordered[list(RANK_FEATURES) + ["realized_label_net_bps"]].isna().any().any():
            continue
        features = ordered[list(RANK_FEATURES)].to_numpy(dtype="float32")
        outcomes = ordered["realized_label_net_bps"].to_numpy(dtype="float64")
        for left in range(len(symbols)):
            for right in range(left + 1, len(symbols)):
                if outcomes[left] == outcomes[right]:
                    continue
                left_id = np.zeros(len(symbols), dtype="float32")
                right_id = np.zeros(len(symbols), dtype="float32")
                left_id[left] = 1.0
                right_id[right] = 1.0
                vector = np.concatenate([features[left] - features[right], left_id, right_id])
                target = int(outcomes[left] > outcomes[right])
                rows.extend([vector, np.concatenate([features[right] - features[left], right_id, left_id])])
                targets.extend([target, 1 - target])
    columns = [f"diff__{feature}" for feature in RANK_FEATURES] + [f"left__{symbol}" for symbol in symbols] + [f"right__{symbol}" for symbol in symbols]
    return pd.DataFrame(rows, columns=columns), np.asarray(targets, dtype=int)


def _choose(model, data: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    selected: list[pd.Series] = []
    all_vectors: list[np.ndarray] = []
    batches: list[tuple[pd.DataFrame, list[tuple[int, int]], int, int]] = []
    for _, group in data.groupby("timestamp", sort=True):
        ordered = group.set_index("symbol").reindex(symbols)
        if ordered[list(RANK_FEATURES)].isna().any().any():
            continue
        features = ordered[list(RANK_FEATURES)].to_numpy(dtype="float32")
        scores = np.zeros(len(symbols), dtype="float64")
        vectors: list[np.ndarray] = []
        pairs: list[tuple[int, int]] = []
        for left in range(len(symbols)):
            for right in range(left + 1, len(symbols)):
                left_id = np.zeros(len(symbols), dtype="float32")
                right_id = np.zeros(len(symbols), dtype="float32")
                left_id[left] = 1.0
                right_id[right] = 1.0
                vectors.append(np.concatenate([features[left] - features[right], left_id, right_id]))
                pairs.append((left, right))
        start = len(all_vectors)
        all_vectors.extend(vectors)
        batches.append((group, pairs, start, len(all_vectors)))
    if not all_vectors:
        return pd.DataFrame(columns=data.columns)
    feature_names = list(model.feature_names_in_)
    pair_frame = pd.DataFrame(np.asarray(all_vectors, dtype="float32"), columns=feature_names)
    all_probabilities = model.predict_proba(pair_frame)[:, 1]
    for group, pairs, start, end in batches:
        probabilities = all_probabilities[start:end]
        scores = np.zeros(len(symbols), dtype="float64")
        for probability, (left, right) in zip(probabilities, pairs, strict=True):
            scores[left] += float(probability)
            scores[right] += 1.0 - float(probability)
        chosen = int(np.argmax(scores))
        selected.append(group[group["symbol"] == symbols[chosen]].iloc[0])
    return pd.DataFrame(selected).reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Research-only ten-pair pairwise mandatory ranker.")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/overwiner-15m-1m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one-1m-mandatory-pairwise-10pair-20260709"))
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
    selected: dict[str, Any] | None = None
    for hour in HOURS:
        for exit_spec in EXITS:
            config = RetrainConfig(train_months=10, validation_months=3, holdout_months=3, horizon_minutes=240, target_gross_bps=exit_spec.target_gross_bps, stop_loss_gross_bps=exit_spec.stop_loss_gross_bps)
            labels = pd.concat([_label_fixed_rows(raw_by_symbol[symbol], config, hour) for symbol in symbols], ignore_index=True)
            labels = labels[["timestamp", "symbol", "entry_price", "label_end", "realized_label_net_bps", "label_valid"]]
            data = feature_data[feature_data["timestamp"].dt.hour == hour].merge(labels, on=["timestamp", "symbol"], how="inner", suffixes=("", "_label"))
            data = data[data["label_valid"]].dropna(subset=list(RANK_FEATURES) + ["realized_label_net_bps"]).reset_index(drop=True)
            train = data[(data["timestamp"] >= train_start) & (data["timestamp"] < validation_start) & (data["label_end"] < validation_start)]
            validation = data[(data["timestamp"] >= validation_start) & (data["timestamp"] < holdout_start) & (data["label_end"] < holdout_start)]
            final_train = data[(data["timestamp"] >= train_start) & (data["timestamp"] < holdout_start) & (data["label_end"] < holdout_start)]
            holdout = data[(data["timestamp"] >= holdout_start) & (data["timestamp"] < latest_end) & (data["label_end"] < latest_end)]
            train_matrix, train_targets = _pairwise_training(train, symbols)
            final_matrix, final_targets = _pairwise_training(final_train, symbols)
            for model_name in ("logistic", "hgb", "extra_trees"):
                model = _model(model_name, config.seed)
                model.fit(train_matrix, train_targets)
                validation_selected = _choose(model, validation, symbols)
                validation_result, _ = _summarize(validation_selected, 31.0)
                final_model = _model(model_name, config.seed)
                final_model.fit(final_matrix, final_targets)
                holdout_selected = _choose(final_model, holdout, symbols)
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
        raise RuntimeError("no pairwise candidate completed")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "variant_summaries.json").write_text(json.dumps(summaries, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    for fee, trades in selected["trades"].items():
        trades.to_csv(args.out / f"holdout_trades_{int(float(fee))}bps.csv", index=False)
    joblib.dump(selected["model"], args.out / "model.joblib")
    summary = {"strategy": "all4one_1m_mandatory_pairwise_10pair", "status": "RESEARCH_ONLY_MANDATORY_ACTION", "research_action": "MANDATORY_ONE_TRADE_PER_UTC_DAY", "operational_action": "NO_TRADE", "trade_authorized": False, "selected_by": "best January-March validation return at 31 bps", "selected_hour_utc": selected["hour"], "selected_exit": selected["exit"], "selected_model": selected["model_name"], "selected_validation_score": selected["key"], "selected_holdout_fee_stress": selected["costs"], "selected_holdout_monthly_31bps": _monthly(selected["trades"]["31.0"]), "candidate_count": len(summaries), "split": {"train_start": train_start.isoformat(), "validation_start": validation_start.isoformat(), "holdout_start": holdout_start.isoformat(), "holdout_end": latest_end.isoformat()}, "symbols": symbols, "limitations": ["Every policy executes once daily with no abstention.", "Corrected no-touch outcomes remain timeouts.", "OHLCV touch fills omit spread, latency, slippage, queue priority, and partial fills.", "No result grants paper, testnet, mainnet, or broker authority."], "artifacts": {"variant_summaries": "variant_summaries.json"}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
