#!/usr/bin/env python3
"""Short prospective July check for the frozen mandatory-daily ten-pair model."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import joblib
import pandas as pd

try:
    from scripts.optimize_all4one_1m_mandatory_daily import _label_fixed_rows
    from scripts.optimize_all4one_1m_mandatory_net_10pair import _model, _rank
    from scripts.optimize_all4one_1m_mandatory_online_selector import _monthly, _summarize
    from scripts.optimize_all4one_1m_mandatory_ranker_10pair import (
        RANK_FEATURES,
        SYMBOLS,
        _load_one,
    )
    from scripts.train_all4one_1m_retrained_walkforward import (
        RetrainConfig,
        _add_cross_pair_features,
        _add_symbol_indicators,
    )
except ModuleNotFoundError:  # pragma: no cover - direct invocation fallback
    from optimize_all4one_1m_mandatory_daily import _label_fixed_rows
    from optimize_all4one_1m_mandatory_net_10pair import _model, _rank
    from optimize_all4one_1m_mandatory_online_selector import _monthly, _summarize
    from optimize_all4one_1m_mandatory_ranker_10pair import RANK_FEATURES, SYMBOLS, _load_one
    from train_all4one_1m_retrained_walkforward import (
        RetrainConfig,
        _add_cross_pair_features,
        _add_symbol_indicators,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Research-only July prospective mandatory-daily check."
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/overwiner-15m-1m"))
    parser.add_argument(
        "--out", type=Path, default=Path("labs/results/all4one-1m-july-prospective-20260709")
    )
    parser.add_argument(
        "--test-start", default="2026-07-01", help="Inclusive UTC date for scoring."
    )
    parser.add_argument("--test-end", default="2026-07-08", help="Exclusive UTC date for scoring.")
    parser.add_argument(
        "--frozen-model",
        type=Path,
        default=None,
        help="Optional already-fitted model. When supplied, training is skipped.",
    )
    args = parser.parse_args()
    symbols = sorted(SYMBOLS)
    train_start = pd.Timestamp("2025-03-01", tz="UTC")
    freeze_time = pd.Timestamp("2026-07-01", tz="UTC")
    test_start = pd.Timestamp(args.test_start, tz="UTC")
    test_end = pd.Timestamp(args.test_end, tz="UTC")
    if test_start < freeze_time:
        raise SystemExit(
            f"test start must be on or after the frozen cutoff {freeze_time.isoformat()}"
        )
    if test_end <= test_start:
        raise SystemExit("test end must be after test start")
    raw_by_symbol: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        loaded_symbol, frame = _load_one(
            symbol, train_start - pd.Timedelta(days=2), test_end, args.cache_dir
        )
        raw_by_symbol[loaded_symbol] = frame
        print(f"loaded {loaded_symbol}: {len(frame):,} rows", flush=True)
    fixed_features: list[pd.DataFrame] = []
    for symbol in symbols:
        enriched = _add_symbol_indicators(raw_by_symbol[symbol])
        fixed_features.append(
            enriched[(enriched["timestamp"].dt.hour == 16) & (enriched["timestamp"].dt.minute == 0)]
        )
    feature_data = _add_cross_pair_features(
        pd.concat(fixed_features, ignore_index=True)
        .sort_values(["timestamp", "symbol"])
        .reset_index(drop=True)
    )
    for symbol in symbols:
        feature_data[f"symbol_{symbol}"] = (feature_data["symbol"] == symbol).astype("float32")
    features = [*RANK_FEATURES, *(f"symbol_{symbol}" for symbol in symbols)]
    feature_data[features] = feature_data[features].replace([float("inf"), float("-inf")], pd.NA)
    config = RetrainConfig(
        train_months=16,
        validation_months=0,
        holdout_months=0,
        horizon_minutes=240,
        target_gross_bps=100.0,
        stop_loss_gross_bps=150.0,
    )
    labels = pd.concat(
        [_label_fixed_rows(raw_by_symbol[symbol], config, 16) for symbol in symbols],
        ignore_index=True,
    )
    labels = labels[
        ["timestamp", "symbol", "entry_price", "label_end", "realized_label_net_bps", "label_valid"]
    ]
    data = feature_data.merge(
        labels, on=["timestamp", "symbol"], how="inner", suffixes=("", "_label")
    )
    data = (
        data[data["label_valid"]]
        .dropna(subset=features + ["realized_label_net_bps"])
        .reset_index(drop=True)
    )
    train = data[
        (data["timestamp"] >= train_start)
        & (data["timestamp"] < freeze_time)
        & (data["label_end"] < freeze_time)
    ]
    test = data[
        (data["timestamp"] >= test_start)
        & (data["timestamp"] < test_end)
        & (data["label_end"] < test_end)
    ]
    if args.frozen_model is None:
        model = _model("extra_trees", config.seed)
        model.fit(
            train[features].astype("float32"), train["realized_label_net_bps"].astype("float32")
        )
        model_source = "deterministic_refit_through_2026-06-30"
        source_model_sha256 = None
    else:
        if not args.frozen_model.is_file():
            raise SystemExit(f"frozen model does not exist: {args.frozen_model}")
        model = joblib.load(args.frozen_model)
        model_source = str(args.frozen_model)
        source_model_sha256 = sha256(args.frozen_model.read_bytes()).hexdigest()
    selected = _rank(model, test, features)
    fee_stress = {}
    trades_by_fee = {}
    for fee in (20.0, 31.0, 51.0):
        fee_stress[str(fee)], trades_by_fee[str(fee)] = _summarize(selected, fee)
    args.out.mkdir(parents=True, exist_ok=True)
    for fee, trades in trades_by_fee.items():
        trades.to_csv(args.out / f"trades_{int(float(fee))}bps.csv", index=False)
    joblib.dump(model, args.out / "model.joblib")
    test_days = int((test_end - test_start).days)
    summary = {
        "strategy": "all4one_1m_frozen_mandatory_net_10pair",
        "status": "RESEARCH_ONLY_PROSPECTIVE_CHECK",
        "research_action": "MANDATORY_ONE_TRADE_PER_UTC_DAY",
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "frozen_from": "January-March 2026 validation campaign",
        "decision_hour_utc": 16,
        "target_gross_bps": 100.0,
        "stop_loss_gross_bps": 150.0,
        "horizon_minutes": 240,
        "model": "ExtraTreesRegressor",
        "model_source": model_source,
        "source_model_sha256": source_model_sha256,
        "train_start": train_start.isoformat(),
        "train_end": freeze_time.isoformat(),
        "test_start": test_start.isoformat(),
        "test_end": test_end.isoformat(),
        "test_days": test_days,
        "fee_stress": fee_stress,
        "monthly_31bps": _monthly(trades_by_fee["31.0"]),
        "symbols": symbols,
        "limitations": [
            f"Only {test_days} UTC days; this cannot establish stable profitability.",
            "Every day executes one paper cycle with no abstention.",
            "OHLCV fills omit spread, latency, slippage, queue priority, and partial fills.",
            "No result grants paper, testnet, mainnet, or broker authority.",
        ],
        "artifacts": {"model": "model.joblib"},
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
