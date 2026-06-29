from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from quantbot.research.all4one import All4OneConfig, _add_symbol_features_and_labels, build_all4one_dataset
from quantbot.research.volume_perturbation import load_compact_candles

from test_all4one_dl_cascade import (
    _build_candle_lookup,
    _equal_weight_hold_bps,
    _simulate_trades,
    _summarize_trades,
)
from train_all4one_multipair_lstm_best_min import (
    One4AllMinMaxLstm,
    SequenceDataset,
    _cap_training_positions,
    _pair_blacklist_labels,
    _pair_max_labels,
    _predict,
    _safe_auc,
    _standardize,
    _symbol_labels,
    _train,
)


def _positions_for_window(
    dataset: pd.DataFrame,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    lookback_bars: int,
) -> np.ndarray:
    mask = (dataset["timestamp"] >= start) & (dataset["timestamp"] < end)
    positions = np.flatnonzero(mask.to_numpy())
    return positions[positions >= lookback_bars - 1]


def _loader(
    standardized: np.ndarray,
    buy: np.ndarray,
    symbol: np.ndarray,
    peak: np.ndarray,
    pair_max: np.ndarray,
    pair_blacklist: np.ndarray,
    positions: np.ndarray,
    *,
    lookback_bars: int,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        SequenceDataset(standardized, buy, symbol, peak, pair_max, pair_blacklist, positions, lookback_bars),
        batch_size=batch_size,
        shuffle=shuffle,
    )


def _pair_max_positive_weights(pair_max: np.ndarray, positions: np.ndarray) -> torch.Tensor:
    positives = np.maximum(pair_max[positions].sum(axis=0), 1.0)
    negatives = np.maximum(len(positions) - pair_max[positions].sum(axis=0), 1.0)
    return torch.tensor(negatives / positives, dtype=torch.float32)


def _pair_blacklist_positive_weights(pair_blacklist: np.ndarray, positions: np.ndarray) -> torch.Tensor:
    positives = np.maximum(pair_blacklist[positions].sum(axis=0), 1.0)
    negatives = np.maximum(len(positions) - pair_blacklist[positions].sum(axis=0), 1.0)
    return torch.tensor(negatives / positives, dtype=torch.float32)


def _train_window(
    model: One4AllMinMaxLstm,
    standardized: np.ndarray,
    buy: np.ndarray,
    symbol: np.ndarray,
    peak: np.ndarray,
    pair_max: np.ndarray,
    pair_blacklist: np.ndarray,
    positions: np.ndarray,
    *,
    lookback_bars: int,
    batch_size: int,
    max_sequences: int,
    min_positive_fraction: float,
    seed: int,
    epochs: int,
    learning_rate: float,
    buy_loss_multiplier: float,
    focal_gamma: float,
    symbol_loss_weight: float,
    peak_loss_weight: float,
    pair_max_loss_weight: float,
    blacklist_loss_weight: float,
    market_confidence_loss_weight: float,
) -> dict[str, Any]:
    selected = _cap_training_positions(
        positions,
        buy,
        max_sequences=max_sequences,
        min_positive_fraction=min_positive_fraction,
        seed=seed,
    )
    if len(selected) < 100:
        return {"train_rows": int(len(selected)), "skipped": True}
    positives = max(1.0, float(buy[selected].sum()))
    negatives = max(1.0, float(len(selected) - buy[selected].sum()))
    _train(
        model,
        _loader(
            standardized,
            buy,
            symbol,
            peak,
            pair_max,
            pair_blacklist,
            selected,
            lookback_bars=lookback_bars,
            batch_size=batch_size,
            shuffle=True,
        ),
        positive_weight=negatives / positives,
        pair_max_positive_weights=_pair_max_positive_weights(pair_max, selected),
        pair_blacklist_positive_weights=_pair_blacklist_positive_weights(pair_blacklist, selected),
        epochs=epochs,
        learning_rate=learning_rate,
        symbol_loss_weight=symbol_loss_weight,
        peak_loss_weight=peak_loss_weight,
        pair_max_loss_weight=pair_max_loss_weight,
        blacklist_loss_weight=blacklist_loss_weight,
        market_confidence_loss_weight=market_confidence_loss_weight,
        buy_loss_multiplier=buy_loss_multiplier,
        focal_gamma=focal_gamma,
    )
    return {
        "train_rows": int(len(selected)),
        "uncapped_train_rows": int(len(positions)),
        "train_positive_rate": float(buy[selected].mean()),
        "skipped": False,
    }


def _build_predictions(
    dataset: pd.DataFrame,
    validation_positions: np.ndarray,
    symbols: list[str],
    buy_probability: np.ndarray,
    symbol_prediction: np.ndarray,
    peak_prediction: np.ndarray,
    pair_max_probability: np.ndarray,
    pair_blacklist_probability: np.ndarray,
    market_confidence_probability: np.ndarray,
) -> pd.DataFrame:
    predictions = dataset.iloc[validation_positions][["timestamp", "buy_signal", "best_symbol", "best_future_peak_net_bps"]].copy()
    predictions["buy_probability"] = buy_probability
    predictions["is_min_probability"] = buy_probability
    predictions["market_confidence"] = market_confidence_probability
    predictions["predicted_symbol"] = [symbols[int(idx)] for idx in symbol_prediction]
    predictions["pair2buy"] = predictions["predicted_symbol"]
    predictions["predicted_peak_net_bps"] = peak_prediction
    predictions["predicted_pair_max_probability"] = pair_max_probability[
        np.arange(len(pair_max_probability)),
        symbol_prediction.astype(int),
    ]
    predictions["predicted_pair_blacklist_probability"] = pair_blacklist_probability[
        np.arange(len(pair_blacklist_probability)),
        symbol_prediction.astype(int),
    ]
    for idx in range(len(symbols)):
        predictions[f"is_blacklisted_pair{idx + 1}_probability"] = pair_blacklist_probability[:, idx]
    return predictions


def _actual_rows(long_features: pd.DataFrame, config: All4OneConfig) -> pd.DataFrame:
    actual = long_features[
        [
            "timestamp",
            "symbol",
            "future_peak_net_bps",
            "future_trough_gross_bps",
            "dip_candidate",
        ]
    ].copy()
    actual["high_mfe"] = (actual["future_peak_net_bps"] >= config.min_future_net_bps).astype(int)
    actual["stop_hit_risk"] = (actual["future_trough_gross_bps"] <= -config.stop_loss_bps).astype(int)
    actual["target_before_stop"] = (
        actual["dip_candidate"].astype(bool)
        & (actual["future_peak_net_bps"] >= config.min_future_net_bps)
        & (actual["future_trough_gross_bps"] >= -config.max_success_drawdown_bps)
    ).astype(int)
    return actual


def _accepted_candidates(
    predictions: pd.DataFrame,
    actual: pd.DataFrame,
    *,
    is_min_threshold: float,
    market_confidence_threshold: float,
    predicted_pair_max_threshold: float,
    max_pair_blacklist_probability: float,
    min_predicted_net_bps: float,
) -> pd.DataFrame:
    pred = predictions.copy()
    pred["timestamp"] = pd.to_datetime(pred["timestamp"], utc=True)
    actual = actual.copy()
    actual["timestamp"] = pd.to_datetime(actual["timestamp"], utc=True)
    merged = pred.merge(
        actual,
        left_on=["timestamp", "predicted_symbol"],
        right_on=["timestamp", "symbol"],
        how="inner",
        suffixes=("", "_actual"),
    )
    accepted = merged[
        (merged["is_min_probability"] >= is_min_threshold)
        & (merged["market_confidence"] >= market_confidence_threshold)
        & (merged["predicted_pair_max_probability"] >= predicted_pair_max_threshold)
        & (merged["predicted_pair_blacklist_probability"] <= max_pair_blacklist_probability)
        & (merged["predicted_peak_net_bps"] >= min_predicted_net_bps)
    ].copy()
    accepted["high_mfe_probability"] = accepted["predicted_pair_max_probability"]
    accepted["stop_hit_risk_probability"] = 1.0 - accepted["market_confidence"]
    return accepted.sort_values("timestamp").reset_index(drop=True)


def _fold_edges(end: pd.Timestamp, validation_days: int, step_days: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    start = end - pd.Timedelta(days=validation_days)
    edges = []
    current = start
    while current < end:
        nxt = min(current + pd.Timedelta(days=step_days), end)
        edges.append((current, nxt))
        current = nxt
    return edges


def main() -> None:
    parser = argparse.ArgumentParser(description="One4All staged continuous retraining and 15-day walk-forward backtest.")
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_5y_top_halal_volume_5m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/one4all_staged_continuous"))
    parser.add_argument("--validation-days", type=int, default=90)
    parser.add_argument("--step-days", type=int, default=15)
    parser.add_argument("--pretrain-end-years-ago", type=float, default=2.0)
    parser.add_argument("--recent-finetune-years", type=float, default=1.0)
    parser.add_argument("--rolling-train-days", type=int, default=90)
    parser.add_argument("--lookback-bars", type=int, default=72)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--lstm-layers", type=int, default=2)
    parser.add_argument("--ffn-width", type=int, default=128)
    parser.add_argument("--ffn-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--pretrain-epochs", type=int, default=8)
    parser.add_argument("--finetune-epochs", type=int, default=3)
    parser.add_argument("--rolling-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--finetune-learning-rate", type=float, default=0.00025)
    parser.add_argument("--rolling-learning-rate", type=float, default=0.0002)
    parser.add_argument("--max-train-sequences", type=int, default=20000)
    parser.add_argument("--min-positive-fraction", type=float, default=0.50)
    parser.add_argument("--buy-loss-multiplier", type=float, default=2.5)
    parser.add_argument("--focal-gamma", type=float, default=1.5)
    parser.add_argument("--symbol-loss-weight", type=float, default=0.45)
    parser.add_argument("--peak-loss-weight", type=float, default=0.10)
    parser.add_argument("--pair-max-loss-weight", type=float, default=0.60)
    parser.add_argument("--blacklist-loss-weight", type=float, default=0.35)
    parser.add_argument("--market-confidence-loss-weight", type=float, default=0.20)
    parser.add_argument("--is-min-threshold", type=float, default=0.85)
    parser.add_argument("--market-confidence-threshold", type=float, default=0.85)
    parser.add_argument("--predicted-pair-max-threshold", type=float, default=0.95)
    parser.add_argument("--max-pair-blacklist-probability", type=float, default=0.60)
    parser.add_argument("--min-predicted-net-bps", type=float, default=100.0)
    parser.add_argument("--max-trades-per-day", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260626)
    parser.add_argument("--skip-model-save", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    config = replace(
        All4OneConfig(),
        min_buy_after_trough_bars=0,
        max_buy_after_trough_bars=1,
        min_future_net_bps=40.0,
        max_success_drawdown_bps=220.0,
        max_dip_distance_bps=30.0,
        stop_loss_bps=260.0,
        min_exit_net_bps=args.min_predicted_net_bps,
        max_target_net_bps=260.0,
        max_trades_per_day=args.max_trades_per_day,
    )
    candles = load_compact_candles(args.candle_dir, interval="5m")
    symbols = sorted(candles["symbol"].unique().tolist())
    end = pd.Timestamp(candles["timestamp"].max()).tz_convert("UTC")
    fold_ranges = _fold_edges(end, args.validation_days, args.step_days)
    first_validation_start = fold_ranges[0][0]
    pretrain_end = end - pd.Timedelta(days=365.25 * args.pretrain_end_years_ago)
    recent_finetune_start = first_validation_start - pd.Timedelta(days=365.25 * args.recent_finetune_years)
    warmup_start = min(candles["timestamp"].min(), recent_finetune_start - pd.Timedelta(days=7))
    candles = candles[(candles["timestamp"] >= warmup_start) & (candles["timestamp"] <= end)].copy()
    dataset, long_features, feature_columns = build_all4one_dataset(candles, config, symbols=symbols)
    dataset = dataset.sort_values("timestamp").reset_index(drop=True)
    feature_matrix = dataset[feature_columns].astype(np.float32).to_numpy()
    buy = dataset["buy_signal"].astype(float).to_numpy(np.float32)
    symbol = _symbol_labels(dataset, symbols)
    peak = dataset["best_future_peak_net_bps"].astype(float).to_numpy(np.float32)
    pair_max = _pair_max_labels(
        long_features,
        dataset,
        symbols,
        config.min_future_net_bps,
        config.max_success_drawdown_bps,
    )
    pair_blacklist, blacklist_case_counts = _pair_blacklist_labels(long_features, dataset, symbols, config)

    pretrain_positions = _positions_for_window(
        dataset,
        start=pd.Timestamp(candles["timestamp"].min()).tz_convert("UTC"),
        end=pretrain_end,
        lookback_bars=args.lookback_bars,
    )
    if len(pretrain_positions) < 100:
        raise SystemExit("not enough pretrain rows")
    pretrain_selected = _cap_training_positions(
        pretrain_positions,
        buy,
        max_sequences=args.max_train_sequences,
        min_positive_fraction=args.min_positive_fraction,
        seed=args.seed,
    )
    standardized, scaler = _standardize(feature_matrix[pretrain_selected], feature_matrix)
    model = One4AllMinMaxLstm(
        standardized.shape[1],
        len(symbols),
        hidden_size=args.hidden_size,
        lstm_layers=args.lstm_layers,
        ffn_width=args.ffn_width,
        ffn_layers=args.ffn_layers,
        dropout=args.dropout,
    )

    pretrain_metrics = _train_window(
        model,
        standardized,
        buy,
        symbol,
        peak,
        pair_max,
        pair_blacklist,
        pretrain_positions,
        lookback_bars=args.lookback_bars,
        batch_size=args.batch_size,
        max_sequences=args.max_train_sequences,
        min_positive_fraction=args.min_positive_fraction,
        seed=args.seed,
        epochs=args.pretrain_epochs,
        learning_rate=args.learning_rate,
        buy_loss_multiplier=args.buy_loss_multiplier,
        focal_gamma=args.focal_gamma,
        symbol_loss_weight=args.symbol_loss_weight,
        peak_loss_weight=args.peak_loss_weight,
        pair_max_loss_weight=args.pair_max_loss_weight,
        blacklist_loss_weight=args.blacklist_loss_weight,
        market_confidence_loss_weight=args.market_confidence_loss_weight,
    )
    recent_positions = _positions_for_window(
        dataset,
        start=recent_finetune_start,
        end=first_validation_start,
        lookback_bars=args.lookback_bars,
    )
    recent_metrics = _train_window(
        model,
        standardized,
        buy,
        symbol,
        peak,
        pair_max,
        pair_blacklist,
        recent_positions,
        lookback_bars=args.lookback_bars,
        batch_size=args.batch_size,
        max_sequences=args.max_train_sequences,
        min_positive_fraction=args.min_positive_fraction,
        seed=args.seed + 1,
        epochs=args.finetune_epochs,
        learning_rate=args.finetune_learning_rate,
        buy_loss_multiplier=args.buy_loss_multiplier,
        focal_gamma=args.focal_gamma,
        symbol_loss_weight=args.symbol_loss_weight,
        peak_loss_weight=args.peak_loss_weight,
        pair_max_loss_weight=args.pair_max_loss_weight,
        blacklist_loss_weight=args.blacklist_loss_weight,
        market_confidence_loss_weight=args.market_confidence_loss_weight,
    )

    featured_candles = pd.concat(
        [_add_symbol_features_and_labels(frame, config) for _, frame in candles.groupby("symbol", sort=False)],
        ignore_index=True,
    )
    lookup, index_lookup = _build_candle_lookup(featured_candles)
    actual = _actual_rows(long_features, config)
    args.out.mkdir(parents=True, exist_ok=True)
    fold_rows: list[dict[str, Any]] = []
    all_trades: list[pd.DataFrame] = []
    for fold_idx, (validation_start, validation_end) in enumerate(fold_ranges, start=1):
        rolling_start = validation_start - pd.Timedelta(days=args.rolling_train_days)
        rolling_positions = _positions_for_window(
            dataset,
            start=rolling_start,
            end=validation_start,
            lookback_bars=args.lookback_bars,
        )
        rolling_metrics = _train_window(
            model,
            standardized,
            buy,
            symbol,
            peak,
            pair_max,
            pair_blacklist,
            rolling_positions,
            lookback_bars=args.lookback_bars,
            batch_size=args.batch_size,
            max_sequences=args.max_train_sequences,
            min_positive_fraction=args.min_positive_fraction,
            seed=args.seed + 100 + fold_idx,
            epochs=args.rolling_epochs,
            learning_rate=args.rolling_learning_rate,
            buy_loss_multiplier=args.buy_loss_multiplier,
            focal_gamma=args.focal_gamma,
            symbol_loss_weight=args.symbol_loss_weight,
            peak_loss_weight=args.peak_loss_weight,
            pair_max_loss_weight=args.pair_max_loss_weight,
            blacklist_loss_weight=args.blacklist_loss_weight,
            market_confidence_loss_weight=args.market_confidence_loss_weight,
        )
        validation_positions = _positions_for_window(
            dataset,
            start=validation_start,
            end=validation_end,
            lookback_bars=args.lookback_bars,
        )
        validation_loader = _loader(
            standardized,
            buy,
            symbol,
            peak,
            pair_max,
            pair_blacklist,
            validation_positions,
            lookback_bars=args.lookback_bars,
            batch_size=args.batch_size,
            shuffle=False,
        )
        (
            buy_probability,
            symbol_prediction,
            peak_prediction,
            pair_max_probability,
            pair_blacklist_probability,
            market_confidence_probability,
            buy_label,
            symbol_label,
        ) = _predict(model, validation_loader)
        predictions = _build_predictions(
            dataset,
            validation_positions,
            symbols,
            buy_probability,
            symbol_prediction,
            peak_prediction,
            pair_max_probability,
            pair_blacklist_probability,
            market_confidence_probability,
        )
        accepted = _accepted_candidates(
            predictions,
            actual,
            is_min_threshold=args.is_min_threshold,
            market_confidence_threshold=args.market_confidence_threshold,
            predicted_pair_max_threshold=args.predicted_pair_max_threshold,
            max_pair_blacklist_probability=args.max_pair_blacklist_probability,
            min_predicted_net_bps=args.min_predicted_net_bps,
        )
        trades = _simulate_trades(
            accepted,
            lookup,
            index_lookup,
            config,
            min_predicted_net_bps=args.min_predicted_net_bps,
            dynamic_stop_mode="off",
            min_dynamic_stop_bps=120.0,
            max_dynamic_stop_probability=0.70,
            no_move_exit_bars=0,
            no_move_min_net_bps=0.0,
            profit_protect_bars=0,
            profit_protect_min_net_bps=0.0,
            profit_protect_floor_net_bps=0.0,
        )
        if not trades.empty:
            trades = trades.copy()
            trades["fold"] = fold_idx
            all_trades.append(trades)
        fold_dir = args.out / f"fold_{fold_idx:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(fold_dir / "validation_predictions.csv", index=False)
        accepted.to_csv(fold_dir / "accepted_candidates.csv", index=False)
        trades.to_csv(fold_dir / "trades.csv", index=False)
        hold_bps = _equal_weight_hold_bps(featured_candles, validation_start, validation_end)
        trade_summary = _summarize_trades(trades, config)
        selected_true = (buy_probability >= args.is_min_threshold) & (buy_label > 0.5)
        row = {
            "fold": fold_idx,
            "validation_start": validation_start.isoformat(),
            "validation_end": validation_end.isoformat(),
            "rolling_train_start": rolling_start.isoformat(),
            "rolling_train_end": validation_start.isoformat(),
            "validation_rows": int(len(validation_positions)),
            "candidate_rows": int(len(accepted)),
            "label_win_precision": float(accepted["buy_signal"].mean()) if len(accepted) else 0.0,
            "buy_auc": _safe_auc(buy_label.astype(int), buy_probability),
            "market_confidence_auc": _safe_auc(buy_label.astype(int), market_confidence_probability),
            "symbol_accuracy_on_selected_true_buys": float(
                (symbol_prediction[selected_true] == symbol_label[selected_true]).mean()
            )
            if bool(selected_true.any())
            else 0.0,
            "equal_weight_hold_bps": hold_bps,
            "return_vs_equal_weight_hold_bps": float(trade_summary["return_bps"] - hold_bps),
            **{f"rolling_{key}": value for key, value in rolling_metrics.items()},
            **trade_summary,
        }
        fold_rows.append(row)
        (fold_dir / "summary.json").write_text(json.dumps(row, indent=2, sort_keys=True, default=str), encoding="utf-8")
        print(json.dumps({"event": "fold_complete", **row}, sort_keys=True, default=str), flush=True)

    folds = pd.DataFrame(fold_rows)
    trades_all = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    folds.to_csv(args.out / "fold_results.csv", index=False)
    trades_all.to_csv(args.out / "all_trades.csv", index=False)
    total_return_bps = float((trades_all["net_bps"] / 10000.0 + 1.0).prod() * 10000.0 - 10000.0) if not trades_all.empty else 0.0
    summary = {
        "strategy": "one4all_staged_continuous_retraining",
        "status": "research_only_paper_backtest",
        "training_method": {
            "pretrain": "Train on the full old-history block ending two years before the latest candle.",
            "recent_finetune": "Continue training on the last one year before the rolling validation window starts.",
            "rolling_update": "Before each 15-day validation block, continue training on the previous rolling 3 months only.",
            "validation": "Backtest the next unseen 15-day block, then roll forward and repeat.",
        },
        "config": {
            **asdict(config),
            "validation_days": args.validation_days,
            "step_days": args.step_days,
            "rolling_train_days": args.rolling_train_days,
            "thresholds": {
                "is_min": args.is_min_threshold,
                "market_confidence": args.market_confidence_threshold,
                "predicted_pair_max": args.predicted_pair_max_threshold,
                "max_pair_blacklist_probability": args.max_pair_blacklist_probability,
            },
            "model": {
                "lookback_bars": args.lookback_bars,
                "hidden_size": args.hidden_size,
                "lstm_layers": args.lstm_layers,
                "ffn_width": args.ffn_width,
                "ffn_layers": args.ffn_layers,
                "dropout": args.dropout,
                "pretrain_epochs": args.pretrain_epochs,
                "finetune_epochs": args.finetune_epochs,
                "rolling_epochs": args.rolling_epochs,
                "pair_max_loss_weight": args.pair_max_loss_weight,
                "blacklist_loss_weight": args.blacklist_loss_weight,
                "market_confidence_loss_weight": args.market_confidence_loss_weight,
            },
        },
        "blacklist_labels": blacklist_case_counts,
        "symbols": symbols,
        "pretrain": pretrain_metrics,
        "recent_finetune": recent_metrics,
        "aggregate": {
            "folds": int(len(folds)),
            "fills": int(len(trades_all)),
            "wins": int((trades_all["net_bps"] > 0.0).sum()) if not trades_all.empty else 0,
            "losses": int((trades_all["net_bps"] <= 0.0).sum()) if not trades_all.empty else 0,
            "win_rate": float((trades_all["net_bps"] > 0.0).mean()) if not trades_all.empty else 0.0,
            "return_bps_compounded_trade_path": total_return_bps,
            "sum_fold_return_bps": float(folds["return_bps"].sum()) if len(folds) else 0.0,
            "sum_hold_bps": float(folds["equal_weight_hold_bps"].sum()) if len(folds) else 0.0,
            "sum_return_vs_hold_bps": float(folds["return_vs_equal_weight_hold_bps"].sum()) if len(folds) else 0.0,
            "positive_return_folds": int((folds["return_bps"] > 0.0).sum()) if len(folds) else 0,
            "positive_vs_hold_folds": int((folds["return_vs_equal_weight_hold_bps"] > 0.0).sum()) if len(folds) else 0,
            "realized_loss_bps": float(-trades_all.loc[trades_all["net_bps"] < 0.0, "net_bps"].sum())
            if not trades_all.empty
            else 0.0,
            "stop_loss_count": int((trades_all["exit_reason"] == "stop_loss").sum()) if not trades_all.empty else 0,
        },
        "artifacts": {
            "fold_results_csv": str(args.out / "fold_results.csv"),
            "all_trades_csv": str(args.out / "all_trades.csv"),
        },
        "note": "Research-only staged continuous retraining; emits no broker-native orders.",
    }
    if not args.skip_model_save:
        torch.save(model.state_dict(), args.out / "one4all_staged_continuous.pt")
        (args.out / "scaler.json").write_text(json.dumps(scaler, indent=2), encoding="utf-8")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"aggregate": summary["aggregate"], "summary": str(args.out / "summary.json")}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
