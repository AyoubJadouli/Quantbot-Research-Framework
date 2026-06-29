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

from evaluate_one4all_blacklist_predictions import _accepted, _actual_rows, _prepare_candidates, _values
from test_all4one_dl_cascade import _build_candle_lookup, _equal_weight_hold_bps, _simulate_trades, _summarize_trades
from train_all4one_multipair_lstm_best_min import (
    One4AllMinMaxLstm,
    SequenceDataset,
    _cap_training_positions,
    _mean_pair_auc,
    _pair_blacklist_labels,
    _pair_max_labels,
    _predict,
    _safe_auc,
    _standardize,
    _symbol_labels,
    _train,
)


def _fold_edges(end: pd.Timestamp, validation_days: int, step_days: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    start = end - pd.Timedelta(days=validation_days)
    edges: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    current = start
    while current < end:
        nxt = min(current + pd.Timedelta(days=step_days), end)
        edges.append((current, nxt))
        current = nxt
    return edges


def _positions(dataset: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, lookback_bars: int) -> np.ndarray:
    mask = (dataset["timestamp"] >= start) & (dataset["timestamp"] < end)
    positions = np.flatnonzero(mask.to_numpy())
    return positions[positions >= lookback_bars - 1]


def _pair_positive_weights(labels: np.ndarray, positions: np.ndarray) -> torch.Tensor:
    positives = np.maximum(labels[positions].sum(axis=0), 1.0)
    negatives = np.maximum(len(positions) - labels[positions].sum(axis=0), 1.0)
    return torch.tensor(negatives / positives, dtype=torch.float32)


def _prediction_frame(
    dataset: pd.DataFrame,
    positions: np.ndarray,
    symbols: list[str],
    buy_probability: np.ndarray,
    symbol_prediction: np.ndarray,
    peak_prediction: np.ndarray,
    pair_max_probability: np.ndarray,
    pair_blacklist_probability: np.ndarray,
    market_confidence_probability: np.ndarray,
) -> pd.DataFrame:
    predictions = dataset.iloc[positions][["timestamp", "buy_signal", "best_symbol", "best_future_peak_net_bps"]].copy()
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
    for idx, symbol in enumerate(symbols):
        predictions[f"is_max_{symbol}_probability"] = pair_max_probability[:, idx]
        predictions[f"is_blacklisted_{symbol}_probability"] = pair_blacklist_probability[:, idx]
    return predictions


def _score_profile(
    trades: pd.DataFrame,
    config: All4OneConfig,
    *,
    min_fills: int,
) -> float:
    summary = _summarize_trades(trades, config)
    if summary["fills"] < min_fills:
        return float("-inf")
    return (
        float(summary["return_bps"])
        - 0.30 * float(summary["realized_loss_bps"])
        - 100.0 * float(summary["stop_loss_count"])
        + 80.0 * float(summary["win_rate"])
    )


def _select_thresholds(
    calibration_candidates: pd.DataFrame,
    lookup: dict[str, pd.DataFrame],
    index_lookup: dict[str, dict[pd.Timestamp, int]],
    config: All4OneConfig,
    *,
    is_min_thresholds: list[float],
    market_thresholds: list[float],
    pair_max_thresholds: list[float],
    blacklist_thresholds: list[float],
    min_predicted_values: list[float],
    min_calibration_fills: int,
) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    for is_min_threshold in is_min_thresholds:
        for market_threshold in market_thresholds:
            for pair_max_threshold in pair_max_thresholds:
                for blacklist_threshold in blacklist_thresholds:
                    for min_predicted_net_bps in min_predicted_values:
                        accepted = _accepted(
                            calibration_candidates,
                            is_min_threshold=is_min_threshold,
                            market_confidence_threshold=market_threshold,
                            pair_max_threshold=pair_max_threshold,
                            blacklist_threshold=blacklist_threshold,
                            min_predicted_net_bps=min_predicted_net_bps,
                            exclude_symbols=set(),
                        )
                        trades = _simulate_trades(
                            accepted,
                            lookup,
                            index_lookup,
                            config,
                            min_predicted_net_bps=min_predicted_net_bps,
                            dynamic_stop_mode="off",
                            min_dynamic_stop_bps=120.0,
                            max_dynamic_stop_probability=0.70,
                            no_move_exit_bars=0,
                            no_move_min_net_bps=0.0,
                            profit_protect_bars=0,
                            profit_protect_min_net_bps=0.0,
                            profit_protect_floor_net_bps=0.0,
                        )
                        score = _score_profile(trades, config, min_fills=min_calibration_fills)
                        if best is None or score > best["score"]:
                            best = {
                                "score": score,
                                "is_min_threshold": is_min_threshold,
                                "market_confidence_threshold": market_threshold,
                                "predicted_pair_max_threshold": pair_max_threshold,
                                "max_pair_blacklist_probability": blacklist_threshold,
                                "min_predicted_net_bps": min_predicted_net_bps,
                                "calibration": _summarize_trades(trades, config),
                            }
    return best


def _train_and_predict_fold(
    candles: pd.DataFrame,
    symbols: list[str],
    config: All4OneConfig,
    *,
    train_months: float,
    calibration_start: pd.Timestamp,
    validation_start: pd.Timestamp,
    validation_end: pd.Timestamp,
    args: argparse.Namespace,
    seed: int,
) -> dict[str, Any]:
    train_start = calibration_start - pd.Timedelta(days=30.4375 * train_months)
    warmup = pd.Timedelta(hours=config.dip_lookback_hours + 24)
    lookahead = pd.Timedelta(hours=config.peak_window_hours + 2)
    frame = candles[
        (candles["timestamp"] >= train_start - warmup)
        & (candles["timestamp"] <= validation_end + lookahead)
    ].copy()
    dataset, long_features, feature_columns = build_all4one_dataset(frame, config, symbols=symbols)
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
    train_positions = _positions(dataset, train_start, calibration_start, args.lookback_bars)
    calibration_positions = _positions(dataset, calibration_start, validation_start, args.lookback_bars)
    validation_positions = _positions(dataset, validation_start, validation_end, args.lookback_bars)
    if len(train_positions) < args.min_train_rows or len(calibration_positions) < 100 or len(validation_positions) < 100:
        return {
            "skipped": True,
            "reason": "not_enough_rows",
            "train_rows": int(len(train_positions)),
            "calibration_rows": int(len(calibration_positions)),
            "validation_rows": int(len(validation_positions)),
        }
    selected_train_positions = _cap_training_positions(
        train_positions,
        buy,
        max_sequences=args.max_train_sequences,
        min_positive_fraction=args.min_positive_fraction,
        seed=seed,
    )
    standardized, _ = _standardize(feature_matrix[selected_train_positions], feature_matrix)
    train_dataset = SequenceDataset(
        standardized,
        buy,
        symbol,
        peak,
        pair_max,
        pair_blacklist,
        selected_train_positions,
        args.lookback_bars,
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    positives = max(1.0, float(buy[selected_train_positions].sum()))
    negatives = max(1.0, float(len(selected_train_positions) - buy[selected_train_positions].sum()))
    model = One4AllMinMaxLstm(
        standardized.shape[1],
        len(symbols),
        hidden_size=args.hidden_size,
        lstm_layers=args.lstm_layers,
        ffn_width=args.ffn_width,
        ffn_layers=args.ffn_layers,
        dropout=args.dropout,
    )
    _train(
        model,
        train_loader,
        positive_weight=negatives / positives,
        pair_max_positive_weights=_pair_positive_weights(pair_max, selected_train_positions),
        pair_blacklist_positive_weights=_pair_positive_weights(pair_blacklist, selected_train_positions),
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        symbol_loss_weight=args.symbol_loss_weight,
        peak_loss_weight=args.peak_loss_weight,
        pair_max_loss_weight=args.pair_max_loss_weight,
        blacklist_loss_weight=args.blacklist_loss_weight,
        market_confidence_loss_weight=args.market_confidence_loss_weight,
        buy_loss_multiplier=args.buy_loss_multiplier,
        focal_gamma=args.focal_gamma,
    )
    def predict_positions(positions: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        loader = DataLoader(
            SequenceDataset(standardized, buy, symbol, peak, pair_max, pair_blacklist, positions, args.lookback_bars),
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
            _,
        ) = _predict(model, loader)
        predictions = _prediction_frame(
            dataset,
            positions,
            symbols,
            buy_probability,
            symbol_prediction,
            peak_prediction,
            pair_max_probability,
            pair_blacklist_probability,
            market_confidence_probability,
        )
        return predictions, buy_label, buy_probability, pair_max_probability, pair_blacklist_probability

    calibration_predictions, calibration_buy_label, calibration_buy_probability, _, _ = predict_positions(
        calibration_positions
    )
    validation_predictions, validation_buy_label, validation_buy_probability, validation_pair_max, validation_blacklist = (
        predict_positions(validation_positions)
    )
    actual = _actual_rows(long_features, config)
    calibration_candidates = _prepare_candidates(calibration_predictions, actual, symbols)
    validation_candidates = _prepare_candidates(validation_predictions, actual, symbols)
    featured_candles = pd.concat(
        [_add_symbol_features_and_labels(group, config) for _, group in frame.groupby("symbol", sort=False)],
        ignore_index=True,
    )
    lookup, index_lookup = _build_candle_lookup(featured_candles)
    selected_thresholds = _select_thresholds(
        calibration_candidates,
        lookup,
        index_lookup,
        config,
        is_min_thresholds=_values(args.is_min_thresholds),
        market_thresholds=_values(args.market_confidence_thresholds),
        pair_max_thresholds=_values(args.pair_max_thresholds),
        blacklist_thresholds=_values(args.blacklist_thresholds),
        min_predicted_values=_values(args.min_predicted_net_bps_values),
        min_calibration_fills=args.min_calibration_fills,
    )
    if selected_thresholds is None or selected_thresholds["score"] == float("-inf"):
        return {
            "skipped": True,
            "reason": "no_calibration_profile",
            "train_rows": int(len(selected_train_positions)),
            "calibration_rows": int(len(calibration_positions)),
            "validation_rows": int(len(validation_positions)),
        }
    accepted = _accepted(
        validation_candidates,
        is_min_threshold=selected_thresholds["is_min_threshold"],
        market_confidence_threshold=selected_thresholds["market_confidence_threshold"],
        pair_max_threshold=selected_thresholds["predicted_pair_max_threshold"],
        blacklist_threshold=selected_thresholds["max_pair_blacklist_probability"],
        min_predicted_net_bps=selected_thresholds["min_predicted_net_bps"],
        exclude_symbols=set(),
    )
    trades = _simulate_trades(
        accepted,
        lookup,
        index_lookup,
        config,
        min_predicted_net_bps=selected_thresholds["min_predicted_net_bps"],
        dynamic_stop_mode="off",
        min_dynamic_stop_bps=120.0,
        max_dynamic_stop_probability=0.70,
        no_move_exit_bars=0,
        no_move_min_net_bps=0.0,
        profit_protect_bars=0,
        profit_protect_min_net_bps=0.0,
        profit_protect_floor_net_bps=0.0,
    )
    hold_bps = _equal_weight_hold_bps(featured_candles, validation_start, validation_end)
    trade_summary = _summarize_trades(trades, config)
    return {
        "skipped": False,
        "train_start": train_start.isoformat(),
        "train_end": calibration_start.isoformat(),
        "calibration_start": calibration_start.isoformat(),
        "calibration_end": validation_start.isoformat(),
        "validation_start": validation_start.isoformat(),
        "validation_end": validation_end.isoformat(),
        "train_rows": int(len(selected_train_positions)),
        "uncapped_train_rows": int(len(train_positions)),
        "calibration_rows": int(len(calibration_positions)),
        "validation_rows": int(len(validation_positions)),
        "train_positive_rate": float(buy[selected_train_positions].mean()),
        "calibration_buy_auc": _safe_auc(calibration_buy_label.astype(int), calibration_buy_probability),
        "validation_buy_auc": _safe_auc(validation_buy_label.astype(int), validation_buy_probability),
        "validation_pair_max_auc": _mean_pair_auc(pair_max[validation_positions], validation_pair_max),
        "validation_blacklist_auc": _mean_pair_auc(pair_blacklist[validation_positions], validation_blacklist),
        "selected_thresholds": selected_thresholds,
        "candidate_rows": int(len(accepted)),
        "label_win_precision": float(accepted["buy_signal"].mean()) if len(accepted) else 0.0,
        "equal_weight_hold_bps": hold_bps,
        "return_vs_equal_weight_hold_bps": float(trade_summary["return_bps"] - hold_bps),
        "blacklist_labels": blacklist_case_counts["total_by_case"],
        **trade_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal walk-forward comparison of One4All training-history windows.")
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_5y_top_halal_volume_5m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/one4all_history_window_walkforward_20260627"))
    parser.add_argument("--train-months", default="6,12,24,36,60")
    parser.add_argument("--validation-days", type=int, default=90)
    parser.add_argument("--step-days", type=int, default=30)
    parser.add_argument("--calibration-days", type=int, default=30)
    parser.add_argument("--lookback-bars", type=int, default=72)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--lstm-layers", type=int, default=2)
    parser.add_argument("--ffn-width", type=int, default=128)
    parser.add_argument("--ffn-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--max-train-sequences", type=int, default=60000)
    parser.add_argument("--min-train-rows", type=int, default=5000)
    parser.add_argument("--min-positive-fraction", type=float, default=0.35)
    parser.add_argument("--buy-loss-multiplier", type=float, default=1.0)
    parser.add_argument("--focal-gamma", type=float, default=0.0)
    parser.add_argument("--symbol-loss-weight", type=float, default=0.45)
    parser.add_argument("--peak-loss-weight", type=float, default=0.10)
    parser.add_argument("--pair-max-loss-weight", type=float, default=0.25)
    parser.add_argument("--blacklist-loss-weight", type=float, default=0.35)
    parser.add_argument("--market-confidence-loss-weight", type=float, default=0.25)
    parser.add_argument("--is-min-thresholds", default="0.75,0.80,0.85,0.90,0.95")
    parser.add_argument("--market-confidence-thresholds", default="0.80,0.90,0.95")
    parser.add_argument("--pair-max-thresholds", default="0.85,0.90,0.95")
    parser.add_argument("--blacklist-thresholds", default="0.80,0.90,1.00")
    parser.add_argument("--min-predicted-net-bps-values", default="40,60,80,100")
    parser.add_argument("--min-calibration-fills", type=int, default=5)
    parser.add_argument("--stop-loss-bps", type=float, default=220.0)
    parser.add_argument("--max-target-net-bps", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=20260627)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    config = replace(
        All4OneConfig(),
        min_buy_after_trough_bars=0,
        max_buy_after_trough_bars=1,
        min_future_net_bps=40.0,
        max_success_drawdown_bps=220.0,
        max_dip_distance_bps=30.0,
        stop_loss_bps=args.stop_loss_bps,
        min_exit_net_bps=min(_values(args.min_predicted_net_bps_values)),
        max_target_net_bps=args.max_target_net_bps,
        max_trades_per_day=8,
    )
    candles = load_compact_candles(args.candle_dir, interval="5m")
    symbols = sorted(candles["symbol"].unique().tolist())
    end = pd.Timestamp(candles["timestamp"].max()).tz_convert("UTC")
    folds = _fold_edges(end, args.validation_days, args.step_days)
    args.out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for fold_idx, (validation_start, validation_end) in enumerate(folds, start=1):
        calibration_start = validation_start - pd.Timedelta(days=args.calibration_days)
        for window_idx, train_months in enumerate(_values(args.train_months), start=1):
            print(
                json.dumps(
                    {
                        "event": "window_fold_start",
                        "fold": fold_idx,
                        "train_months": train_months,
                        "validation_start": validation_start.isoformat(),
                        "validation_end": validation_end.isoformat(),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            result = _train_and_predict_fold(
                candles,
                symbols,
                config,
                train_months=train_months,
                calibration_start=calibration_start,
                validation_start=validation_start,
                validation_end=validation_end,
                args=args,
                seed=args.seed + fold_idx * 100 + window_idx,
            )
            row = {
                "fold": fold_idx,
                "train_months": train_months,
                **result,
            }
            rows.append(row)
            fold_dir = args.out / f"fold_{fold_idx:02d}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            (fold_dir / f"train_{int(train_months):02d}m_summary.json").write_text(
                json.dumps(row, indent=2, sort_keys=True, default=str),
                encoding="utf-8",
            )
            print(json.dumps({"event": "window_fold_complete", **row}, sort_keys=True, default=str), flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(args.out / "fold_window_results.csv", index=False)
    completed = results[results["skipped"] == False].copy()  # noqa: E712
    if not completed.empty:
        aggregate = (
            completed.groupby("train_months")
            .agg(
                folds=("fold", "count"),
                fills=("fills", "sum"),
                wins=("wins", "sum"),
                losses=("losses", "sum"),
                return_bps_sum=("return_bps", "sum"),
                return_vs_hold_bps_sum=("return_vs_equal_weight_hold_bps", "sum"),
                realized_loss_bps_sum=("realized_loss_bps", "sum"),
                stops=("stop_loss_count", "sum"),
                positive_return_folds=("return_bps", lambda s: int((s > 0.0).sum())),
                positive_vs_hold_folds=("return_vs_equal_weight_hold_bps", lambda s: int((s > 0.0).sum())),
                avg_validation_buy_auc=("validation_buy_auc", "mean"),
            )
            .reset_index()
        )
        aggregate["win_rate"] = aggregate["wins"] / (aggregate["wins"] + aggregate["losses"]).replace(0, np.nan)
        aggregate["selection_score"] = (
            aggregate["return_bps_sum"]
            + 0.25 * aggregate["return_vs_hold_bps_sum"]
            - 0.25 * aggregate["realized_loss_bps_sum"]
            - 100.0 * aggregate["stops"]
        )
        aggregate = aggregate.sort_values(["selection_score", "return_bps_sum"], ascending=[False, False])
    else:
        aggregate = pd.DataFrame()
    aggregate.to_csv(args.out / "window_aggregate.csv", index=False)
    summary = {
        "strategy": "one4all_history_window_causal_walkforward",
        "status": "research_only_paper_backtest",
        "config": {
            **asdict(config),
            "train_months_grid": _values(args.train_months),
            "validation_days": args.validation_days,
            "step_days": args.step_days,
            "calibration_days": args.calibration_days,
            "epochs": args.epochs,
            "max_train_sequences": args.max_train_sequences,
            "threshold_grid": {
                "is_min": args.is_min_thresholds,
                "market_confidence": args.market_confidence_thresholds,
                "pair_max": args.pair_max_thresholds,
                "blacklist": args.blacklist_thresholds,
                "min_predicted_net_bps": args.min_predicted_net_bps_values,
            },
        },
        "symbols": symbols,
        "best_window": aggregate.head(1).to_dict(orient="records")[0] if not aggregate.empty else None,
        "artifacts": {
            "fold_window_results_csv": str(args.out / "fold_window_results.csv"),
            "window_aggregate_csv": str(args.out / "window_aggregate.csv"),
        },
        "note": "Causal screening run; trains only before calibration, selects thresholds on calibration, validates next unseen fold.",
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"best_window": summary["best_window"], "summary": str(args.out / "summary.json")}, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
