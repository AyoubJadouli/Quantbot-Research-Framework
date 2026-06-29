from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from quantbot.research.all4one import (
    All4OneConfig,
    SYMBOL_FEATURES_5M,
    _add_symbol_features_and_labels,
    build_all4one_dataset,
)
from quantbot.research.volume_perturbation import load_compact_candles

from train_all4one_multipair_lstm_best_min import (
    MultiPairLstmBestMin,
    SequenceDataset,
    _cap_training_positions,
    _predict,
    _safe_auc,
    _standardize,
    _symbol_labels,
    _threshold_frontier,
    _train,
)
from train_all4one_outcome_targets import (
    _add_outcome_targets,
    _fit_classifier,
    _positive_probability,
)
from test_all4one_dl_cascade import (
    _build_candle_lookup,
    _equal_weight_hold_bps,
    _score_symbol_rows,
    _simulate_trades,
    _summarize_trades,
)
from train_all4one_multioutput_outcome_mlp import (
    CLASSIFIER_TARGETS,
    MultiOutputOutcomeMlp,
    _predict as _predict_multioutput,
    _standardize as _standardize_multioutput,
    _train_model as _train_multioutput_model,
)


def _build_long_dataset(candles: pd.DataFrame, config: All4OneConfig) -> pd.DataFrame:
    frames = []
    for _, symbol_frame in candles.groupby("symbol", sort=False):
        featured = _add_symbol_features_and_labels(symbol_frame, config)
        frames.append(_add_outcome_targets(featured, config))
    long = pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    for rank_col, source in {
        "x_ret_1h_rank": "ret_1h_bps",
        "x_ret_4h_rank": "ret_4h_bps",
        "x_volume_z_rank": "volume_z_4h",
        "x_position_4h_rank": "position_4h",
        "x_drawdown_rank": "drawdown_from_4h_high_bps",
        "x_volatility_rank": "volatility_4h_bps",
        "x_vwap_dist_rank": "vwap_dist_4h_bps",
    }.items():
        long[rank_col] = long.groupby("timestamp")[source].rank(pct=True)
    market_context = long.groupby("timestamp").agg(
        x_market_ret_1h_mean_bps=("ret_1h_bps", "mean"),
        x_market_ret_4h_mean_bps=("ret_4h_bps", "mean"),
        x_market_breadth_1h=("ret_1h_bps", lambda values: float((values > 0.0).mean())),
        x_market_volatility_4h_median_bps=("volatility_4h_bps", "median"),
    )
    long = long.join(market_context, on="timestamp")
    targets = [
        "future_peak_net_bps",
        "future_trough_gross_bps",
        "future_close_net_bps",
        "future_realized_vol_bps",
        "target_before_stop",
        "stop_hit_risk",
        "positive_close_return",
        "high_mfe",
        "high_future_volatility",
    ]
    for column in SYMBOL_FEATURES_5M:
        long[column] = long[column].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return long.dropna(subset=SYMBOL_FEATURES_5M + targets).reset_index(drop=True)


def _fit_outcome_models(
    long: pd.DataFrame,
    *,
    train_start: pd.Timestamp,
    validation_start: pd.Timestamp,
    validation_end: pd.Timestamp,
    seed: int,
    max_iter: int,
    feature_columns: list[str] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    feature_columns = feature_columns or SYMBOL_FEATURES_5M
    train = long[(long["timestamp"] >= train_start) & (long["timestamp"] < validation_start)].copy()
    validation = long[(long["timestamp"] >= validation_start) & (long["timestamp"] < validation_end)].copy()
    if len(train) < 500 or len(validation) < 100:
        raise ValueError(f"not enough outcome rows: train={len(train)} validation={len(validation)}")
    models = {}
    metrics = {}
    for offset, target in enumerate(["high_mfe", "stop_hit_risk"]):
        model = _fit_classifier(train[feature_columns], train[target], seed + offset, max_iter)
        probability = _positive_probability(model, validation[feature_columns])
        models[target] = model
        metrics[f"{target}_train_positive_rate"] = float(train[target].mean())
        metrics[f"{target}_validation_positive_rate"] = float(validation[target].mean())
        metrics[f"{target}_validation_mean_probability"] = float(np.mean(probability))
    labeled_features = list(dict.fromkeys(SYMBOL_FEATURES_5M + feature_columns))
    columns = (
        ["timestamp", "symbol"]
        + labeled_features
        + [
            "target_before_stop",
            "stop_hit_risk",
            "positive_close_return",
            "high_mfe",
            "high_future_volatility",
            "future_peak_net_bps",
            "future_trough_gross_bps",
            "future_close_net_bps",
            "future_realized_vol_bps",
        ]
    )
    return models, validation[columns].copy(), metrics


def _add_tree_augmented_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    ts = pd.to_datetime(out["timestamp"], utc=True)
    minute_of_day = ts.dt.hour.astype(float) * 60.0 + ts.dt.minute.astype(float)
    day_of_week = ts.dt.dayofweek.astype(float)
    out["x_time_sin"] = np.sin(2.0 * np.pi * minute_of_day / 1440.0)
    out["x_time_cos"] = np.cos(2.0 * np.pi * minute_of_day / 1440.0)
    out["x_dow_sin"] = np.sin(2.0 * np.pi * day_of_week / 7.0)
    out["x_dow_cos"] = np.cos(2.0 * np.pi * day_of_week / 7.0)
    out["x_log_close"] = np.log(out["close"].astype(float).clip(lower=1e-12))
    out["x_log_quote_volume"] = np.log1p(out["quote_volume"].astype(float).clip(lower=0.0))
    out["x_range_position"] = (
        (out["close"].astype(float) - out["low"].astype(float))
        / (out["high"].astype(float) - out["low"].astype(float)).replace(0.0, np.nan)
    ).clip(0.0, 1.0).fillna(0.5)
    symbol_dummies = pd.get_dummies(out["symbol"].astype(str), prefix="x_symbol", dtype=float)
    out = pd.concat([out, symbol_dummies], axis=1)
    return out


def _tree_feature_columns(long: pd.DataFrame, mode: str) -> list[str]:
    if mode == "base":
        return SYMBOL_FEATURES_5M
    symbol_columns = sorted(column for column in long.columns if column.startswith("x_symbol_"))
    return SYMBOL_FEATURES_5M + [
        "x_time_sin",
        "x_time_cos",
        "x_dow_sin",
        "x_dow_cos",
        "x_log_close",
        "x_log_quote_volume",
        "x_range_position",
    ] + symbol_columns


def _fit_multioutput_outcome_model(
    long: pd.DataFrame,
    *,
    train_start: pd.Timestamp,
    validation_start: pd.Timestamp,
    validation_end: pd.Timestamp,
    seed: int,
    width: int,
    depth: int,
    dropout: float,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    focal_gamma: float,
) -> tuple[MultiOutputOutcomeMlp, dict[str, Any], pd.DataFrame, dict[str, Any]]:
    train = long[(long["timestamp"] >= train_start) & (long["timestamp"] < validation_start)].copy()
    validation = long[(long["timestamp"] >= validation_start) & (long["timestamp"] < validation_end)].copy()
    if len(train) < 500 or len(validation) < 100:
        raise ValueError(f"not enough multi-output outcome rows: train={len(train)} validation={len(validation)}")
    torch.manual_seed(seed)
    train_x = train[SYMBOL_FEATURES_5M].astype(np.float32).to_numpy()
    all_x = long[SYMBOL_FEATURES_5M].astype(np.float32).to_numpy()
    standardized, scaler = _standardize_multioutput(train_x, all_x)
    train_idx = train.index.to_numpy()
    validation_idx = validation.index.to_numpy()
    train_y = train[CLASSIFIER_TARGETS].astype(np.float32).to_numpy()
    positives = np.maximum(train_y.sum(axis=0), 1.0)
    negatives = np.maximum(len(train_y) - train_y.sum(axis=0), 1.0)
    loader = DataLoader(
        TensorDataset(
            torch.tensor(standardized[train_idx], dtype=torch.float32),
            torch.tensor(train_y, dtype=torch.float32),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    model = MultiOutputOutcomeMlp(len(SYMBOL_FEATURES_5M), width=width, depth=depth, dropout=dropout)
    _train_multioutput_model(
        model,
        loader,
        positive_weights=torch.tensor(negatives / positives, dtype=torch.float32),
        epochs=epochs,
        learning_rate=learning_rate,
        focal_gamma=focal_gamma,
    )
    probabilities = _predict_multioutput(model, standardized[validation_idx], batch_size)
    for target, probability in probabilities.items():
        validation[f"{target}_probability"] = probability
    validation["high_mfe_probability"] = validation["high_mfe_probability"]
    validation["stop_hit_risk_probability"] = validation["stop_hit_risk_probability"]
    metrics = {
        "multioutput_train_rows": int(len(train)),
        "multioutput_validation_rows": int(len(validation)),
        "high_mfe_train_positive_rate": float(train["high_mfe"].mean()),
        "high_mfe_validation_mean_probability": float(validation["high_mfe_probability"].mean()),
        "high_mfe_validation_positive_rate": float(validation["high_mfe"].mean()),
        "stop_hit_risk_train_positive_rate": float(train["stop_hit_risk"].mean()),
        "stop_hit_risk_validation_mean_probability": float(validation["stop_hit_risk_probability"].mean()),
        "stop_hit_risk_validation_positive_rate": float(validation["stop_hit_risk"].mean()),
    }
    columns = (
        ["timestamp", "symbol"]
        + SYMBOL_FEATURES_5M
        + [
            "target_before_stop",
            "stop_hit_risk",
            "positive_close_return",
            "high_mfe",
            "high_future_volatility",
            "future_peak_net_bps",
            "future_trough_gross_bps",
            "future_close_net_bps",
            "future_realized_vol_bps",
            "high_mfe_probability",
            "stop_hit_risk_probability",
        ]
    )
    return model, scaler, validation[columns].copy(), metrics


def _train_lstm_fold(
    dataset: pd.DataFrame,
    feature_columns: list[str],
    symbols: list[str],
    *,
    train_start: pd.Timestamp,
    validation_start: pd.Timestamp,
    validation_end: pd.Timestamp,
    lookback_bars: int,
    hidden_size: int,
    lstm_layers: int,
    ffn_width: int,
    ffn_layers: int,
    dropout: float,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    buy_loss_multiplier: float,
    focal_gamma: float,
    symbol_loss_weight: float,
    peak_loss_weight: float,
    max_train_sequences: int,
    min_positive_fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any], MultiPairLstmBestMin, dict[str, Any]]:
    torch.manual_seed(seed)
    feature_matrix = dataset[feature_columns].astype(np.float32).to_numpy()
    buy = dataset["buy_signal"].astype(float).to_numpy(np.float32)
    symbol = _symbol_labels(dataset, symbols)
    peak = dataset["best_future_peak_net_bps"].astype(float).to_numpy(np.float32)
    train_mask = (dataset["timestamp"] >= train_start) & (dataset["timestamp"] < validation_start)
    validation_mask = (dataset["timestamp"] >= validation_start) & (dataset["timestamp"] < validation_end)
    train_positions = np.flatnonzero(train_mask.to_numpy())
    validation_positions = np.flatnonzero(validation_mask.to_numpy())
    train_positions = train_positions[train_positions >= lookback_bars - 1]
    validation_positions = validation_positions[validation_positions >= lookback_bars - 1]
    if len(train_positions) < 300 or len(validation_positions) < 100:
        raise ValueError(f"not enough LSTM rows: train={len(train_positions)} validation={len(validation_positions)}")
    uncapped_train_rows = len(train_positions)
    train_positions = _cap_training_positions(
        train_positions,
        buy,
        max_sequences=max_train_sequences,
        min_positive_fraction=min_positive_fraction,
        seed=seed,
    )
    standardized, scaler = _standardize(feature_matrix[train_positions], feature_matrix)
    train_dataset = SequenceDataset(standardized, buy, symbol, peak, train_positions, lookback_bars)
    validation_dataset = SequenceDataset(standardized, buy, symbol, peak, validation_positions, lookback_bars)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False)
    positives = max(1.0, float(buy[train_positions].sum()))
    negatives = max(1.0, float(len(train_positions) - buy[train_positions].sum()))
    model = MultiPairLstmBestMin(
        standardized.shape[1],
        len(symbols),
        hidden_size=hidden_size,
        lstm_layers=lstm_layers,
        ffn_width=ffn_width,
        ffn_layers=ffn_layers,
        dropout=dropout,
    )
    _train(
        model,
        train_loader,
        positive_weight=negatives / positives,
        epochs=epochs,
        learning_rate=learning_rate,
        symbol_loss_weight=symbol_loss_weight,
        peak_loss_weight=peak_loss_weight,
        buy_loss_multiplier=buy_loss_multiplier,
        focal_gamma=focal_gamma,
    )
    buy_probability, symbol_prediction, peak_prediction, buy_label, symbol_label = _predict(model, validation_loader)
    frontier = pd.DataFrame(_threshold_frontier(buy_label, buy_probability, symbol_label, symbol_prediction))
    selected_mask = buy_probability >= 0.75
    buy_mask = buy_label > 0.5
    selected_buy_mask = selected_mask & buy_mask
    predictions = dataset.iloc[validation_positions][
        ["timestamp", "buy_signal", "best_symbol", "best_future_peak_net_bps"]
    ].copy()
    predictions["buy_probability"] = buy_probability
    predictions["predicted_symbol"] = [symbols[int(idx)] for idx in symbol_prediction]
    predictions["predicted_peak_net_bps"] = peak_prediction
    metrics = {
        "train_rows": int(len(train_positions)),
        "uncapped_train_rows": int(uncapped_train_rows),
        "validation_rows": int(len(validation_positions)),
        "train_positive_rate": float(buy[train_positions].mean()),
        "validation_positive_rate": float(buy_label.mean()),
        "buy_auc": _safe_auc(buy_label.astype(int), buy_probability),
        "buy_precision_at_075": float(buy_label[selected_mask].mean()) if bool(selected_mask.any()) else 0.0,
        "buy_selected_at_075": int(selected_mask.sum()),
        "symbol_accuracy_on_selected_true_buys": float(
            (symbol_prediction[selected_buy_mask] == symbol_label[selected_buy_mask]).mean()
        )
        if bool(selected_buy_mask.any())
        else 0.0,
    }
    return predictions, metrics, model, scaler


def _fold_edges(end: pd.Timestamp, *, validation_weeks: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    start = end - pd.Timedelta(weeks=validation_weeks)
    edges = [start + pd.Timedelta(weeks=idx) for idx in range(validation_weeks + 1)]
    return [(edges[idx], edges[idx + 1]) for idx in range(validation_weeks)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Weekly All4One continuous retrain: 2w train -> 1w validation.")
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_5y_top_halal_volume_5m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one_5y_volume/weekly_2w_continuous_retrain"))
    parser.add_argument("--validation-weeks", type=int, default=13)
    parser.add_argument("--train-weeks", type=float, default=2.0)
    parser.add_argument("--lookback-bars", type=int, default=144)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--lstm-layers", type=int, default=2)
    parser.add_argument("--ffn-width", type=int, default=192)
    parser.add_argument("--ffn-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--buy-loss-multiplier", type=float, default=3.5)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--symbol-loss-weight", type=float, default=0.65)
    parser.add_argument("--peak-loss-weight", type=float, default=0.15)
    parser.add_argument("--max-train-sequences", type=int, default=30000)
    parser.add_argument("--min-positive-fraction", type=float, default=0.50)
    parser.add_argument("--outcome-max-iter", type=int, default=80)
    parser.add_argument("--outcome-mode", choices=("tree", "multioutput_mlp"), default="tree")
    parser.add_argument("--tree-feature-mode", choices=("base", "augmented"), default="base")
    parser.add_argument("--outcome-width", type=int, default=768)
    parser.add_argument("--outcome-depth", type=int, default=9)
    parser.add_argument("--outcome-dropout", type=float, default=0.25)
    parser.add_argument("--outcome-epochs", type=int, default=8)
    parser.add_argument("--outcome-batch-size", type=int, default=4096)
    parser.add_argument("--outcome-learning-rate", type=float, default=0.00035)
    parser.add_argument("--outcome-focal-gamma", type=float, default=1.5)
    parser.add_argument("--buy-threshold", type=float, default=0.60)
    parser.add_argument("--mfe-threshold", type=float, default=0.75)
    parser.add_argument("--max-stop-probability", type=float, default=0.80)
    parser.add_argument("--min-predicted-net-bps", type=float, default=100.0)
    parser.add_argument("--max-trades-per-day", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260626)
    parser.add_argument("--skip-model-save", action="store_true")
    args = parser.parse_args()

    config = replace(
        All4OneConfig(),
        train_months=0.0,
        calibration_months=0.0,
        validation_months=0.0,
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
    fold_ranges = _fold_edges(end, validation_weeks=args.validation_weeks)
    earliest_train_start = fold_ranges[0][0] - pd.Timedelta(weeks=args.train_weeks) - pd.Timedelta(
        hours=config.dip_lookback_hours + 24
    )
    candles = candles[(candles["timestamp"] >= earliest_train_start) & (candles["timestamp"] <= end)].copy()
    dataset, _, feature_columns = build_all4one_dataset(candles, config, symbols=symbols)
    dataset = dataset.sort_values("timestamp").reset_index(drop=True)
    long = _build_long_dataset(candles, config)
    if args.tree_feature_mode == "augmented":
        long = _add_tree_augmented_features(long)
    tree_feature_columns = _tree_feature_columns(long, args.tree_feature_mode)
    featured_frames = []
    for _, symbol_frame in candles.groupby("symbol", sort=False):
        featured_frames.append(_add_symbol_features_and_labels(symbol_frame, config))
    featured_candles = pd.concat(featured_frames, ignore_index=True)
    lookup, index_lookup = _build_candle_lookup(featured_candles)

    args.out.mkdir(parents=True, exist_ok=True)
    model_root = args.out / "models"
    model_root.mkdir(parents=True, exist_ok=True)
    fold_rows: list[dict[str, Any]] = []
    all_trades: list[pd.DataFrame] = []
    all_candidates: list[pd.DataFrame] = []
    for fold_idx, (validation_start, validation_end) in enumerate(fold_ranges, start=1):
        train_start = validation_start - pd.Timedelta(weeks=args.train_weeks)
        fold_dir = args.out / f"fold_{fold_idx:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        print(
            json.dumps(
                {
                    "event": "fold_start",
                    "fold": fold_idx,
                    "train_start": train_start.isoformat(),
                    "validation_start": validation_start.isoformat(),
                    "validation_end": validation_end.isoformat(),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        try:
            if args.outcome_mode == "tree":
                models, labeled, outcome_metrics = _fit_outcome_models(
                    long,
                    train_start=train_start,
                    validation_start=validation_start,
                    validation_end=validation_end,
                    seed=args.seed + fold_idx * 10,
                    max_iter=args.outcome_max_iter,
                    feature_columns=tree_feature_columns,
                )
                outcome_model = None
                outcome_scaler = None
            else:
                outcome_model, outcome_scaler, labeled, outcome_metrics = _fit_multioutput_outcome_model(
                    long,
                    train_start=train_start,
                    validation_start=validation_start,
                    validation_end=validation_end,
                    seed=args.seed + fold_idx * 10,
                    width=args.outcome_width,
                    depth=args.outcome_depth,
                    dropout=args.outcome_dropout,
                    epochs=args.outcome_epochs,
                    batch_size=args.outcome_batch_size,
                    learning_rate=args.outcome_learning_rate,
                    focal_gamma=args.outcome_focal_gamma,
                )
                models = {}
            predictions, lstm_metrics, model, scaler = _train_lstm_fold(
                dataset,
                feature_columns,
                symbols,
                train_start=train_start,
                validation_start=validation_start,
                validation_end=validation_end,
                lookback_bars=args.lookback_bars,
                hidden_size=args.hidden_size,
                lstm_layers=args.lstm_layers,
                ffn_width=args.ffn_width,
                ffn_layers=args.ffn_layers,
                dropout=args.dropout,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                buy_loss_multiplier=args.buy_loss_multiplier,
                focal_gamma=args.focal_gamma,
                symbol_loss_weight=args.symbol_loss_weight,
                peak_loss_weight=args.peak_loss_weight,
                max_train_sequences=args.max_train_sequences,
                min_positive_fraction=args.min_positive_fraction,
                seed=args.seed + fold_idx * 100,
            )
            if args.outcome_mode == "tree":
                if args.tree_feature_mode == "base":
                    cascade = _score_symbol_rows(labeled, predictions, models)
                else:
                    feature_x = labeled[tree_feature_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)
                    labeled = labeled.copy()
                    labeled["high_mfe_probability"] = _positive_probability(models["high_mfe"], feature_x)
                    labeled["stop_hit_risk_probability"] = _positive_probability(models["stop_hit_risk"], feature_x)
                    pred = predictions.copy()
                    pred["timestamp"] = pd.to_datetime(pred["timestamp"], utc=True)
                    labeled["timestamp"] = pd.to_datetime(labeled["timestamp"], utc=True)
                    cascade = labeled.merge(
                        pred[
                            [
                                "timestamp",
                                "buy_probability",
                                "predicted_symbol",
                                "predicted_peak_net_bps",
                                "buy_signal",
                                "best_symbol",
                                "best_future_peak_net_bps",
                            ]
                        ],
                        on="timestamp",
                        how="inner",
                        suffixes=("", "_lstm"),
                    )
                    cascade = cascade[cascade["symbol"].astype(str) == cascade["predicted_symbol"].astype(str)].copy()
            else:
                pred = predictions.copy()
                pred["timestamp"] = pd.to_datetime(pred["timestamp"], utc=True)
                labeled["timestamp"] = pd.to_datetime(labeled["timestamp"], utc=True)
                cascade = labeled.merge(
                    pred[
                        [
                            "timestamp",
                            "buy_probability",
                            "predicted_symbol",
                            "predicted_peak_net_bps",
                            "buy_signal",
                            "best_symbol",
                            "best_future_peak_net_bps",
                        ]
                    ],
                    on="timestamp",
                    how="inner",
                    suffixes=("", "_lstm"),
                )
                cascade = cascade[cascade["symbol"].astype(str) == cascade["predicted_symbol"].astype(str)].copy()
            accepted = cascade[
                (cascade["buy_probability"] >= args.buy_threshold)
                & (cascade["high_mfe_probability"] >= args.mfe_threshold)
                & (cascade["stop_hit_risk_probability"] <= args.max_stop_probability)
                & (cascade["predicted_peak_net_bps"] >= args.min_predicted_net_bps)
            ].copy()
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
            hold_bps = _equal_weight_hold_bps(featured_candles, validation_start, validation_end)
            summary = _summarize_trades(trades, config)
            row = {
                "fold": fold_idx,
                "status": "ok",
                "train_start": train_start.isoformat(),
                "validation_start": validation_start.isoformat(),
                "validation_end": validation_end.isoformat(),
                "candidate_rows": int(len(accepted)),
                "candidate_high_mfe_precision": float(accepted["high_mfe"].mean()) if len(accepted) else 0.0,
                "candidate_stop_rate": float(accepted["stop_hit_risk"].mean()) if len(accepted) else 0.0,
                "candidate_target_before_stop_precision": float(accepted["target_before_stop"].mean())
                if len(accepted)
                else 0.0,
                "equal_weight_hold_bps": hold_bps,
                "return_vs_equal_weight_hold_bps": float(summary["return_bps"] - hold_bps),
                **summary,
                **outcome_metrics,
                **{f"lstm_{key}": value for key, value in lstm_metrics.items()},
            }
            labeled.to_csv(fold_dir / "validation_labeled_ohlcv_indicators.csv", index=False)
            predictions.to_csv(fold_dir / "validation_predictions.csv", index=False)
            cascade.to_csv(fold_dir / "cascade_scored_candidates.csv", index=False)
            accepted.to_csv(fold_dir / "accepted_candidates.csv", index=False)
            trades.to_csv(fold_dir / "trades.csv", index=False)
            if not args.skip_model_save:
                fold_model_dir = model_root / f"fold_{fold_idx:02d}"
                fold_model_dir.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), fold_model_dir / "multipair_lstm_best_min.pt")
                joblib.dump(scaler, fold_model_dir / "scaler.joblib")
                for name, fitted in models.items():
                    joblib.dump(fitted, fold_model_dir / f"{name}.joblib")
                if outcome_model is not None:
                    torch.save(outcome_model.state_dict(), fold_model_dir / "multioutput_outcome_mlp.pt")
                    (fold_model_dir / "multioutput_scaler.json").write_text(
                        json.dumps(outcome_scaler, indent=2),
                        encoding="utf-8",
                    )
            if not trades.empty:
                trades = trades.copy()
                trades["fold"] = fold_idx
                all_trades.append(trades)
            if not accepted.empty:
                accepted = accepted.copy()
                accepted["fold"] = fold_idx
                all_candidates.append(accepted)
        except Exception as exc:
            row = {
                "fold": fold_idx,
                "status": "failed",
                "train_start": train_start.isoformat(),
                "validation_start": validation_start.isoformat(),
                "validation_end": validation_end.isoformat(),
                "error": repr(exc),
            }
        fold_rows.append(row)
        (fold_dir / "summary.json").write_text(json.dumps(row, indent=2, sort_keys=True, default=str), encoding="utf-8")
        print(json.dumps({"event": "fold_complete", **row}, sort_keys=True, default=str), flush=True)

    folds = pd.DataFrame(fold_rows)
    folds.to_csv(args.out / "weekly_fold_results.csv", index=False)
    trades_all = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    candidates_all = pd.concat(all_candidates, ignore_index=True) if all_candidates else pd.DataFrame()
    trades_all.to_csv(args.out / "all_trades.csv", index=False)
    candidates_all.to_csv(args.out / "all_accepted_candidates.csv", index=False)
    ok = folds[folds["status"] == "ok"].copy()
    total_return_bps = 0.0
    if not trades_all.empty:
        total_return_bps = float((trades_all["net_bps"] / 10000.0 + 1.0).prod() * 10000.0 - 10000.0)
    summary = {
        "strategy": "all4one_weekly_2w_continuous_retrain",
        "status": "research_only_paper_test",
        "config": {
            **asdict(config),
            "validation_weeks": args.validation_weeks,
            "train_weeks": args.train_weeks,
            "buy_threshold": args.buy_threshold,
            "mfe_threshold": args.mfe_threshold,
            "max_stop_probability": args.max_stop_probability,
            "lstm": {
                "lookback_bars": args.lookback_bars,
                "hidden_size": args.hidden_size,
                "lstm_layers": args.lstm_layers,
                "ffn_width": args.ffn_width,
                "ffn_layers": args.ffn_layers,
                "dropout": args.dropout,
                "epochs": args.epochs,
                "learning_rate": args.learning_rate,
                "buy_loss_multiplier": args.buy_loss_multiplier,
                "focal_gamma": args.focal_gamma,
                "max_train_sequences": args.max_train_sequences,
                "min_positive_fraction": args.min_positive_fraction,
            },
            "outcome_mode": args.outcome_mode,
            "tree_feature_mode": args.tree_feature_mode,
            "tree_feature_count": len(tree_feature_columns),
            "multioutput_outcome": {
                "width": args.outcome_width,
                "depth": args.outcome_depth,
                "dropout": args.outcome_dropout,
                "epochs": args.outcome_epochs,
                "learning_rate": args.outcome_learning_rate,
                "focal_gamma": args.outcome_focal_gamma,
            },
        },
        "symbols": symbols,
        "aggregate": {
            "folds": int(len(folds)),
            "ok_folds": int(len(ok)),
            "positive_return_folds": int((ok["return_bps"] > 0.0).sum()) if len(ok) else 0,
            "positive_vs_hold_folds": int((ok["return_vs_equal_weight_hold_bps"] > 0.0).sum()) if len(ok) else 0,
            "fills": int(len(trades_all)),
            "wins": int((trades_all["net_bps"] > 0.0).sum()) if not trades_all.empty else 0,
            "losses": int((trades_all["net_bps"] <= 0.0).sum()) if not trades_all.empty else 0,
            "win_rate": float((trades_all["net_bps"] > 0.0).mean()) if not trades_all.empty else 0.0,
            "return_bps_compounded_trade_path": total_return_bps,
            "sum_fold_return_bps": float(ok["return_bps"].sum()) if len(ok) else 0.0,
            "sum_hold_bps": float(ok["equal_weight_hold_bps"].sum()) if len(ok) else 0.0,
            "sum_return_vs_hold_bps": float(ok["return_vs_equal_weight_hold_bps"].sum()) if len(ok) else 0.0,
            "realized_loss_bps": float(-trades_all.loc[trades_all["net_bps"] < 0.0, "net_bps"].sum())
            if not trades_all.empty
            else 0.0,
            "stop_loss_count": int((trades_all["exit_reason"] == "stop_loss").sum()) if not trades_all.empty else 0,
        },
        "artifacts": {
            "weekly_fold_results_csv": str(args.out / "weekly_fold_results.csv"),
            "all_trades_csv": str(args.out / "all_trades.csv"),
            "all_accepted_candidates_csv": str(args.out / "all_accepted_candidates.csv"),
            "models_dir": str(model_root),
        },
        "note": "Each fold trains only on past data. Research/paper output only; no broker-native orders.",
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"aggregate": summary["aggregate"], "summary": str(args.out / "summary.json")}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
