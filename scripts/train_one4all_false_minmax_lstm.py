from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import precision_score, roc_auc_score

from quantbot.research.all4one import All4OneConfig, _add_symbol_features_and_labels, build_all4one_dataset
from quantbot.research.volume_perturbation import load_compact_candles

from test_all4one_dl_cascade import _build_candle_lookup, _equal_weight_hold_bps, _simulate_trades, _summarize_trades
from train_all4one_multipair_lstm_best_min import ResidualFfnBlock, _cap_training_positions, _standardize, _symbol_labels


class FalseMinMaxDataset(Dataset[tuple[torch.Tensor, ...]]):
    def __init__(
        self,
        features: np.ndarray,
        pair_min: np.ndarray,
        pair_max: np.ndarray,
        false_min: np.ndarray,
        false_max: np.ndarray,
        market: np.ndarray,
        best_pair: np.ndarray,
        peak: np.ndarray,
        indices: np.ndarray,
        lookback: int,
    ) -> None:
        self.features = features
        self.pair_min = pair_min
        self.pair_max = pair_max
        self.false_min = false_min
        self.false_max = false_max
        self.market = market
        self.best_pair = best_pair
        self.peak = peak
        self.indices = indices
        self.lookback = lookback

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, ...]:
        end = int(self.indices[item])
        start = end - self.lookback + 1
        return (
            torch.tensor(self.features[start : end + 1], dtype=torch.float32),
            torch.tensor(self.pair_min[end], dtype=torch.float32),
            torch.tensor(self.pair_max[end], dtype=torch.float32),
            torch.tensor(self.false_min[end], dtype=torch.float32),
            torch.tensor(self.false_max[end], dtype=torch.float32),
            torch.tensor(self.market[end], dtype=torch.float32),
            torch.tensor(self.best_pair[end], dtype=torch.long),
            torch.tensor(self.peak[end], dtype=torch.float32),
        )


class One4AllFalseMinMaxLstm(nn.Module):
    def __init__(
        self,
        input_size: int,
        symbol_count: int,
        *,
        hidden_size: int,
        lstm_layers: int,
        ffn_width: int,
        ffn_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_size)
        self.input_projection = nn.Sequential(
            nn.Linear(input_size, ffn_width),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            input_size=ffn_width,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            dropout=dropout if lstm_layers > 1 else 0.0,
            batch_first=True,
        )
        shared_width = hidden_size * 2
        self.shared = nn.Sequential(
            nn.LayerNorm(shared_width),
            nn.Linear(shared_width, ffn_width),
            nn.GELU(),
            nn.Dropout(dropout),
            *[ResidualFfnBlock(ffn_width, dropout) for _ in range(ffn_layers)],
        )
        self.pair_min_head = nn.Linear(ffn_width, symbol_count)
        self.pair_max_head = nn.Linear(ffn_width, symbol_count)
        self.false_min_head = nn.Linear(ffn_width, symbol_count)
        self.false_max_head = nn.Linear(ffn_width, symbol_count)
        self.best_pair_head = nn.Linear(ffn_width, symbol_count)
        self.market_head = nn.Linear(ffn_width, 1)
        self.peak_head = nn.Linear(ffn_width, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        projected = self.input_projection(self.input_norm(x))
        lstm_out, (hidden, _) = self.lstm(projected)
        pooled = lstm_out.mean(dim=1)
        last = hidden[-1]
        shared = self.shared(torch.cat([last, pooled], dim=1))
        return {
            "pair_min_logit": self.pair_min_head(shared),
            "pair_max_logit": self.pair_max_head(shared),
            "false_min_logit": self.false_min_head(shared),
            "false_max_logit": self.false_max_head(shared),
            "best_pair_logit": self.best_pair_head(shared),
            "market_logit": self.market_head(shared).squeeze(-1),
            "peak": self.peak_head(shared).squeeze(-1),
        }


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def _mean_pair_auc(labels: np.ndarray, probabilities: np.ndarray) -> float | None:
    values = [
        auc
        for auc in (_safe_auc(labels[:, idx].astype(int), probabilities[:, idx]) for idx in range(labels.shape[1]))
        if auc is not None
    ]
    return float(np.nanmean(values)) if values else None


def _positive_weights(labels: np.ndarray, positions: np.ndarray) -> torch.Tensor:
    positives = np.maximum(labels[positions].sum(axis=0), 1.0)
    negatives = np.maximum(len(positions) - labels[positions].sum(axis=0), 1.0)
    return torch.tensor(negatives / positives, dtype=torch.float32)


def _window_positions(
    dataset: pd.DataFrame,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    lookback_bars: int,
    inclusive_end: bool = False,
) -> np.ndarray:
    if inclusive_end:
        mask = (dataset["timestamp"] >= start) & (dataset["timestamp"] <= end)
    else:
        mask = (dataset["timestamp"] >= start) & (dataset["timestamp"] < end)
    positions = np.flatnonzero(mask.to_numpy())
    return positions[positions >= lookback_bars - 1]


def _pair_label_matrices(
    long_features: pd.DataFrame,
    dataset: pd.DataFrame,
    symbols: list[str],
    config: All4OneConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    timestamps = pd.to_datetime(dataset["timestamp"], utc=True)
    pair_min_frames: list[pd.Series] = []
    pair_max_frames: list[pd.Series] = []
    actionable_frames: list[pd.Series] = []
    bad_entry_frames: list[pd.Series] = []
    for symbol in symbols:
        frame = long_features[long_features["symbol"].astype(str) == symbol].set_index("timestamp")
        pair_min = frame["dip_candidate"].astype(float)
        pair_max = (
            (frame["future_peak_net_bps"].astype(float) >= config.min_future_net_bps)
            & (frame["future_trough_gross_bps"].astype(float) >= -config.max_success_drawdown_bps)
        ).astype(float)
        actionable = ((pair_min > 0.5) & (pair_max > 0.5)).astype(float)
        good_entry = (
            (pair_min > 0.5)
            & (frame["future_peak_net_bps"].astype(float) >= config.min_future_net_bps)
            & (frame["future_trough_gross_bps"].astype(float) > -config.stop_loss_bps)
        ).astype(float)
        bad_entry = (good_entry < 0.5).astype(float)
        pair_min_frames.append(pair_min.rename(symbol))
        pair_max_frames.append(pair_max.rename(symbol))
        actionable_frames.append(actionable.rename(symbol))
        bad_entry_frames.append(bad_entry.rename(symbol))
    pair_min_wide = pd.concat(pair_min_frames, axis=1).reindex(timestamps).fillna(0.0)
    pair_max_wide = pd.concat(pair_max_frames, axis=1).reindex(timestamps).fillna(0.0)
    actionable_wide = pd.concat(actionable_frames, axis=1).reindex(timestamps).fillna(0.0)
    bad_entry_wide = pd.concat(bad_entry_frames, axis=1).reindex(timestamps).fillna(1.0)
    return (
        pair_min_wide.to_numpy(np.float32),
        pair_max_wide.to_numpy(np.float32),
        actionable_wide.to_numpy(np.float32),
        bad_entry_wide.to_numpy(np.float32),
    )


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


def _loader(
    features: np.ndarray,
    pair_min: np.ndarray,
    pair_max: np.ndarray,
    false_min: np.ndarray,
    false_max: np.ndarray,
    market: np.ndarray,
    best_pair: np.ndarray,
    peak: np.ndarray,
    positions: np.ndarray,
    *,
    lookback_bars: int,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        FalseMinMaxDataset(
            features,
            pair_min,
            pair_max,
            false_min,
            false_max,
            market,
            best_pair,
            peak,
            positions,
            lookback_bars,
        ),
        batch_size=batch_size,
        shuffle=shuffle,
    )


def _train(
    model: One4AllFalseMinMaxLstm,
    loader: DataLoader,
    *,
    pair_min_weights: torch.Tensor,
    pair_max_weights: torch.Tensor,
    false_min_weights: torch.Tensor,
    false_max_weights: torch.Tensor,
    market_positive_weight: float,
    epochs: int,
    learning_rate: float,
    pair_min_loss_weight: float,
    pair_max_loss_weight: float,
    false_min_loss_weight: float,
    false_max_loss_weight: float,
    best_pair_loss_weight: float,
    market_loss_weight: float,
    peak_loss_weight: float,
) -> None:
    pair_min_loss = nn.BCEWithLogitsLoss(pos_weight=pair_min_weights)
    pair_max_loss = nn.BCEWithLogitsLoss(pos_weight=pair_max_weights)
    false_min_loss = nn.BCEWithLogitsLoss(pos_weight=false_min_weights)
    false_max_loss = nn.BCEWithLogitsLoss(pos_weight=false_max_weights)
    market_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([market_positive_weight], dtype=torch.float32))
    best_pair_loss = nn.CrossEntropyLoss()
    peak_loss = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=2e-3)
    model.train()
    for epoch in range(epochs):
        started = time.monotonic()
        total = 0.0
        batches = 0
        for x, pair_min_y, pair_max_y, false_min_y, false_max_y, market_y, best_pair_y, peak_y in loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(x)
            loss = pair_min_loss_weight * pair_min_loss(outputs["pair_min_logit"], pair_min_y)
            loss = loss + pair_max_loss_weight * pair_max_loss(outputs["pair_max_logit"], pair_max_y)
            if false_min_loss_weight > 0.0:
                loss = loss + false_min_loss_weight * false_min_loss(outputs["false_min_logit"], false_min_y)
            if false_max_loss_weight > 0.0:
                loss = loss + false_max_loss_weight * false_max_loss(outputs["false_max_logit"], false_max_y)
            loss = loss + market_loss_weight * market_loss(outputs["market_logit"], market_y)
            market_mask = market_y > 0.5
            if bool(market_mask.any()):
                loss = loss + best_pair_loss_weight * best_pair_loss(
                    outputs["best_pair_logit"][market_mask],
                    best_pair_y[market_mask],
                )
                loss = loss + peak_loss_weight * peak_loss(outputs["peak"][market_mask], peak_y[market_mask] / 100.0)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total += float(loss.detach().cpu())
            batches += 1
        print(
            json.dumps(
                {
                    "event": "epoch_complete",
                    "epoch": epoch + 1,
                    "epochs": epochs,
                    "avg_loss": total / max(batches, 1),
                    "seconds": round(time.monotonic() - started, 2),
                    "batches": batches,
                },
                sort_keys=True,
            ),
            flush=True,
        )


def _predict(
    model: One4AllFalseMinMaxLstm,
    loader: DataLoader,
) -> dict[str, np.ndarray]:
    model.eval()
    out: dict[str, list[np.ndarray]] = {
        "pair_min_probability": [],
        "pair_max_probability": [],
        "false_min_probability": [],
        "false_max_probability": [],
        "market_probability": [],
        "best_pair_probability": [],
        "best_pair_prediction": [],
        "peak_prediction": [],
    }
    with torch.no_grad():
        for x, *_ in loader:
            outputs = model(x)
            best_pair_probability = torch.softmax(outputs["best_pair_logit"], dim=1)
            out["pair_min_probability"].append(torch.sigmoid(outputs["pair_min_logit"]).cpu().numpy())
            out["pair_max_probability"].append(torch.sigmoid(outputs["pair_max_logit"]).cpu().numpy())
            out["false_min_probability"].append(torch.sigmoid(outputs["false_min_logit"]).cpu().numpy())
            out["false_max_probability"].append(torch.sigmoid(outputs["false_max_logit"]).cpu().numpy())
            out["market_probability"].append(torch.sigmoid(outputs["market_logit"]).cpu().numpy())
            out["best_pair_probability"].append(best_pair_probability.cpu().numpy())
            out["best_pair_prediction"].append(best_pair_probability.argmax(dim=1).cpu().numpy())
            out["peak_prediction"].append((outputs["peak"].cpu().numpy() * 100.0))
    return {key: np.concatenate(value) for key, value in out.items()}


def _full_probability_matrix(
    model: One4AllFalseMinMaxLstm,
    features: np.ndarray,
    labels: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    positions: np.ndarray,
    *,
    lookback_bars: int,
    batch_size: int,
) -> dict[str, np.ndarray]:
    pair_min, pair_max, false_min, false_max, market, best_pair, peak = labels
    loader = _loader(
        features,
        pair_min,
        pair_max,
        false_min,
        false_max,
        market,
        best_pair,
        peak,
        positions,
        lookback_bars=lookback_bars,
        batch_size=batch_size,
        shuffle=False,
    )
    scored = _predict(model, loader)
    full: dict[str, np.ndarray] = {}
    row_count = len(features)
    for key, value in scored.items():
        shape = (row_count, *value.shape[1:])
        full_value = np.zeros(shape, dtype=np.float32)
        full_value[positions] = value.astype(np.float32)
        full[key] = full_value
    return full


def _build_prediction_frame(
    dataset: pd.DataFrame,
    positions: np.ndarray,
    symbols: list[str],
    probabilities: dict[str, np.ndarray],
    pair_min: np.ndarray,
    pair_max: np.ndarray,
    actionable: np.ndarray,
) -> pd.DataFrame:
    frame = dataset.iloc[positions][["timestamp", "buy_signal", "best_symbol", "best_future_peak_net_bps"]].copy()
    best_pair_prediction = probabilities["best_pair_prediction"][positions].astype(int)
    row_index = np.arange(len(positions))
    pair_min_probability = probabilities["pair_min_probability"][positions]
    pair_max_probability = probabilities["pair_max_probability"][positions]
    false_min_probability = probabilities["false_min_probability"][positions]
    false_max_probability = probabilities["false_max_probability"][positions]
    best_pair_probability = probabilities["best_pair_probability"][positions]
    market_probability = probabilities["market_probability"][positions]
    frame["predicted_symbol"] = [symbols[idx] for idx in best_pair_prediction]
    frame["pair2buy"] = frame["predicted_symbol"]
    frame["buy_probability"] = market_probability
    frame["market_confidence"] = market_probability
    frame["predicted_peak_net_bps"] = probabilities["peak_prediction"][positions]
    frame["predicted_pair_min_probability"] = pair_min_probability[row_index, best_pair_prediction]
    frame["predicted_pair_max_probability"] = pair_max_probability[row_index, best_pair_prediction]
    frame["predicted_false_min_probability"] = false_min_probability[row_index, best_pair_prediction]
    frame["predicted_false_max_probability"] = false_max_probability[row_index, best_pair_prediction]
    frame["predicted_pair_probability"] = best_pair_probability[row_index, best_pair_prediction]
    frame["selected_pair_score"] = (
        frame["market_confidence"].astype(float)
        * frame["predicted_pair_probability"].astype(float)
        * frame["predicted_pair_min_probability"].astype(float)
        * frame["predicted_pair_max_probability"].astype(float)
        * (1.0 - frame["predicted_false_min_probability"].astype(float))
        * (1.0 - frame["predicted_false_max_probability"].astype(float))
    )
    for idx, symbol in enumerate(symbols):
        frame[f"is_min_{symbol}_label"] = pair_min[positions, idx]
        frame[f"is_max_{symbol}_label"] = pair_max[positions, idx]
        frame[f"is_actionable_{symbol}_label"] = actionable[positions, idx]
        frame[f"is_min_{symbol}_probability"] = pair_min_probability[:, idx]
        frame[f"is_max_{symbol}_probability"] = pair_max_probability[:, idx]
        frame[f"is_false_min_{symbol}_probability"] = false_min_probability[:, idx]
        frame[f"is_false_max_{symbol}_probability"] = false_max_probability[:, idx]
    return frame


def _accepted_candidates(
    predictions: pd.DataFrame,
    actual: pd.DataFrame,
    *,
    min_pair_min_probability: float,
    min_pair_max_probability: float,
    min_market_confidence: float,
    max_false_min_probability: float,
    max_false_max_probability: float,
    min_pair_score: float,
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
        (merged["predicted_pair_min_probability"] >= min_pair_min_probability)
        & (merged["predicted_pair_max_probability"] >= min_pair_max_probability)
        & (merged["market_confidence"] >= min_market_confidence)
        & (merged["predicted_false_min_probability"] <= max_false_min_probability)
        & (merged["predicted_false_max_probability"] <= max_false_max_probability)
        & (merged["selected_pair_score"] >= min_pair_score)
        & (merged["predicted_peak_net_bps"] >= min_predicted_net_bps)
    ].copy()
    accepted["high_mfe_probability"] = accepted["predicted_pair_max_probability"]
    accepted["stop_hit_risk_probability"] = np.maximum(
        accepted["predicted_false_min_probability"],
        accepted["predicted_false_max_probability"],
    )
    return accepted.sort_values("timestamp").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Research-only One4All staged false-min/false-max LSTM backtest.")
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/one4all_false_minmax_lstm"))
    parser.add_argument("--train-months", type=float, default=12.0)
    parser.add_argument("--validation-months", type=float, default=3.0)
    parser.add_argument("--symbol-limit", type=int, default=10)
    parser.add_argument("--lookback-bars", type=int, default=96)
    parser.add_argument("--minmax-window-hours", type=float, default=4.0)
    parser.add_argument("--max-buy-after-trough-bars", type=int, default=1)
    parser.add_argument("--max-dip-distance-bps", type=float, default=30.0)
    parser.add_argument("--min-future-net-bps", type=float, default=40.0)
    parser.add_argument("--max-success-drawdown-bps", type=float, default=220.0)
    parser.add_argument("--stop-loss-bps", type=float, default=260.0)
    parser.add_argument("--max-target-net-bps", type=float, default=260.0)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--lstm-layers", type=int, default=3)
    parser.add_argument("--ffn-width", type=int, default=192)
    parser.add_argument("--ffn-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--base-epochs", type=int, default=2)
    parser.add_argument("--false-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--false-learning-rate", type=float, default=0.00035)
    parser.add_argument("--max-train-sequences", type=int, default=30000)
    parser.add_argument("--min-positive-fraction", type=float, default=0.40)
    parser.add_argument("--pair-min-loss-weight", type=float, default=0.70)
    parser.add_argument("--pair-max-loss-weight", type=float, default=0.80)
    parser.add_argument("--false-min-loss-weight", type=float, default=0.65)
    parser.add_argument("--false-max-loss-weight", type=float, default=0.65)
    parser.add_argument("--best-pair-loss-weight", type=float, default=0.45)
    parser.add_argument("--market-loss-weight", type=float, default=0.35)
    parser.add_argument("--peak-loss-weight", type=float, default=0.10)
    parser.add_argument("--false-label-threshold", type=float, default=0.55)
    parser.add_argument(
        "--false-label-mode",
        choices=("actionable", "bad-entry"),
        default="actionable",
        help=(
            "Label second-stage false heads from base-confident non-actionable rows, or from "
            "base-confident rows that would be bad entries under the configured forward stop/target criteria."
        ),
    )
    parser.add_argument("--min-pair-min-probability", type=float, default=0.60)
    parser.add_argument("--min-pair-max-probability", type=float, default=0.60)
    parser.add_argument("--min-market-confidence", type=float, default=0.55)
    parser.add_argument("--max-false-min-probability", type=float, default=0.45)
    parser.add_argument("--max-false-max-probability", type=float, default=0.45)
    parser.add_argument("--min-pair-score", type=float, default=0.04)
    parser.add_argument("--min-predicted-net-bps", type=float, default=80.0)
    parser.add_argument("--max-trades-per-day", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260628)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    config = replace(
        All4OneConfig(),
        train_months=args.train_months,
        validation_months=args.validation_months,
        calibration_months=0.0,
        dip_lookback_hours=args.minmax_window_hours,
        peak_window_hours=args.minmax_window_hours,
        min_buy_after_trough_bars=0,
        max_buy_after_trough_bars=args.max_buy_after_trough_bars,
        max_dip_distance_bps=args.max_dip_distance_bps,
        min_future_net_bps=args.min_future_net_bps,
        max_success_drawdown_bps=args.max_success_drawdown_bps,
        stop_loss_bps=args.stop_loss_bps,
        min_exit_net_bps=args.min_predicted_net_bps,
        max_target_net_bps=args.max_target_net_bps,
        max_trades_per_day=args.max_trades_per_day,
    )

    candles = load_compact_candles(args.candle_dir, interval="5m")
    symbols = sorted(candles["symbol"].astype(str).str.upper().unique().tolist())
    if args.symbol_limit > 0:
        symbols = symbols[: args.symbol_limit]
    if len(symbols) != 10:
        raise SystemExit(f"expected exactly 10 symbols for this experiment, found {len(symbols)}: {symbols}")
    end = pd.Timestamp(candles["timestamp"].max()).tz_convert("UTC")
    validation_start = end - pd.Timedelta(days=30.4375 * args.validation_months)
    train_start = validation_start - pd.Timedelta(days=30.4375 * args.train_months)
    warmup = pd.Timedelta(hours=args.minmax_window_hours + 24)
    candles = candles[
        (candles["symbol"].astype(str).str.upper().isin(symbols))
        & (candles["timestamp"] >= train_start - warmup)
        & (candles["timestamp"] <= end)
    ].copy()

    dataset, long_features, feature_columns = build_all4one_dataset(candles, config, symbols=symbols)
    dataset = dataset.sort_values("timestamp").reset_index(drop=True)
    feature_matrix = dataset[feature_columns].astype(np.float32).to_numpy()
    train_positions = _window_positions(
        dataset,
        start=train_start,
        end=validation_start,
        lookback_bars=args.lookback_bars,
    )
    validation_positions = _window_positions(
        dataset,
        start=validation_start,
        end=end,
        lookback_bars=args.lookback_bars,
        inclusive_end=True,
    )
    all_positions = np.arange(args.lookback_bars - 1, len(dataset), dtype=np.int64)
    if len(train_positions) < 500 or len(validation_positions) < 100:
        raise SystemExit(f"not enough sequence rows: train={len(train_positions)} validation={len(validation_positions)}")

    pair_min, pair_max, actionable, bad_entry = _pair_label_matrices(long_features, dataset, symbols, config)
    market = dataset["buy_signal"].astype(float).to_numpy(np.float32)
    best_pair = _symbol_labels(dataset, symbols)
    peak = dataset["best_future_peak_net_bps"].astype(float).to_numpy(np.float32)
    false_min_zero = np.zeros_like(pair_min, dtype=np.float32)
    false_max_zero = np.zeros_like(pair_max, dtype=np.float32)

    selected_train_positions = _cap_training_positions(
        train_positions,
        market,
        max_sequences=args.max_train_sequences,
        min_positive_fraction=args.min_positive_fraction,
        seed=args.seed,
    )
    standardized, scaler = _standardize(feature_matrix[selected_train_positions], feature_matrix)
    base_model = One4AllFalseMinMaxLstm(
        standardized.shape[1],
        len(symbols),
        hidden_size=args.hidden_size,
        lstm_layers=args.lstm_layers,
        ffn_width=args.ffn_width,
        ffn_layers=args.ffn_layers,
        dropout=args.dropout,
    )
    market_positive = max(1.0, float(market[selected_train_positions].sum()))
    market_negative = max(1.0, float(len(selected_train_positions) - market[selected_train_positions].sum()))
    _train(
        base_model,
        _loader(
            standardized,
            pair_min,
            pair_max,
            false_min_zero,
            false_max_zero,
            market,
            best_pair,
            peak,
            selected_train_positions,
            lookback_bars=args.lookback_bars,
            batch_size=args.batch_size,
            shuffle=True,
        ),
        pair_min_weights=_positive_weights(pair_min, selected_train_positions),
        pair_max_weights=_positive_weights(pair_max, selected_train_positions),
        false_min_weights=torch.ones(len(symbols), dtype=torch.float32),
        false_max_weights=torch.ones(len(symbols), dtype=torch.float32),
        market_positive_weight=market_negative / market_positive,
        epochs=args.base_epochs,
        learning_rate=args.learning_rate,
        pair_min_loss_weight=args.pair_min_loss_weight,
        pair_max_loss_weight=args.pair_max_loss_weight,
        false_min_loss_weight=0.0,
        false_max_loss_weight=0.0,
        best_pair_loss_weight=args.best_pair_loss_weight,
        market_loss_weight=args.market_loss_weight,
        peak_loss_weight=args.peak_loss_weight,
    )

    empty_labels = (pair_min, pair_max, false_min_zero, false_max_zero, market, best_pair, peak)
    base_full = _full_probability_matrix(
        base_model,
        standardized,
        empty_labels,
        all_positions,
        lookback_bars=args.lookback_bars,
        batch_size=args.batch_size,
    )
    false_source = bad_entry if args.false_label_mode == "bad-entry" else (actionable < 0.5)
    false_min = (
        (base_full["pair_min_probability"] >= args.false_label_threshold)
        & (false_source > 0.5)
    ).astype(np.float32)
    false_max = (
        (base_full["pair_max_probability"] >= args.false_label_threshold)
        & (false_source > 0.5)
    ).astype(np.float32)
    augmented = np.concatenate(
        [
            standardized,
            base_full["pair_min_probability"],
            base_full["pair_max_probability"],
            base_full["market_probability"].reshape(-1, 1),
            base_full["best_pair_probability"],
        ],
        axis=1,
    ).astype(np.float32)

    final_model = One4AllFalseMinMaxLstm(
        augmented.shape[1],
        len(symbols),
        hidden_size=args.hidden_size,
        lstm_layers=args.lstm_layers,
        ffn_width=args.ffn_width,
        ffn_layers=args.ffn_layers,
        dropout=args.dropout,
    )
    _train(
        final_model,
        _loader(
            augmented,
            pair_min,
            pair_max,
            false_min,
            false_max,
            market,
            best_pair,
            peak,
            selected_train_positions,
            lookback_bars=args.lookback_bars,
            batch_size=args.batch_size,
            shuffle=True,
        ),
        pair_min_weights=_positive_weights(pair_min, selected_train_positions),
        pair_max_weights=_positive_weights(pair_max, selected_train_positions),
        false_min_weights=_positive_weights(false_min, selected_train_positions),
        false_max_weights=_positive_weights(false_max, selected_train_positions),
        market_positive_weight=market_negative / market_positive,
        epochs=args.false_epochs,
        learning_rate=args.false_learning_rate,
        pair_min_loss_weight=args.pair_min_loss_weight,
        pair_max_loss_weight=args.pair_max_loss_weight,
        false_min_loss_weight=args.false_min_loss_weight,
        false_max_loss_weight=args.false_max_loss_weight,
        best_pair_loss_weight=args.best_pair_loss_weight,
        market_loss_weight=args.market_loss_weight,
        peak_loss_weight=args.peak_loss_weight,
    )

    final_full = _full_probability_matrix(
        final_model,
        augmented,
        (pair_min, pair_max, false_min, false_max, market, best_pair, peak),
        all_positions,
        lookback_bars=args.lookback_bars,
        batch_size=args.batch_size,
    )
    base_predictions = _build_prediction_frame(dataset, validation_positions, symbols, base_full, pair_min, pair_max, actionable)
    final_predictions = _build_prediction_frame(dataset, validation_positions, symbols, final_full, pair_min, pair_max, actionable)
    actual = _actual_rows(long_features, config)
    accepted = _accepted_candidates(
        final_predictions,
        actual,
        min_pair_min_probability=args.min_pair_min_probability,
        min_pair_max_probability=args.min_pair_max_probability,
        min_market_confidence=args.min_market_confidence,
        max_false_min_probability=args.max_false_min_probability,
        max_false_max_probability=args.max_false_max_probability,
        min_pair_score=args.min_pair_score,
        min_predicted_net_bps=args.min_predicted_net_bps,
    )
    featured_candles = pd.concat(
        [_add_symbol_features_and_labels(frame, config) for _, frame in candles.groupby("symbol", sort=False)],
        ignore_index=True,
    )
    lookup, index_lookup = _build_candle_lookup(featured_candles)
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
    hold_bps = _equal_weight_hold_bps(featured_candles, validation_start, end)
    trade_summary = _summarize_trades(trades, config)

    args.out.mkdir(parents=True, exist_ok=True)
    model_dir = args.out / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(base_model.state_dict(), model_dir / "base_false_minmax_lstm.pt")
    torch.save(final_model.state_dict(), model_dir / "final_false_minmax_lstm.pt")
    joblib.dump(scaler, model_dir / "base_scaler.joblib")
    base_predictions.to_csv(args.out / "base_validation_predictions.csv", index=False)
    final_predictions.to_csv(args.out / "validation_predictions.csv", index=False)
    accepted.to_csv(args.out / "accepted_candidates.csv", index=False)
    trades.to_csv(args.out / "validation_trades.csv", index=False)

    validation_pair_min = pair_min[validation_positions]
    validation_pair_max = pair_max[validation_positions]
    validation_false_min = false_min[validation_positions]
    validation_false_max = false_max[validation_positions]
    validation_market = market[validation_positions]
    final_pair_min = final_full["pair_min_probability"][validation_positions]
    final_pair_max = final_full["pair_max_probability"][validation_positions]
    final_false_min = final_full["false_min_probability"][validation_positions]
    final_false_max = final_full["false_max_probability"][validation_positions]
    final_market = final_full["market_probability"][validation_positions]
    summary = {
        "strategy": "one4all_staged_false_minmax_lstm",
        "status": "research_only_paper_backtest",
        "safety": "No broker-native requests or Binance mainnet order path; paper simulator only.",
        "config": asdict(config),
        "split": {
            "train_start": train_start.isoformat(),
            "validation_start": validation_start.isoformat(),
            "validation_end": end.isoformat(),
            "train_rows": int(len(selected_train_positions)),
            "uncapped_train_rows": int(len(train_positions)),
            "validation_rows": int(len(validation_positions)),
            "train_positive_rate": float(market[selected_train_positions].mean()),
            "validation_positive_rate": float(validation_market.mean()),
        },
        "architecture": {
            "symbols": symbols,
            "input_channels_base": int(standardized.shape[1]),
            "input_channels_augmented": int(augmented.shape[1]),
            "lookback_bars": args.lookback_bars,
            "lookback_minutes": args.lookback_bars * config.interval_minutes,
            "hidden_size": args.hidden_size,
            "lstm_layers": args.lstm_layers,
            "ffn_width": args.ffn_width,
            "ffn_layers": args.ffn_layers,
            "dropout": args.dropout,
            "base_epochs": args.base_epochs,
            "false_epochs": args.false_epochs,
            "false_label_threshold": args.false_label_threshold,
            "false_label_mode": args.false_label_mode,
            "max_buy_after_trough_bars": args.max_buy_after_trough_bars,
            "max_dip_distance_bps": args.max_dip_distance_bps,
            "min_future_net_bps": args.min_future_net_bps,
            "max_success_drawdown_bps": args.max_success_drawdown_bps,
            "stop_loss_bps": args.stop_loss_bps,
            "max_target_net_bps": args.max_target_net_bps,
        },
        "thresholds": {
            "min_pair_min_probability": args.min_pair_min_probability,
            "min_pair_max_probability": args.min_pair_max_probability,
            "min_market_confidence": args.min_market_confidence,
            "max_false_min_probability": args.max_false_min_probability,
            "max_false_max_probability": args.max_false_max_probability,
            "min_pair_score": args.min_pair_score,
            "min_predicted_net_bps": args.min_predicted_net_bps,
        },
        "metrics": {
            "market_auc": _safe_auc(validation_market.astype(int), final_market),
            "market_precision_at_050": float(
                precision_score(validation_market.astype(int), (final_market >= 0.5).astype(int), zero_division=0)
            ),
            "pair_min_mean_auc": _mean_pair_auc(validation_pair_min, final_pair_min),
            "pair_max_mean_auc": _mean_pair_auc(validation_pair_max, final_pair_max),
            "false_min_mean_auc": _mean_pair_auc(validation_false_min, final_false_min),
            "false_max_mean_auc": _mean_pair_auc(validation_false_max, final_false_max),
            "accepted_candidate_rows": int(len(accepted)),
            "accepted_label_precision": float(accepted["buy_signal"].mean()) if len(accepted) else 0.0,
            "accepted_target_before_stop_precision": float(accepted["target_before_stop"].mean())
            if len(accepted)
            else 0.0,
            "accepted_stop_rate": float(accepted["stop_hit_risk"].mean()) if len(accepted) else 0.0,
        },
        "backtest": {
            **trade_summary,
            "equal_weight_hold_bps": hold_bps,
            "return_vs_equal_weight_hold_bps": float(trade_summary["return_bps"] - hold_bps),
        },
        "artifacts": {
            "summary_json": str(args.out / "summary.json"),
            "base_validation_predictions_csv": str(args.out / "base_validation_predictions.csv"),
            "validation_predictions_csv": str(args.out / "validation_predictions.csv"),
            "accepted_candidates_csv": str(args.out / "accepted_candidates.csv"),
            "validation_trades_csv": str(args.out / "validation_trades.csv"),
            "models_dir": str(model_dir),
        },
        "note": (
            "Validation thresholds are fixed from CLI defaults unless changed by the caller. "
            "This is a staged label experiment, not a promoted live-trading strategy."
        ),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"backtest": summary["backtest"], "metrics": summary["metrics"], "summary": str(args.out / "summary.json")}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
