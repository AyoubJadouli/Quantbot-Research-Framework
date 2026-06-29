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
from sklearn.metrics import accuracy_score, mean_absolute_error, precision_score, roc_auc_score

from quantbot.research.all4one import All4OneConfig, _add_symbol_features_and_labels, build_all4one_dataset
from quantbot.research.volume_perturbation import load_compact_candles

from train_all4one_multipair_lstm_best_min import ResidualFfnBlock, _cap_training_positions, _standardize


class FirstTouchDataset(Dataset[tuple[torch.Tensor, ...]]):
    def __init__(
        self,
        features: np.ndarray,
        pair_min: np.ndarray,
        pair_sell30: np.ndarray,
        pair_peak: np.ndarray,
        pair_net: np.ndarray,
        pair_tail: np.ndarray,
        market: np.ndarray,
        best_pair: np.ndarray,
        best_peak: np.ndarray,
        indices: np.ndarray,
        lookback: int,
    ) -> None:
        self.features = features
        self.pair_min = pair_min
        self.pair_sell30 = pair_sell30
        self.pair_peak = pair_peak
        self.pair_net = pair_net
        self.pair_tail = pair_tail
        self.market = market
        self.best_pair = best_pair
        self.best_peak = best_peak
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
            torch.tensor(self.pair_sell30[end], dtype=torch.float32),
            torch.tensor(self.pair_peak[end], dtype=torch.float32),
            torch.tensor(self.pair_net[end], dtype=torch.float32),
            torch.tensor(self.pair_tail[end], dtype=torch.float32),
            torch.tensor(self.market[end], dtype=torch.float32),
            torch.tensor(self.best_pair[end], dtype=torch.long),
            torch.tensor(self.best_peak[end], dtype=torch.float32),
        )


class One4AllFirstTouchBestPeakLstm(nn.Module):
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
        self.pair_sell30_head = nn.Linear(ffn_width, symbol_count)
        self.pair_peak_head = nn.Linear(ffn_width, symbol_count)
        self.pair_net_head = nn.Linear(ffn_width, symbol_count)
        self.pair_tail_head = nn.Linear(ffn_width, symbol_count)
        self.best_pair_head = nn.Linear(ffn_width, symbol_count)
        self.market_head = nn.Linear(ffn_width, 1)
        self.best_peak_head = nn.Linear(ffn_width, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        projected = self.input_projection(self.input_norm(x))
        lstm_out, (hidden, _) = self.lstm(projected)
        pooled = lstm_out.mean(dim=1)
        last = hidden[-1]
        shared = self.shared(torch.cat([last, pooled], dim=1))
        return {
            "pair_min_logit": self.pair_min_head(shared),
            "pair_sell30_logit": self.pair_sell30_head(shared),
            "pair_peak": self.pair_peak_head(shared),
            "pair_net": self.pair_net_head(shared),
            "pair_tail_logit": self.pair_tail_head(shared),
            "best_pair_logit": self.best_pair_head(shared),
            "market_logit": self.market_head(shared).squeeze(-1),
            "best_peak": self.best_peak_head(shared).squeeze(-1),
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
    after_start = dataset["timestamp"] >= start
    before_end = dataset["timestamp"] <= end if inclusive_end else dataset["timestamp"] < end
    mask = after_start & before_end
    positions = np.flatnonzero(mask.to_numpy())
    return positions[positions >= lookback_bars - 1]


def _first_touch_outcomes_for_symbol(
    frame: pd.DataFrame,
    config: All4OneConfig,
    *,
    target_net_bps: float,
) -> pd.DataFrame:
    ordered = frame.sort_values("timestamp").reset_index(drop=True).copy()
    close = ordered["close"].astype(float).to_numpy()
    high = ordered["high"].astype(float).to_numpy()
    low = ordered["low"].astype(float).to_numpy()
    can_sell = np.zeros(len(ordered), dtype=np.float32)
    first_touch_net = np.zeros(len(ordered), dtype=np.float32)
    first_touch_reason: list[str] = ["insufficient_future"] * len(ordered)
    target_gross_bps = target_net_bps + config.roundtrip_fee_bps
    for idx in range(len(ordered)):
        if idx + config.peak_window_bars >= len(ordered):
            continue
        entry = close[idx]
        target_price = entry * (1.0 + target_gross_bps / 10000.0)
        stop_price = entry * (1.0 - config.stop_loss_bps / 10000.0)
        timeout_close = close[idx + config.peak_window_bars]
        timeout_net = (timeout_close / entry - 1.0) * 10000.0 - config.roundtrip_fee_bps
        first_touch_net[idx] = timeout_net
        first_touch_reason[idx] = "timeout_close"
        for future_idx in range(idx + 1, idx + config.peak_window_bars + 1):
            if low[future_idx] <= stop_price:
                first_touch_net[idx] = -config.stop_loss_bps - config.roundtrip_fee_bps
                first_touch_reason[idx] = "stop_loss"
                break
            if high[future_idx] >= target_price:
                first_touch_net[idx] = target_net_bps
                first_touch_reason[idx] = "target30_hit"
                can_sell[idx] = 1.0
                break
    ordered["first_touch_30_net_bps"] = first_touch_net
    ordered["first_touch_30_reason"] = first_touch_reason
    ordered["first_touch_sell30"] = can_sell
    return ordered


def _first_touch_labels(
    candles: pd.DataFrame,
    long_features: pd.DataFrame,
    dataset: pd.DataFrame,
    symbols: list[str],
    config: All4OneConfig,
    *,
    target_net_bps: float,
    tail_loss_bps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    timestamps = pd.to_datetime(dataset["timestamp"], utc=True)
    pair_min_frames: list[pd.Series] = []
    pair_sell_frames: list[pd.Series] = []
    pair_peak_frames: list[pd.Series] = []
    pair_net_frames: list[pd.Series] = []
    pair_tail_frames: list[pd.Series] = []
    first_touch_frames: list[pd.DataFrame] = []
    for symbol in symbols:
        candle_frame = candles[candles["symbol"].astype(str).str.upper() == symbol]
        first_touch = _first_touch_outcomes_for_symbol(candle_frame, config, target_net_bps=target_net_bps)
        feature_frame = long_features[long_features["symbol"].astype(str) == symbol].copy()
        merged = feature_frame.merge(
            first_touch[["timestamp", "first_touch_30_net_bps", "first_touch_30_reason", "first_touch_sell30"]],
            on="timestamp",
            how="left",
        ).set_index("timestamp")
        max_after_min_bars = (
            config.dip_lookback_bars
            if config.max_buy_after_trough_bars is None
            else config.max_buy_after_trough_bars
        )
        min_after_min_bars = max(1, int(config.min_buy_after_trough_bars))
        after_min_candidate = (
            (merged["dist_to_low_4h_bps"].astype(float) <= float(config.max_dip_distance_bps))
            & (merged["bars_since_low_4h"].astype(float) >= float(min_after_min_bars))
            & (merged["bars_since_low_4h"].astype(float) <= float(max_after_min_bars))
        )
        pair_min = after_min_candidate.astype(float)
        pair_sell30 = (after_min_candidate & (merged["first_touch_sell30"].fillna(0.0) > 0.5)).astype(float)
        pair_peak = merged["future_raw_peak_net_bps"].astype(float).fillna(0.0)
        pair_net = merged["first_touch_30_net_bps"].astype(float).fillna(0.0)
        pair_tail = (after_min_candidate & (pair_net <= -float(tail_loss_bps))).astype(float)
        pair_min_frames.append(pair_min.rename(symbol))
        pair_sell_frames.append(pair_sell30.rename(symbol))
        pair_peak_frames.append(pair_peak.rename(symbol))
        pair_net_frames.append(pair_net.rename(symbol))
        pair_tail_frames.append(pair_tail.rename(symbol))
        merged["after_min_candidate"] = after_min_candidate
        merged["tail_loss"] = pair_tail
        out = merged.reset_index()[[
            "timestamp",
            "symbol",
            "dip_candidate",
            "after_min_candidate",
            "bars_since_low_4h",
            "dist_to_low_4h_bps",
            "future_raw_peak_net_bps",
            "future_raw_peak_offset_bars",
            "future_trough_gross_bps",
            "first_touch_30_net_bps",
            "first_touch_30_reason",
            "first_touch_sell30",
            "tail_loss",
        ]].copy()
        first_touch_frames.append(out)
    pair_min = pd.concat(pair_min_frames, axis=1).reindex(timestamps).fillna(0.0).to_numpy(np.float32)
    pair_sell30 = pd.concat(pair_sell_frames, axis=1).reindex(timestamps).fillna(0.0).to_numpy(np.float32)
    pair_peak = pd.concat(pair_peak_frames, axis=1).reindex(timestamps).fillna(0.0).to_numpy(np.float32)
    pair_net = pd.concat(pair_net_frames, axis=1).reindex(timestamps).fillna(0.0).to_numpy(np.float32)
    pair_tail = pd.concat(pair_tail_frames, axis=1).reindex(timestamps).fillna(0.0).to_numpy(np.float32)
    market = (pair_sell30.max(axis=1) > 0.5).astype(np.float32)
    masked_peak = np.where(pair_sell30 > 0.5, pair_peak, -1.0e9)
    best_pair = masked_peak.argmax(axis=1).astype(np.int64)
    best_peak = np.where(market > 0.5, masked_peak[np.arange(len(masked_peak)), best_pair], 0.0).astype(np.float32)
    actual_long = pd.concat(first_touch_frames, ignore_index=True)
    return pair_min, pair_sell30, pair_peak, pair_net, pair_tail, market, best_pair, best_peak, actual_long


def _loader(
    features: np.ndarray,
    pair_min: np.ndarray,
    pair_sell30: np.ndarray,
    pair_peak: np.ndarray,
    pair_net: np.ndarray,
    pair_tail: np.ndarray,
    market: np.ndarray,
    best_pair: np.ndarray,
    best_peak: np.ndarray,
    positions: np.ndarray,
    *,
    lookback_bars: int,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        FirstTouchDataset(
            features,
            pair_min,
            pair_sell30,
            pair_peak,
            pair_net,
            pair_tail,
            market,
            best_pair,
            best_peak,
            positions,
            lookback_bars,
        ),
        batch_size=batch_size,
        shuffle=shuffle,
    )


def _train(
    model: One4AllFirstTouchBestPeakLstm,
    loader: DataLoader,
    *,
    pair_min_weights: torch.Tensor,
    pair_sell_weights: torch.Tensor,
    pair_tail_weights: torch.Tensor,
    market_positive_weight: float,
    epochs: int,
    learning_rate: float,
    pair_min_loss_weight: float,
    pair_sell_loss_weight: float,
    pair_net_loss_weight: float,
    pair_tail_loss_weight: float,
    best_pair_loss_weight: float,
    market_loss_weight: float,
    pair_peak_loss_weight: float,
    best_peak_loss_weight: float,
) -> None:
    pair_min_loss = nn.BCEWithLogitsLoss(pos_weight=pair_min_weights)
    pair_sell_loss = nn.BCEWithLogitsLoss(pos_weight=pair_sell_weights)
    pair_tail_loss = nn.BCEWithLogitsLoss(pos_weight=pair_tail_weights)
    market_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([market_positive_weight], dtype=torch.float32))
    best_pair_loss = nn.CrossEntropyLoss()
    peak_loss = nn.SmoothL1Loss(reduction="none")
    net_loss = nn.SmoothL1Loss(reduction="none")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=2e-3)
    model.train()
    for epoch in range(epochs):
        started = time.monotonic()
        total = 0.0
        batches = 0
        for x, pair_min_y, pair_sell_y, pair_peak_y, pair_net_y, pair_tail_y, market_y, best_pair_y, best_peak_y in loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(x)
            loss = pair_min_loss_weight * pair_min_loss(outputs["pair_min_logit"], pair_min_y)
            loss = loss + pair_sell_loss_weight * pair_sell_loss(outputs["pair_sell30_logit"], pair_sell_y)
            loss = loss + pair_tail_loss_weight * pair_tail_loss(outputs["pair_tail_logit"], pair_tail_y)
            loss = loss + market_loss_weight * market_loss(outputs["market_logit"], market_y)
            peak_weight = 0.15 + 0.35 * pair_min_y + 1.0 * pair_sell_y
            pair_peak_error = peak_loss(outputs["pair_peak"], pair_peak_y / 100.0) * peak_weight
            loss = loss + pair_peak_loss_weight * pair_peak_error.mean()
            net_weight = 0.10 + 1.00 * pair_min_y + 0.75 * pair_sell_y + 1.50 * pair_tail_y
            pair_net_error = net_loss(outputs["pair_net"], pair_net_y / 100.0) * net_weight
            loss = loss + pair_net_loss_weight * pair_net_error.mean()
            market_mask = market_y > 0.5
            if bool(market_mask.any()):
                loss = loss + best_pair_loss_weight * best_pair_loss(
                    outputs["best_pair_logit"][market_mask],
                    best_pair_y[market_mask],
                )
                loss = loss + best_peak_loss_weight * peak_loss(
                    outputs["best_peak"][market_mask],
                    best_peak_y[market_mask] / 100.0,
                ).mean()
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


def _predict(model: One4AllFirstTouchBestPeakLstm, loader: DataLoader) -> dict[str, np.ndarray]:
    model.eval()
    out: dict[str, list[np.ndarray]] = {
        "pair_min_probability": [],
        "pair_sell30_probability": [],
        "pair_peak_prediction": [],
        "pair_net_prediction": [],
        "pair_tail_probability": [],
        "best_pair_probability": [],
        "best_pair_prediction": [],
        "market_probability": [],
        "best_peak_prediction": [],
    }
    with torch.no_grad():
        for x, *_ in loader:
            outputs = model(x)
            best_pair_probability = torch.softmax(outputs["best_pair_logit"], dim=1)
            out["pair_min_probability"].append(torch.sigmoid(outputs["pair_min_logit"]).cpu().numpy())
            out["pair_sell30_probability"].append(torch.sigmoid(outputs["pair_sell30_logit"]).cpu().numpy())
            out["pair_peak_prediction"].append((outputs["pair_peak"].cpu().numpy() * 100.0))
            out["pair_net_prediction"].append((outputs["pair_net"].cpu().numpy() * 100.0))
            out["pair_tail_probability"].append(torch.sigmoid(outputs["pair_tail_logit"]).cpu().numpy())
            out["best_pair_probability"].append(best_pair_probability.cpu().numpy())
            out["best_pair_prediction"].append(best_pair_probability.argmax(dim=1).cpu().numpy())
            out["market_probability"].append(torch.sigmoid(outputs["market_logit"]).cpu().numpy())
            out["best_peak_prediction"].append((outputs["best_peak"].cpu().numpy() * 100.0))
    return {key: np.concatenate(values) for key, values in out.items()}


def _full_predictions(
    model: One4AllFirstTouchBestPeakLstm,
    features: np.ndarray,
    labels: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    positions: np.ndarray,
    *,
    lookback_bars: int,
    batch_size: int,
) -> dict[str, np.ndarray]:
    pair_min, pair_sell30, pair_peak, pair_net, pair_tail, market, best_pair, best_peak = labels
    scored = _predict(
        model,
        _loader(
            features,
            pair_min,
            pair_sell30,
            pair_peak,
            pair_net,
            pair_tail,
            market,
            best_pair,
            best_peak,
            positions,
            lookback_bars=lookback_bars,
            batch_size=batch_size,
            shuffle=False,
        ),
    )
    row_count = len(features)
    full: dict[str, np.ndarray] = {}
    for key, value in scored.items():
        full_value = np.zeros((row_count, *value.shape[1:]), dtype=np.float32)
        full_value[positions] = value.astype(np.float32)
        full[key] = full_value
    return full


def _build_prediction_frame(
    dataset: pd.DataFrame,
    positions: np.ndarray,
    symbols: list[str],
    predictions: dict[str, np.ndarray],
    pair_min: np.ndarray,
    pair_sell30: np.ndarray,
    pair_peak: np.ndarray,
    pair_net: np.ndarray,
    pair_tail: np.ndarray,
    market: np.ndarray,
    best_pair: np.ndarray,
    best_peak: np.ndarray,
) -> pd.DataFrame:
    frame = dataset.iloc[positions][["timestamp"]].copy()
    row_index = np.arange(len(positions))
    pair_min_probability = predictions["pair_min_probability"][positions]
    pair_sell_probability = predictions["pair_sell30_probability"][positions]
    pair_peak_prediction = predictions["pair_peak_prediction"][positions]
    pair_net_prediction = predictions["pair_net_prediction"][positions]
    pair_tail_probability = predictions["pair_tail_probability"][positions]
    best_pair_probability = predictions["best_pair_probability"][positions]
    market_probability = predictions["market_probability"][positions]
    peak_score = np.clip(pair_peak_prediction, 0.0, None) / 100.0
    net_score = np.clip(pair_net_prediction, -200.0, 300.0) / 100.0
    positive_net_score = 1.0 + np.clip(net_score, 0.0, None)
    tail_penalty = np.clip(1.0 - pair_tail_probability, 0.05, 1.0)
    combined = (
        market_probability.reshape(-1, 1)
        * pair_min_probability
        * pair_sell_probability
        * best_pair_probability
        * (1.0 + peak_score)
        * positive_net_score
        * tail_penalty
    )
    selected_idx = combined.argmax(axis=1)
    frame["predicted_symbol"] = [symbols[idx] for idx in selected_idx]
    frame["pair2buy"] = frame["predicted_symbol"]
    frame["buy_probability"] = market_probability
    frame["market_confidence"] = market_probability
    frame["predicted_best_pair_symbol"] = [symbols[idx] for idx in predictions["best_pair_prediction"][positions].astype(int)]
    frame["predicted_best_peak_net_bps"] = predictions["best_peak_prediction"][positions]
    frame["predicted_pair_min_probability"] = pair_min_probability[row_index, selected_idx]
    frame["predicted_pair_after_min_probability"] = pair_min_probability[row_index, selected_idx]
    frame["predicted_pair_sell30_probability"] = pair_sell_probability[row_index, selected_idx]
    frame["predicted_pair_probability"] = best_pair_probability[row_index, selected_idx]
    frame["predicted_peak_net_bps"] = pair_peak_prediction[row_index, selected_idx]
    frame["predicted_expected_net_bps"] = pair_net_prediction[row_index, selected_idx]
    frame["predicted_tail_loss_probability"] = pair_tail_probability[row_index, selected_idx]
    frame["selected_pair_score"] = combined[row_index, selected_idx]
    frame["actual_market_good_label"] = market[positions]
    frame["actual_best_pair_label"] = [symbols[idx] for idx in best_pair[positions].astype(int)]
    frame["actual_best_peak_net_bps_label"] = best_peak[positions]
    for idx, symbol in enumerate(symbols):
        frame[f"is_min_{symbol}_label"] = pair_min[positions, idx]
        frame[f"is_after_min_{symbol}_label"] = pair_min[positions, idx]
        frame[f"can_sell30_{symbol}_label"] = pair_sell30[positions, idx]
        frame[f"future_peak_{symbol}_label"] = pair_peak[positions, idx]
        frame[f"first_touch_net_{symbol}_label"] = pair_net[positions, idx]
        frame[f"tail_loss_{symbol}_label"] = pair_tail[positions, idx]
        frame[f"is_min_{symbol}_probability"] = pair_min_probability[:, idx]
        frame[f"is_after_min_{symbol}_probability"] = pair_min_probability[:, idx]
        frame[f"can_sell30_{symbol}_probability"] = pair_sell_probability[:, idx]
        frame[f"future_peak_{symbol}_prediction"] = pair_peak_prediction[:, idx]
        frame[f"expected_net_{symbol}_prediction"] = pair_net_prediction[:, idx]
        frame[f"tail_loss_{symbol}_probability"] = pair_tail_probability[:, idx]
    return frame


def _accepted_candidates(
    predictions: pd.DataFrame,
    actual_long: pd.DataFrame,
    *,
    min_pair_min_probability: float,
    min_pair_sell30_probability: float,
    min_market_confidence: float,
    min_pair_probability: float,
    min_pair_score: float,
    min_predicted_peak_net_bps: float,
    min_predicted_expected_net_bps: float,
    max_tail_loss_probability: float,
) -> pd.DataFrame:
    actual = actual_long.copy()
    actual["timestamp"] = pd.to_datetime(actual["timestamp"], utc=True)
    pred = predictions.copy()
    pred["timestamp"] = pd.to_datetime(pred["timestamp"], utc=True)
    merged = pred.merge(
        actual,
        left_on=["timestamp", "predicted_symbol"],
        right_on=["timestamp", "symbol"],
        how="inner",
    )
    accepted = merged[
        (merged["predicted_pair_min_probability"] >= min_pair_min_probability)
        & (merged["predicted_pair_sell30_probability"] >= min_pair_sell30_probability)
        & (merged["market_confidence"] >= min_market_confidence)
        & (merged["predicted_pair_probability"] >= min_pair_probability)
        & (merged["selected_pair_score"] >= min_pair_score)
        & (merged["predicted_peak_net_bps"] >= min_predicted_peak_net_bps)
        & (merged["predicted_expected_net_bps"] >= min_predicted_expected_net_bps)
        & (merged["predicted_tail_loss_probability"] <= max_tail_loss_probability)
    ].copy()
    accepted["high_mfe_probability"] = accepted["predicted_pair_sell30_probability"]
    accepted["stop_hit_risk_probability"] = accepted["predicted_tail_loss_probability"]
    return accepted.sort_values("timestamp").reset_index(drop=True)


def _simulate_trades(
    accepted: pd.DataFrame,
    candles: pd.DataFrame,
    config: All4OneConfig,
    *,
    target_net_bps: float,
    execution_target_mode: str,
    max_execution_target_bps: float,
) -> pd.DataFrame:
    lookup = {
        symbol: frame.sort_values("timestamp").reset_index(drop=True)
        for symbol, frame in candles.groupby("symbol", sort=False)
    }
    index_lookup = {
        symbol: {pd.Timestamp(ts): idx for idx, ts in enumerate(frame["timestamp"].tolist())}
        for symbol, frame in lookup.items()
    }
    cash = config.starting_cash_usdt
    next_allowed_ts = pd.Timestamp.min.tz_localize("UTC")
    trades_by_day: dict[pd.Timestamp, int] = {}
    rows: list[dict[str, Any]] = []
    for row in accepted.itertuples(index=False):
        ts = pd.Timestamp(row.timestamp)
        if ts < next_allowed_ts:
            continue
        day = ts.floor("D")
        if trades_by_day.get(day, 0) >= config.max_trades_per_day:
            continue
        symbol = str(row.predicted_symbol)
        frame = lookup.get(symbol)
        idx = index_lookup.get(symbol, {}).get(ts)
        if frame is None or idx is None or idx + config.peak_window_bars >= len(frame):
            continue
        entry_price = float(frame.at[idx, "close"])
        if execution_target_mode == "predicted_peak":
            trade_target_bps = min(
                max(float(row.predicted_peak_net_bps), target_net_bps),
                max_execution_target_bps,
            )
        else:
            trade_target_bps = target_net_bps
        target_price = entry_price * (1.0 + (trade_target_bps + config.roundtrip_fee_bps) / 10000.0)
        stop_price = entry_price * (1.0 - config.stop_loss_bps / 10000.0)
        exit_idx = idx + config.peak_window_bars
        exit_price = float(frame.at[exit_idx, "close"])
        exit_ts = frame.at[exit_idx, "timestamp"]
        exit_reason = "timeout_close"
        net_bps = (exit_price / entry_price - 1.0) * 10000.0 - config.roundtrip_fee_bps
        for future_idx in range(idx + 1, exit_idx + 1):
            if float(frame.at[future_idx, "low"]) <= stop_price:
                exit_price = stop_price
                exit_ts = frame.at[future_idx, "timestamp"]
                net_bps = -config.stop_loss_bps - config.roundtrip_fee_bps
                exit_reason = "stop_loss"
                break
            if float(frame.at[future_idx, "high"]) >= target_price:
                exit_price = target_price
                exit_ts = frame.at[future_idx, "timestamp"]
                net_bps = trade_target_bps
                exit_reason = "target_hit"
                break
        cash_before = cash
        cash = cash * (1.0 + net_bps / 10000.0)
        rows.append(
            {
                "entry_timestamp": ts,
                "exit_timestamp": exit_ts,
                "symbol": symbol,
                "entry_price": entry_price,
                "exit_price": float(exit_price),
                "buy_probability": float(row.buy_probability),
                "predicted_pair_sell30_probability": float(row.predicted_pair_sell30_probability),
                "predicted_pair_min_probability": float(row.predicted_pair_min_probability),
                "predicted_pair_probability": float(row.predicted_pair_probability),
                "predicted_peak_net_bps": float(row.predicted_peak_net_bps),
                "predicted_expected_net_bps": float(row.predicted_expected_net_bps),
                "predicted_tail_loss_probability": float(row.predicted_tail_loss_probability),
                "target_net_bps": float(trade_target_bps),
                "actual_can_sell30": int(row.first_touch_sell30),
                "actual_first_touch_30_net_bps": float(row.first_touch_30_net_bps),
                "actual_first_touch_30_reason": str(row.first_touch_30_reason),
                "actual_future_peak_net_bps": float(row.future_raw_peak_net_bps),
                "actual_future_trough_gross_bps": float(row.future_trough_gross_bps),
                "net_bps": float(net_bps),
                "return_usdt": float(cash - cash_before),
                "cash_before_usdt": float(cash_before),
                "cash_after_usdt": float(cash),
                "exit_reason": exit_reason,
                "is_win": bool(net_bps > 0.0),
            }
        )
        next_allowed_ts = pd.Timestamp(exit_ts)
        trades_by_day[day] = trades_by_day.get(day, 0) + 1
    trades = pd.DataFrame(rows)
    if trades.empty:
        trades["cum_net_bps"] = []
    else:
        trades["cum_net_bps"] = ((trades["cash_after_usdt"] / config.starting_cash_usdt) - 1.0) * 10000.0
    return trades


def _summarize_trades(trades: pd.DataFrame, config: All4OneConfig) -> dict[str, Any]:
    if trades.empty:
        return {
            "fills": 0,
            "active_trade_days": 0,
            "avg_fills_per_active_day": 0.0,
            "max_entry_gap_hours": None,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "return_bps": 0.0,
            "final_cash_usdt": config.starting_cash_usdt,
            "realized_loss_bps": 0.0,
            "stop_loss_count": 0,
            "worst_trade_bps": 0.0,
            "avg_trade_bps": 0.0,
        }
    wins = int((trades["net_bps"] > 0.0).sum())
    losses = int((trades["net_bps"] <= 0.0).sum())
    final_cash = float(trades["cash_after_usdt"].iloc[-1])
    entry_times = pd.to_datetime(trades["entry_timestamp"], utc=True).sort_values()
    entry_gaps = entry_times.diff().dropna().dt.total_seconds() / 3600.0
    return {
        "fills": int(len(trades)),
        "active_trade_days": int(entry_times.dt.floor("D").nunique()),
        "avg_fills_per_active_day": float(len(trades) / max(entry_times.dt.floor("D").nunique(), 1)),
        "max_entry_gap_hours": float(entry_gaps.max()) if len(entry_gaps) else None,
        "wins": wins,
        "losses": losses,
        "win_rate": float(wins / len(trades)),
        "return_bps": float((final_cash / config.starting_cash_usdt - 1.0) * 10000.0),
        "final_cash_usdt": final_cash,
        "realized_loss_bps": float(-trades.loc[trades["net_bps"] < 0.0, "net_bps"].sum()),
        "stop_loss_count": int((trades["exit_reason"] == "stop_loss").sum()),
        "worst_trade_bps": float(trades["net_bps"].min()),
        "avg_trade_bps": float(trades["net_bps"].mean()),
    }


def _equal_weight_hold_bps(candles: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> float:
    returns: list[float] = []
    for _, frame in candles.groupby("symbol", sort=False):
        sample = frame[(frame["timestamp"] >= start) & (frame["timestamp"] <= end)]
        if len(sample) >= 2:
            returns.append((float(sample["close"].iloc[-1]) / float(sample["close"].iloc[0]) - 1.0) * 10000.0)
    return float(np.mean(returns)) if returns else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Research-only One4All after-min first-touch best-peak LSTM.")
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/one4all_first_touch_best_peak_lstm"))
    parser.add_argument("--train-months", type=float, default=12.0)
    parser.add_argument("--validation-months", type=float, default=3.0)
    parser.add_argument("--symbol-limit", type=int, default=10)
    parser.add_argument("--lookback-bars", type=int, default=96)
    parser.add_argument("--window-hours", type=float, default=4.0)
    parser.add_argument("--min-buy-after-trough-bars", type=int, default=1)
    parser.add_argument("--max-buy-after-trough-bars", type=int, default=12)
    parser.add_argument("--max-dip-distance-bps", type=float, default=70.0)
    parser.add_argument("--target-net-bps", type=float, default=30.0)
    parser.add_argument("--stop-loss-bps", type=float, default=120.0)
    parser.add_argument("--tail-loss-bps", type=float, default=80.0)
    parser.add_argument("--max-execution-target-bps", type=float, default=180.0)
    parser.add_argument("--execution-target-mode", choices=("fixed30", "predicted_peak"), default="fixed30")
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--lstm-layers", type=int, default=3)
    parser.add_argument("--ffn-width", type=int, default=192)
    parser.add_argument("--ffn-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.00045)
    parser.add_argument("--max-train-sequences", type=int, default=36000)
    parser.add_argument("--min-positive-fraction", type=float, default=0.55)
    parser.add_argument("--pair-min-loss-weight", type=float, default=0.35)
    parser.add_argument("--pair-sell-loss-weight", type=float, default=1.20)
    parser.add_argument("--pair-net-loss-weight", type=float, default=0.40)
    parser.add_argument("--pair-tail-loss-weight", type=float, default=0.90)
    parser.add_argument("--best-pair-loss-weight", type=float, default=0.75)
    parser.add_argument("--market-loss-weight", type=float, default=0.70)
    parser.add_argument("--pair-peak-loss-weight", type=float, default=0.15)
    parser.add_argument("--best-peak-loss-weight", type=float, default=0.10)
    parser.add_argument("--min-pair-min-probability", type=float, default=0.35)
    parser.add_argument("--min-pair-sell30-probability", type=float, default=0.50)
    parser.add_argument("--min-market-confidence", type=float, default=0.35)
    parser.add_argument("--min-pair-probability", type=float, default=0.05)
    parser.add_argument("--min-pair-score", type=float, default=0.001)
    parser.add_argument("--min-predicted-peak-net-bps", type=float, default=30.0)
    parser.add_argument("--min-predicted-expected-net-bps", type=float, default=-20.0)
    parser.add_argument("--max-tail-loss-probability", type=float, default=0.75)
    parser.add_argument("--max-trades-per-day", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20260628)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    config = replace(
        All4OneConfig(),
        train_months=args.train_months,
        validation_months=args.validation_months,
        calibration_months=0.0,
        dip_lookback_hours=args.window_hours,
        peak_window_hours=args.window_hours,
        min_buy_after_trough_bars=args.min_buy_after_trough_bars,
        max_buy_after_trough_bars=args.max_buy_after_trough_bars,
        max_dip_distance_bps=args.max_dip_distance_bps,
        min_future_net_bps=args.target_net_bps,
        stop_loss_bps=args.stop_loss_bps,
        min_exit_net_bps=args.target_net_bps,
        max_target_net_bps=args.max_execution_target_bps,
        max_success_drawdown_bps=args.stop_loss_bps,
        max_trades_per_day=args.max_trades_per_day,
    )
    candles = load_compact_candles(args.candle_dir, interval="5m")
    symbols = sorted(candles["symbol"].astype(str).str.upper().unique().tolist())
    if args.symbol_limit > 0:
        symbols = symbols[: args.symbol_limit]
    if len(symbols) != 10:
        raise SystemExit(f"expected exactly 10 symbols, found {len(symbols)}: {symbols}")
    end = pd.Timestamp(candles["timestamp"].max()).tz_convert("UTC")
    validation_start = end - pd.Timedelta(days=30.4375 * args.validation_months)
    train_start = validation_start - pd.Timedelta(days=30.4375 * args.train_months)
    warmup = pd.Timedelta(hours=args.window_hours + 24)
    candles = candles[
        (candles["symbol"].astype(str).str.upper().isin(symbols))
        & (candles["timestamp"] >= train_start - warmup)
        & (candles["timestamp"] <= end)
    ].copy()
    dataset, long_features, feature_columns = build_all4one_dataset(candles, config, symbols=symbols)
    dataset = dataset.sort_values("timestamp").reset_index(drop=True)
    pair_min, pair_sell30, pair_peak, pair_net, pair_tail, market, best_pair, best_peak, actual_long = _first_touch_labels(
        candles,
        long_features,
        dataset,
        symbols,
        config,
        target_net_bps=args.target_net_bps,
        tail_loss_bps=args.tail_loss_bps,
    )
    feature_matrix = dataset[feature_columns].astype(np.float32).to_numpy()
    train_positions = _window_positions(dataset, start=train_start, end=validation_start, lookback_bars=args.lookback_bars)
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
    selected_train_positions = _cap_training_positions(
        train_positions,
        market,
        max_sequences=args.max_train_sequences,
        min_positive_fraction=args.min_positive_fraction,
        seed=args.seed,
    )
    standardized, scaler = _standardize(feature_matrix[selected_train_positions], feature_matrix)
    market_positive = max(1.0, float(market[selected_train_positions].sum()))
    market_negative = max(1.0, float(len(selected_train_positions) - market[selected_train_positions].sum()))
    model = One4AllFirstTouchBestPeakLstm(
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
        _loader(
            standardized,
            pair_min,
            pair_sell30,
            pair_peak,
            pair_net,
            pair_tail,
            market,
            best_pair,
            best_peak,
            selected_train_positions,
            lookback_bars=args.lookback_bars,
            batch_size=args.batch_size,
            shuffle=True,
        ),
        pair_min_weights=_positive_weights(pair_min, selected_train_positions),
        pair_sell_weights=_positive_weights(pair_sell30, selected_train_positions),
        pair_tail_weights=_positive_weights(pair_tail, selected_train_positions),
        market_positive_weight=market_negative / market_positive,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        pair_min_loss_weight=args.pair_min_loss_weight,
        pair_sell_loss_weight=args.pair_sell_loss_weight,
        pair_net_loss_weight=args.pair_net_loss_weight,
        pair_tail_loss_weight=args.pair_tail_loss_weight,
        best_pair_loss_weight=args.best_pair_loss_weight,
        market_loss_weight=args.market_loss_weight,
        pair_peak_loss_weight=args.pair_peak_loss_weight,
        best_peak_loss_weight=args.best_peak_loss_weight,
    )
    predictions_full = _full_predictions(
        model,
        standardized,
        (pair_min, pair_sell30, pair_peak, pair_net, pair_tail, market, best_pair, best_peak),
        all_positions,
        lookback_bars=args.lookback_bars,
        batch_size=args.batch_size,
    )
    prediction_frame = _build_prediction_frame(
        dataset,
        validation_positions,
        symbols,
        predictions_full,
        pair_min,
        pair_sell30,
        pair_peak,
        pair_net,
        pair_tail,
        market,
        best_pair,
        best_peak,
    )
    accepted = _accepted_candidates(
        prediction_frame,
        actual_long,
        min_pair_min_probability=args.min_pair_min_probability,
        min_pair_sell30_probability=args.min_pair_sell30_probability,
        min_market_confidence=args.min_market_confidence,
        min_pair_probability=args.min_pair_probability,
        min_pair_score=args.min_pair_score,
        min_predicted_peak_net_bps=args.min_predicted_peak_net_bps,
        min_predicted_expected_net_bps=args.min_predicted_expected_net_bps,
        max_tail_loss_probability=args.max_tail_loss_probability,
    )
    trades = _simulate_trades(
        accepted,
        candles,
        config,
        target_net_bps=args.target_net_bps,
        execution_target_mode=args.execution_target_mode,
        max_execution_target_bps=args.max_execution_target_bps,
    )
    trade_summary = _summarize_trades(trades, config)
    hold_bps = _equal_weight_hold_bps(candles, validation_start, end)

    validation_market = market[validation_positions]
    validation_best_pair = best_pair[validation_positions]
    validation_pair_min = pair_min[validation_positions]
    validation_pair_sell30 = pair_sell30[validation_positions]
    validation_pair_peak = pair_peak[validation_positions]
    validation_pair_net = pair_net[validation_positions]
    validation_pair_tail = pair_tail[validation_positions]
    predicted_market = predictions_full["market_probability"][validation_positions]
    predicted_pair_min = predictions_full["pair_min_probability"][validation_positions]
    predicted_pair_sell30 = predictions_full["pair_sell30_probability"][validation_positions]
    predicted_pair_peak = predictions_full["pair_peak_prediction"][validation_positions]
    predicted_pair_net = predictions_full["pair_net_prediction"][validation_positions]
    predicted_pair_tail = predictions_full["pair_tail_probability"][validation_positions]
    predicted_best_pair = predictions_full["best_pair_prediction"][validation_positions].astype(int)
    positive_mask = validation_market > 0.5
    args.out.mkdir(parents=True, exist_ok=True)
    model_dir = args.out / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "first_touch_best_peak_lstm.pt")
    joblib.dump(scaler, model_dir / "scaler.joblib")
    prediction_frame.to_csv(args.out / "validation_predictions.csv", index=False)
    accepted.to_csv(args.out / "accepted_candidates.csv", index=False)
    trades.to_csv(args.out / "validation_trades.csv", index=False)
    actual_long.to_csv(args.out / "first_touch_actual_rows.csv", index=False)
    summary = {
        "strategy": "one4all_after_min_first_touch_best_peak_lstm",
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
            "train_market_good_rate": float(market[selected_train_positions].mean()),
            "validation_market_good_rate": float(validation_market.mean()),
            "train_pair_sell30_rate": float(pair_sell30[selected_train_positions].mean()),
            "validation_pair_sell30_rate": float(validation_pair_sell30.mean()),
        },
        "architecture": {
            "symbols": symbols,
            "input_channels": int(standardized.shape[1]),
            "lookback_bars": args.lookback_bars,
            "lookback_minutes": args.lookback_bars * config.interval_minutes,
            "hidden_size": args.hidden_size,
            "lstm_layers": args.lstm_layers,
            "ffn_width": args.ffn_width,
            "ffn_layers": args.ffn_layers,
            "dropout": args.dropout,
            "epochs": args.epochs,
            "target_net_bps": args.target_net_bps,
            "execution_target_mode": args.execution_target_mode,
            "tail_loss_bps": args.tail_loss_bps,
            "entry_label": "after_min_candidate",
            "min_buy_after_trough_bars": args.min_buy_after_trough_bars,
            "max_buy_after_trough_bars": args.max_buy_after_trough_bars,
        },
        "thresholds": {
            "min_pair_min_probability": args.min_pair_min_probability,
            "min_pair_sell30_probability": args.min_pair_sell30_probability,
            "min_market_confidence": args.min_market_confidence,
            "min_pair_probability": args.min_pair_probability,
            "min_pair_score": args.min_pair_score,
            "min_predicted_peak_net_bps": args.min_predicted_peak_net_bps,
            "min_predicted_expected_net_bps": args.min_predicted_expected_net_bps,
            "max_tail_loss_probability": args.max_tail_loss_probability,
        },
        "metrics": {
            "market_auc": _safe_auc(validation_market.astype(int), predicted_market),
            "market_precision_at_050": float(
                precision_score(validation_market.astype(int), (predicted_market >= 0.5).astype(int), zero_division=0)
            ),
            "pair_min_mean_auc": _mean_pair_auc(validation_pair_min, predicted_pair_min),
            "pair_sell30_mean_auc": _mean_pair_auc(validation_pair_sell30, predicted_pair_sell30),
            "pair_tail_mean_auc": _mean_pair_auc(validation_pair_tail, predicted_pair_tail),
            "best_pair_accuracy_on_market_good": float(
                accuracy_score(validation_best_pair[positive_mask], predicted_best_pair[positive_mask])
            )
            if bool(positive_mask.any())
            else 0.0,
            "pair_peak_mae_bps": float(mean_absolute_error(validation_pair_peak.reshape(-1), predicted_pair_peak.reshape(-1))),
            "pair_expected_net_mae_bps": float(mean_absolute_error(validation_pair_net.reshape(-1), predicted_pair_net.reshape(-1))),
            "accepted_candidate_rows": int(len(accepted)),
            "accepted_can_sell30_precision": float(accepted["first_touch_sell30"].mean()) if len(accepted) else 0.0,
            "accepted_min_precision": float(accepted["dip_candidate"].mean()) if len(accepted) else 0.0,
            "accepted_after_min_precision": float(accepted["after_min_candidate"].mean()) if len(accepted) else 0.0,
            "accepted_tail_loss_rate": float(accepted["tail_loss"].mean()) if len(accepted) else 0.0,
            "accepted_avg_bars_since_low_4h": float(accepted["bars_since_low_4h"].mean()) if len(accepted) else 0.0,
            "accepted_avg_future_peak_net_bps": float(accepted["future_raw_peak_net_bps"].mean()) if len(accepted) else 0.0,
            "accepted_avg_actual_first_touch_net_bps": float(accepted["first_touch_30_net_bps"].mean()) if len(accepted) else 0.0,
            "accepted_avg_predicted_expected_net_bps": float(accepted["predicted_expected_net_bps"].mean()) if len(accepted) else 0.0,
            "accepted_avg_predicted_tail_loss_probability": float(accepted["predicted_tail_loss_probability"].mean()) if len(accepted) else 0.0,
        },
        "backtest": {
            **trade_summary,
            "equal_weight_hold_bps": hold_bps,
            "return_vs_equal_weight_hold_bps": float(trade_summary["return_bps"] - hold_bps),
        },
        "artifacts": {
            "summary_json": str(args.out / "summary.json"),
            "validation_predictions_csv": str(args.out / "validation_predictions.csv"),
            "accepted_candidates_csv": str(args.out / "accepted_candidates.csv"),
            "validation_trades_csv": str(args.out / "validation_trades.csv"),
            "first_touch_actual_rows_csv": str(args.out / "first_touch_actual_rows.csv"),
            "models_dir": str(model_dir),
        },
        "note": "Single shared 10-pair model; labels are after-min first-touch +30 bps viability and best next-4h peak among viable after-min pairs.",
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"backtest": summary["backtest"], "metrics": summary["metrics"], "summary": str(args.out / "summary.json")}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
