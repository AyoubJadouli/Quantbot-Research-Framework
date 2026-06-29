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
from sklearn.metrics import precision_score, recall_score, roc_auc_score

from quantbot.research.all4one import All4OneConfig, build_all4one_dataset
from quantbot.research.volume_perturbation import load_compact_candles


ONE4ALL_OUTPUT_SCHEMA = {
    "strategy_name": "one4all",
    "description": (
        "Single shared 10-pair sequence model. It consumes all pair OHLCV+indicator history "
        "and emits the shared market/min/max heads used to select one paper buy candidate."
    ),
    "heads": {
        "pair2buy": "10-way categorical head over the configured symbols.",
        "is_min": "Binary head for whether the current timestamp is an actionable cross-pair dip/minimum.",
        "is_max_pair1_to_pair10": "Per-pair binary heads for whether each pair reaches the modeled max/exit condition.",
        "is_blacklisted_pair1_to_pair10": (
            "Per-pair binary abstention heads for whether each pair matches a learned bad-setup/blacklist condition."
        ),
        "market_confidence": "Scalar confidence/quality head for whether any trade should be allowed.",
        "expected_peak_net_bps": "Auxiliary regression head retained for ranking and compatibility.",
    },
    "current_implementation_note": (
        "The current trainer maps is_min to the legacy buy_signal head, pair2buy to the symbol head, "
        "expected_peak_net_bps to the peak head, per-pair is_max heads to each pair's max/success label, "
        "per-pair blacklist heads to bad-setup labels, and market_confidence to the any-valid-setup label."
    ),
}

BLACKLIST_CASE_DESCRIPTIONS = {
    "stop_before_success": "Dip candidate hits the configured stop area before reaching the modeled exit target.",
    "deep_stop_tail": "Dip candidate has an unusually deep forward trough beyond the configured stop.",
    "no_target_deep_drawdown": "Dip candidate misses the success target and also violates success drawdown.",
    "weak_peak": "Dip candidate cannot reach even half of the minimum modeled future net bps.",
    "raw_peak_fee_fail": "The raw future peak is too weak after fees, even before sell-before-peak adjustment.",
    "heavy_4h_momentum_break": "Pair is in a large 4h breakdown at the candidate timestamp.",
    "sudden_1h_break": "Pair has both sharp 1h weakness and negative 4h context.",
    "high_vol_low_drawdown_rank": "Pair is among the deepest drawdowns while also among the highest-volatility names.",
    "market_breadth_crash": "Cross-pair market context is broad and weak at the candidate timestamp.",
    "volume_reversal_trap": "Volume spike appears with weak candle location and negative 1h momentum.",
}


class SequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        features: np.ndarray,
        buy: np.ndarray,
        symbol: np.ndarray,
        peak: np.ndarray,
        pair_max: np.ndarray,
        pair_blacklist: np.ndarray,
        indices: np.ndarray,
        lookback: int,
    ) -> None:
        self.features = features
        self.buy = buy
        self.symbol = symbol
        self.peak = peak
        self.pair_max = pair_max
        self.pair_blacklist = pair_blacklist
        self.indices = indices
        self.lookback = lookback

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        end = int(self.indices[item])
        start = end - self.lookback + 1
        return (
            torch.tensor(self.features[start : end + 1], dtype=torch.float32),
            torch.tensor(self.buy[end], dtype=torch.float32),
            torch.tensor(self.symbol[end], dtype=torch.long),
            torch.tensor(self.peak[end], dtype=torch.float32),
            torch.tensor(self.pair_max[end], dtype=torch.float32),
            torch.tensor(self.pair_blacklist[end], dtype=torch.float32),
        )


class ResidualFfnBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, width),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class One4AllMinMaxLstm(nn.Module):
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
        self.buy_head = nn.Linear(ffn_width, 1)
        self.symbol_head = nn.Linear(ffn_width, symbol_count)
        self.peak_head = nn.Linear(ffn_width, 1)
        self.pair_max_head = nn.Linear(ffn_width, symbol_count)
        self.pair_blacklist_head = nn.Linear(ffn_width, symbol_count)
        self.market_confidence_head = nn.Linear(ffn_width, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        projected = self.input_projection(self.input_norm(x))
        lstm_out, (hidden, _) = self.lstm(projected)
        pooled = lstm_out.mean(dim=1)
        last = hidden[-1]
        shared = self.shared(torch.cat([last, pooled], dim=1))
        return {
            "is_min_logit": self.buy_head(shared).squeeze(-1),
            "pair2buy_logit": self.symbol_head(shared),
            "expected_peak_net_bps": self.peak_head(shared).squeeze(-1),
            "is_max_pair_logit": self.pair_max_head(shared),
            "is_blacklisted_pair_logit": self.pair_blacklist_head(shared),
            "market_confidence_logit": self.market_confidence_head(shared).squeeze(-1),
        }


MultiPairLstmBestMin = One4AllMinMaxLstm


class One4AllMinMaxTransformer(nn.Module):
    def __init__(
        self,
        input_size: int,
        symbol_count: int,
        *,
        lookback_bars: int,
        ffn_width: int,
        transformer_layers: int,
        transformer_heads: int,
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
        self.position_embedding = nn.Parameter(torch.zeros(1, lookback_bars, ffn_width))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=ffn_width,
            nhead=transformer_heads,
            dim_feedforward=ffn_width * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        shared_width = ffn_width * 2
        self.shared = nn.Sequential(
            nn.LayerNorm(shared_width),
            nn.Linear(shared_width, ffn_width),
            nn.GELU(),
            nn.Dropout(dropout),
            *[ResidualFfnBlock(ffn_width, dropout) for _ in range(ffn_layers)],
        )
        self.buy_head = nn.Linear(ffn_width, 1)
        self.symbol_head = nn.Linear(ffn_width, symbol_count)
        self.peak_head = nn.Linear(ffn_width, 1)
        self.pair_max_head = nn.Linear(ffn_width, symbol_count)
        self.pair_blacklist_head = nn.Linear(ffn_width, symbol_count)
        self.market_confidence_head = nn.Linear(ffn_width, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        projected = self.input_projection(self.input_norm(x))
        encoded = self.encoder(projected + self.position_embedding[:, : projected.shape[1], :])
        pooled = encoded.mean(dim=1)
        last = encoded[:, -1, :]
        shared = self.shared(torch.cat([last, pooled], dim=1))
        return {
            "is_min_logit": self.buy_head(shared).squeeze(-1),
            "pair2buy_logit": self.symbol_head(shared),
            "expected_peak_net_bps": self.peak_head(shared).squeeze(-1),
            "is_max_pair_logit": self.pair_max_head(shared),
            "is_blacklisted_pair_logit": self.pair_blacklist_head(shared),
            "market_confidence_logit": self.market_confidence_head(shared).squeeze(-1),
        }


class One4AllMinMaxCnn(nn.Module):
    def __init__(
        self,
        input_size: int,
        symbol_count: int,
        *,
        ffn_width: int,
        cnn_layers: int,
        cnn_kernel_size: int,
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
        conv_layers: list[nn.Module] = []
        for layer_idx in range(cnn_layers):
            dilation = 2 ** layer_idx
            padding = dilation * (cnn_kernel_size - 1)
            conv_layers.extend(
                [
                    nn.ConstantPad1d((padding, 0), 0.0),
                    nn.Conv1d(ffn_width, ffn_width, kernel_size=cnn_kernel_size, dilation=dilation),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.BatchNorm1d(ffn_width),
                ]
            )
        self.cnn = nn.Sequential(*conv_layers)
        shared_width = ffn_width * 2
        self.shared = nn.Sequential(
            nn.LayerNorm(shared_width),
            nn.Linear(shared_width, ffn_width),
            nn.GELU(),
            nn.Dropout(dropout),
            *[ResidualFfnBlock(ffn_width, dropout) for _ in range(ffn_layers)],
        )
        self.buy_head = nn.Linear(ffn_width, 1)
        self.symbol_head = nn.Linear(ffn_width, symbol_count)
        self.peak_head = nn.Linear(ffn_width, 1)
        self.pair_max_head = nn.Linear(ffn_width, symbol_count)
        self.pair_blacklist_head = nn.Linear(ffn_width, symbol_count)
        self.market_confidence_head = nn.Linear(ffn_width, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        projected = self.input_projection(self.input_norm(x))
        encoded = self.cnn(projected.transpose(1, 2)).transpose(1, 2)
        pooled = encoded.mean(dim=1)
        last = encoded[:, -1, :]
        shared = self.shared(torch.cat([last, pooled], dim=1))
        return {
            "is_min_logit": self.buy_head(shared).squeeze(-1),
            "pair2buy_logit": self.symbol_head(shared),
            "expected_peak_net_bps": self.peak_head(shared).squeeze(-1),
            "is_max_pair_logit": self.pair_max_head(shared),
            "is_blacklisted_pair_logit": self.pair_blacklist_head(shared),
            "market_confidence_logit": self.market_confidence_head(shared).squeeze(-1),
        }


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def _mean_pair_auc(labels: np.ndarray, probabilities: np.ndarray) -> float | None:
    aucs = [
        auc
        for auc in (
            _safe_auc(labels[:, idx].astype(int), probabilities[:, idx])
            for idx in range(labels.shape[1])
        )
        if auc is not None
    ]
    return float(np.nanmean(aucs)) if aucs else None


def _standardize(train_x: np.ndarray, all_x: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return ((all_x - mean) / std).astype(np.float32), {"mean": mean.tolist(), "std": std.tolist()}


def _symbol_labels(dataset: pd.DataFrame, symbols: list[str]) -> np.ndarray:
    symbol_to_idx = {symbol: idx for idx, symbol in enumerate(symbols)}
    fallback = 0
    return np.array([symbol_to_idx.get(str(value), fallback) for value in dataset["best_symbol"]], dtype=np.int64)


def _pair_max_labels(
    long_features: pd.DataFrame,
    dataset: pd.DataFrame,
    symbols: list[str],
    min_future_net_bps: float,
    max_success_drawdown_bps: float | None = None,
) -> np.ndarray:
    per_symbol: list[pd.Series] = []
    for symbol in symbols:
        symbol_frame = long_features[long_features["symbol"].astype(str) == symbol].set_index("timestamp")
        label_mask = (
            symbol_frame["dip_candidate"].astype(bool)
            & (symbol_frame["future_peak_net_bps"].astype(float) >= min_future_net_bps)
        )
        if max_success_drawdown_bps is not None:
            label_mask = label_mask & (
                symbol_frame["future_trough_gross_bps"].astype(float) >= -float(max_success_drawdown_bps)
            )
        label = label_mask.astype(float)
        per_symbol.append(label.rename(symbol))
    wide = pd.concat(per_symbol, axis=1).reindex(pd.to_datetime(dataset["timestamp"], utc=True)).fillna(0.0)
    return wide.to_numpy(np.float32)


def _numeric_column(frame: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(default, index=frame.index, dtype=float)
    return frame[column].astype(float).replace([np.inf, -np.inf], np.nan).fillna(default)


def _pair_blacklist_labels(
    long_features: pd.DataFrame,
    dataset: pd.DataFrame,
    symbols: list[str],
    config: All4OneConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    per_symbol: list[pd.Series] = []
    total_by_case = {case_name: 0 for case_name in BLACKLIST_CASE_DESCRIPTIONS}
    total_by_symbol: dict[str, int] = {}
    by_symbol_case: dict[str, dict[str, int]] = {}
    for symbol in symbols:
        symbol_frame = long_features[long_features["symbol"].astype(str) == symbol].set_index("timestamp")
        candidate = symbol_frame["dip_candidate"].astype(bool)
        future_peak = _numeric_column(symbol_frame, "future_peak_net_bps")
        future_raw_peak = _numeric_column(symbol_frame, "future_raw_peak_net_bps")
        future_trough = _numeric_column(symbol_frame, "future_trough_gross_bps")
        ret_1h = _numeric_column(symbol_frame, "ret_1h_bps")
        ret_4h = _numeric_column(symbol_frame, "ret_4h_bps")
        drawdown_rank = _numeric_column(symbol_frame, "x_drawdown_rank", default=0.5)
        volatility_rank = _numeric_column(symbol_frame, "x_volatility_rank", default=0.5)
        market_ret_4h = _numeric_column(symbol_frame, "x_market_ret_4h_mean_bps")
        market_breadth = _numeric_column(symbol_frame, "x_market_breadth_1h", default=0.5)
        volume_z_1h = _numeric_column(symbol_frame, "volume_z_1h")
        close_location = _numeric_column(symbol_frame, "close_location_5m", default=0.5)
        case_masks = {
            "stop_before_success": (
                candidate
                & (future_trough <= -float(config.stop_loss_bps))
                & (future_peak < float(config.min_exit_net_bps))
            ),
            "deep_stop_tail": candidate & (future_trough <= -(float(config.stop_loss_bps) + 80.0)),
            "no_target_deep_drawdown": (
                candidate
                & (future_peak < float(config.min_future_net_bps))
                & (future_trough <= -float(config.max_success_drawdown_bps))
            ),
            "weak_peak": candidate & (future_peak < float(config.min_future_net_bps) * 0.5),
            "raw_peak_fee_fail": candidate & (future_raw_peak < float(config.min_future_net_bps)),
            "heavy_4h_momentum_break": candidate & (ret_4h <= -200.0),
            "sudden_1h_break": candidate & (ret_1h <= -120.0) & (ret_4h <= -80.0),
            "high_vol_low_drawdown_rank": candidate & (drawdown_rank <= 0.20) & (volatility_rank >= 0.80),
            "market_breadth_crash": candidate & (market_breadth <= 0.20) & (market_ret_4h <= -80.0),
            "volume_reversal_trap": (
                candidate
                & (volume_z_1h >= 1.5)
                & (close_location <= 0.35)
                & (ret_1h < 0.0)
            ),
        }
        symbol_case_counts = {case_name: int(mask.sum()) for case_name, mask in case_masks.items()}
        for case_name, count in symbol_case_counts.items():
            total_by_case[case_name] += count
        label = pd.concat(case_masks.values(), axis=1).any(axis=1).astype(float).rename(symbol)
        total_by_symbol[symbol] = int(label.sum())
        by_symbol_case[symbol] = symbol_case_counts
        per_symbol.append(label)
    wide = pd.concat(per_symbol, axis=1).reindex(pd.to_datetime(dataset["timestamp"], utc=True)).fillna(0.0)
    case_counts = {
        "descriptions": BLACKLIST_CASE_DESCRIPTIONS,
        "total_by_case": total_by_case,
        "total_by_symbol": total_by_symbol,
        "by_symbol_case": by_symbol_case,
    }
    return wide.to_numpy(np.float32), case_counts


def _train(
    model: MultiPairLstmBestMin,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    positive_weight: float,
    pair_max_positive_weights: torch.Tensor,
    pair_blacklist_positive_weights: torch.Tensor,
    epochs: int,
    learning_rate: float,
    symbol_loss_weight: float,
    peak_loss_weight: float,
    pair_max_loss_weight: float,
    blacklist_loss_weight: float,
    market_confidence_loss_weight: float,
    buy_loss_multiplier: float,
    focal_gamma: float,
) -> None:
    buy_loss = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([positive_weight * buy_loss_multiplier], dtype=torch.float32),
        reduction="none",
    )
    market_confidence_loss = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([positive_weight * buy_loss_multiplier], dtype=torch.float32),
        reduction="none",
    )
    pair_max_loss = nn.BCEWithLogitsLoss(pos_weight=pair_max_positive_weights, reduction="none")
    pair_blacklist_loss = nn.BCEWithLogitsLoss(pos_weight=pair_blacklist_positive_weights, reduction="none")
    symbol_loss = nn.CrossEntropyLoss()
    peak_loss = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=2e-3)
    model.train()
    for epoch in range(epochs):
        started = time.monotonic()
        total_loss = 0.0
        batches = 0
        for x, buy_y, symbol_y, peak_y, pair_max_y, pair_blacklist_y in loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(x)
            buy_logit = outputs["is_min_logit"]
            symbol_logit = outputs["pair2buy_logit"]
            peak_pred = outputs["expected_peak_net_bps"]
            pair_max_logit = outputs["is_max_pair_logit"]
            pair_blacklist_logit = outputs["is_blacklisted_pair_logit"]
            market_confidence_logit = outputs["market_confidence_logit"]
            per_row_buy_loss = buy_loss(buy_logit, buy_y)
            per_row_market_confidence_loss = market_confidence_loss(market_confidence_logit, buy_y)
            if focal_gamma > 0.0:
                probability = torch.sigmoid(buy_logit)
                pt = torch.where(buy_y > 0.5, probability, 1.0 - probability)
                per_row_buy_loss = per_row_buy_loss * torch.pow(1.0 - pt, focal_gamma)
                market_probability = torch.sigmoid(market_confidence_logit)
                market_pt = torch.where(buy_y > 0.5, market_probability, 1.0 - market_probability)
                per_row_market_confidence_loss = per_row_market_confidence_loss * torch.pow(1.0 - market_pt, focal_gamma)
            loss = per_row_buy_loss.mean()
            loss = loss + market_confidence_loss_weight * per_row_market_confidence_loss.mean()
            loss = loss + pair_max_loss_weight * pair_max_loss(pair_max_logit, pair_max_y).mean()
            loss = loss + blacklist_loss_weight * pair_blacklist_loss(pair_blacklist_logit, pair_blacklist_y).mean()
            buy_mask = buy_y > 0.5
            if bool(buy_mask.any()):
                loss = loss + symbol_loss_weight * symbol_loss(symbol_logit[buy_mask], symbol_y[buy_mask])
                loss = loss + peak_loss_weight * peak_loss(peak_pred[buy_mask], peak_y[buy_mask] / 100.0)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu())
            batches += 1
        print(
            json.dumps(
                {
                    "event": "epoch_complete",
                    "epoch": epoch + 1,
                    "epochs": epochs,
                    "avg_loss": total_loss / max(batches, 1),
                    "seconds": round(time.monotonic() - started, 2),
                    "batches": batches,
                },
                sort_keys=True,
            ),
            flush=True,
        )


def _cap_training_positions(
    positions: np.ndarray,
    buy: np.ndarray,
    *,
    max_sequences: int | None,
    min_positive_fraction: float,
    seed: int,
) -> np.ndarray:
    if max_sequences is None or max_sequences <= 0 or len(positions) <= max_sequences:
        return positions
    rng = np.random.default_rng(seed)
    positive_positions = positions[buy[positions] > 0.5]
    negative_positions = positions[buy[positions] <= 0.5]
    min_positive_count = int(max_sequences * min_positive_fraction)
    selected_positive_count = min(len(positive_positions), max(min_positive_count, min(len(positive_positions), max_sequences)))
    selected_negative_count = max_sequences - selected_positive_count
    if selected_negative_count > len(negative_positions):
        selected_negative_count = len(negative_positions)
        selected_positive_count = min(len(positive_positions), max_sequences - selected_negative_count)
    selected_positive = (
        rng.choice(positive_positions, size=selected_positive_count, replace=False)
        if selected_positive_count < len(positive_positions)
        else positive_positions
    )
    selected_negative = (
        rng.choice(negative_positions, size=selected_negative_count, replace=False)
        if selected_negative_count < len(negative_positions)
        else negative_positions
    )
    return np.sort(np.concatenate([selected_positive, selected_negative]))


def _predict(
    model: MultiPairLstmBestMin,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    buy_probabilities: list[np.ndarray] = []
    symbol_predictions: list[np.ndarray] = []
    peak_predictions: list[np.ndarray] = []
    pair_max_probabilities: list[np.ndarray] = []
    pair_blacklist_probabilities: list[np.ndarray] = []
    market_confidence_probabilities: list[np.ndarray] = []
    buy_labels: list[np.ndarray] = []
    symbol_labels: list[np.ndarray] = []
    with torch.no_grad():
        for x, buy_y, symbol_y, _, _, _ in loader:
            outputs = model(x)
            buy_logit = outputs["is_min_logit"]
            symbol_logit = outputs["pair2buy_logit"]
            peak_pred = outputs["expected_peak_net_bps"]
            buy_probabilities.append(torch.sigmoid(buy_logit).cpu().numpy())
            symbol_predictions.append(symbol_logit.argmax(dim=1).cpu().numpy())
            peak_predictions.append((peak_pred.cpu().numpy() * 100.0))
            pair_max_probabilities.append(torch.sigmoid(outputs["is_max_pair_logit"]).cpu().numpy())
            pair_blacklist_probabilities.append(torch.sigmoid(outputs["is_blacklisted_pair_logit"]).cpu().numpy())
            market_confidence_probabilities.append(torch.sigmoid(outputs["market_confidence_logit"]).cpu().numpy())
            buy_labels.append(buy_y.cpu().numpy())
            symbol_labels.append(symbol_y.cpu().numpy())
    return (
        np.concatenate(buy_probabilities),
        np.concatenate(symbol_predictions),
        np.concatenate(peak_predictions),
        np.concatenate(pair_max_probabilities),
        np.concatenate(pair_blacklist_probabilities),
        np.concatenate(market_confidence_probabilities),
        np.concatenate(buy_labels),
        np.concatenate(symbol_labels),
    )


def _threshold_frontier(
    buy_label: np.ndarray,
    buy_probability: np.ndarray,
    symbol_label: np.ndarray,
    symbol_prediction: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for threshold in np.arange(0.10, 0.96, 0.05):
        selected = buy_probability >= threshold
        selected_count = int(selected.sum())
        selected_true = selected & (buy_label > 0.5)
        rows.append(
            {
                "threshold": float(threshold),
                "selected": selected_count,
                "coverage": float(selected_count / max(len(buy_label), 1)),
                "buy_precision": float(buy_label[selected].mean()) if selected_count else 0.0,
                "buy_recall": float(recall_score(buy_label.astype(int), selected.astype(int), zero_division=0)),
                "symbol_accuracy_on_selected_true_buys": float(
                    (symbol_prediction[selected_true] == symbol_label[selected_true]).mean()
                )
                if bool(selected_true.any())
                else 0.0,
            }
        )
    return rows


def _one4all_threshold_frontier(
    buy_label: np.ndarray,
    buy_probability: np.ndarray,
    market_confidence_probability: np.ndarray,
    pair_max_probability: np.ndarray,
    pair_blacklist_probability: np.ndarray,
    symbol_label: np.ndarray,
    symbol_prediction: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    predicted_pair_max_probability = pair_max_probability[
        np.arange(len(pair_max_probability)),
        symbol_prediction.astype(int),
    ]
    predicted_pair_blacklist_probability = pair_blacklist_probability[
        np.arange(len(pair_blacklist_probability)),
        symbol_prediction.astype(int),
    ]
    for min_threshold in np.arange(0.50, 0.96, 0.05):
        for market_threshold in np.arange(0.40, 0.96, 0.05):
            for max_threshold in np.arange(0.40, 0.96, 0.05):
                for blacklist_threshold in np.arange(0.20, 1.01, 0.10):
                    selected = (
                        (buy_probability >= min_threshold)
                        & (market_confidence_probability >= market_threshold)
                        & (predicted_pair_max_probability >= max_threshold)
                        & (predicted_pair_blacklist_probability <= blacklist_threshold)
                    )
                    selected_count = int(selected.sum())
                    if selected_count == 0:
                        continue
                    selected_true = selected & (buy_label > 0.5)
                    rows.append(
                        {
                            "is_min_threshold": float(min_threshold),
                            "market_confidence_threshold": float(market_threshold),
                            "predicted_pair_max_threshold": float(max_threshold),
                            "max_pair_blacklist_probability": float(blacklist_threshold),
                            "selected": selected_count,
                            "coverage": float(selected_count / max(len(buy_label), 1)),
                            "win_precision": float(buy_label[selected].mean()),
                            "win_recall": float(recall_score(buy_label.astype(int), selected.astype(int), zero_division=0)),
                            "symbol_accuracy_on_selected_true_buys": float(
                                (symbol_prediction[selected_true] == symbol_label[selected_true]).mean()
                            )
                            if bool(selected_true.any())
                            else 0.0,
                        }
                    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="One4All single shared 10-pair sequence min/max trainer.")
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/one4all_minmax_lstm"))
    parser.add_argument("--train-months", type=float, default=9.0)
    parser.add_argument("--calibration-months", type=float, default=1.0)
    parser.add_argument("--validation-months", type=float, default=3.0)
    parser.add_argument("--lookback-bars", type=int, default=72)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--lstm-layers", type=int, default=3)
    parser.add_argument("--architecture", choices=("lstm", "transformer", "cnn"), default="lstm")
    parser.add_argument("--transformer-layers", type=int, default=3)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--cnn-layers", type=int, default=4)
    parser.add_argument("--cnn-kernel-size", type=int, default=3)
    parser.add_argument("--ffn-width", type=int, default=192)
    parser.add_argument("--ffn-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.0007)
    parser.add_argument("--symbol-loss-weight", type=float, default=0.45)
    parser.add_argument("--peak-loss-weight", type=float, default=0.10)
    parser.add_argument("--pair-max-loss-weight", type=float, default=0.25)
    parser.add_argument("--blacklist-loss-weight", type=float, default=0.35)
    parser.add_argument("--market-confidence-loss-weight", type=float, default=0.25)
    parser.add_argument("--buy-loss-multiplier", type=float, default=1.0)
    parser.add_argument("--focal-gamma", type=float, default=0.0)
    parser.add_argument("--max-train-sequences", type=int, default=0)
    parser.add_argument("--min-positive-fraction", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=20260624)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    config = replace(
        All4OneConfig(),
        train_months=args.train_months,
        calibration_months=args.calibration_months,
        validation_months=args.validation_months,
        min_buy_after_trough_bars=0,
        max_buy_after_trough_bars=1,
        min_future_net_bps=40.0,
        max_success_drawdown_bps=220.0,
        max_dip_distance_bps=30.0,
        stop_loss_bps=260.0,
        min_exit_net_bps=100.0,
        max_target_net_bps=260.0,
    )
    candles = load_compact_candles(args.candle_dir, interval="5m")
    symbols = sorted(candles["symbol"].unique().tolist())
    end = pd.Timestamp(candles["timestamp"].max()).tz_convert("UTC")
    validation_start = end - pd.Timedelta(days=30.4375 * config.validation_months)
    train_start = validation_start - pd.Timedelta(days=30.4375 * config.train_months)
    warmup = pd.Timedelta(hours=config.dip_lookback_hours + 24)
    candles = candles[(candles["timestamp"] >= train_start - warmup) & (candles["timestamp"] <= end)].copy()
    dataset, long_features, feature_columns = build_all4one_dataset(candles, config, symbols=symbols)
    dataset = dataset.sort_values("timestamp").reset_index(drop=True)
    feature_matrix = dataset[feature_columns].astype(np.float32).to_numpy()
    train_mask = (dataset["timestamp"] >= train_start) & (dataset["timestamp"] < validation_start)
    validation_mask = (dataset["timestamp"] >= validation_start) & (dataset["timestamp"] <= end)
    train_positions = np.flatnonzero(train_mask.to_numpy())
    validation_positions = np.flatnonzero(validation_mask.to_numpy())
    train_positions = train_positions[train_positions >= args.lookback_bars - 1]
    validation_positions = validation_positions[validation_positions >= args.lookback_bars - 1]
    if len(train_positions) < 500 or len(validation_positions) < 100:
        raise SystemExit(f"not enough sequence rows: train={len(train_positions)} validation={len(validation_positions)}")

    buy = dataset["buy_signal"].astype(float).to_numpy(np.float32)
    original_train_positions = train_positions
    train_positions = _cap_training_positions(
        train_positions,
        buy,
        max_sequences=args.max_train_sequences,
        min_positive_fraction=args.min_positive_fraction,
        seed=args.seed,
    )
    standardized, scaler = _standardize(feature_matrix[train_positions], feature_matrix)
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
    train_dataset = SequenceDataset(
        standardized,
        buy,
        symbol,
        peak,
        pair_max,
        pair_blacklist,
        train_positions,
        args.lookback_bars,
    )
    validation_dataset = SequenceDataset(
        standardized,
        buy,
        symbol,
        peak,
        pair_max,
        pair_blacklist,
        validation_positions,
        args.lookback_bars,
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False)

    positives = max(1.0, float(buy[train_positions].sum()))
    negatives = max(1.0, float(len(train_positions) - buy[train_positions].sum()))
    pair_max_positives = np.maximum(pair_max[train_positions].sum(axis=0), 1.0)
    pair_max_negatives = np.maximum(len(train_positions) - pair_max[train_positions].sum(axis=0), 1.0)
    pair_blacklist_positives = np.maximum(pair_blacklist[train_positions].sum(axis=0), 1.0)
    pair_blacklist_negatives = np.maximum(len(train_positions) - pair_blacklist[train_positions].sum(axis=0), 1.0)
    if args.architecture == "transformer":
        model = One4AllMinMaxTransformer(
            standardized.shape[1],
            len(symbols),
            lookback_bars=args.lookback_bars,
            ffn_width=args.ffn_width,
            transformer_layers=args.transformer_layers,
            transformer_heads=args.transformer_heads,
            ffn_layers=args.ffn_layers,
            dropout=args.dropout,
        )
    elif args.architecture == "cnn":
        model = One4AllMinMaxCnn(
            standardized.shape[1],
            len(symbols),
            ffn_width=args.ffn_width,
            cnn_layers=args.cnn_layers,
            cnn_kernel_size=args.cnn_kernel_size,
            ffn_layers=args.ffn_layers,
            dropout=args.dropout,
        )
    else:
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
        pair_max_positive_weights=torch.tensor(pair_max_negatives / pair_max_positives, dtype=torch.float32),
        pair_blacklist_positive_weights=torch.tensor(
            pair_blacklist_negatives / pair_blacklist_positives,
            dtype=torch.float32,
        ),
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
    buy_prediction = (buy_probability >= 0.5).astype(int)
    frontier = pd.DataFrame(
        _threshold_frontier(buy_label, buy_probability, symbol_label, symbol_prediction)
    )
    one4all_frontier = pd.DataFrame(
        _one4all_threshold_frontier(
            buy_label,
            buy_probability,
            market_confidence_probability,
            pair_max_probability,
            pair_blacklist_probability,
            symbol_label,
            symbol_prediction,
        )
    )
    viable_frontier = frontier[frontier["selected"] >= 25].copy()
    if not viable_frontier.empty:
        viable_frontier["score"] = (
            viable_frontier["buy_precision"]
            + 0.5 * viable_frontier["symbol_accuracy_on_selected_true_buys"]
            + np.minimum(viable_frontier["coverage"] * 8.0, 0.25)
        )
        best_threshold = viable_frontier.sort_values(
            ["score", "buy_precision", "symbol_accuracy_on_selected_true_buys"],
            ascending=[False, False, False],
        ).iloc[0].to_dict()
    else:
        best_threshold = None
    buy_mask = buy_label > 0.5
    selected_mask = buy_probability >= 0.75
    selected_buy_mask = selected_mask & buy_mask
    args.out.mkdir(parents=True, exist_ok=True)
    model_dir = args.out / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / f"one4all_minmax_{args.architecture}.pt")
    joblib.dump(scaler, model_dir / "scaler.joblib")
    predictions = dataset.iloc[validation_positions][["timestamp", "buy_signal", "best_symbol", "best_future_peak_net_bps"]].copy()
    predictions["buy_probability"] = buy_probability
    predictions["is_min_probability"] = buy_probability
    predictions["market_confidence"] = market_confidence_probability
    predictions["predicted_symbol"] = [symbols[int(idx)] for idx in symbol_prediction]
    predictions["pair2buy"] = predictions["predicted_symbol"]
    predictions["predicted_peak_net_bps"] = peak_prediction
    predictions["predicted_pair_blacklist_probability"] = pair_blacklist_probability[
        np.arange(len(pair_blacklist_probability)),
        symbol_prediction.astype(int),
    ]
    for idx, symbol_name in enumerate(symbols, start=1):
        predictions[f"is_max_pair{idx}_probability"] = pair_max_probability[:, idx - 1]
        predictions[f"is_max_{symbol_name}_probability"] = pair_max_probability[:, idx - 1]
        predictions[f"is_blacklisted_pair{idx}_probability"] = pair_blacklist_probability[:, idx - 1]
        predictions[f"is_blacklisted_{symbol_name}_probability"] = pair_blacklist_probability[:, idx - 1]
    predictions.to_csv(args.out / "validation_predictions.csv", index=False)
    frontier.to_csv(args.out / "buy_threshold_frontier.csv", index=False)
    one4all_frontier.to_csv(args.out / "one4all_threshold_frontier.csv", index=False)
    viable_one4all_frontier = one4all_frontier[one4all_frontier["selected"] >= 25].copy()
    best_one4all_threshold = None
    if not viable_one4all_frontier.empty:
        viable_one4all_frontier["score"] = (
            viable_one4all_frontier["win_precision"]
            + 0.5 * viable_one4all_frontier["symbol_accuracy_on_selected_true_buys"]
            + np.minimum(viable_one4all_frontier["coverage"] * 8.0, 0.25)
        )
        best_one4all_threshold = viable_one4all_frontier.sort_values(
            ["score", "win_precision", "symbol_accuracy_on_selected_true_buys", "selected"],
            ascending=[False, False, False, False],
        ).iloc[0].to_dict()
    summary = {
        "strategy": "one4all_single_model_minmax",
        "status": "research_only_sequence_model_test",
        "config": asdict(config),
        "output_schema": ONE4ALL_OUTPUT_SCHEMA,
        "architecture": {
            "architecture": args.architecture,
            "model_class": {
                "cnn": "One4AllMinMaxCnn",
                "lstm": "One4AllMinMaxLstm",
                "transformer": "One4AllMinMaxTransformer",
            }[args.architecture],
            "lookback_bars": args.lookback_bars,
            "lookback_minutes": args.lookback_bars * 5,
            "input_channels": int(standardized.shape[1]),
            "symbols": symbols,
            "hidden_size": args.hidden_size,
            "lstm_layers": args.lstm_layers,
            "transformer_layers": args.transformer_layers,
            "transformer_heads": args.transformer_heads,
            "cnn_layers": args.cnn_layers,
            "cnn_kernel_size": args.cnn_kernel_size,
            "ffn_width": args.ffn_width,
            "ffn_layers": args.ffn_layers,
            "dropout": args.dropout,
            "epochs": args.epochs,
            "buy_loss_multiplier": args.buy_loss_multiplier,
            "focal_gamma": args.focal_gamma,
            "symbol_loss_weight": args.symbol_loss_weight,
            "peak_loss_weight": args.peak_loss_weight,
            "pair_max_loss_weight": args.pair_max_loss_weight,
            "blacklist_loss_weight": args.blacklist_loss_weight,
            "market_confidence_loss_weight": args.market_confidence_loss_weight,
        },
        "split": {
            "train_start": train_start.isoformat(),
            "validation_start": validation_start.isoformat(),
            "validation_end": end.isoformat(),
            "train_rows": int(len(train_positions)),
            "uncapped_train_rows": int(len(original_train_positions)),
            "validation_rows": int(len(validation_positions)),
            "train_positive_rate": float(buy[train_positions].mean()),
            "validation_positive_rate": float(buy_label.mean()),
            "max_train_sequences": int(args.max_train_sequences),
            "min_positive_fraction": float(args.min_positive_fraction),
        },
        "metrics": {
            "buy_auc": _safe_auc(buy_label.astype(int), buy_probability),
            "buy_precision_at_050": float(precision_score(buy_label.astype(int), buy_prediction, zero_division=0)),
            "buy_precision_at_075": float(buy_label[selected_mask].mean()) if bool(selected_mask.any()) else 0.0,
            "market_confidence_auc": _safe_auc(buy_label.astype(int), market_confidence_probability),
            "buy_selected_at_075": int(selected_mask.sum()),
            "symbol_accuracy_on_true_buys": float((symbol_prediction[buy_mask] == symbol_label[buy_mask]).mean()) if bool(buy_mask.any()) else 0.0,
            "symbol_accuracy_on_selected_true_buys": float((symbol_prediction[selected_buy_mask] == symbol_label[selected_buy_mask]).mean()) if bool(selected_buy_mask.any()) else 0.0,
            "pair_max_mean_auc": _mean_pair_auc(pair_max[validation_positions], pair_max_probability),
            "pair_blacklist_mean_auc": _mean_pair_auc(pair_blacklist[validation_positions], pair_blacklist_probability),
            "best_threshold": best_threshold,
            "best_one4all_threshold": best_one4all_threshold,
        },
        "blacklist_labels": blacklist_case_counts,
        "artifacts": {
            "validation_predictions_csv": str(args.out / "validation_predictions.csv"),
            "buy_threshold_frontier_csv": str(args.out / "buy_threshold_frontier.csv"),
            "one4all_threshold_frontier_csv": str(args.out / "one4all_threshold_frontier.csv"),
            "models_dir": str(model_dir),
        },
        "note": (
            "Uses all 10-pair OHLCV+indicator wide inputs over a long sequence. "
            "Research-only; does not create broker-native orders."
        ),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"metrics": summary["metrics"], "summary": str(args.out / "summary.json")}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
