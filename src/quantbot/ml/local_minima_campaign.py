from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

ModelKind = Literal[
    "cnn",
    "gru",
    "lstm",
    "transformer",
    "cnn_gru",
    "attention_cnn_lstm",
]
ExtremumKind = Literal["minimum", "maximum"]

BASE_FEATURES = (
    "return_1",
    "return_3",
    "return_6",
    "return_12",
    "open_distance",
    "high_distance",
    "low_distance",
    "true_range",
    "atr_14",
    "realized_vol_12",
    "realized_vol_24",
    "low_distance_6",
    "low_distance_12",
    "low_distance_24",
    "high_distance_12",
    "rsi_14",
    "ema_gap",
    "macd_hist",
    "bollinger_z",
    "bollinger_width",
    "volume_z",
    "quote_volume_z",
    "trade_count_z",
    "taker_share",
    "body",
    "upper_wick",
    "lower_wick",
    "plr_short_slope",
    "plr_long_slope",
    "plr_curvature",
    "clock_sin",
    "clock_cos",
)


@dataclass(frozen=True)
class WindowSpec:
    bars: int
    rebound_bps: float

    @property
    def minutes(self) -> int:
        return self.bars * 5


@dataclass(frozen=True)
class PolicySpec:
    take_profit_bps: float = 60.0
    stop_loss_bps: float = 50.0
    round_trip_cost_bps: float = 31.0


@dataclass
class SymbolSamples:
    symbol: str
    timestamps: np.ndarray
    features: np.ndarray
    tabular: np.ndarray
    labels: np.ndarray
    policy_gross_bps: np.ndarray
    policy_net_bps: np.ndarray
    exit_rows: np.ndarray
    exit_reasons: np.ndarray
    plr_candidate: np.ndarray


@dataclass(frozen=True)
class SampleRefs:
    symbol_ids: np.ndarray
    rows: np.ndarray

    def __len__(self) -> int:
        return len(self.rows)


@dataclass(frozen=True)
class RobustSequenceScaler:
    median: np.ndarray
    scale: np.ndarray
    clip: float = 10.0

    @classmethod
    def fit(cls, samples: Sequence[SymbolSamples], refs: SampleRefs) -> RobustSequenceScaler:
        chunks = [
            samples[int(symbol_id)].features[int(row)]
            for symbol_id, row in zip(refs.symbol_ids, refs.rows, strict=True)
        ]
        values = np.asarray(chunks, dtype="float32")
        median = np.nanmedian(values, axis=0).astype("float32")
        lower = np.nanquantile(values, 0.25, axis=0).astype("float32")
        upper = np.nanquantile(values, 0.75, axis=0).astype("float32")
        scale = upper - lower
        scale[~np.isfinite(scale) | (scale < 1e-6)] = 1.0
        median[~np.isfinite(median)] = 0.0
        return cls(median=median, scale=scale)

    def transform(self, values: np.ndarray) -> np.ndarray:
        normalized = (values - self.median) / self.scale
        result = np.clip(np.nan_to_num(normalized), -self.clip, self.clip).astype("float32")
        return cast(np.ndarray, result)


class MinimaSequenceDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        samples: Sequence[SymbolSamples],
        refs: SampleRefs,
        scaler: RobustSequenceScaler,
        lookback: int,
    ) -> None:
        self.samples = samples
        self.refs = refs
        self.scaler = scaler
        self.lookback = lookback

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        symbol_id = int(self.refs.symbol_ids[index])
        row = int(self.refs.rows[index])
        sample = self.samples[symbol_id]
        sequence = sample.features[row - self.lookback + 1 : row + 1]
        x = self.scaler.transform(sequence)
        return {
            "x": torch.from_numpy(x),
            "label": torch.tensor(float(sample.labels[row]), dtype=torch.float32),
            "net": torch.tensor(float(sample.policy_net_bps[row]) / 100.0, dtype=torch.float32),
        }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator / denominator.replace(0.0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _rolling_z(series: pd.Series, bars: int) -> pd.Series:
    mean = series.rolling(bars, min_periods=bars).mean()
    std = series.rolling(bars, min_periods=bars).std(ddof=0)
    return _safe_divide(series - mean, std)


def _rsi(close: pd.Series, bars: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / bars, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / bars, adjust=False).mean()
    relative = _safe_divide(gain, loss)
    return (100.0 - 100.0 / (1.0 + relative)).fillna(50.0)


def build_causal_features(
    frame: pd.DataFrame, *, extremum: ExtremumKind = "minimum"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    required = {
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "trade_count",
        "taker_base",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"missing candle columns: {missing}")
    data = frame.sort_values("timestamp").reset_index(drop=True).copy()
    close = data["close"].astype(float)
    high = data["high"].astype(float)
    low = data["low"].astype(float)
    open_ = data["open"].astype(float)
    previous_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()], axis=1
    ).max(axis=1)
    ema_9 = close.ewm(span=9, adjust=False).mean()
    ema_21 = close.ewm(span=21, adjust=False).mean()
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    middle = close.rolling(20, min_periods=20).mean()
    deviation = close.rolling(20, min_periods=20).std(ddof=0)
    returns = close.pct_change()
    minutes = data["timestamp"].dt.hour * 60 + data["timestamp"].dt.minute

    features = pd.DataFrame(index=data.index)
    for bars in (1, 3, 6, 12):
        features[f"return_{bars}"] = close.pct_change(bars) * 10_000.0
    features["open_distance"] = (open_ / close - 1.0) * 10_000.0
    features["high_distance"] = (high / close - 1.0) * 10_000.0
    features["low_distance"] = (low / close - 1.0) * 10_000.0
    features["true_range"] = _safe_divide(true_range, close) * 10_000.0
    features["atr_14"] = _safe_divide(true_range.rolling(14).mean(), close) * 10_000.0
    features["realized_vol_12"] = returns.rolling(12).std(ddof=0) * 10_000.0
    features["realized_vol_24"] = returns.rolling(24).std(ddof=0) * 10_000.0
    for bars in (6, 12, 24):
        features[f"low_distance_{bars}"] = (
            close / low.rolling(bars, min_periods=bars).min() - 1.0
        ) * 10_000.0
    features["high_distance_12"] = (
        close / high.rolling(12, min_periods=12).max() - 1.0
    ) * 10_000.0
    features["rsi_14"] = _rsi(close)
    features["ema_gap"] = (ema_9 / ema_21 - 1.0) * 10_000.0
    features["macd_hist"] = _safe_divide(macd - macd_signal, close) * 10_000.0
    features["bollinger_z"] = _safe_divide(close - middle, deviation)
    features["bollinger_width"] = _safe_divide(4.0 * deviation, middle) * 10_000.0
    features["volume_z"] = _rolling_z(np.log1p(data["volume"].astype(float)), 24)
    features["quote_volume_z"] = _rolling_z(
        np.log1p(data["quote_volume"].astype(float)), 24
    )
    features["trade_count_z"] = _rolling_z(
        np.log1p(data["trade_count"].astype(float)), 24
    )
    features["taker_share"] = _safe_divide(
        data["taker_base"].astype(float), data["volume"].astype(float)
    )
    features["body"] = (close / open_ - 1.0) * 10_000.0
    features["upper_wick"] = _safe_divide(high - np.maximum(open_, close), close) * 10_000.0
    features["lower_wick"] = _safe_divide(np.minimum(open_, close) - low, close) * 10_000.0
    features["plr_short_slope"] = close.pct_change(3) * 10_000.0 / 3.0
    features["plr_long_slope"] = close.pct_change(12) * 10_000.0 / 12.0
    features["plr_curvature"] = features["plr_short_slope"] - features["plr_long_slope"]
    features["clock_sin"] = np.sin(2.0 * math.pi * minutes / 1440.0)
    features["clock_cos"] = np.cos(2.0 * math.pi * minutes / 1440.0)
    feature_values = features.loc[:, BASE_FEATURES].replace([np.inf, -np.inf], np.nan)

    summaries: list[pd.DataFrame] = [feature_values]
    extremum_distance = "low_distance_12" if extremum == "minimum" else "high_distance_12"
    summary_source = feature_values[
        [
            "return_1",
            "true_range",
            "realized_vol_12",
            extremum_distance,
            "rsi_14",
            "volume_z",
            "taker_share",
            "plr_curvature",
        ]
    ]
    for bars in (6, 12, 24, 48):
        rolling = summary_source.rolling(bars, min_periods=bars)
        summaries.append(rolling.mean().add_suffix(f"_mean_{bars}"))
        summaries.append(rolling.std(ddof=0).add_suffix(f"_std_{bars}"))
    tabular = pd.concat(summaries, axis=1).replace([np.inf, -np.inf], np.nan)
    if extremum == "minimum":
        plr_candidate = (
            (features["low_distance_12"] <= 20.0)
            & (features["plr_long_slope"] < 0.0)
            & (features["plr_curvature"] > -5.0)
        ).to_numpy(dtype=bool)
    else:
        plr_candidate = (
            (features["high_distance_12"] >= -20.0)
            & (features["plr_long_slope"] > 0.0)
            & (features["plr_curvature"] < 5.0)
        ).to_numpy(dtype=bool)
    return (
        feature_values.fillna(0.0).to_numpy(dtype="float32"),
        tabular.fillna(0.0).to_numpy(dtype="float32"),
        plr_candidate,
    )


def build_targets(
    frame: pd.DataFrame,
    window: WindowSpec,
    policy: PolicySpec,
    *,
    extremum: ExtremumKind = "minimum",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    low = frame["low"].to_numpy(dtype=float)
    high = frame["high"].to_numpy(dtype=float)
    open_ = frame["open"].to_numpy(dtype=float)
    size = len(frame)
    labels = np.zeros(size, dtype=bool)
    gross = np.full(size, np.nan, dtype="float32")
    net = np.full(size, np.nan, dtype="float32")
    exit_rows = np.full(size, -1, dtype="int64")
    reasons = np.full(size, "invalid", dtype="U8")
    bars = window.bars
    if size <= 2 * bars + 2:
        return labels, gross, net, exit_rows, reasons

    centers = np.arange(bars, size - bars)
    extrema_values = low if extremum == "minimum" else high
    centered = np.lib.stride_tricks.sliding_window_view(extrema_values, 2 * bars + 1)
    if extremum == "minimum":
        centered_extrema = centered.min(axis=1)
        labels[centers] = low[centers] <= centered_extrema * (1.0 + 1e-12)
    else:
        centered_extrema = centered.max(axis=1)
        labels[centers] = high[centers] >= centered_extrema * (1.0 - 1e-12)

    for row in range(bars, size - bars - 1):
        if extremum == "minimum":
            future_high = high[row + 1 : row + bars + 1]
            reversal = (float(np.max(future_high)) / low[row] - 1.0) * 10_000.0
        else:
            future_low = low[row + 1 : row + bars + 1]
            reversal = (1.0 - float(np.min(future_low)) / high[row]) * 10_000.0
        labels[row] = bool(labels[row] and reversal >= window.rebound_bps)
        anchor_price = open_[row + 1]
        direction = 1.0 if extremum == "minimum" else -1.0
        target = anchor_price * (1.0 + direction * policy.take_profit_bps / 10_000.0)
        stop = anchor_price * (1.0 - direction * policy.stop_loss_bps / 10_000.0)
        exit_row = row + bars + 1
        exit_price = open_[exit_row]
        reason = "timeout"
        for offset in range(1, bars + 1):
            candle_row = row + offset
            if extremum == "minimum":
                stop_hit = low[candle_row] <= stop
                target_hit = high[candle_row] >= target
            else:
                stop_hit = high[candle_row] >= stop
                target_hit = low[candle_row] <= target
            if stop_hit:
                exit_row = candle_row
                exit_price = stop
                reason = "stop"
                break
            if target_hit:
                exit_row = candle_row
                exit_price = target
                reason = "target"
                break
        if extremum == "minimum":
            gross_bps = (exit_price / anchor_price - 1.0) * 10_000.0
        else:
            gross_bps = (anchor_price / exit_price - 1.0) * 10_000.0
        gross[row] = gross_bps
        net[row] = gross_bps - policy.round_trip_cost_bps
        exit_rows[row] = exit_row
        reasons[row] = reason
    return labels, gross, net, exit_rows, reasons


def make_symbol_samples(
    symbol: str,
    frame: pd.DataFrame,
    window: WindowSpec,
    policy: PolicySpec,
    *,
    extremum: ExtremumKind = "minimum",
) -> SymbolSamples:
    features, tabular, candidate = build_causal_features(frame, extremum=extremum)
    labels, gross, net, exit_rows, reasons = build_targets(
        frame, window, policy, extremum=extremum
    )
    timestamps = frame["timestamp"].to_numpy(dtype="datetime64[ns]")
    return SymbolSamples(
        symbol=symbol,
        timestamps=timestamps,
        features=features,
        tabular=tabular,
        labels=labels,
        policy_gross_bps=gross,
        policy_net_bps=net,
        exit_rows=exit_rows,
        exit_reasons=reasons,
        plr_candidate=candidate,
    )


def split_refs(
    samples: Sequence[SymbolSamples],
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    lookback: int,
) -> SampleRefs:
    start64 = start.tz_convert("UTC").tz_localize(None).to_datetime64()
    end64 = end.tz_convert("UTC").tz_localize(None).to_datetime64()
    symbol_ids: list[np.ndarray] = []
    rows: list[np.ndarray] = []
    for symbol_id, sample in enumerate(samples):
        candidate_rows = np.arange(lookback - 1, len(sample.timestamps), dtype="int64")
        exit_rows = sample.exit_rows[candidate_rows]
        valid_exit = exit_rows >= 0
        exit_times = np.full(len(candidate_rows), np.datetime64("NaT"), dtype="datetime64[ns]")
        exit_times[valid_exit] = sample.timestamps[exit_rows[valid_exit]]
        mask = (
            (sample.timestamps[candidate_rows] >= start64)
            & (sample.timestamps[candidate_rows] < end64)
            & valid_exit
            & (exit_times < end64)
            & np.isfinite(sample.policy_net_bps[candidate_rows])
        )
        selected = candidate_rows[mask]
        rows.append(selected)
        symbol_ids.append(np.full(len(selected), symbol_id, dtype="int16"))
    return SampleRefs(symbol_ids=np.concatenate(symbol_ids), rows=np.concatenate(rows))


def balanced_training_refs(
    samples: Sequence[SymbolSamples],
    refs: SampleRefs,
    *,
    negative_ratio: int,
    maximum_rows: int,
    seed: int,
) -> SampleRefs:
    labels = labels_for_refs(samples, refs)
    rng = np.random.default_rng(seed)
    positive = np.flatnonzero(labels)
    negative = np.flatnonzero(~labels)
    if len(positive) == 0 or len(negative) == 0:
        raise ValueError("balanced training requires both positive and negative labels")
    positive_limit = max(maximum_rows // (negative_ratio + 1), 1)
    positive_count = min(len(positive), positive_limit)
    chosen_positive = rng.choice(positive, size=positive_count, replace=False)
    negative_count = min(len(negative), positive_count * negative_ratio)
    chosen_negative = rng.choice(negative, size=negative_count, replace=False)
    chosen = np.concatenate([chosen_positive, chosen_negative])
    rng.shuffle(chosen)
    return SampleRefs(symbol_ids=refs.symbol_ids[chosen], rows=refs.rows[chosen])


def tabular_for_refs(samples: Sequence[SymbolSamples], refs: SampleRefs) -> np.ndarray:
    return np.stack(
        [
            samples[int(symbol_id)].tabular[int(row)]
            for symbol_id, row in zip(refs.symbol_ids, refs.rows, strict=True)
        ]
    ).astype("float32")


def labels_for_refs(samples: Sequence[SymbolSamples], refs: SampleRefs) -> np.ndarray:
    return np.asarray(
        [
            samples[int(symbol_id)].labels[int(row)]
            for symbol_id, row in zip(refs.symbol_ids, refs.rows, strict=True)
        ],
        dtype=bool,
    )


class SequenceBottomModel(nn.Module):
    def __init__(
        self,
        kind: ModelKind,
        input_size: int,
        hidden_size: int = 32,
        dropout: float = 0.10,
        lookback: int = 48,
    ) -> None:
        super().__init__()
        self.kind = kind
        self.hidden_size = hidden_size
        self.input_projection = nn.Linear(input_size, hidden_size)
        self.position = nn.Parameter(torch.zeros(1, lookback, hidden_size))
        self.conv: nn.Module
        if kind in {"cnn", "cnn_gru", "attention_cnn_lstm"}:
            self.conv = nn.Sequential(
                nn.Conv1d(hidden_size, hidden_size, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1),
                nn.GELU(),
            )
        else:
            self.conv = nn.Identity()
        if kind in {"gru", "cnn_gru"}:
            self.recurrent: nn.Module | None = nn.GRU(
                hidden_size, hidden_size, batch_first=True
            )
        elif kind in {"lstm", "attention_cnn_lstm"}:
            self.recurrent = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        else:
            self.recurrent = None
        if kind == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=4,
                dim_feedforward=hidden_size * 2,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            self.transformer: nn.Module | None = nn.TransformerEncoder(
                layer, num_layers=1, enable_nested_tensor=False
            )
        else:
            self.transformer = None
        self.attention = nn.Linear(hidden_size, 1)
        self.trunk = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.event_head = nn.Linear(hidden_size, 1)
        self.net_head = nn.Linear(hidden_size, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.input_projection(x) + self.position[:, : x.shape[1]]
        if self.kind in {"cnn", "cnn_gru", "attention_cnn_lstm"}:
            encoded = self.conv(encoded.transpose(1, 2)).transpose(1, 2)
        if self.recurrent is not None:
            result = self.recurrent(encoded)
            encoded = result[0]
        elif self.transformer is not None:
            encoded = self.transformer(encoded)
        if self.kind in {"attention_cnn_lstm", "transformer"}:
            weights = torch.softmax(self.attention(encoded).squeeze(-1), dim=1)
            pooled = (encoded * weights.unsqueeze(-1)).sum(dim=1)
        elif self.kind == "cnn":
            pooled = encoded.mean(dim=1)
        else:
            pooled = encoded[:, -1]
        return cast(torch.Tensor, self.trunk(pooled))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        representation = self.encode(x)
        return {
            "event_logit": self.event_head(representation).squeeze(-1),
            "net": self.net_head(representation).squeeze(-1),
            "representation": representation,
        }


def multitask_loss(
    outputs: dict[str, torch.Tensor],
    labels: torch.Tensor,
    net: torch.Tensor,
    *,
    positive_weight: float,
    focal: bool,
) -> torch.Tensor:
    logits = outputs["event_logit"]
    if focal:
        probability = torch.sigmoid(logits)
        cross_entropy = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        probability_true = probability * labels + (1.0 - probability) * (1.0 - labels)
        alpha = 0.75 * labels + 0.25 * (1.0 - labels)
        event_loss = (alpha * (1.0 - probability_true).pow(2.0) * cross_entropy).mean()
    else:
        weight = torch.tensor(positive_weight, device=logits.device, dtype=logits.dtype)
        event_loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=weight)
    net_loss = F.smooth_l1_loss(outputs["net"], net)
    return event_loss + 0.20 * net_loss


def event_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    predicted = scores >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels.astype(int), predicted.astype(int), average="binary", zero_division=0
    )
    metrics = {
        "average_precision": float(average_precision_score(labels, scores)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "predicted_positive": float(predicted.sum()),
        "actual_positive": float(labels.sum()),
    }
    if len(np.unique(labels)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(labels, scores))
    else:
        metrics["roc_auc"] = -1.0
    return metrics


def simulate_policy(
    samples: Sequence[SymbolSamples],
    refs: SampleRefs,
    scores: np.ndarray,
    threshold: float,
    *,
    cost_bps: float,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for position, score in enumerate(scores):
        if score < threshold:
            continue
        symbol_id = int(refs.symbol_ids[position])
        row = int(refs.rows[position])
        sample = samples[symbol_id]
        exit_row = int(sample.exit_rows[row])
        rows.append(
            {
                "timestamp": sample.timestamps[row],
                "symbol": sample.symbol,
                "score": float(score),
                "anchor_row": row,
                "exit_timestamp": sample.timestamps[exit_row],
                "gross_bps": float(sample.policy_gross_bps[row]),
                "net_bps": float(sample.policy_gross_bps[row]) - cost_bps,
                "reason": str(sample.exit_reasons[row]),
            }
        )
    candidates = pd.DataFrame(rows)
    if candidates.empty:
        empty = pd.DataFrame(
            columns=[
                "timestamp",
                "symbol",
                "score",
                "anchor_row",
                "exit_timestamp",
                "gross_bps",
                "net_bps",
                "reason",
            ]
        )
        return _summarize_trades(empty), empty
    candidates = candidates.sort_values(
        ["timestamp", "score", "symbol"], ascending=[True, False, True]
    )
    selected: list[pd.Series] = []
    active_until = np.datetime64("NaT")
    for _, group in candidates.groupby("timestamp", sort=True):
        row = group.iloc[0]
        timestamp = np.datetime64(row["timestamp"])
        if not np.isnat(active_until) and timestamp <= active_until:
            continue
        selected.append(row)
        active_until = np.datetime64(row["exit_timestamp"])
    trades = pd.DataFrame(selected).reset_index(drop=True)
    return _summarize_trades(trades), trades


def _summarize_trades(trades: pd.DataFrame) -> dict[str, float | int]:
    if trades.empty:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "mean_net_bps": 0.0,
            "summed_net_bps": 0.0,
            "compounded_return_bps": 0.0,
            "maximum_drawdown_bps": 0.0,
            "final_equity": 100.0,
        }
    net = trades["net_bps"].to_numpy(dtype=float)
    factors = np.maximum(1.0 + net / 10_000.0, 1e-9)
    equity = 100.0 * np.cumprod(factors)
    running_high = np.maximum.accumulate(np.concatenate([[100.0], equity]))[1:]
    drawdown = equity / running_high - 1.0
    return {
        "trades": int(len(trades)),
        "wins": int((net > 0.0).sum()),
        "losses": int((net <= 0.0).sum()),
        "mean_net_bps": float(net.mean()),
        "summed_net_bps": float(net.sum()),
        "compounded_return_bps": float((equity[-1] / 100.0 - 1.0) * 10_000.0),
        "maximum_drawdown_bps": float(-drawdown.min() * 10_000.0),
        "final_equity": float(equity[-1]),
    }


def select_threshold(
    samples: Sequence[SymbolSamples],
    refs: SampleRefs,
    scores: np.ndarray,
    *,
    cost_bps: float,
    minimum_trades: int,
) -> tuple[float, dict[str, float | int], bool]:
    quantiles = (
        0.50,
        0.60,
        0.70,
        0.80,
        0.85,
        0.90,
        0.92,
        0.94,
        0.95,
        0.96,
        0.97,
        0.98,
        0.99,
        0.995,
    )
    candidates = sorted(set(float(np.quantile(scores, value)) for value in quantiles))
    evaluated: list[tuple[float, dict[str, float | int]]] = []
    for threshold in candidates:
        summary, _ = simulate_policy(samples, refs, scores, threshold, cost_bps=cost_bps)
        if int(summary["trades"]) >= minimum_trades:
            evaluated.append((threshold, summary))
    if not evaluated:
        threshold = float(np.quantile(scores, 0.90))
        summary, _ = simulate_policy(samples, refs, scores, threshold, cost_bps=cost_bps)
        return threshold, summary, False
    evaluated.sort(
        key=lambda item: (
            float(item[1]["compounded_return_bps"]),
            float(item[1]["mean_net_bps"]),
            -float(item[1]["maximum_drawdown_bps"]),
        ),
        reverse=True,
    )
    threshold, summary = evaluated[0]
    passed = (
        float(summary["compounded_return_bps"]) > 0.0
        and float(summary["mean_net_bps"]) > 0.0
        and float(summary["maximum_drawdown_bps"]) <= 1_000.0
    )
    return threshold, summary, passed


def localization_metrics(
    samples: Sequence[SymbolSamples],
    refs: SampleRefs,
    scores: np.ndarray,
    threshold: float,
    window_bars: int,
) -> dict[str, float | int]:
    distances: list[int] = []
    unmatched = 0
    for symbol_id in range(len(samples)):
        positions = np.flatnonzero(refs.symbol_ids == symbol_id)
        predicted_rows = refs.rows[positions][scores[positions] >= threshold]
        true_rows = refs.rows[positions][samples[symbol_id].labels[refs.rows[positions]]]
        for row in predicted_rows:
            if len(true_rows) == 0:
                unmatched += 1
                continue
            distance = int(np.min(np.abs(true_rows - row)))
            if distance <= window_bars:
                distances.append(distance)
            else:
                unmatched += 1
    return {
        "matched_predictions": len(distances),
        "unmatched_predictions": unmatched,
        "median_absolute_error_bars": float(np.median(distances)) if distances else -1.0,
        "median_absolute_error_minutes": float(np.median(distances) * 5.0)
        if distances
        else -1.0,
    }
