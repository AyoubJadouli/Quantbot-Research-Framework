from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

Timeframe = Literal["1m", "1h"]


@dataclass(frozen=True)
class FeatureFrame:
    timestamps_ns: NDArray[np.int64]
    values: NDArray[np.float32]
    names: tuple[str, ...]
    bars: pd.DataFrame


@dataclass(frozen=True)
class RobustScaler:
    median: NDArray[np.float32]
    scale: NDArray[np.float32]
    clip: float = 8.0

    def transform(self, values: np.ndarray) -> NDArray[np.float32]:
        array = np.asarray(values, dtype=np.float32)
        if array.shape[-1] != len(self.median):
            raise ValueError("feature count does not match scaler")
        result = (array - self.median) / self.scale
        return np.asarray(np.clip(result, -self.clip, self.clip), dtype=np.float32)

    def to_dict(self) -> dict[str, object]:
        return {
            "median": self.median.tolist(),
            "scale": self.scale.tolist(),
            "clip": self.clip,
        }


@dataclass(frozen=True)
class ExtremaLabels:
    low_class: NDArray[np.int64]
    high_class: NDArray[np.int64]
    low_offset: NDArray[np.int64]
    high_offset: NDArray[np.int64]
    range_bps: NDArray[np.float32]


@dataclass(frozen=True)
class ExtremaLSTMConfig:
    feature_count: int
    lookback: int
    timing_classes: int
    projection_size: int = 32
    hidden_size: int = 32
    head_size: int = 48
    recurrent_layers: int = 1
    dropout: float = 0.10
    seed: int = 20260709

    def __post_init__(self) -> None:
        integer_values = (
            self.feature_count,
            self.lookback,
            self.timing_classes,
            self.projection_size,
            self.hidden_size,
            self.head_size,
            self.recurrent_layers,
        )
        if any(value < 1 for value in integer_values):
            raise ValueError("model dimensions must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 2
    batch_size: int = 256
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    gradient_clip: float = 1.0
    torch_threads: int = 8
    class_balance: bool = False
    class_weight_cap: float = 4.0
    seed: int = 20260709

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1 or self.torch_threads < 1:
            raise ValueError("epochs, batch size, and torch threads must be positive")
        if self.learning_rate <= 0.0 or self.weight_decay < 0.0:
            raise ValueError("invalid optimizer settings")
        if self.gradient_clip <= 0.0:
            raise ValueError("gradient clip must be positive")
        if self.class_weight_cap < 1.0:
            raise ValueError("class weight cap must be at least one")


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    total_loss: float
    low_cross_entropy: float
    high_cross_entropy: float
    range_huber: float
    rows: int


@dataclass(frozen=True)
class TimingPredictions:
    anchors: NDArray[np.int64]
    low_class: NDArray[np.int64]
    high_class: NDArray[np.int64]
    low_confidence: NDArray[np.float32]
    high_confidence: NDArray[np.float32]
    low_margin: NDArray[np.float32]
    high_margin: NDArray[np.float32]
    low_entropy: NDArray[np.float32]
    high_entropy: NDArray[np.float32]
    predicted_range_bps: NDArray[np.float32]


@dataclass(frozen=True)
class DailySchedule:
    low_anchor_hour: int
    high_anchor_hour: int
    entry_minute: int
    exit_minute: int
    low_hour_was_capped: bool
    high_hour_was_capped: bool


@dataclass(frozen=True)
class SelectorPredictions:
    predicted_net_bps: NDArray[np.float64]
    prediction_dispersion_bps: NDArray[np.float64]
    good_probability: NDArray[np.float64]
    score: NDArray[np.float64]


def _zscore(values: pd.Series, window: int) -> pd.Series:
    mean = values.rolling(window, min_periods=window).mean()
    std = values.rolling(window, min_periods=window).std(ddof=0)
    result = (values - mean) / std.replace(0.0, np.nan)
    return result.mask(std.eq(0.0), 0.0)


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(
        alpha=1.0 / period, adjust=False, min_periods=period
    ).mean()
    loss = (-delta.clip(upper=0.0)).ewm(
        alpha=1.0 / period, adjust=False, min_periods=period
    ).mean()
    relative = gain / loss.replace(0.0, np.nan)
    result = 100.0 - 100.0 / (1.0 + relative)
    return result.fillna(50.0)


def aggregate_hourly(candles: pd.DataFrame) -> pd.DataFrame:
    """Aggregate complete UTC one-minute candles into left-labeled one-hour bars."""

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
        "taker_quote",
    }
    missing = required.difference(candles.columns)
    if missing:
        raise ValueError(f"candles are missing columns: {sorted(missing)}")
    indexed = candles.sort_values("timestamp").set_index("timestamp")
    hourly = indexed.resample("1h", label="left", closed="left").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
            "quote_volume": "sum",
            "trade_count": "sum",
            "taker_base": "sum",
            "taker_quote": "sum",
        }
    )
    if hourly.isna().any(axis=None):
        raise ValueError("hourly aggregation contains incomplete bars")
    return hourly.reset_index()


def build_causal_features(candles: pd.DataFrame, timeframe: Timeframe) -> FeatureFrame:
    """Build pair-local OHLCV and common indicators from completed bars only."""

    if timeframe not in ("1m", "1h"):
        raise ValueError("timeframe must be '1m' or '1h'")
    bars = aggregate_hourly(candles) if timeframe == "1h" else candles.copy()
    bars = bars.sort_values("timestamp").reset_index(drop=True)
    timestamp = pd.DatetimeIndex(pd.to_datetime(bars["timestamp"], utc=True))
    if len(timestamp) > 1:
        expected = pd.Timedelta(hours=1) if timeframe == "1h" else pd.Timedelta(minutes=1)
        if not bool((timestamp.to_series().diff().iloc[1:] == expected).all()):
            raise ValueError(f"{timeframe} candles are not contiguous")

    columns = ("open", "high", "low", "close", "volume", "quote_volume", "trade_count")
    numeric = {name: pd.to_numeric(bars[name], errors="coerce") for name in columns}
    open_ = numeric["open"]
    high = numeric["high"]
    low = numeric["low"]
    close = numeric["close"]
    volume = numeric["volume"]
    quote_volume = numeric["quote_volume"]
    trade_count = numeric["trade_count"]
    if bool(((open_ <= 0.0) | (high <= 0.0) | (low <= 0.0) | (close <= 0.0)).any()):
        raise ValueError("OHLC prices must be positive")

    previous_close = close.shift(1)
    log_close = np.log(close)
    log_return = log_close.diff()
    true_range = pd.concat(
        (high - low, (high - previous_close).abs(), (low - previous_close).abs()), axis=1
    ).max(axis=1)
    true_range_bps = 10_000.0 * true_range / previous_close
    taker_base = pd.to_numeric(bars["taker_base"], errors="coerce")

    feature: dict[str, pd.Series] = {
        "log_close": log_close,
        "open_to_close_bps": 10_000.0 * (open_ / close - 1.0),
        "high_to_close_bps": 10_000.0 * (high / close - 1.0),
        "low_to_close_bps": 10_000.0 * (low / close - 1.0),
        "log_volume": np.log1p(volume),
        "log_quote_volume": np.log1p(quote_volume),
        "log_trade_count": np.log1p(trade_count),
        # A zero-volume candle has no taker-buy participation. Treat its ratio as
        # neutral zero instead of making an otherwise complete causal sequence absent.
        "taker_buy_ratio": (taker_base / volume.replace(0.0, np.nan)).fillna(0.0),
        "true_range_bps": true_range_bps,
        "atr_14_bps": true_range_bps.rolling(14, min_periods=14).mean(),
        "body_bps": 10_000.0 * (close - open_) / open_,
        "upper_wick_bps": 10_000.0 * (high - pd.concat((open_, close), axis=1).max(axis=1)) / open_,
        "lower_wick_bps": 10_000.0 * (pd.concat((open_, close), axis=1).min(axis=1) - low) / open_,
        "rsi_14": _rsi(close),
    }

    return_windows = (1, 3, 6, 12, 24, 72, 168) if timeframe == "1h" else (
        1,
        5,
        15,
        30,
        60,
        120,
    )
    statistic_windows = (6, 24, 72, 168) if timeframe == "1h" else (15, 60, 120)
    for window in return_windows:
        feature[f"return_{window}_bps"] = 10_000.0 * (close / close.shift(window) - 1.0)
    for window in statistic_windows:
        feature[f"volatility_{window}_bps"] = (
            10_000.0 * log_return.rolling(window, min_periods=window).std(ddof=0)
        )
        rolling_high = high.rolling(window, min_periods=window).max()
        rolling_low = low.rolling(window, min_periods=window).min()
        feature[f"range_{window}_bps"] = 10_000.0 * (rolling_high / rolling_low - 1.0)
        feature[f"volume_z_{window}"] = _zscore(np.log1p(volume), window)
    longest = statistic_windows[-1]
    rolling_high = high.rolling(longest, min_periods=longest).max()
    rolling_low = low.rolling(longest, min_periods=longest).min()
    feature[f"close_location_{longest}"] = (
        (close - rolling_low) / (rolling_high - rolling_low).replace(0.0, np.nan)
    ).fillna(0.5)

    ema9 = close.ewm(span=9, adjust=False, min_periods=9).mean()
    ema21 = close.ewm(span=21, adjust=False, min_periods=21).mean()
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    ema55 = close.ewm(span=55, adjust=False, min_periods=55).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    rolling_mean = close.rolling(20, min_periods=20).mean()
    rolling_std = close.rolling(20, min_periods=20).std(ddof=0)
    feature.update(
        {
            "ema_9_21_gap_bps": 10_000.0 * (ema9 / ema21 - 1.0),
            "ema_21_55_gap_bps": 10_000.0 * (ema21 / ema55 - 1.0),
            "macd_bps": 10_000.0 * macd / close,
            "macd_signal_gap_bps": 10_000.0 * (macd - macd_signal) / close,
            "bollinger_z_20": (
                (close - rolling_mean) / rolling_std.replace(0.0, np.nan)
            ).mask(rolling_std.eq(0.0), 0.0),
        }
    )

    minute_of_day = timestamp.hour.to_numpy() * 60 + timestamp.minute.to_numpy()
    feature["time_sin"] = pd.Series(
        np.sin(2.0 * np.pi * minute_of_day / 1440.0), index=bars.index
    )
    feature["time_cos"] = pd.Series(
        np.cos(2.0 * np.pi * minute_of_day / 1440.0), index=bars.index
    )
    day = timestamp.dayofweek.to_numpy()
    feature["weekday_sin"] = pd.Series(np.sin(2.0 * np.pi * day / 7.0), index=bars.index)
    feature["weekday_cos"] = pd.Series(np.cos(2.0 * np.pi * day / 7.0), index=bars.index)

    frame = pd.DataFrame(feature, index=bars.index).replace([np.inf, -np.inf], np.nan)
    names = tuple(frame.columns)
    values = frame.to_numpy(dtype=np.float32)
    return FeatureFrame(
        timestamps_ns=np.asarray(
            timestamp.to_numpy(dtype="datetime64[ns]"), dtype="datetime64[ns]"
        ).astype(np.int64, copy=False),
        values=values,
        names=names,
        bars=bars,
    )


def fit_robust_scaler(
    values: np.ndarray, fit_mask: np.ndarray, *, clip: float = 8.0
) -> RobustScaler:
    array = np.asarray(values, dtype=np.float32)
    mask = np.asarray(fit_mask, dtype=bool)
    if array.ndim != 2 or mask.shape != (len(array),):
        raise ValueError("values must be [T,F] and fit_mask must be [T]")
    if clip <= 0.0:
        raise ValueError("clip must be positive")
    selected = array[mask]
    if not len(selected):
        raise ValueError("scaler fit mask is empty")
    median = np.nanmedian(selected, axis=0)
    q25 = np.nanquantile(selected, 0.25, axis=0)
    q75 = np.nanquantile(selected, 0.75, axis=0)
    scale = q75 - q25
    if bool(np.any(~np.isfinite(median))):
        raise ValueError("at least one feature has no finite training values")
    scale = np.where(np.isfinite(scale) & (scale >= 1e-6), scale, 1.0)
    return RobustScaler(
        median=np.asarray(median, dtype=np.float32),
        scale=np.asarray(scale, dtype=np.float32),
        clip=float(clip),
    )


def extrema_labels_at_anchors(
    highs: np.ndarray,
    lows: np.ndarray,
    anchors: np.ndarray,
    *,
    horizon: int,
    timing_classes: int,
    ordered_high_after_low: bool,
) -> ExtremaLabels:
    high_values = np.asarray(highs, dtype=np.float64)
    low_values = np.asarray(lows, dtype=np.float64)
    indices = np.asarray(anchors, dtype=np.int64)
    if high_values.shape != low_values.shape or high_values.ndim != 1:
        raise ValueError("highs and lows must be equal one-dimensional arrays")
    if horizon < 1 or timing_classes < 1 or horizon % timing_classes:
        raise ValueError("horizon must be positive and divisible by timing_classes")
    if len(indices) and (int(indices.min()) < 0 or int(indices.max()) + horizon > len(high_values)):
        raise IndexError("target horizon falls outside the price arrays")
    bucket = horizon // timing_classes
    low_offset = np.empty(len(indices), dtype=np.int64)
    high_offset = np.empty(len(indices), dtype=np.int64)
    ranges = np.empty(len(indices), dtype=np.float32)
    for row, anchor in enumerate(indices):
        future_low = low_values[anchor : anchor + horizon]
        future_high = high_values[anchor : anchor + horizon]
        low_at = int(np.argmin(future_low))
        if ordered_high_after_low:
            high_at = low_at + int(np.argmax(future_high[low_at:]))
        else:
            high_at = int(np.argmax(future_high))
        low_offset[row] = low_at
        high_offset[row] = high_at
        ranges[row] = np.float32(10_000.0 * (future_high[high_at] / future_low[low_at] - 1.0))
    return ExtremaLabels(
        low_class=np.asarray(low_offset // bucket, dtype=np.int64),
        high_class=np.asarray(high_offset // bucket, dtype=np.int64),
        low_offset=low_offset,
        high_offset=high_offset,
        range_bps=ranges,
    )


def valid_sequence_anchors(
    normalized_features: np.ndarray,
    anchors: np.ndarray,
    *,
    lookback: int,
) -> NDArray[np.int64]:
    values = np.asarray(normalized_features)
    candidates = np.asarray(anchors, dtype=np.int64)
    valid: list[int] = []
    for anchor in candidates:
        if anchor < lookback or anchor > len(values):
            continue
        if bool(np.isfinite(values[anchor - lookback : anchor]).all()):
            valid.append(int(anchor))
    return np.asarray(valid, dtype=np.int64)


class ExtremaSequenceDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        features: np.ndarray,
        anchors: np.ndarray,
        *,
        lookback: int,
        labels: ExtremaLabels | None = None,
    ) -> None:
        values = np.asarray(features, dtype=np.float32)
        indices = np.asarray(anchors, dtype=np.int64)
        if values.ndim != 2 or indices.ndim != 1:
            raise ValueError("features must be [T,F] and anchors must be [N]")
        if len(indices) and (int(indices.min()) < lookback or int(indices.max()) > len(values)):
            raise IndexError("anchor does not have a complete sequence")
        if labels is not None and len(labels.low_class) != len(indices):
            raise ValueError("labels must align with anchors")
        self.features = values
        self.anchors = indices
        self.lookback = lookback
        self.labels = labels

    def __len__(self) -> int:
        return len(self.anchors)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        anchor = int(self.anchors[item])
        sequence = np.asarray(
            self.features[anchor - self.lookback : anchor], dtype=np.float32
        )
        if not bool(np.isfinite(sequence).all()):
            raise ValueError("sequence contains non-finite features")
        result = {
            "features": torch.from_numpy(sequence),
            "anchor": torch.tensor(anchor, dtype=torch.int64),
        }
        if self.labels is not None:
            result.update(
                {
                    "low_target": torch.tensor(
                        int(self.labels.low_class[item]), dtype=torch.int64
                    ),
                    "high_target": torch.tensor(
                        int(self.labels.high_class[item]), dtype=torch.int64
                    ),
                    "range_target": torch.tensor(
                        float(self.labels.range_bps[item]) / 100.0,
                        dtype=torch.float32,
                    ),
                }
            )
        return result


class ExtremaTimingLSTM(nn.Module):
    def __init__(self, config: ExtremaLSTMConfig) -> None:
        super().__init__()
        self.config = config
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self.projection = nn.Sequential(
                nn.Linear(config.feature_count, config.projection_size),
                nn.LayerNorm(config.projection_size),
                nn.GELU(),
            )
            self.lstm = nn.LSTM(
                config.projection_size,
                config.hidden_size,
                num_layers=config.recurrent_layers,
                batch_first=True,
                dropout=config.dropout if config.recurrent_layers > 1 else 0.0,
            )
            self.head = nn.Sequential(
                nn.Linear(config.hidden_size, config.head_size),
                nn.LayerNorm(config.head_size),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            self.low_head = nn.Linear(config.head_size, config.timing_classes)
            self.high_head = nn.Linear(config.head_size, config.timing_classes)
            self.range_head = nn.Linear(config.head_size, 1)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        if features.ndim != 3 or features.shape[1:] != (
            self.config.lookback,
            self.config.feature_count,
        ):
            raise ValueError(
                "features must be [batch, lookback, feature_count] for this model"
            )
        temporal, _ = self.lstm(self.projection(features))
        representation = self.head(temporal[:, -1])
        return {
            "low_logits": self.low_head(representation),
            "high_logits": self.high_head(representation),
            "range_scaled": self.range_head(representation).squeeze(-1),
        }

    def metadata(self) -> dict[str, object]:
        return {
            "family": "pair_specific_hierarchical_extrema_lstm",
            "config": asdict(self.config),
            "target_range_scale_bps": 100.0,
        }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def train_extrema_model(
    model: ExtremaTimingLSTM,
    dataset: ExtremaSequenceDataset,
    config: TrainingConfig,
) -> tuple[EpochMetrics, ...]:
    if dataset.labels is None:
        raise ValueError("training dataset requires labels")
    seed_everything(config.seed)
    torch.set_num_threads(config.torch_threads)
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    low_weight: torch.Tensor | None = None
    high_weight: torch.Tensor | None = None
    if config.class_balance:
        low_weight = _inverse_sqrt_class_weights(
            dataset.labels.low_class,
            classes=model.config.timing_classes,
            cap=config.class_weight_cap,
        )
        high_weight = _inverse_sqrt_class_weights(
            dataset.labels.high_class,
            classes=model.config.timing_classes,
            cap=config.class_weight_cap,
        )
    history: list[EpochMetrics] = []
    model.train()
    for epoch in range(1, config.epochs + 1):
        totals = np.zeros(4, dtype=np.float64)
        rows = 0
        for batch in loader:
            output = model(batch["features"])
            low_loss = F.cross_entropy(
                output["low_logits"], batch["low_target"], weight=low_weight
            )
            high_loss = F.cross_entropy(
                output["high_logits"], batch["high_target"], weight=high_weight
            )
            range_loss = F.smooth_l1_loss(
                output["range_scaled"], batch["range_target"], beta=0.5
            )
            loss = 0.35 * low_loss + 0.35 * high_loss + 0.30 * range_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
            batch_rows = int(len(batch["anchor"]))
            rows += batch_rows
            totals += batch_rows * np.asarray(
                (loss.item(), low_loss.item(), high_loss.item(), range_loss.item())
            )
        history.append(
            EpochMetrics(
                epoch=epoch,
                total_loss=float(totals[0] / rows),
                low_cross_entropy=float(totals[1] / rows),
                high_cross_entropy=float(totals[2] / rows),
                range_huber=float(totals[3] / rows),
                rows=rows,
            )
        )
    return tuple(history)


def _inverse_sqrt_class_weights(
    labels: np.ndarray, *, classes: int, cap: float
) -> torch.Tensor:
    values = np.asarray(labels, dtype=np.int64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("class-weight labels must be a non-empty vector")
    if int(values.min()) < 0 or int(values.max()) >= classes:
        raise ValueError("class-weight label falls outside configured classes")
    counts = np.bincount(values, minlength=classes).astype(np.float64)
    if bool(np.any(counts == 0.0)):
        raise ValueError("every timing class needs training support")
    frequency = counts / counts.sum()
    weight = 1.0 / np.sqrt(frequency)
    weight /= weight.mean()
    weight = np.clip(weight, 1.0 / cap, cap)
    return torch.from_numpy(weight.astype(np.float32))


def _probability_statistics(
    logits: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    probability = torch.softmax(logits, dim=-1)
    confidence, predicted = probability.max(dim=-1)
    top = torch.topk(probability, k=min(2, probability.shape[-1]), dim=-1).values
    margin = top[:, 0] if probability.shape[-1] == 1 else top[:, 0] - top[:, 1]
    denominator = math.log(probability.shape[-1]) if probability.shape[-1] > 1 else 1.0
    entropy = -(probability * torch.log(probability.clamp_min(1e-12))).sum(dim=-1)
    entropy = entropy / denominator
    return (
        predicted.cpu().numpy().astype(np.int64, copy=False),
        confidence.cpu().numpy().astype(np.float32, copy=False),
        margin.cpu().numpy().astype(np.float32, copy=False),
        entropy.cpu().numpy().astype(np.float32, copy=False),
    )


def predict_extrema(
    model: ExtremaTimingLSTM,
    features: np.ndarray,
    anchors: np.ndarray,
    *,
    batch_size: int = 512,
) -> TimingPredictions:
    dataset = ExtremaSequenceDataset(
        features, anchors, lookback=model.config.lookback, labels=None
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    fields: dict[str, list[np.ndarray]] = {
        name: []
        for name in (
            "anchors",
            "low_class",
            "high_class",
            "low_confidence",
            "high_confidence",
            "low_margin",
            "high_margin",
            "low_entropy",
            "high_entropy",
            "predicted_range_bps",
        )
    }
    model.eval()
    with torch.no_grad():
        for batch in loader:
            output = model(batch["features"])
            low = _probability_statistics(output["low_logits"])
            high = _probability_statistics(output["high_logits"])
            fields["anchors"].append(batch["anchor"].numpy())
            for name, values in zip(
                ("low_class", "low_confidence", "low_margin", "low_entropy"),
                low,
                strict=True,
            ):
                fields[name].append(values)
            for name, values in zip(
                ("high_class", "high_confidence", "high_margin", "high_entropy"),
                high,
                strict=True,
            ):
                fields[name].append(values)
            fields["predicted_range_bps"].append(
                (output["range_scaled"] * 100.0).cpu().numpy().astype(np.float32)
            )

    def joined(name: str, dtype: Any) -> np.ndarray:
        if not fields[name]:
            return np.asarray([], dtype=dtype)
        return np.concatenate(fields[name]).astype(dtype, copy=False)

    return TimingPredictions(
        anchors=joined("anchors", np.int64),
        low_class=joined("low_class", np.int64),
        high_class=joined("high_class", np.int64),
        low_confidence=joined("low_confidence", np.float32),
        high_confidence=joined("high_confidence", np.float32),
        low_margin=joined("low_margin", np.float32),
        high_margin=joined("high_margin", np.float32),
        low_entropy=joined("low_entropy", np.float32),
        high_entropy=joined("high_entropy", np.float32),
        predicted_range_bps=joined("predicted_range_bps", np.float32),
    )


def schedule_daily_trade(
    *,
    predicted_low_hour: int,
    predicted_high_hour: int,
    predicted_low_minute_bucket: int,
    predicted_high_minute_bucket: int,
    bucket_minutes: int = 10,
    bucket_midpoint: int = 5,
    maximum_low_anchor_hour: int = 20,
    maximum_high_anchor_hour: int = 22,
) -> DailySchedule:
    if not 0 <= predicted_low_hour < 24 or not 0 <= predicted_high_hour < 24:
        raise ValueError("hour classes must be in [0, 23]")
    if predicted_low_minute_bucket < 0 or predicted_high_minute_bucket < 0:
        raise ValueError("minute buckets cannot be negative")
    low_hour = min(predicted_low_hour, maximum_low_anchor_hour)
    entry_minute = low_hour * 60 + (
        predicted_low_minute_bucket * bucket_minutes + bucket_midpoint
    )
    next_complete_hour = int(math.ceil((entry_minute + 1) / 60.0))
    ordered_high = max(predicted_high_hour, predicted_low_hour)
    high_hour = max(next_complete_hour, min(ordered_high, maximum_high_anchor_hour))
    high_hour = min(high_hour, maximum_high_anchor_hour)
    exit_minute = high_hour * 60 + (
        predicted_high_minute_bucket * bucket_minutes + bucket_midpoint
    )
    exit_minute = min(exit_minute, 23 * 60 + 59)
    if exit_minute <= entry_minute:
        exit_minute = min(entry_minute + 1, 23 * 60 + 59)
    if not 0 <= entry_minute < exit_minute <= 23 * 60 + 59:
        raise ValueError("schedule cannot fit an ordered same-day buy and sell")
    return DailySchedule(
        low_anchor_hour=low_hour,
        high_anchor_hour=high_hour,
        entry_minute=entry_minute,
        exit_minute=exit_minute,
        low_hour_was_capped=predicted_low_hour > maximum_low_anchor_hour,
        high_hour_was_capped=(
            ordered_high > maximum_high_anchor_hour or high_hour != ordered_high
        ),
    )


def exact_net_bps(entry_price: float, exit_price: float, round_trip_cost_bps: float) -> float:
    if entry_price <= 0.0 or exit_price <= 0.0:
        raise ValueError("prices must be positive")
    if not 0.0 <= round_trip_cost_bps < 20_000.0:
        raise ValueError("round-trip cost must be in [0, 20000) bps")
    one_way = round_trip_cost_bps / 20_000.0
    return 10_000.0 * (exit_price / entry_price * (1.0 - one_way) ** 2 - 1.0)


SELECTOR_CURRENT_FEATURES = (
    "hour_pred_low",
    "hour_pred_high_ordered",
    "hour_low_confidence",
    "hour_high_confidence",
    "hour_low_margin",
    "hour_high_margin",
    "hour_low_entropy",
    "hour_high_entropy",
    "hour_predicted_range_bps",
    "hour_predicted_gap",
    "hour_low_cap_flag",
    "hour_high_cap_flag",
)

SELECTOR_LAG_SOURCES = (
    "net_bps_31",
    "win_31",
    "good_outcome",
    "hour_low_abs_error",
    "hour_high_abs_error",
    "minute_low_bucket_abs_error",
    "minute_high_bucket_abs_error",
    "holding_minutes",
)


def build_selector_feature_frame(
    candidates: pd.DataFrame,
    symbols: tuple[str, ...],
    *,
    include_calendar_features: bool = True,
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Create midnight-available selector features with strictly lagged outcome history."""

    required = {"date", "symbol", *SELECTOR_CURRENT_FEATURES, *SELECTOR_LAG_SOURCES}
    missing = required.difference(candidates.columns)
    if missing:
        raise ValueError(f"candidate frame lacks selector fields: {sorted(missing)}")
    frame = candidates.copy()
    frame["_original_position"] = np.arange(len(frame), dtype=np.int64)
    frame["date"] = pd.to_datetime(frame["date"], utc=True)
    if set(frame["symbol"].unique()) != set(symbols):
        raise ValueError("candidate frame symbol universe does not match")
    symbol_order = {symbol: index for index, symbol in enumerate(symbols)}
    frame["_symbol_order"] = frame["symbol"].map(symbol_order)
    frame = frame.sort_values(["date", "_symbol_order"]).reset_index(drop=True)
    output = pd.DataFrame(index=frame.index)
    for name in SELECTOR_CURRENT_FEATURES:
        output[name] = pd.to_numeric(frame[name], errors="raise").astype(float)

    if include_calendar_features:
        day_of_year = frame["date"].dt.dayofyear.to_numpy(dtype=float)
        output["calendar_sin"] = np.sin(2.0 * np.pi * day_of_year / 366.0)
        output["calendar_cos"] = np.cos(2.0 * np.pi * day_of_year / 366.0)
    output["range_rank"] = frame.groupby("date", sort=False)[
        "hour_predicted_range_bps"
    ].rank(method="first", pct=True)
    confidence_average = 0.5 * (
        frame["hour_low_confidence"].astype(float)
        + frame["hour_high_confidence"].astype(float)
    )
    output["confidence_rank"] = confidence_average.groupby(frame["date"]).rank(
        method="first", pct=True
    )

    defaults = {
        "net_bps_31": 0.0,
        "win_31": 0.5,
        "good_outcome": 0.25,
        "hour_low_abs_error": 6.0,
        "hour_high_abs_error": 6.0,
        "minute_low_bucket_abs_error": 3.0,
        "minute_high_bucket_abs_error": 3.0,
        "holding_minutes": 120.0,
    }
    grouped = frame.groupby("symbol", sort=False)
    for source in SELECTOR_LAG_SOURCES:
        shifted = grouped[source].shift(1)
        for window in (7, 21):
            name = f"lag_{source}_mean_{window}d"
            output[name] = (
                shifted.groupby(frame["symbol"])
                .rolling(window, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
                .reindex(frame.index)
                .fillna(defaults[source])
                .astype(float)
            )
        if source == "net_bps_31":
            output["lag_net_bps_31_std_21d"] = (
                shifted.groupby(frame["symbol"])
                .rolling(21, min_periods=2)
                .std(ddof=0)
                .reset_index(level=0, drop=True)
                .reindex(frame.index)
                .fillna(100.0)
                .astype(float)
            )

    for symbol in symbols:
        output[f"pair_{symbol}"] = (frame["symbol"] == symbol).astype(float)
    if not bool(np.isfinite(output.to_numpy(dtype=float)).all()):
        raise ValueError("selector feature matrix contains non-finite values")
    output["_original_position"] = frame["_original_position"].to_numpy(dtype=np.int64)
    output = output.set_index("_original_position").sort_index()
    output.index = pd.RangeIndex(len(output))
    return output, tuple(output.columns)


def fit_pair_selector(
    features: pd.DataFrame,
    net_target_bps: np.ndarray,
    good_target: np.ndarray,
    *,
    trees: int = 300,
    minimum_leaf_rows: int = 20,
    maximum_features: float = 0.75,
    random_state: int = 20260709,
) -> tuple[RandomForestRegressor, RandomForestClassifier]:
    matrix = features.to_numpy(dtype=np.float64)
    net = np.asarray(net_target_bps, dtype=np.float64)
    good = np.asarray(good_target, dtype=np.int64)
    if matrix.ndim != 2 or len(matrix) != len(net) or len(net) != len(good):
        raise ValueError("selector features and targets must align")
    if len(np.unique(good)) != 2:
        raise ValueError("selector calibration requires both good and bad outcomes")
    common = {
        "n_estimators": trees,
        "min_samples_leaf": minimum_leaf_rows,
        "max_features": maximum_features,
        "random_state": random_state,
        "n_jobs": -1,
    }
    regressor = RandomForestRegressor(**common)
    classifier = RandomForestClassifier(**common, class_weight="balanced")
    regressor.fit(matrix, net)
    classifier.fit(matrix, good)
    return regressor, classifier


def predict_pair_selector(
    regressor: RandomForestRegressor,
    classifier: RandomForestClassifier,
    features: pd.DataFrame,
    *,
    uncertainty_penalty: float = 0.25,
    good_probability_weight_bps: float = 20.0,
) -> SelectorPredictions:
    matrix = features.to_numpy(dtype=np.float64)
    tree_values = np.column_stack(
        [estimator.predict(matrix) for estimator in regressor.estimators_]
    )
    predicted = tree_values.mean(axis=1)
    dispersion = tree_values.std(axis=1, ddof=0)
    classes = list(classifier.classes_)
    probability = classifier.predict_proba(matrix)
    good_probability = probability[:, classes.index(1)]
    score = (
        predicted
        - uncertainty_penalty * dispersion
        + good_probability_weight_bps * (good_probability - 0.5)
    )
    return SelectorPredictions(
        predicted_net_bps=np.asarray(predicted, dtype=np.float64),
        prediction_dispersion_bps=np.asarray(dispersion, dtype=np.float64),
        good_probability=np.asarray(good_probability, dtype=np.float64),
        score=np.asarray(score, dtype=np.float64),
    )
