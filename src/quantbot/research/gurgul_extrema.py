"""Causal helpers for a research-only paired daily-extrema strategy.

The module has no broker, credential, order, or authenticated exchange path.  It
only transforms already loaded public candles and simulates fully funded Spot
inventory with cash as the sole alternative state.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from torch import nn

ModelFamily = Literal[
    "logistic",
    "hist_gradient_boosting",
    "mlp",
    "lstm",
    "tft_proxy",
]
DeepFamily = Literal["lstm", "tft_proxy"]

FEATURE_NAMES = (
    "return_1",
    "return_2",
    "return_3",
    "return_5",
    "return_7",
    "return_14",
    "return_21",
    "return_30",
    "return_60",
    "return_90",
    "open_close_gap",
    "high_distance",
    "low_distance",
    "true_range",
    "atr_7",
    "atr_14",
    "atr_21",
    "volatility_7",
    "volatility_14",
    "volatility_21",
    "volatility_30",
    "distance_low_7",
    "distance_low_14",
    "distance_low_21",
    "distance_high_7",
    "distance_high_14",
    "distance_high_21",
    "rsi_7",
    "rsi_14",
    "rsi_21",
    "ema_gap_7_14",
    "ema_gap_14_30",
    "ema_gap_30_60",
    "macd_hist",
    "bollinger_z",
    "bollinger_width",
    "volume_change_1",
    "volume_z_7",
    "volume_z_14",
    "volume_z_30",
    "trade_count_z_14",
    "taker_share",
    "body",
    "upper_wick",
    "lower_wick",
)


@dataclass(frozen=True)
class DailySamples:
    symbol: str
    timestamps: np.ndarray
    opens: np.ndarray
    features: np.ndarray
    minimum_labels: np.ndarray
    maximum_labels: np.ndarray
    label_valid: np.ndarray
    maturity_rows: np.ndarray


@dataclass(frozen=True)
class PredictionSlice:
    sample: DailySamples
    rows: np.ndarray
    minimum_scores: np.ndarray
    maximum_scores: np.ndarray


@dataclass(frozen=True)
class RobustFeatureScaler:
    median: np.ndarray
    scale: np.ndarray
    clip: float = 10.0

    @classmethod
    def fit(cls, values: np.ndarray) -> RobustFeatureScaler:
        median = np.nanmedian(values, axis=0).astype("float32")
        lower = np.nanquantile(values, 0.25, axis=0).astype("float32")
        upper = np.nanquantile(values, 0.75, axis=0).astype("float32")
        scale = upper - lower
        median[~np.isfinite(median)] = 0.0
        scale[~np.isfinite(scale) | (scale < 1e-6)] = 1.0
        return cls(median=median, scale=scale)

    def transform(self, values: np.ndarray) -> np.ndarray:
        normalized = (values - self.median) / self.scale
        return cast(
            np.ndarray,
            np.clip(np.nan_to_num(normalized), -self.clip, self.clip).astype("float32"),
        )


@dataclass(frozen=True)
class StrategyResult:
    summary: dict[str, float | int]
    events: pd.DataFrame
    daily: pd.DataFrame


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator / denominator.replace(0.0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _rolling_z(series: pd.Series, days: int) -> pd.Series:
    mean = series.rolling(days, min_periods=days).mean()
    std = series.rolling(days, min_periods=days).std(ddof=0)
    return _safe_divide(series - mean, std)


def _rsi(close: pd.Series, days: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / days, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / days, adjust=False).mean()
    relative = _safe_divide(gain, loss)
    return (100.0 - 100.0 / (1.0 + relative)).fillna(50.0)


def build_daily_features(frame: pd.DataFrame) -> np.ndarray:
    required = {
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "trade_count",
        "taker_base",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"missing daily candle columns: {missing}")
    data = frame.sort_values("timestamp").reset_index(drop=True)
    open_ = data["open"].astype(float)
    high = data["high"].astype(float)
    low = data["low"].astype(float)
    close = data["close"].astype(float)
    volume = data["volume"].astype(float)
    previous_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()], axis=1
    ).max(axis=1)
    returns = close.pct_change()
    ema_7 = close.ewm(span=7, adjust=False).mean()
    ema_14 = close.ewm(span=14, adjust=False).mean()
    ema_30 = close.ewm(span=30, adjust=False).mean()
    ema_60 = close.ewm(span=60, adjust=False).mean()
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    middle = close.rolling(20, min_periods=20).mean()
    deviation = close.rolling(20, min_periods=20).std(ddof=0)

    features = pd.DataFrame(index=data.index)
    for days in (1, 2, 3, 5, 7, 14, 21, 30, 60, 90):
        features[f"return_{days}"] = close.pct_change(days) * 10_000.0
    features["open_close_gap"] = (open_ / previous_close - 1.0) * 10_000.0
    features["high_distance"] = (high / close - 1.0) * 10_000.0
    features["low_distance"] = (low / close - 1.0) * 10_000.0
    features["true_range"] = _safe_divide(true_range, close) * 10_000.0
    for days in (7, 14, 21):
        features[f"atr_{days}"] = (
            _safe_divide(true_range.rolling(days, min_periods=days).mean(), close) * 10_000.0
        )
    for days in (7, 14, 21, 30):
        features[f"volatility_{days}"] = (
            returns.rolling(days, min_periods=days).std(ddof=0) * 10_000.0
        )
    for days in (7, 14, 21):
        rolling_low = low.rolling(days, min_periods=days).min()
        rolling_high = high.rolling(days, min_periods=days).max()
        features[f"distance_low_{days}"] = (close / rolling_low - 1.0) * 10_000.0
        features[f"distance_high_{days}"] = (close / rolling_high - 1.0) * 10_000.0
        features[f"rsi_{days}"] = _rsi(close, days)
    features["ema_gap_7_14"] = (ema_7 / ema_14 - 1.0) * 10_000.0
    features["ema_gap_14_30"] = (ema_14 / ema_30 - 1.0) * 10_000.0
    features["ema_gap_30_60"] = (ema_30 / ema_60 - 1.0) * 10_000.0
    features["macd_hist"] = _safe_divide(macd - macd_signal, close) * 10_000.0
    features["bollinger_z"] = _safe_divide(close - middle, deviation)
    features["bollinger_width"] = _safe_divide(4.0 * deviation, middle) * 10_000.0
    features["volume_change_1"] = volume.pct_change() * 10_000.0
    log_volume = np.log1p(volume)
    for days in (7, 14, 30):
        features[f"volume_z_{days}"] = _rolling_z(log_volume, days)
    features["trade_count_z_14"] = _rolling_z(
        np.log1p(data["trade_count"].astype(float)), 14
    )
    features["taker_share"] = _safe_divide(data["taker_base"].astype(float), volume)
    features["body"] = (close / open_ - 1.0) * 10_000.0
    features["upper_wick"] = _safe_divide(high - np.maximum(open_, close), close) * 10_000.0
    features["lower_wick"] = _safe_divide(np.minimum(open_, close) - low, close) * 10_000.0
    return cast(
        np.ndarray,
        features.loc[:, FEATURE_NAMES].fillna(0.0).to_numpy(dtype="float32"),
    )


def build_next_day_extrema_targets(
    frame: pd.DataFrame, window_days: int, *, price_field: str = "open"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if window_days <= 0:
        raise ValueError("window_days must be positive")
    if price_field not in frame:
        raise ValueError(f"missing extrema price field: {price_field}")
    price = frame[price_field].to_numpy(dtype=float)
    size = len(price)
    minimum = np.zeros(size, dtype=bool)
    maximum = np.zeros(size, dtype=bool)
    valid = np.zeros(size, dtype=bool)
    maturity_rows = np.full(size, -1, dtype="int64")
    if size <= 2 * window_days + 1:
        return minimum, maximum, valid, maturity_rows
    centered = np.lib.stride_tricks.sliding_window_view(price, 2 * window_days + 1)
    centered_minimum = centered.min(axis=1)
    centered_maximum = centered.max(axis=1)
    for decision_row in range(size - 1):
        target_row = decision_row + 1
        if target_row < window_days or target_row >= size - window_days:
            continue
        centered_row = target_row - window_days
        minimum[decision_row] = bool(
            price[target_row] <= centered_minimum[centered_row] * (1.0 + 1e-12)
        )
        maximum[decision_row] = bool(
            price[target_row] >= centered_maximum[centered_row] * (1.0 - 1e-12)
        )
        valid[decision_row] = True
        maturity_rows[decision_row] = target_row + window_days
    return minimum, maximum, valid, maturity_rows


def make_daily_samples(symbol: str, frame: pd.DataFrame, window_days: int) -> DailySamples:
    data = frame.sort_values("timestamp").reset_index(drop=True)
    minimum, maximum, valid, maturity = build_next_day_extrema_targets(data, window_days)
    timestamps = data["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
    return DailySamples(
        symbol=symbol,
        timestamps=timestamps,
        opens=data["open"].to_numpy(dtype=float),
        features=build_daily_features(data),
        minimum_labels=minimum,
        maximum_labels=maximum,
        label_valid=valid,
        maturity_rows=maturity,
    )


def _time64(value: pd.Timestamp) -> np.datetime64:
    return cast(np.datetime64, value.tz_convert("UTC").tz_localize(None).to_datetime64())


def purged_training_rows(
    sample: DailySamples, *, before: pd.Timestamp, sequence_days: int
) -> np.ndarray:
    rows = np.arange(sequence_days - 1, len(sample.timestamps) - 1, dtype="int64")
    maturity = sample.maturity_rows[rows]
    valid = sample.label_valid[rows] & (maturity >= 0)
    maturity_times = np.full(len(rows), np.datetime64("NaT"), dtype="datetime64[ns]")
    maturity_times[valid] = sample.timestamps[maturity[valid]]
    mask = valid & (maturity_times < _time64(before))
    return rows[mask]


def decision_rows(
    sample: DailySamples,
    *,
    execution_start: pd.Timestamp,
    execution_end: pd.Timestamp,
    sequence_days: int,
) -> np.ndarray:
    rows = np.arange(sequence_days - 1, len(sample.timestamps) - 1, dtype="int64")
    execution_times = sample.timestamps[rows + 1]
    mask = (execution_times >= _time64(execution_start)) & (
        execution_times < _time64(execution_end)
    )
    return cast(np.ndarray, rows[mask])


def sequence_values(sample: DailySamples, rows: np.ndarray, sequence_days: int) -> np.ndarray:
    return np.stack(
        [sample.features[row - sequence_days + 1 : row + 1] for row in rows]
    ).astype("float32")


def balanced_rows(
    labels: np.ndarray,
    rows: np.ndarray,
    *,
    negative_to_positive_ratio: int,
    seed: int,
) -> np.ndarray:
    if negative_to_positive_ratio <= 0:
        raise ValueError("negative_to_positive_ratio must be positive")
    row_labels = labels[rows]
    positive = rows[row_labels]
    negative = rows[~row_labels]
    if len(positive) == 0 or len(negative) == 0:
        raise ValueError("balanced rows require both extrema and non-extrema")
    rng = np.random.default_rng(seed)
    negative_count = min(len(negative), len(positive) * negative_to_positive_ratio)
    selected = np.concatenate(
        [positive, rng.choice(negative, size=negative_count, replace=False)]
    )
    rng.shuffle(selected)
    return selected.astype("int64")


class DailyExtremaNet(nn.Module):
    def __init__(
        self,
        kind: DeepFamily,
        *,
        input_size: int,
        hidden_size: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.kind = kind
        self.input_projection = nn.Linear(input_size, hidden_size)
        self.variable_gate = nn.Sequential(nn.Linear(input_size, input_size), nn.Sigmoid())
        self.lstm = nn.LSTM(
            hidden_size,
            hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.attention = nn.MultiheadAttention(
            hidden_size, num_heads=4, dropout=dropout, batch_first=True
        )
        self.gate = nn.Sequential(nn.Linear(hidden_size * 2, hidden_size), nn.Sigmoid())
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "tft_proxy":
            x = x * self.variable_gate(x)
        encoded, _ = self.lstm(self.input_projection(x))
        if self.kind == "lstm":
            representation = encoded[:, -1]
        else:
            attended, _ = self.attention(encoded, encoded, encoded, need_weights=False)
            context = attended.mean(dim=1)
            recent = encoded[:, -1]
            gate = self.gate(torch.cat([recent, context], dim=-1))
            representation = self.norm(gate * context + (1.0 - gate) * recent)
        return cast(torch.Tensor, self.head(representation).squeeze(-1))


def _empty_events() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "timestamp",
            "symbol",
            "action",
            "price",
            "minimum_score",
            "maximum_score",
            "equity_after",
            "cycle_net_bps",
            "reason",
        ]
    )


def simulate_paired_strategy(
    predictions: Mapping[str, PredictionSlice],
    *,
    execution_start: pd.Timestamp,
    execution_end: pd.Timestamp,
    threshold: float,
    round_trip_cost_bps: float,
    starting_equity: float = 100.0,
) -> StrategyResult:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    if not predictions:
        raise ValueError("predictions cannot be empty")
    symbols = sorted(predictions)
    sleeve_equity = starting_equity / len(symbols)
    side_cost = round_trip_cost_bps / 20_000.0
    per_symbol_daily: list[pd.DataFrame] = []
    event_rows: list[dict[str, object]] = []
    completed_cycles = 0
    winning_cycles = 0
    losing_cycles = 0
    conflicts = 0

    for symbol in symbols:
        prediction = predictions[symbol]
        sample = prediction.sample
        score_by_execution_row = {
            int(row) + 1: (float(minimum), float(maximum))
            for row, minimum, maximum in zip(
                prediction.rows,
                prediction.minimum_scores,
                prediction.maximum_scores,
                strict=True,
            )
        }
        start64 = _time64(execution_start)
        end64 = _time64(execution_end)
        execution_rows = np.flatnonzero(
            (sample.timestamps >= start64) & (sample.timestamps <= end64)
        )
        if len(execution_rows) == 0 or sample.timestamps[execution_rows[-1]] != end64:
            raise ValueError(f"{symbol} lacks the terminal execution open {execution_end}")
        cash = sleeve_equity
        quantity = 0.0
        entry_equity = 0.0
        daily_rows: list[dict[str, object]] = []
        for execution_row in execution_rows:
            timestamp = sample.timestamps[execution_row]
            price = float(sample.opens[execution_row])
            minimum_score, maximum_score = score_by_execution_row.get(
                int(execution_row), (float("nan"), float("nan"))
            )
            is_terminal = timestamp == end64
            buy_signal = (
                math.isfinite(minimum_score)
                and minimum_score >= threshold
                and maximum_score < threshold
            )
            sell_signal = (
                math.isfinite(maximum_score)
                and maximum_score >= threshold
                and minimum_score < threshold
            )
            if (
                math.isfinite(minimum_score)
                and minimum_score >= threshold
                and math.isfinite(maximum_score)
                and maximum_score >= threshold
            ):
                conflicts += 1
            if quantity == 0.0 and buy_signal and not is_terminal:
                entry_equity = cash
                quantity = cash * (1.0 - side_cost) / price
                cash = 0.0
                event_rows.append(
                    {
                        "timestamp": timestamp,
                        "symbol": symbol,
                        "action": "BUY",
                        "price": price,
                        "minimum_score": minimum_score,
                        "maximum_score": maximum_score,
                        "equity_after": quantity * price,
                        "cycle_net_bps": np.nan,
                        "reason": "minimum",
                    }
                )
            elif quantity > 0.0 and (sell_signal or is_terminal):
                cash = quantity * price * (1.0 - side_cost)
                quantity = 0.0
                cycle_net_bps = (cash / entry_equity - 1.0) * 10_000.0
                completed_cycles += 1
                if cycle_net_bps > 0.0:
                    winning_cycles += 1
                else:
                    losing_cycles += 1
                event_rows.append(
                    {
                        "timestamp": timestamp,
                        "symbol": symbol,
                        "action": "SELL",
                        "price": price,
                        "minimum_score": minimum_score,
                        "maximum_score": maximum_score,
                        "equity_after": cash,
                        "cycle_net_bps": cycle_net_bps,
                        "reason": "terminal" if is_terminal else "maximum",
                    }
                )
            marked_equity = cash if quantity == 0.0 else quantity * price
            daily_rows.append({"timestamp": timestamp, symbol: marked_equity})
        per_symbol_daily.append(pd.DataFrame(daily_rows).set_index("timestamp"))

    daily = pd.concat(per_symbol_daily, axis=1).sort_index()
    daily["equity"] = daily[symbols].sum(axis=1)
    running_peak = np.maximum.accumulate(
        np.concatenate([[starting_equity], daily["equity"].to_numpy(dtype=float)])
    )[1:]
    drawdown = daily["equity"].to_numpy(dtype=float) / running_peak - 1.0
    daily["drawdown_bps"] = drawdown * 10_000.0
    final_equity = float(daily.iloc[-1]["equity"])
    summary: dict[str, float | int] = {
        "starting_equity": starting_equity,
        "final_equity": final_equity,
        "return_bps": (final_equity / starting_equity - 1.0) * 10_000.0,
        "maximum_drawdown_bps": float(-drawdown.min() * 10_000.0),
        "completed_cycles": completed_cycles,
        "wins": winning_cycles,
        "losses": losing_cycles,
        "conflicts": conflicts,
        "transaction_events": len(event_rows),
    }
    events = pd.DataFrame(event_rows) if event_rows else _empty_events()
    return StrategyResult(summary=summary, events=events, daily=daily.reset_index())


def buy_and_hold_benchmark(
    samples: Mapping[str, DailySamples],
    *,
    execution_start: pd.Timestamp,
    execution_end: pd.Timestamp,
    round_trip_cost_bps: float,
    starting_equity: float = 100.0,
) -> dict[str, float]:
    side_cost = round_trip_cost_bps / 20_000.0
    sleeve = starting_equity / len(samples)
    final = 0.0
    for sample in samples.values():
        start_rows = np.flatnonzero(sample.timestamps == _time64(execution_start))
        end_rows = np.flatnonzero(sample.timestamps == _time64(execution_end))
        if len(start_rows) != 1 or len(end_rows) != 1:
            raise ValueError("benchmark bounds must match unique daily opens")
        quantity = sleeve * (1.0 - side_cost) / float(sample.opens[start_rows[0]])
        final += quantity * float(sample.opens[end_rows[0]]) * (1.0 - side_cost)
    return {
        "starting_equity": starting_equity,
        "final_equity": final,
        "return_bps": (final / starting_equity - 1.0) * 10_000.0,
    }


def select_threshold(
    predictions: Mapping[str, PredictionSlice],
    *,
    execution_start: pd.Timestamp,
    execution_end: pd.Timestamp,
    thresholds: Sequence[float],
    round_trip_cost_bps: float,
    minimum_completed_cycles: int,
) -> tuple[float, dict[str, float | int], bool]:
    evaluated: list[tuple[float, dict[str, float | int]]] = []
    for threshold in thresholds:
        result = simulate_paired_strategy(
            predictions,
            execution_start=execution_start,
            execution_end=execution_end,
            threshold=float(threshold),
            round_trip_cost_bps=round_trip_cost_bps,
        )
        if int(result.summary["completed_cycles"]) >= minimum_completed_cycles:
            evaluated.append((float(threshold), result.summary))
    if not evaluated:
        threshold = 0.5
        result = simulate_paired_strategy(
            predictions,
            execution_start=execution_start,
            execution_end=execution_end,
            threshold=threshold,
            round_trip_cost_bps=round_trip_cost_bps,
        )
        return threshold, result.summary, False
    evaluated.sort(
        key=lambda item: (
            float(item[1]["return_bps"]),
            -float(item[1]["maximum_drawdown_bps"]),
            item[0],
        ),
        reverse=True,
    )
    threshold, summary = evaluated[0]
    return threshold, summary, float(summary["return_bps"]) > 0.0


def event_metrics(predictions: Mapping[str, PredictionSlice], threshold: float) -> dict[str, float]:
    minimum_labels: list[np.ndarray] = []
    maximum_labels: list[np.ndarray] = []
    minimum_scores: list[np.ndarray] = []
    maximum_scores: list[np.ndarray] = []
    for prediction in predictions.values():
        valid = prediction.sample.label_valid[prediction.rows]
        rows = prediction.rows[valid]
        minimum_labels.append(prediction.sample.minimum_labels[rows])
        maximum_labels.append(prediction.sample.maximum_labels[rows])
        minimum_scores.append(prediction.minimum_scores[valid])
        maximum_scores.append(prediction.maximum_scores[valid])
    min_y = np.concatenate(minimum_labels).astype(int)
    max_y = np.concatenate(maximum_labels).astype(int)
    min_score = np.concatenate(minimum_scores)
    max_score = np.concatenate(maximum_scores)
    metrics = {
        "minimum_average_precision": float(average_precision_score(min_y, min_score)),
        "maximum_average_precision": float(average_precision_score(max_y, max_score)),
        "minimum_accuracy": float(accuracy_score(min_y, min_score >= threshold)),
        "maximum_accuracy": float(accuracy_score(max_y, max_score >= threshold)),
        "minimum_prevalence": float(min_y.mean()),
        "maximum_prevalence": float(max_y.mean()),
    }
    metrics["minimum_roc_auc"] = (
        float(roc_auc_score(min_y, min_score)) if len(np.unique(min_y)) == 2 else -1.0
    )
    metrics["maximum_roc_auc"] = (
        float(roc_auc_score(max_y, max_score)) if len(np.unique(max_y)) == 2 else -1.0
    )
    return metrics
