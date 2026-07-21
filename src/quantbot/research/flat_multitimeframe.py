from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantbot.research.chronos_edge import ChronosEdgeConfig, add_interval_oracle_labels

TIMEFRAMES = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "1h": "1h",
    "1d": "24h",
    "7d": "168h",
}
PRICE_FIELDS = ("open", "high", "low", "close")
INDICATOR_FIELDS = (
    "return_bps",
    "rsi_14",
    "atr_14_bps",
    "ema_9_21_gap_bps",
    "macd_hist_bps",
    "bollinger_z_20",
    "bollinger_width_bps",
    "realized_volatility_14_bps",
    "volume_z_20",
)


@dataclass(frozen=True)
class FlatMultiTimeframeConfig:
    lags: int = 5
    minimum_bucket_coverage: float = 0.98


def _completed_bars(
    minute_candles: pd.DataFrame,
    rule: str,
    minimum_bucket_coverage: float,
) -> pd.DataFrame:
    frame = minute_candles.sort_values("timestamp").copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame["bar_end"] = frame["timestamp"] + pd.Timedelta(minutes=1)
    indexed = frame.set_index("bar_end")
    if rule == "1min":
        result = indexed[["open", "high", "low", "close", "volume"]].copy()
        result["samples"] = 1
        return result
    result = indexed.resample(
        rule,
        label="right",
        closed="right",
        origin="epoch",
    ).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        samples=("close", "count"),
    )
    expected = pd.Timedelta(rule) / pd.Timedelta(minutes=1)
    result = result[result["samples"] >= expected * minimum_bucket_coverage]
    return result.dropna(subset=["open", "high", "low", "close", "volume"])


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    relative = gain / loss.replace(0, np.nan)
    return (100.0 - 100.0 / (1.0 + relative)).fillna(50.0)


def _indicator_bars(bars: pd.DataFrame) -> pd.DataFrame:
    out = bars.copy()
    close = out["close"].astype(float).replace(0, np.nan)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    volume = out["volume"].astype(float)
    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    ema_9 = close.ewm(span=9, adjust=False).mean()
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_21 = close.ewm(span=21, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    rolling_mean = close.rolling(20, min_periods=20).mean()
    rolling_std = close.rolling(20, min_periods=20).std().replace(0, np.nan)
    volume_median = volume.rolling(20, min_periods=20).median().replace(0, np.nan)
    volume_mean = volume.rolling(20, min_periods=20).mean()
    volume_std = volume.rolling(20, min_periods=20).std().replace(0, np.nan)
    returns = close.pct_change()

    out["volume_bps"] = (volume / volume_median - 1.0) * 10_000.0
    out["return_bps"] = returns * 10_000.0
    out["rsi_14"] = _rsi(close)
    out["atr_14_bps"] = true_range.ewm(alpha=1 / 14, adjust=False).mean() / close * 10_000.0
    out["ema_9_21_gap_bps"] = (ema_9 - ema_21) / close * 10_000.0
    out["macd_hist_bps"] = (macd - macd_signal) / close * 10_000.0
    out["bollinger_z_20"] = (close - rolling_mean) / rolling_std
    out["bollinger_width_bps"] = 4.0 * rolling_std / close * 10_000.0
    out["realized_volatility_14_bps"] = returns.rolling(14, min_periods=14).std() * 10_000.0
    out["volume_z_20"] = (volume - volume_mean) / volume_std
    return out


def _lagged_timeframe_frame(
    bars: pd.DataFrame,
    timeframe: str,
    lags: int,
) -> pd.DataFrame:
    enriched = _indicator_bars(bars)
    pieces: list[pd.DataFrame] = []
    raw_fields = (*PRICE_FIELDS, "volume_bps", *INDICATOR_FIELDS)
    for lag in range(1, lags + 1):
        shifted = enriched[list(raw_fields)].shift(lag - 1)
        shifted = shifted.rename(
            columns={field: f"{timeframe}_lag{lag}_{field}" for field in raw_fields}
        )
        pieces.append(shifted)
    return pd.concat(pieces, axis=1)


def flat_feature_columns(config: FlatMultiTimeframeConfig) -> list[str]:
    columns: list[str] = []
    for timeframe in TIMEFRAMES:
        for lag in range(1, config.lags + 1):
            columns.extend(f"{timeframe}_lag{lag}_{field}_distance_bps" for field in PRICE_FIELDS)
            columns.append(f"{timeframe}_lag{lag}_volume_bps")
            columns.extend(f"{timeframe}_lag{lag}_{field}" for field in INDICATOR_FIELDS)
    return columns


def build_flat_multitimeframe_dataset(
    minute_candles: pd.DataFrame,
    symbol: str,
    chronos_config: ChronosEdgeConfig,
    flat_config: FlatMultiTimeframeConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    config = flat_config or FlatMultiTimeframeConfig()
    completed = {
        timeframe: _completed_bars(minute_candles, rule, config.minimum_bucket_coverage)
        for timeframe, rule in TIMEFRAMES.items()
    }
    base = completed["5m"][["open", "high", "low", "close", "volume"]].copy()
    base["decision_time"] = base.index
    base["timestamp"] = base["decision_time"] - pd.Timedelta(minutes=5)
    base["symbol"] = symbol
    base = base.reset_index(drop=True)
    features = base[
        ["decision_time", "timestamp", "symbol", "open", "high", "low", "close", "volume"]
    ].copy()

    for timeframe, bars in completed.items():
        lagged = _lagged_timeframe_frame(bars, timeframe, config.lags)
        lagged["available_at"] = lagged.index
        features = pd.merge_asof(
            features.sort_values("decision_time"),
            lagged.reset_index(drop=True).sort_values("available_at"),
            left_on="decision_time",
            right_on="available_at",
            direction="backward",
            allow_exact_matches=True,
        ).drop(columns="available_at")

    price_distances: dict[str, pd.Series] = {}
    raw_price_columns: list[str] = []
    for timeframe in TIMEFRAMES:
        for lag in range(1, config.lags + 1):
            for field in PRICE_FIELDS:
                raw = f"{timeframe}_lag{lag}_{field}"
                destination = f"{raw}_distance_bps"
                price_distances[destination] = (features[raw] / features["close"] - 1.0) * 10_000.0
                raw_price_columns.append(raw)
    features = pd.concat(
        [
            features.drop(columns=raw_price_columns),
            pd.DataFrame(price_distances, index=features.index),
        ],
        axis=1,
    )

    columns = flat_feature_columns(config)
    features[columns] = features[columns].replace([np.inf, -np.inf], np.nan)
    features = features.dropna(subset=columns).reset_index(drop=True)
    features[columns] = features[columns].astype("float32")
    labeled = add_interval_oracle_labels(features, chronos_config)
    labeled = labeled.dropna(
        subset=["next_open", "oracle_net_bps", "future_max_bps_in_interval"]
    ).reset_index(drop=True)
    candles = base[["timestamp", "symbol", "open", "high", "low", "close", "volume"]].copy()
    return labeled, candles, columns
