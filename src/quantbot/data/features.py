from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from quantbot.domain.events import EventEnvelope

FEATURE_COLUMNS = [
    "log_return", "realized_vol_bps", "atr_bps", "volume", "dollar_volume", "vwap_distance_bps",
    "spread_bps", "relative_spread_bps", "top_bid_qty", "top_ask_qty", "depth_imbalance",
    "microprice", "trade_sign_imbalance", "order_flow_imbalance", "momentum_bps", "mean_reversion_bps",
    "liquidity_regime", "volatility_regime", "stale_flag", "gap_flag",
]

FEATURE_DOCS = {
    "log_return": "ln(close_t/close_t-1); unit log points; no future input.",
    "realized_vol_bps": "rolling std of log returns * 10000; lookback 20; missing -> 0.",
    "atr_bps": "rolling average true range normalized by close; lookback 14.",
    "dollar_volume": "close * volume; quote units.",
    "vwap_distance_bps": "close vs rolling vwap distance in bps.",
    "spread_bps": "ask-bid over mid in bps from top of book.",
    "depth_imbalance": "(bid_qty-ask_qty)/(bid_qty+ask_qty), clipped by missing data to 0.",
    "microprice": "top-of-book microprice, no queue-position claim.",
    "order_flow_imbalance": "change in top bid qty minus ask qty normalized.",
}


ENHANCED_INDICATOR_COLUMNS = [
    "return_3_bps",
    "return_6_bps",
    "return_24_bps",
    "return_60_bps",
    "ema_fast_distance_bps",
    "ema_slow_distance_bps",
    "ema_cross_bps",
    "rsi_14",
    "macd_bps",
    "macd_signal_bps",
    "bollinger_position_20",
    "bollinger_width_bps",
    "volume_zscore_60",
    "quote_volume_zscore_60",
    "candle_body_bps",
    "upper_wick_bps",
    "lower_wick_bps",
    "close_position_in_range",
    "downside_vol_bps",
    "upside_vol_bps",
    "drawdown_60_bps",
    "runup_60_bps",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
]

ENHANCED_FEATURE_COLUMNS = FEATURE_COLUMNS + ENHANCED_INDICATOR_COLUMNS


def add_enhanced_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add pair-normalized technical indicators without changing baseline columns."""
    if df.empty:
        return df
    out = df.copy()
    close = out["close"].astype(float).replace(0, np.nan)
    open_price = out["open"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    volume = out["volume"].astype(float)
    quote_volume = out.get("quote_volume", close * volume).astype(float)
    log_return = out.get("log_return", np.log(close / close.shift(1))).astype(float).fillna(0.0)

    for window in (3, 6, 24, 60):
        out[f"return_{window}_bps"] = (close / close.shift(window) - 1.0).fillna(0.0) * 10000.0

    ema_fast = close.ewm(span=12, adjust=False, min_periods=1).mean()
    ema_slow = close.ewm(span=26, adjust=False, min_periods=1).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=9, adjust=False, min_periods=1).mean()
    out["ema_fast_distance_bps"] = ((close - ema_fast) / close * 10000.0).fillna(0.0)
    out["ema_slow_distance_bps"] = ((close - ema_slow) / close * 10000.0).fillna(0.0)
    out["ema_cross_bps"] = ((ema_fast - ema_slow) / close * 10000.0).fillna(0.0)
    out["macd_bps"] = (macd / close * 10000.0).fillna(0.0)
    out["macd_signal_bps"] = (macd_signal / close * 10000.0).fillna(0.0)

    delta = close.diff().fillna(0.0)
    gains = delta.clip(lower=0).rolling(14, min_periods=1).mean()
    losses = (-delta.clip(upper=0)).rolling(14, min_periods=1).mean()
    rs = gains / losses.replace(0, np.nan)
    out["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    rolling_mean = close.rolling(20, min_periods=2).mean()
    rolling_std = close.rolling(20, min_periods=2).std().replace(0, np.nan)
    out["bollinger_position_20"] = ((close - rolling_mean) / (2.0 * rolling_std)).fillna(0.0)
    out["bollinger_width_bps"] = ((4.0 * rolling_std) / close * 10000.0).fillna(0.0)

    volume_mean = volume.rolling(60, min_periods=2).mean()
    volume_std = volume.rolling(60, min_periods=2).std().replace(0, np.nan)
    quote_mean = quote_volume.rolling(60, min_periods=2).mean()
    quote_std = quote_volume.rolling(60, min_periods=2).std().replace(0, np.nan)
    out["volume_zscore_60"] = ((volume - volume_mean) / volume_std).fillna(0.0)
    out["quote_volume_zscore_60"] = ((quote_volume - quote_mean) / quote_std).fillna(0.0)

    range_width = (high - low).replace(0, np.nan)
    out["candle_body_bps"] = ((close - open_price) / close * 10000.0).fillna(0.0)
    out["upper_wick_bps"] = ((high - np.maximum(open_price, close)) / close * 10000.0).fillna(0.0)
    out["lower_wick_bps"] = ((np.minimum(open_price, close) - low) / close * 10000.0).fillna(0.0)
    out["close_position_in_range"] = ((close - low) / range_width).fillna(0.5).clip(0.0, 1.0)

    downside = log_return.clip(upper=0)
    upside = log_return.clip(lower=0)
    out["downside_vol_bps"] = downside.rolling(60, min_periods=2).std().fillna(0.0) * 10000.0
    out["upside_vol_bps"] = upside.rolling(60, min_periods=2).std().fillna(0.0) * 10000.0
    out["drawdown_60_bps"] = ((close / close.rolling(60, min_periods=1).max()) - 1.0).fillna(0.0) * 10000.0
    out["runup_60_bps"] = ((close / close.rolling(60, min_periods=1).min()) - 1.0).fillna(0.0) * 10000.0

    timestamps = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    hour = timestamps.dt.hour.fillna(0).astype(float) + timestamps.dt.minute.fillna(0).astype(float) / 60.0
    day = timestamps.dt.dayofweek.fillna(0).astype(float)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["day_of_week_sin"] = np.sin(2.0 * np.pi * day / 7.0)
    out["day_of_week_cos"] = np.cos(2.0 * np.pi * day / 7.0)

    for column in ENHANCED_INDICATOR_COLUMNS:
        out[column] = out[column].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out


def events_to_frame(events: Iterable[EventEnvelope]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    latest_book: dict[str, float] = {"bid_price": math.nan, "ask_price": math.nan, "bid_qty": math.nan, "ask_qty": math.nan}
    latest_trade_sign = 0.0
    last_seq: int | None = None
    gap_flag = False
    for event in sorted(events, key=lambda e: (e.exchange_time, e.sequence or -1)):
        if event.sequence is not None and last_seq is not None and event.sequence > last_seq + 1:
            gap_flag = True
        if event.sequence is not None:
            last_seq = event.sequence
        payload = event.payload
        if event.event_type == "book_ticker":
            latest_book = {k: float(payload[k]) for k in ["bid_price", "ask_price", "bid_qty", "ask_qty"]}
        elif event.event_type == "agg_trade":
            latest_trade_sign = float(payload.get("side_sign", 0))
        elif event.event_type == "candle":
            close = float(payload["close"])
            row = {
                "timestamp": event.exchange_time.isoformat(),
                "symbol": event.symbol,
                "open": float(payload["open"]),
                "high": float(payload["high"]),
                "low": float(payload["low"]),
                "close": close,
                "volume": float(payload["volume"]),
                "quote_volume": float(payload.get("quote_volume", close * float(payload["volume"]))),
                "regime": str(payload.get("regime", "unknown")),
                "stale_flag": bool(payload.get("stale", False)),
                "gap_flag": gap_flag or bool(payload.get("missing_hint", False)),
                "trade_sign": latest_trade_sign,
                **latest_book,
            }
            rows.append(row)
            gap_flag = False
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["prev_close"] = df["close"].shift(1)
    df["log_return"] = np.log(df["close"] / df["prev_close"]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    df["realized_vol_bps"] = df["log_return"].rolling(20, min_periods=2).std().fillna(0.0) * 10000.0
    tr = np.maximum(df["high"] - df["low"], np.maximum(abs(df["high"] - df["prev_close"].fillna(df["open"])), abs(df["low"] - df["prev_close"].fillna(df["open"]))))
    df["atr_bps"] = (tr.rolling(14, min_periods=1).mean() / df["close"] * 10000.0).fillna(0.0)
    df["dollar_volume"] = df["close"] * df["volume"]
    vwap = (df["close"] * df["volume"]).rolling(20, min_periods=1).sum() / df["volume"].rolling(20, min_periods=1).sum()
    df["vwap_distance_bps"] = ((df["close"] - vwap) / df["close"] * 10000.0).fillna(0.0)
    mid = (df["bid_price"] + df["ask_price"]) / 2.0
    df["spread_bps"] = ((df["ask_price"] - df["bid_price"]) / mid * 10000.0).replace([np.inf, -np.inf], np.nan).fillna(9999.0)
    df["relative_spread_bps"] = df["spread_bps"]
    df["top_bid_qty"] = df["bid_qty"].fillna(0.0)
    df["top_ask_qty"] = df["ask_qty"].fillna(0.0)
    denom = (df["top_bid_qty"] + df["top_ask_qty"]).replace(0, np.nan)
    df["depth_imbalance"] = ((df["top_bid_qty"] - df["top_ask_qty"]) / denom).fillna(0.0)
    df["microprice"] = ((df["ask_price"] * df["top_bid_qty"] + df["bid_price"] * df["top_ask_qty"]) / denom).fillna(df["close"])
    df["trade_sign_imbalance"] = df["trade_sign"].rolling(10, min_periods=1).mean().fillna(0.0)
    df["order_flow_imbalance"] = (df["top_bid_qty"].diff().fillna(0.0) - df["top_ask_qty"].diff().fillna(0.0)) / denom.fillna(1.0)
    df["momentum_bps"] = (df["close"] / df["close"].shift(12) - 1.0).fillna(0.0) * 10000.0
    df["mean_reversion_bps"] = -df["vwap_distance_bps"]
    df["liquidity_regime"] = np.where((df["relative_spread_bps"] < 20) & (df["dollar_volume"] > 100), 1.0, 0.0)
    df["volatility_regime"] = np.where(df["realized_vol_bps"] < 250, 1.0, 0.0)
    for col in FEATURE_COLUMNS:
        if col not in df:
            df[col] = 0.0
    return add_enhanced_indicators(df)


def feature_schema_hash() -> str:
    import hashlib, json
    return hashlib.sha256(json.dumps(FEATURE_COLUMNS, sort_keys=True).encode()).hexdigest()
