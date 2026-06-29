from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from html import escape
import json
from pathlib import Path
import shutil
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, precision_score, roc_auc_score

from quantbot.research.volume_perturbation import load_compact_candles


SYMBOL_FEATURES_5M = [
    "ret_5m_bps",
    "ret_15m_bps",
    "ret_30m_bps",
    "ret_1h_bps",
    "ret_2h_bps",
    "ret_4h_bps",
    "ret_6h_bps",
    "ret_12h_bps",
    "volatility_1h_bps",
    "volatility_4h_bps",
    "downside_volatility_4h_bps",
    "atr_1h_bps",
    "atr_4h_bps",
    "range_5m_bps",
    "body_5m_bps",
    "close_location_5m",
    "upper_wick_5m_bps",
    "lower_wick_5m_bps",
    "volume_z_1h",
    "volume_z_4h",
    "volume_trend_1h_vs_4h",
    "dist_to_low_4h_bps",
    "dist_to_high_4h_bps",
    "bars_since_low_4h",
    "position_4h",
    "drawdown_from_4h_high_bps",
    "rebound_from_4h_low_bps",
    "rsi_1h",
    "rsi_4h",
    "macd_1h_4h_bps",
    "ema_trend_1h_4h_bps",
    "bollinger_z_4h",
    "vwap_dist_1h_bps",
    "vwap_dist_4h_bps",
    "x_ret_1h_rank",
    "x_ret_4h_rank",
    "x_volume_z_rank",
    "x_position_4h_rank",
    "x_drawdown_rank",
    "x_volatility_rank",
    "x_vwap_dist_rank",
    "x_market_ret_1h_mean_bps",
    "x_market_ret_4h_mean_bps",
    "x_market_breadth_1h",
    "x_market_volatility_4h_median_bps",
]

SELL_FEATURE_COLUMNS = [
    "open_net_bps",
    "max_net_so_far_bps",
    "bars_held",
    "remaining_bars",
    "ret_5m_bps",
    "ret_15m_bps",
    "ret_1h_bps",
    "ret_4h_bps",
    "volatility_1h_bps",
    "volatility_4h_bps",
    "atr_1h_bps",
    "atr_4h_bps",
    "range_5m_bps",
    "volume_z_1h",
    "volume_z_4h",
    "volume_trend_1h_vs_4h",
    "position_4h",
    "drawdown_from_4h_high_bps",
    "rebound_from_4h_low_bps",
    "rsi_1h",
    "rsi_4h",
    "macd_1h_4h_bps",
    "bollinger_z_4h",
    "vwap_dist_4h_bps",
]

TRADE_COLUMNS = [
    "entry_timestamp",
    "exit_timestamp",
    "symbol",
    "entry_price",
    "exit_price",
    "buy_probability",
    "predicted_symbol_probability",
    "predicted_peak_net_bps",
    "predicted_peak_offset_bars",
    "target_net_bps",
    "sell_continue_probability",
    "actual_labeled_best_symbol",
    "actual_best_future_peak_net_bps",
    "net_bps",
    "return_usdt",
    "cash_before_usdt",
    "cash_after_usdt",
    "exit_reason",
    "is_win",
    "cum_net_bps",
]


@dataclass(frozen=True)
class All4OneConfig:
    train_months: float = 21.0
    validation_months: float = 3.0
    calibration_months: float = 3.0
    interval_minutes: int = 5
    dip_lookback_hours: float = 4.0
    peak_window_hours: float = 6.0
    sell_lookahead_hours: float = 2.0
    max_dip_distance_bps: float = 10.0
    min_buy_after_trough_bars: int = 0
    max_buy_after_trough_bars: int | None = None
    sell_before_peak_bars: int = 0
    min_future_net_bps: float = 35.0
    max_success_drawdown_bps: float = 180.0
    roundtrip_fee_bps: float = 20.0
    stop_loss_bps: float = 140.0
    min_exit_net_bps: float = 35.0
    max_target_net_bps: float = 180.0
    min_buy_probability_grid: tuple[float, ...] = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
    min_symbol_probability_grid: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30)
    min_predicted_net_bps_grid: tuple[float, ...] = (20.0, 35.0, 50.0, 80.0)
    min_sell_continue_probability: float = 0.45
    max_trades_per_day: int = 4
    starting_cash_usdt: float = 100.0
    model_max_iter: int = 180
    max_sell_training_entries: int = 5000
    seed: int = 42

    @property
    def dip_lookback_bars(self) -> int:
        return max(2, int(round(self.dip_lookback_hours * 60 / self.interval_minutes)))

    @property
    def peak_window_bars(self) -> int:
        return max(1, int(round(self.peak_window_hours * 60 / self.interval_minutes)))

    @property
    def sell_lookahead_bars(self) -> int:
        return max(1, int(round(self.sell_lookahead_hours * 60 / self.interval_minutes)))


@dataclass(frozen=True)
class All4OneSearchSpace:
    max_dip_distance_bps: tuple[float, ...] = (5.0, 10.0, 15.0, 25.0)
    min_future_net_bps: tuple[float, ...] = (25.0, 35.0, 50.0)
    max_success_drawdown_bps: tuple[float, ...] = (120.0, 180.0, 260.0)
    stop_loss_bps: tuple[float, ...] = (90.0, 140.0, 220.0)
    min_exit_net_bps: tuple[float, ...] = (30.0, 35.0, 50.0)
    max_trades_per_day: tuple[int, ...] = (1, 2, 4, 8)
    min_sell_continue_probability: tuple[float, ...] = (0.35, 0.45, 0.55)


def _future_window_stats(values: np.ndarray, window: int, *, reducer: str) -> np.ndarray:
    out = np.full(len(values), np.nan)
    if len(values) <= window:
        return out
    windows = np.lib.stride_tricks.sliding_window_view(values[1:], window_shape=window)
    if reducer == "max":
        reduced = windows.max(axis=1)
    elif reducer == "min":
        reduced = windows.min(axis=1)
    elif reducer == "argmax":
        reduced = windows.argmax(axis=1) + 1
    else:
        raise ValueError(f"unsupported reducer: {reducer}")
    out[: len(reduced)] = reduced
    return out


def _future_value_at_offset(values: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    out = np.full(len(values), np.nan)
    indexes = np.arange(len(values))
    valid_offsets = ~np.isnan(offsets)
    target = np.zeros(len(values), dtype=int)
    target[valid_offsets] = indexes[valid_offsets] + offsets[valid_offsets].astype(int)
    valid = valid_offsets & (target >= 0) & (target < len(values))
    out[valid] = values[target[valid]]
    return out


def _rolling_bars_since_min(values: np.ndarray, window: int) -> np.ndarray:
    out = np.full(len(values), np.nan)
    if len(values) < window:
        return out
    windows = np.lib.stride_tricks.sliding_window_view(values, window_shape=window)
    argmin = windows.argmin(axis=1)
    out[window - 1 :] = (window - 1) - argmin
    return out


def _add_symbol_features_and_labels(frame: pd.DataFrame, config: All4OneConfig) -> pd.DataFrame:
    frame = frame.sort_values("timestamp").reset_index(drop=True).copy()
    close = frame["close"].astype(float)
    high = frame["high"].astype(float)
    low = frame["low"].astype(float)
    open_price = frame["open"].astype(float)
    quote_volume = frame["quote_volume"].astype(float)
    bar_map = {
        "5m": 1,
        "15m": 3,
        "30m": 6,
        "1h": 12,
        "2h": 24,
        "4h": config.dip_lookback_bars,
        "6h": config.peak_window_bars,
        "12h": config.peak_window_bars * 2,
    }
    for label, bars in bar_map.items():
        frame[f"ret_{label}_bps"] = (close / close.shift(bars) - 1.0) * 10000.0
    ret_5m = frame["ret_5m_bps"]
    dip_min_periods = min(18, config.dip_lookback_bars)
    peak_trend_min_periods = min(36, config.peak_window_bars * 2)
    frame["volatility_1h_bps"] = ret_5m.rolling(12, min_periods=6).std()
    frame["volatility_4h_bps"] = ret_5m.rolling(
        config.dip_lookback_bars,
        min_periods=dip_min_periods,
    ).std()
    frame["downside_volatility_4h_bps"] = ret_5m.clip(upper=0.0).rolling(
        config.dip_lookback_bars,
        min_periods=dip_min_periods,
    ).std()
    frame["range_5m_bps"] = (high / low - 1.0) * 10000.0
    frame["body_5m_bps"] = (close / open_price - 1.0) * 10000.0
    candle_range = (high - low).replace(0, np.nan)
    frame["close_location_5m"] = ((close - low) / candle_range).clip(0.0, 1.0)
    frame["upper_wick_5m_bps"] = (high / np.maximum(open_price, close) - 1.0) * 10000.0
    frame["lower_wick_5m_bps"] = (np.minimum(open_price, close) / low - 1.0) * 10000.0
    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    frame["atr_1h_bps"] = true_range.rolling(12, min_periods=6).mean() / close * 10000.0
    frame["atr_4h_bps"] = (
        true_range.rolling(config.dip_lookback_bars, min_periods=dip_min_periods).mean()
        / close
        * 10000.0
    )
    log_volume = np.log1p(quote_volume)
    for label, bars, min_periods in (
        ("1h", 12, 6),
        ("4h", config.dip_lookback_bars, dip_min_periods),
    ):
        mean = log_volume.rolling(bars, min_periods=min_periods).mean()
        std = log_volume.rolling(bars, min_periods=min_periods).std().replace(0, np.nan)
        frame[f"volume_z_{label}"] = ((log_volume - mean) / std).replace([np.inf, -np.inf], np.nan)
    volume_1h = quote_volume.rolling(12, min_periods=6).mean()
    volume_4h = quote_volume.rolling(config.dip_lookback_bars, min_periods=dip_min_periods).mean()
    frame["volume_trend_1h_vs_4h"] = (volume_1h / volume_4h.replace(0, np.nan) - 1.0).replace(
        [np.inf, -np.inf],
        np.nan,
    )
    rolling_low = low.rolling(config.dip_lookback_bars, min_periods=dip_min_periods).min()
    rolling_high = high.rolling(config.dip_lookback_bars, min_periods=dip_min_periods).max()
    span = (rolling_high - rolling_low).replace(0, np.nan)
    frame["dist_to_low_4h_bps"] = (close / rolling_low - 1.0) * 10000.0
    frame["dist_to_high_4h_bps"] = (close / rolling_high - 1.0) * 10000.0
    frame["bars_since_low_4h"] = _rolling_bars_since_min(
        low.to_numpy(float),
        config.dip_lookback_bars,
    )
    frame["position_4h"] = ((close - rolling_low) / span).clip(0.0, 1.0)
    frame["drawdown_from_4h_high_bps"] = (close / rolling_high - 1.0) * 10000.0
    frame["rebound_from_4h_low_bps"] = (close / rolling_low - 1.0) * 10000.0
    delta = close.diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)
    for label, bars, min_periods in (
        ("1h", 12, 6),
        ("4h", config.dip_lookback_bars, dip_min_periods),
    ):
        avg_gain = gains.rolling(bars, min_periods=min_periods).mean()
        avg_loss = losses.rolling(bars, min_periods=min_periods).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        frame[f"rsi_{label}"] = (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)
    ema_1h = close.ewm(span=12, adjust=False, min_periods=6).mean()
    ema_4h = close.ewm(
        span=config.dip_lookback_bars,
        adjust=False,
        min_periods=dip_min_periods,
    ).mean()
    ema_12h = close.ewm(
        span=config.peak_window_bars * 2,
        adjust=False,
        min_periods=peak_trend_min_periods,
    ).mean()
    frame["macd_1h_4h_bps"] = (ema_1h / ema_4h - 1.0) * 10000.0
    frame["ema_trend_1h_4h_bps"] = (ema_4h / ema_12h - 1.0) * 10000.0
    rolling_mean_4h = close.rolling(config.dip_lookback_bars, min_periods=dip_min_periods).mean()
    rolling_std_4h = (
        close.rolling(config.dip_lookback_bars, min_periods=dip_min_periods).std().replace(0, np.nan)
    )
    frame["bollinger_z_4h"] = (close - rolling_mean_4h) / rolling_std_4h
    typical_price = (high + low + close) / 3.0
    base_volume_estimate = quote_volume / typical_price.replace(0, np.nan)
    for label, bars, min_periods in (
        ("1h", 12, 6),
        ("4h", config.dip_lookback_bars, dip_min_periods),
    ):
        rolling_quote = quote_volume.rolling(bars, min_periods=min_periods).sum()
        rolling_base = base_volume_estimate.rolling(bars, min_periods=min_periods).sum().replace(0, np.nan)
        rolling_vwap = rolling_quote / rolling_base
        frame[f"vwap_dist_{label}_bps"] = (close / rolling_vwap - 1.0) * 10000.0
    future_high = _future_window_stats(high.to_numpy(float), config.peak_window_bars, reducer="max")
    future_low = _future_window_stats(low.to_numpy(float), config.peak_window_bars, reducer="min")
    peak_offset = _future_window_stats(high.to_numpy(float), config.peak_window_bars, reducer="argmax")
    raw_peak_offset = peak_offset.copy()
    sell_offset = np.maximum(
        1,
        raw_peak_offset - max(0, int(config.sell_before_peak_bars)),
    )
    future_label_high = _future_value_at_offset(high.to_numpy(float), sell_offset)
    frame["future_raw_peak_gross_bps"] = (future_high / close.to_numpy(float) - 1.0) * 10000.0
    frame["future_raw_peak_net_bps"] = frame["future_raw_peak_gross_bps"] - config.roundtrip_fee_bps
    frame["future_peak_gross_bps"] = (future_label_high / close.to_numpy(float) - 1.0) * 10000.0
    frame["future_peak_net_bps"] = frame["future_peak_gross_bps"] - config.roundtrip_fee_bps
    frame["future_trough_gross_bps"] = (future_low / close.to_numpy(float) - 1.0) * 10000.0
    frame["future_raw_peak_offset_bars"] = raw_peak_offset
    frame["future_peak_offset_bars"] = sell_offset
    return frame


def _wide_feature_name(symbol: str, feature: str) -> str:
    return f"{symbol}__{feature}"


def build_all4one_dataset(
    candles: pd.DataFrame,
    config: All4OneConfig,
    symbols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    if symbols is None:
        symbols = sorted(candles["symbol"].unique().tolist())
    symbols = [symbol.upper() for symbol in symbols]
    symbol_frames = [
        _add_symbol_features_and_labels(frame, config)
        for symbol, frame in candles[candles["symbol"].isin(symbols)].groupby("symbol")
        if symbol in symbols
    ]
    long = pd.concat(symbol_frames, ignore_index=True).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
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
    for column in SYMBOL_FEATURES_5M:
        long[column] = long[column].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    max_buy_after_trough_bars = (
        config.dip_lookback_bars
        if config.max_buy_after_trough_bars is None
        else config.max_buy_after_trough_bars
    )
    long["dip_candidate"] = (
        (long["dist_to_low_4h_bps"] <= config.max_dip_distance_bps)
        & (long["bars_since_low_4h"] >= config.min_buy_after_trough_bars)
        & (long["bars_since_low_4h"] <= max_buy_after_trough_bars)
    )
    long["entry_success"] = (
        long["dip_candidate"]
        & (long["future_peak_net_bps"] >= config.min_future_net_bps)
        & (long["future_trough_gross_bps"] >= -config.max_success_drawdown_bps)
    )
    feature_columns: list[str] = []
    wide_parts: list[pd.DataFrame] = []
    for symbol in symbols:
        frame = long[long["symbol"] == symbol].set_index("timestamp")
        renamed = frame[SYMBOL_FEATURES_5M].rename(
            columns={feature: _wide_feature_name(symbol, feature) for feature in SYMBOL_FEATURES_5M}
        )
        feature_columns.extend(renamed.columns.tolist())
        wide_parts.append(renamed)
    dataset = pd.concat(wide_parts, axis=1).sort_index()
    dataset[feature_columns] = dataset[feature_columns].fillna(0.0)
    labels = []
    for timestamp, group in long.groupby("timestamp", sort=True):
        successes = group[group["entry_success"]].copy()
        if successes.empty:
            labels.append(
                {
                    "timestamp": timestamp,
                    "buy_signal": 0,
                    "best_symbol": "NO_TRADE",
                    "best_future_peak_net_bps": 0.0,
                    "best_future_peak_offset_bars": 0.0,
                    "candidate_count": int(group["dip_candidate"].sum()),
                }
            )
            continue
        best = successes.sort_values("future_peak_net_bps", ascending=False).iloc[0]
        labels.append(
            {
                "timestamp": timestamp,
                "buy_signal": 1,
                "best_symbol": str(best["symbol"]),
                "best_future_peak_net_bps": float(best["future_peak_net_bps"]),
                "best_future_peak_offset_bars": float(best["future_peak_offset_bars"]),
                "candidate_count": int(group["dip_candidate"].sum()),
            }
        )
    labels_df = pd.DataFrame(labels).set_index("timestamp")
    dataset = dataset.join(labels_df, how="inner").reset_index()
    dataset = dataset.dropna(subset=feature_columns + ["buy_signal", "best_symbol"]).reset_index(drop=True)
    return dataset, long, feature_columns


def _fit_classifier(x: pd.DataFrame, y: pd.Series, *, seed: int, max_iter: int) -> Any:
    if y.empty:
        model = DummyClassifier(strategy="constant", constant=0)
        model.fit(pd.DataFrame(np.zeros((1, len(x.columns))), columns=x.columns), pd.Series([0]))
        return model
    if y.nunique() < 2:
        model = DummyClassifier(strategy="constant", constant=y.iloc[0])
    else:
        model = HistGradientBoostingClassifier(
            max_iter=max_iter,
            learning_rate=0.04,
            max_leaf_nodes=31,
            l2_regularization=0.04,
            class_weight="balanced",
            random_state=seed,
        )
    model.fit(x, y)
    return model


def _fit_regressor(x: pd.DataFrame, y: pd.Series, *, seed: int, max_iter: int) -> Any:
    if len(y) < 10 or float(y.std()) == 0.0:
        model = DummyRegressor(strategy="mean")
    else:
        model = HistGradientBoostingRegressor(
            max_iter=max_iter,
            learning_rate=0.04,
            max_leaf_nodes=31,
            l2_regularization=0.04,
            random_state=seed,
        )
    model.fit(x, y)
    return model


def _build_sell_dataset(
    rows: pd.DataFrame,
    long_features: pd.DataFrame,
    config: All4OneConfig,
) -> pd.DataFrame:
    buy_rows = rows[rows["buy_signal"] == 1].copy()
    if len(buy_rows) > config.max_sell_training_entries:
        buy_rows = buy_rows.sample(config.max_sell_training_entries, random_state=config.seed).sort_values("timestamp")
    lookup = {
        symbol: frame.sort_values("timestamp").reset_index(drop=True)
        for symbol, frame in long_features.groupby("symbol")
    }
    index_lookup = {
        symbol: {ts: idx for idx, ts in enumerate(frame["timestamp"].tolist())}
        for symbol, frame in lookup.items()
    }
    out: list[dict[str, Any]] = []
    for row in buy_rows.itertuples(index=False):
        symbol = str(row.best_symbol)
        frame = lookup.get(symbol)
        idx = index_lookup.get(symbol, {}).get(pd.Timestamp(row.timestamp))
        if frame is None or idx is None or idx + config.peak_window_bars >= len(frame):
            continue
        entry = float(frame.at[idx, "close"])
        max_high = entry
        for offset in range(1, config.peak_window_bars + 1):
            pos = idx + offset
            current_close = float(frame.at[pos, "close"])
            max_high = max(max_high, float(frame.at[pos, "high"]))
            open_net_bps = (current_close / entry - 1.0) * 10000.0 - config.roundtrip_fee_bps
            max_net_so_far_bps = (max_high / entry - 1.0) * 10000.0 - config.roundtrip_fee_bps
            lookahead_end = min(pos + config.sell_lookahead_bars, idx + config.peak_window_bars, len(frame) - 1)
            future_max = float(frame.loc[pos + 1 : lookahead_end, "high"].max()) if pos < lookahead_end else current_close
            future_net_bps = (future_max / entry - 1.0) * 10000.0 - config.roundtrip_fee_bps
            item = {
                "open_net_bps": open_net_bps,
                "max_net_so_far_bps": max_net_so_far_bps,
                "bars_held": float(offset),
                "remaining_bars": float(config.peak_window_bars - offset),
                "continue_2h_success": int(future_net_bps >= config.min_exit_net_bps),
            }
            for feature in SELL_FEATURE_COLUMNS:
                if feature not in item:
                    item[feature] = float(frame.at[pos, feature])
            out.append(item)
    sell = pd.DataFrame(out)
    if sell.empty:
        return pd.DataFrame(columns=SELL_FEATURE_COLUMNS + ["continue_2h_success"])
    sell[SELL_FEATURE_COLUMNS] = sell[SELL_FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return sell


def _fit_models(
    train: pd.DataFrame,
    long_features: pd.DataFrame,
    feature_columns: list[str],
    config: All4OneConfig,
) -> dict[str, Any]:
    x_train = train[feature_columns]
    buy = _fit_classifier(x_train, train["buy_signal"].astype(int), seed=config.seed, max_iter=config.model_max_iter)
    buy_only = train[train["buy_signal"] == 1].copy()
    if buy_only.empty:
        symbol = DummyClassifier(strategy="constant", constant="NO_TRADE")
        symbol.fit(x_train, pd.Series(["NO_TRADE"] * len(train)))
        peak_return = _fit_regressor(
            x_train, pd.Series([0.0] * len(train)), seed=config.seed + 2, max_iter=config.model_max_iter
        )
        peak_offset = _fit_regressor(
            x_train, pd.Series([1.0] * len(train)), seed=config.seed + 3, max_iter=config.model_max_iter
        )
    else:
        symbol = _fit_classifier(
            buy_only[feature_columns], buy_only["best_symbol"], seed=config.seed + 1, max_iter=config.model_max_iter
        )
        peak_return = _fit_regressor(
            buy_only[feature_columns],
            buy_only["best_future_peak_net_bps"].astype(float),
            seed=config.seed + 2,
            max_iter=config.model_max_iter,
        )
        peak_offset = _fit_regressor(
            buy_only[feature_columns],
            buy_only["best_future_peak_offset_bars"].astype(float),
            seed=config.seed + 3,
            max_iter=config.model_max_iter,
        )
    sell_rows = _build_sell_dataset(train, long_features, config)
    sell_continue = _fit_classifier(
        sell_rows[SELL_FEATURE_COLUMNS],
        sell_rows["continue_2h_success"].astype(int),
        seed=config.seed + 4,
        max_iter=config.model_max_iter,
    )
    return {
        "buy": buy,
        "symbol": symbol,
        "peak_return": peak_return,
        "peak_offset": peak_offset,
        "sell_continue": sell_continue,
    }


def _positive_probability(model: Any, x: pd.DataFrame, positive: Any = 1) -> np.ndarray:
    if not hasattr(model, "predict_proba"):
        return np.zeros(len(x))
    probabilities = model.predict_proba(x)
    classes = list(model.classes_)
    if positive not in classes:
        return np.zeros(len(x))
    return probabilities[:, classes.index(positive)]


def _max_class_probability(model: Any, x: pd.DataFrame) -> np.ndarray:
    if not hasattr(model, "predict_proba"):
        return np.ones(len(x))
    probabilities = model.predict_proba(x)
    return probabilities.max(axis=1)


def _predict(frame: pd.DataFrame, models: dict[str, Any], feature_columns: list[str], config: All4OneConfig) -> pd.DataFrame:
    out = frame.copy()
    x = out[feature_columns]
    out["buy_probability"] = _positive_probability(models["buy"], x, 1)
    out["predicted_symbol"] = models["symbol"].predict(x)
    out["predicted_symbol_probability"] = _max_class_probability(models["symbol"], x)
    out["predicted_peak_net_bps"] = models["peak_return"].predict(x)
    out["predicted_peak_offset_bars"] = (
        np.rint(models["peak_offset"].predict(x)).clip(1, config.peak_window_bars).astype(int)
    )
    out["model_score"] = (
        out["buy_probability"]
        * out["predicted_symbol_probability"]
        * out["predicted_peak_net_bps"].clip(lower=0.0)
    )
    return out


def _sell_continue_probability(model: Any, row: dict[str, float]) -> float:
    frame = pd.DataFrame([row], columns=SELL_FEATURE_COLUMNS)
    return float(_positive_probability(model, frame, 1)[0])


def _simulate_predictions(
    predictions: pd.DataFrame,
    long_features: pd.DataFrame,
    models: dict[str, Any],
    *,
    min_buy_probability: float,
    min_symbol_probability: float,
    min_predicted_net_bps: float,
    config: All4OneConfig,
) -> pd.DataFrame:
    eligible = predictions[
        (predictions["buy_probability"] >= min_buy_probability)
        & (predictions["predicted_symbol_probability"] >= min_symbol_probability)
        & (predictions["predicted_peak_net_bps"] >= min_predicted_net_bps)
        & (predictions["predicted_symbol"] != "NO_TRADE")
    ].copy()
    if eligible.empty:
        return pd.DataFrame()
    eligible = eligible.sort_values(["timestamp", "model_score"], ascending=[True, False]).drop_duplicates("timestamp")
    lookup = {
        symbol: frame.sort_values("timestamp").reset_index(drop=True)
        for symbol, frame in long_features.groupby("symbol")
    }
    index_lookup = {
        symbol: {ts: idx for idx, ts in enumerate(frame["timestamp"].tolist())}
        for symbol, frame in lookup.items()
    }
    rows: list[dict[str, Any]] = []
    cash = config.starting_cash_usdt
    next_allowed_ts = pd.Timestamp.min.tz_localize("UTC")
    trades_by_day: dict[pd.Timestamp, int] = {}
    for row in eligible.itertuples(index=False):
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
        if float(frame.at[idx, "dist_to_low_4h_bps"]) > config.max_dip_distance_bps:
            continue
        max_buy_after_trough_bars = (
            config.dip_lookback_bars
            if config.max_buy_after_trough_bars is None
            else config.max_buy_after_trough_bars
        )
        bars_since_low = float(frame.at[idx, "bars_since_low_4h"])
        if (
            bars_since_low < config.min_buy_after_trough_bars
            or bars_since_low > max_buy_after_trough_bars
        ):
            continue
        entry_price = float(frame.at[idx, "close"])
        target_net_bps = min(
            max(float(row.predicted_peak_net_bps), min_predicted_net_bps, config.min_exit_net_bps),
            config.max_target_net_bps,
        )
        target_gross_bps = target_net_bps + config.roundtrip_fee_bps
        target_price = entry_price * (1.0 + target_gross_bps / 10000.0)
        stop_price = entry_price * (1.0 - config.stop_loss_bps / 10000.0)
        exit_idx = idx + config.peak_window_bars
        exit_price = float(frame.at[exit_idx, "close"])
        exit_ts = frame.at[exit_idx, "timestamp"]
        exit_reason = "timeout_close"
        net_bps = (exit_price / entry_price - 1.0) * 10000.0 - config.roundtrip_fee_bps
        max_high = entry_price
        sell_continue_probability = np.nan
        for future_idx in range(idx + 1, exit_idx + 1):
            max_high = max(max_high, float(frame.at[future_idx, "high"]))
            if float(frame.at[future_idx, "low"]) <= stop_price:
                exit_price = stop_price
                exit_ts = frame.at[future_idx, "timestamp"]
                net_bps = -config.stop_loss_bps - config.roundtrip_fee_bps
                exit_reason = "stop_loss"
                break
            if float(frame.at[future_idx, "high"]) >= target_price:
                exit_price = target_price
                exit_ts = frame.at[future_idx, "timestamp"]
                net_bps = target_net_bps
                exit_reason = "target_hit"
                break
            close_price = float(frame.at[future_idx, "close"])
            current_net_bps = (close_price / entry_price - 1.0) * 10000.0 - config.roundtrip_fee_bps
            reached_predicted_peak_time = (future_idx - idx) >= int(row.predicted_peak_offset_bars)
            if current_net_bps < config.min_exit_net_bps:
                continue
            if reached_predicted_peak_time:
                exit_price = close_price
                exit_ts = frame.at[future_idx, "timestamp"]
                net_bps = current_net_bps
                exit_reason = "sell_model"
                break
            sell_row = {
                "open_net_bps": current_net_bps,
                "max_net_so_far_bps": (max_high / entry_price - 1.0) * 10000.0 - config.roundtrip_fee_bps,
                "bars_held": float(future_idx - idx),
                "remaining_bars": float(exit_idx - future_idx),
            }
            for feature in SELL_FEATURE_COLUMNS:
                if feature not in sell_row:
                    sell_row[feature] = float(frame.at[future_idx, feature])
            sell_continue_probability = _sell_continue_probability(models["sell_continue"], sell_row)
            if sell_continue_probability < config.min_sell_continue_probability:
                exit_price = close_price
                exit_ts = frame.at[future_idx, "timestamp"]
                net_bps = current_net_bps
                exit_reason = "sell_model"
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
                "predicted_symbol_probability": float(row.predicted_symbol_probability),
                "predicted_peak_net_bps": float(row.predicted_peak_net_bps),
                "predicted_peak_offset_bars": int(row.predicted_peak_offset_bars),
                "target_net_bps": float(target_net_bps),
                "sell_continue_probability": sell_continue_probability,
                "actual_labeled_best_symbol": str(row.best_symbol),
                "actual_best_future_peak_net_bps": float(row.best_future_peak_net_bps),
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
    if not trades.empty:
        trades["cum_net_bps"] = ((trades["cash_after_usdt"] / config.starting_cash_usdt) - 1.0) * 10000.0
    else:
        trades = pd.DataFrame(columns=TRADE_COLUMNS)
    return trades


def _choose_thresholds(
    predictions: pd.DataFrame,
    long_features: pd.DataFrame,
    models: dict[str, Any],
    config: All4OneConfig,
) -> dict[str, float]:
    best: tuple[float, dict[str, float]] | None = None
    for min_buy in config.min_buy_probability_grid:
        for min_symbol in config.min_symbol_probability_grid:
            for min_predicted in config.min_predicted_net_bps_grid:
                trades = _simulate_predictions(
                    predictions,
                    long_features,
                    models,
                    min_buy_probability=min_buy,
                    min_symbol_probability=min_symbol,
                    min_predicted_net_bps=min_predicted,
                    config=config,
                )
                fills = len(trades)
                final_cash = float(trades["cash_after_usdt"].iloc[-1]) if fills else config.starting_cash_usdt
                return_bps = (final_cash / config.starting_cash_usdt - 1.0) * 10000.0
                win_rate = float(trades["is_win"].mean()) if fills else 0.0
                score = return_bps + 220.0 * win_rate - max(0, 15 - fills) * 35.0
                candidate = {
                    "min_buy_probability": float(min_buy),
                    "min_symbol_probability": float(min_symbol),
                    "min_predicted_net_bps": float(min_predicted),
                    "calibration_fills": float(fills),
                    "calibration_return_bps": float(return_bps),
                    "calibration_win_rate": win_rate,
                    "calibration_score": score,
                }
                if best is None or score > best[0]:
                    best = (score, candidate)
    if best is None:
        return {
            "min_buy_probability": 0.6,
            "min_symbol_probability": 0.2,
            "min_predicted_net_bps": config.min_exit_net_bps,
            "calibration_fills": 0.0,
            "calibration_return_bps": 0.0,
            "calibration_win_rate": 0.0,
            "calibration_score": -float("inf"),
        }
    return best[1]


def _hold_bps(candles: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> float | None:
    values: list[float] = []
    for _, frame in candles.groupby("symbol"):
        sample = frame[(frame["timestamp"] >= start) & (frame["timestamp"] <= end)]
        if len(sample) >= 2:
            values.append((float(sample["close"].iloc[-1]) / float(sample["close"].iloc[0]) - 1.0) * 10000.0)
    return float(np.mean(values)) if values else None


def _classification_auc(frame: pd.DataFrame) -> float | None:
    if frame["buy_signal"].nunique() < 2:
        return None
    return float(roc_auc_score(frame["buy_signal"].astype(int), frame["buy_probability"]))


def _write_close_plot(candles: pd.DataFrame, trades: pd.DataFrame, path: Path, *, title: str) -> None:
    if trades.empty:
        return
    trades = trades.copy()
    trades["entry_timestamp"] = pd.to_datetime(trades["entry_timestamp"], utc=True)
    trades["exit_timestamp"] = pd.to_datetime(trades["exit_timestamp"], utc=True)
    start = trades["entry_timestamp"].min().floor("D")
    end = trades["exit_timestamp"].max().ceil("D")
    symbols = sorted(trades["symbol"].unique().tolist())[:10]
    candles = candles[
        (candles["symbol"].isin(symbols)) & (candles["timestamp"] >= start) & (candles["timestamp"] <= end)
    ].copy()
    if candles.empty:
        return
    width, height = 1120, 520
    left, right, top, bottom = 70, 24, 44, 60
    plot_w = width - left - right
    plot_h = height - top - bottom
    x_min = float(candles["timestamp"].astype("int64").min())
    x_max = float(candles["timestamp"].astype("int64").max())
    normalized_frames = []
    for symbol, frame in candles.groupby("symbol"):
        frame = frame.sort_values("timestamp").copy()
        if frame.empty:
            continue
        base = float(frame["close"].iloc[0])
        frame["norm_close"] = frame["close"].astype(float) / base * 100.0
        normalized_frames.append(frame)
    norm = pd.concat(normalized_frames, ignore_index=True)
    y_min = float(norm["norm_close"].min())
    y_max = float(norm["norm_close"].max())
    if x_max == x_min:
        x_max += 1.0
    if y_max == y_min:
        y_max += 1.0

    def sx(ts: Any) -> float:
        return left + (float(pd.Timestamp(ts).value) - x_min) / (x_max - x_min) * plot_w

    def sy(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * plot_h

    colors = ["#334155", "#0f766e", "#7c3aed", "#2563eb", "#9333ea", "#b45309", "#be123c", "#15803d", "#0369a1", "#a16207"]
    paths: list[str] = []
    for color, (symbol, frame) in zip(colors, norm.groupby("symbol"), strict=False):
        points = " ".join(f"{sx(row.timestamp):.2f},{sy(float(row.norm_close)):.2f}" for row in frame.itertuples())
        paths.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.2" opacity="0.55"><title>{escape(symbol)}</title></polyline>')
    dots: list[str] = []
    norm_lookup = {
        (row.symbol, row.timestamp): float(row.norm_close)
        for row in norm[["symbol", "timestamp", "norm_close"]].itertuples(index=False)
    }
    for trade in trades.itertuples(index=False):
        entry_y = norm_lookup.get((trade.symbol, pd.Timestamp(trade.entry_timestamp)))
        exit_y = norm_lookup.get((trade.symbol, pd.Timestamp(trade.exit_timestamp)))
        if entry_y is not None:
            dots.append(
                f'<circle cx="{sx(trade.entry_timestamp):.2f}" cy="{sy(entry_y):.2f}" r="4.8" fill="#16a34a">'
                f"<title>{escape(str(trade.symbol))} buy {float(trade.net_bps):.2f}bps</title></circle>"
            )
        if exit_y is not None:
            color = "#16a34a" if float(trade.net_bps) > 0.0 else "#dc2626"
            dots.append(
                f'<circle cx="{sx(trade.exit_timestamp):.2f}" cy="{sy(exit_y):.2f}" r="4.8" fill="{color}" stroke="#111827" stroke-width="0.6">'
                f"<title>{escape(str(trade.symbol))} sell {float(trade.net_bps):.2f}bps</title></circle>"
            )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="{left}" y="26" font-family="Arial, sans-serif" font-size="16" font-weight="700" fill="#0f172a">{escape(title)}</text>
  <line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#94a3b8"/>
  <line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#94a3b8"/>
  <text x="{left}" y="{height-20}" font-family="Arial, sans-serif" font-size="12" fill="#475569">normalized close; green buy/win sell, red loss sell</text>
  {''.join(paths)}
  {''.join(dots)}
</svg>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg, encoding="utf-8")


def _write_validation_plots(candles: pd.DataFrame, trades: pd.DataFrame, out: Path, config: All4OneConfig) -> None:
    _write_close_plot(candles, trades, out / "validation_close_dots.svg", title="All4One validation close with buy/sell dots")
    if trades.empty:
        return
    trades_ts = pd.to_datetime(trades["entry_timestamp"], utc=True)
    min_day = trades_ts.min().floor("D")
    max_day = trades_ts.max().floor("D")
    if max_day - min_day <= pd.Timedelta(days=15):
        sample_start = min_day
    else:
        rng = np.random.default_rng(config.seed)
        max_offset = int((max_day - min_day - pd.Timedelta(days=15)).days)
        sample_start = min_day + pd.Timedelta(days=int(rng.integers(0, max_offset + 1)))
    sample_end = sample_start + pd.Timedelta(days=15)
    sample_trades = trades[(trades_ts >= sample_start) & (trades_ts <= sample_end)].copy()
    if sample_trades.empty:
        sample_trades = trades.sample(min(len(trades), 20), random_state=config.seed).sort_values("entry_timestamp")
    _write_close_plot(
        candles,
        sample_trades,
        out / "validation_random_15d_close_dots.svg",
        title="All4One random 15d validation close with buy/sell dots",
    )


def run_all4one_research(
    *,
    candle_dir: str | Path,
    out_dir: str | Path,
    interval: str = "5m",
    symbols: list[str] | None = None,
    config: All4OneConfig | None = None,
    end_timestamp: str | pd.Timestamp | None = None,
    fixed_threshold: dict[str, float] | None = None,
    write_plots: bool = True,
    write_predictions: bool = True,
) -> dict[str, Any]:
    config = config or All4OneConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    candles = load_compact_candles(candle_dir, interval=interval, symbols=symbols)
    if end_timestamp is not None:
        end_cutoff = pd.Timestamp(end_timestamp)
        if end_cutoff.tzinfo is None:
            end_cutoff = end_cutoff.tz_localize("UTC")
        else:
            end_cutoff = end_cutoff.tz_convert("UTC")
        candles = candles[candles["timestamp"] <= end_cutoff].copy()
        if candles.empty:
            raise ValueError(f"no candles at or before end_timestamp={end_cutoff.isoformat()}")
    symbols = sorted(candles["symbol"].unique().tolist()) if symbols is None else [s.upper() for s in symbols]
    end = pd.Timestamp(candles["timestamp"].max()).tz_convert("UTC")
    validation_start = end - pd.Timedelta(days=30.4375 * config.validation_months)
    train_start = validation_start - pd.Timedelta(days=30.4375 * config.train_months)
    calibration_start = validation_start - pd.Timedelta(days=30.4375 * config.calibration_months)
    warmup = pd.Timedelta(hours=config.dip_lookback_hours + 24)
    candles = candles[(candles["timestamp"] >= train_start - warmup) & (candles["timestamp"] <= end)].copy()
    dataset, long_features, feature_columns = build_all4one_dataset(candles, config, symbols=symbols)
    train_full = dataset[(dataset["timestamp"] >= train_start) & (dataset["timestamp"] < validation_start)].copy()
    model_train = train_full[train_full["timestamp"] < calibration_start].copy()
    calibration = train_full[train_full["timestamp"] >= calibration_start].copy()
    validation = dataset[(dataset["timestamp"] >= validation_start) & (dataset["timestamp"] <= end)].copy()
    if len(model_train) < 500 or len(calibration) < 100 or len(validation) < 100:
        raise ValueError(
            "not enough all4one rows for train/calibration/validation split: "
            f"model_train={len(model_train)} calibration={len(calibration)} validation={len(validation)}"
        )
    inner_models = _fit_models(model_train, long_features, feature_columns, config)
    calibration_predictions = _predict(calibration, inner_models, feature_columns, config)
    if fixed_threshold is None:
        threshold = _choose_thresholds(calibration_predictions, long_features, inner_models, config)
    else:
        threshold = {
            "min_buy_probability": float(fixed_threshold["min_buy_probability"]),
            "min_symbol_probability": float(fixed_threshold["min_symbol_probability"]),
            "min_predicted_net_bps": float(fixed_threshold["min_predicted_net_bps"]),
            "calibration_fills": 0.0,
            "calibration_return_bps": 0.0,
            "calibration_win_rate": 0.0,
            "calibration_score": 0.0,
            "selection": "fixed_threshold",
        }
    final_models = _fit_models(train_full, long_features, feature_columns, config)
    validation_predictions = _predict(validation, final_models, feature_columns, config)
    trades = _simulate_predictions(
        validation_predictions,
        long_features,
        final_models,
        min_buy_probability=threshold["min_buy_probability"],
        min_symbol_probability=threshold["min_symbol_probability"],
        min_predicted_net_bps=threshold["min_predicted_net_bps"],
        config=config,
    )
    model_dir = out / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, model in final_models.items():
        joblib.dump(model, model_dir / f"{name}.joblib")
    if write_predictions:
        validation_predictions.to_csv(out / "validation_predictions.csv", index=False)
    trades.to_csv(out / "validation_trades.csv", index=False)
    if write_plots:
        _write_validation_plots(candles, trades, out, config)
    dataset_manifest = {
        "rows": int(len(dataset)),
        "train_rows": int(len(train_full)),
        "model_train_rows": int(len(model_train)),
        "calibration_rows": int(len(calibration)),
        "validation_rows": int(len(validation)),
        "feature_count": int(len(feature_columns)),
        "feature_columns": feature_columns,
        "symbols": symbols,
    }
    (out / "dataset_manifest.json").write_text(json.dumps(dataset_manifest, indent=2), encoding="utf-8")
    fills = int(len(trades))
    wins = int(trades["is_win"].sum()) if fills else 0
    final_cash = float(trades["cash_after_usdt"].iloc[-1]) if fills else config.starting_cash_usdt
    return_bps = (final_cash / config.starting_cash_usdt - 1.0) * 10000.0
    equal_hold = _hold_bps(candles, validation_start, end)
    symbol_accuracy = float(accuracy_score(validation_predictions["best_symbol"], validation_predictions["predicted_symbol"]))
    summary = {
        "strategy": "all4one_cross_pair_5m_4h_dip_6h_peak_ml",
        "source_kind": "compact_5m_candles",
        "candle_dir": str(candle_dir),
        "interval": interval,
        "symbol_count": int(len(symbols)),
        "symbols": symbols,
        "split": {
            "train_start": train_start.isoformat(),
            "calibration_start": calibration_start.isoformat(),
            "validation_start": validation_start.isoformat(),
            "validation_end": end.isoformat(),
            "train_months": config.train_months,
            "validation_months": config.validation_months,
            "calibration_months": config.calibration_months,
        },
        "config": asdict(config),
        "dataset": dataset_manifest,
        "threshold": threshold,
        "metrics": {
            "calibration_auc": _classification_auc(calibration_predictions),
            "validation_auc": _classification_auc(validation_predictions),
            "validation_buy_precision": float(
                precision_score(
                    validation_predictions["buy_signal"].astype(int),
                    (validation_predictions["buy_probability"] >= threshold["min_buy_probability"]).astype(int),
                    zero_division=0,
                )
            ),
            "validation_symbol_accuracy": symbol_accuracy,
            "validation_peak_return_mae_bps": float(
                mean_absolute_error(
                    validation_predictions["best_future_peak_net_bps"],
                    validation_predictions["predicted_peak_net_bps"],
                )
            ),
            "validation_peak_offset_mae_minutes": float(
                mean_absolute_error(
                    validation_predictions["best_future_peak_offset_bars"] * config.interval_minutes,
                    validation_predictions["predicted_peak_offset_bars"] * config.interval_minutes,
                )
            ),
        },
        "paper_account": {
            "starting_cash_usdt": config.starting_cash_usdt,
            "final_cash_usdt": final_cash,
            "net_gain_usdt": final_cash - config.starting_cash_usdt,
            "return_bps": return_bps,
        },
        "paper_trades": {
            "fills": fills,
            "wins": wins,
            "losses": fills - wins,
            "win_rate": float(wins / fills) if fills else 0.0,
            "avg_net_bps": float(trades["net_bps"].mean()) if fills else 0.0,
            "gross_sum_net_bps": float(trades["net_bps"].sum()) if fills else 0.0,
            "equal_weight_hold_bps": equal_hold,
            "return_minus_equal_hold_bps": return_bps - equal_hold if equal_hold is not None else None,
            "exit_reasons": trades["exit_reason"].value_counts().to_dict() if fills else {},
        },
        "artifacts": {
            "validation_predictions_csv": str(out / "validation_predictions.csv") if write_predictions else None,
            "validation_trades_csv": str(out / "validation_trades.csv"),
            "validation_close_plot": str(out / "validation_close_dots.svg"),
            "validation_random_15d_close_plot": str(out / "validation_random_15d_close_dots.svg"),
            "dataset_manifest": str(out / "dataset_manifest.json"),
            "models": str(model_dir),
        },
        "note": "Research-only All4One 5m cross-pair paper simulation; no order path or profit guarantee.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return summary


def optimize_all4one_research(
    *,
    candle_dir: str | Path,
    out_dir: str | Path,
    interval: str = "5m",
    symbols: list[str] | None = None,
    base_config: All4OneConfig | None = None,
    search: All4OneSearchSpace | None = None,
    max_trials: int | None = 48,
) -> dict[str, Any]:
    base_config = base_config or All4OneConfig()
    search = search or All4OneSearchSpace()
    out = Path(out_dir)
    trials_dir = out / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)
    configs: list[All4OneConfig] = []
    for max_dip in search.max_dip_distance_bps:
        for min_future in search.min_future_net_bps:
            for max_drawdown in search.max_success_drawdown_bps:
                for stop_loss in search.stop_loss_bps:
                    for min_exit in search.min_exit_net_bps:
                        for max_trades in search.max_trades_per_day:
                            for sell_continue in search.min_sell_continue_probability:
                                configs.append(
                                    replace(
                                        base_config,
                                        max_dip_distance_bps=max_dip,
                                        min_future_net_bps=min_future,
                                        max_success_drawdown_bps=max_drawdown,
                                        stop_loss_bps=stop_loss,
                                        min_exit_net_bps=min_exit,
                                        max_trades_per_day=max_trades,
                                        min_sell_continue_probability=sell_continue,
                                    )
                                )
    if max_trials is not None and len(configs) > max_trials:
        indexes = np.linspace(0, len(configs) - 1, max_trials, dtype=int)
        configs = [configs[index] for index in dict.fromkeys(int(index) for index in indexes)]
    trial_rows: list[dict[str, Any]] = []
    best: tuple[float, dict[str, Any], Path] | None = None
    for trial_id, config in enumerate(configs):
        trial_path = trials_dir / f"trial_{trial_id:03d}"
        try:
            summary = run_all4one_research(
                candle_dir=candle_dir,
                out_dir=trial_path,
                interval=interval,
                symbols=symbols,
                config=config,
                write_plots=False,
                write_predictions=False,
            )
        except ValueError as exc:
            trial_rows.append({"trial": trial_id, "status": "skipped", "error": str(exc), **asdict(config)})
            continue
        trades = summary["paper_trades"]
        account = summary["paper_account"]
        score = (
            float(account["return_bps"])
            + 250.0 * float(trades["win_rate"])
            - max(0, 20 - int(trades["fills"])) * 80.0
        )
        row = {
            "trial": trial_id,
            "status": "ok",
            "validation_score": score,
            "validation_return_bps": account["return_bps"],
            "final_cash_usdt": account["final_cash_usdt"],
            "validation_fills": trades["fills"],
            "validation_win_rate": trades["win_rate"],
            "validation_avg_net_bps": trades["avg_net_bps"],
            "return_minus_equal_hold_bps": trades["return_minus_equal_hold_bps"],
            **summary["threshold"],
            **asdict(config),
        }
        trial_rows.append(row)
        if best is None or score > best[0]:
            best = (score, summary, trial_path)
    trials = pd.DataFrame(trial_rows)
    trials_csv = out / "optimizer_trials.csv"
    trials.to_csv(trials_csv, index=False)
    if best is None:
        raise ValueError("all4one optimizer found no feasible trial")
    _, selected_summary, selected_path = best
    selected_out = out / "selected"
    if selected_out.exists():
        shutil.rmtree(selected_out)
    shutil.copytree(selected_path, selected_out)
    candles = load_compact_candles(candle_dir, interval=interval, symbols=symbols)
    try:
        selected_trades = pd.read_csv(selected_out / "validation_trades.csv")
    except pd.errors.EmptyDataError:
        selected_trades = pd.DataFrame(columns=TRADE_COLUMNS)
    selected_config = All4OneConfig(**selected_summary["config"])
    _write_validation_plots(candles, selected_trades, selected_out, selected_config)
    selected_summary = json.loads((selected_out / "summary.json").read_text(encoding="utf-8"))
    selected_summary["artifacts"] = {
        "validation_predictions_csv": str(selected_out / "validation_predictions.csv")
        if (selected_out / "validation_predictions.csv").exists()
        else None,
        "validation_trades_csv": str(selected_out / "validation_trades.csv"),
        "validation_close_plot": str(selected_out / "validation_close_dots.svg"),
        "validation_random_15d_close_plot": str(selected_out / "validation_random_15d_close_dots.svg"),
        "dataset_manifest": str(selected_out / "dataset_manifest.json"),
        "models": str(selected_out / "models"),
        "optimizer_trials_csv": str(trials_csv),
        "selected_dir": str(selected_out),
    }
    selected_summary["optimizer"] = {
        "selection": "best validation score after calibration-selected thresholds; research evidence only",
        "trials": int(len(trials)),
        "ok_trials": int((trials["status"] == "ok").sum()) if "status" in trials else 0,
        "search_space": asdict(search),
    }
    (out / "summary.json").write_text(
        json.dumps(selected_summary, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    (selected_out / "summary.json").write_text(
        json.dumps(selected_summary, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    return selected_summary
