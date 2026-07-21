"""Deterministic long/cash comparisons for published trend strategies.

This module is research-only.  It turns already validated public daily candles
into causal target weights and evaluates those weights without exposing an
exchange, credential, or broker path.
"""

from __future__ import annotations

import json
import os
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet

SYMBOLS = (
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "BNBUSDT",
    "DOGEUSDT",
    "SHIBUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "TRXUSDT",
)

SMA_WINDOWS = (3, 5, 10, 20, 50, 100, 200)
DONCHIAN_HORIZONS = (5, 10, 20, 30, 60, 90, 150, 250, 360)
CTREND_ALPHA_GRID = (
    1e-6,
    3e-6,
    1e-5,
    3e-5,
    1e-4,
    3e-4,
    1e-3,
    3e-3,
    1e-2,
    3e-2,
    1e-1,
)
ROUND_TRIP_COST_SCENARIOS_BPS = (21.0, 31.0, 51.0)

CTREND_FEATURE_NAMES = (
    "rsi",
    "stochRSI",
    "stochK",
    "stochD",
    "cci",
    *(f"sma_{window}d" for window in SMA_WINDOWS),
    "macd",
    "macd_diff_signal",
    *(f"volsma_{window}d" for window in SMA_WINDOWS),
    "volmacd",
    "volmacd_diff_signal",
    "chaikin",
    "boll_low",
    "boll_mid",
    "boll_high",
    "boll_width",
)

STRATEGY_IDS = (
    "ctrend_top2",
    "ctrend_top1_net_gate",
    "donchian_ensemble",
    "tsmom_12m_long_cash",
    "tsmom_blend_1_3_12_long_cash",
    "equal_weight_buy_hold",
    "btc_buy_hold",
    "regime_rotation_30d_top1",
    "no_trade",
)


@dataclass(frozen=True)
class DailyPanel:
    """Aligned UTC daily OHLC and quote-volume matrices.

    Every matrix is indexed by ``timestamps`` and has ``symbols`` as columns.
    The terminal exclusive-end row is retained because its open values the final
    scored open-to-open return and liquidation.
    """

    timestamps: pd.DatetimeIndex
    symbols: tuple[str, ...]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    quote_volume: np.ndarray


@dataclass(frozen=True)
class StrategyWeights:
    """Causal target weights at each daily execution open."""

    strategy_id: str
    weights: np.ndarray
    decisions: pd.DataFrame
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class PortfolioResult:
    """One strategy evaluated under one round-trip cost assumption."""

    strategy_id: str
    round_trip_cost_bps: float
    daily: pd.DataFrame
    decisions: pd.DataFrame
    summary: Mapping[str, Any]


@dataclass(frozen=True)
class ComparisonResults:
    """Frozen signals and cost-only scenario replays.

    ``scenarios`` is keyed first by round-trip cost in bps and then by strategy
    identifier.
    """

    weights: Mapping[str, StrategyWeights]
    scenarios: Mapping[float, Mapping[str, PortfolioResult]]


def _utc_index(values: pd.Series | pd.Index, *, name: str) -> pd.DatetimeIndex:
    parsed = pd.DatetimeIndex(pd.to_datetime(values, utc=True, errors="raise"), name="timestamp")
    if parsed.has_duplicates:
        raise ValueError(f"{name} contains duplicate timestamps")
    if not parsed.is_monotonic_increasing:
        raise ValueError(f"{name} timestamps must be increasing")
    if len(parsed) and bool((parsed != parsed.normalize()).any()):
        raise ValueError(f"{name} timestamps must be UTC day opens")
    return parsed


def load_daily_panel(
    frames: Mapping[str, pd.DataFrame],
    symbols: Sequence[str] = SYMBOLS,
) -> DailyPanel:
    """Validate and align per-symbol daily frames without downloading data."""

    ordered = tuple(str(symbol).strip().upper() for symbol in symbols)
    if not ordered or len(ordered) != len(set(ordered)):
        raise ValueError("symbols must be a nonempty unique sequence")
    normalized = {str(symbol).strip().upper(): frame for symbol, frame in frames.items()}
    if set(normalized) != set(ordered):
        missing = sorted(set(ordered) - set(normalized))
        extra = sorted(set(normalized) - set(ordered))
        raise ValueError(f"daily panel symbol mismatch: missing={missing}, extra={extra}")

    required = ("open", "high", "low", "close", "quote_volume")
    columns: dict[str, dict[str, pd.Series]] = {field: {} for field in required}
    shared_index: pd.DatetimeIndex | None = None
    for symbol in ordered:
        frame = normalized[symbol].copy()
        if "timestamp" in frame.columns:
            index = _utc_index(frame.pop("timestamp"), name=symbol)
        elif isinstance(frame.index, pd.DatetimeIndex):
            index = _utc_index(frame.index, name=symbol)
        else:
            raise ValueError(f"{symbol} requires a timestamp column or DatetimeIndex")
        frame.index = index
        absent = [field for field in required if field not in frame.columns]
        if absent:
            raise ValueError(f"{symbol} missing daily columns: {absent}")
        if shared_index is None:
            shared_index = index
            if len(index) < 2:
                raise ValueError("daily panel requires at least two rows")
            gaps = index[1:] - index[:-1]
            if bool((gaps != pd.Timedelta(days=1)).any()):
                raise ValueError("daily panel must be an exact contiguous UTC grid")
        elif not index.equals(shared_index):
            raise ValueError(f"{symbol} does not match the shared UTC daily grid")

        numeric = frame.loc[:, required].apply(pd.to_numeric, errors="coerce")
        if numeric.isna().any().any() or not bool(np.isfinite(numeric.to_numpy()).all()):
            raise ValueError(f"{symbol} contains nonnumeric or missing OHLCV")
        if bool((numeric[["open", "high", "low", "close"]] <= 0.0).any().any()):
            raise ValueError(f"{symbol} OHLC must be strictly positive")
        if bool((numeric["quote_volume"] < 0.0).any()):
            raise ValueError(f"{symbol} quote volume must be nonnegative")
        envelope_bad = (
            (numeric["high"] < numeric[["open", "close"]].max(axis=1))
            | (numeric["low"] > numeric[["open", "close"]].min(axis=1))
            | (numeric["high"] < numeric["low"])
        )
        if bool(envelope_bad.any()):
            raise ValueError(f"{symbol} violates OHLC envelope invariants")
        for field in required:
            columns[field][symbol] = numeric[field].astype(float)

    assert shared_index is not None
    matrices = {
        field: pd.DataFrame(values, index=shared_index, columns=ordered, dtype=float)
        .to_numpy(dtype=np.float64, copy=True)
        for field, values in columns.items()
    }
    return DailyPanel(
        timestamps=shared_index,
        symbols=ordered,
        open=matrices["open"],
        high=matrices["high"],
        low=matrices["low"],
        close=matrices["close"],
        quote_volume=matrices["quote_volume"],
    )


def build_ctrend_features(panel: DailyPanel) -> np.ndarray:
    """Return the exact 28 CTREND-inspired daily features."""

    day_count = len(panel.timestamps)
    pair_count = len(panel.symbols)
    values = np.full(
        (day_count, pair_count, len(CTREND_FEATURE_NAMES)),
        np.nan,
        dtype=np.float64,
    )
    for pair in range(pair_count):
        close = pd.Series(panel.close[:, pair], index=panel.timestamps, dtype=float)
        high = pd.Series(panel.high[:, pair], index=panel.timestamps, dtype=float)
        low = pd.Series(panel.low[:, pair], index=panel.timestamps, dtype=float)
        volume = pd.Series(panel.quote_volume[:, pair], index=panel.timestamps, dtype=float)

        delta = close.diff()
        average_gain = delta.clip(lower=0.0).rolling(14, min_periods=14).mean()
        average_loss = (-delta.clip(upper=0.0)).rolling(14, min_periods=14).mean()
        denominator = average_gain + average_loss
        rsi = 100.0 * average_gain / denominator
        rsi = rsi.where(denominator != 0.0, 50.0)

        rsi_low = rsi.rolling(14, min_periods=14).min()
        rsi_high = rsi.rolling(14, min_periods=14).max()
        stoch_rsi = _safe_series_ratio(rsi - rsi_low, rsi_high - rsi_low, neutral=0.5)

        rolling_low = low.rolling(14, min_periods=14).min()
        rolling_high = high.rolling(14, min_periods=14).max()
        stoch_k = _safe_series_ratio(
            close - rolling_low,
            rolling_high - rolling_low,
            neutral=0.5,
        )
        stoch_d = stoch_k.rolling(3, min_periods=3).mean()

        typical = (close + high + low) / 3.0
        typical_sma = typical.rolling(20, min_periods=20).mean()
        mean_deviation = typical.rolling(20, min_periods=20).apply(
            lambda window: float(np.mean(np.abs(window - np.mean(window)))),
            raw=True,
        )
        cci = _safe_series_ratio(typical - typical_sma, 0.015 * mean_deviation, neutral=0.0)

        feature_map: dict[str, pd.Series] = {
            "rsi": rsi,
            "stochRSI": stoch_rsi,
            "stochK": stoch_k,
            "stochD": stoch_d,
            "cci": cci,
        }
        for window in SMA_WINDOWS:
            feature_map[f"sma_{window}d"] = (
                close.rolling(window, min_periods=window).mean() / close
            )

        price_ema_12 = _paper_ema(close, 12)
        price_ema_26 = _paper_ema(close, 26)
        macd = _safe_series_ratio(price_ema_12 - price_ema_26, price_ema_12, neutral=0.0)
        feature_map["macd"] = macd
        feature_map["macd_diff_signal"] = macd - _paper_ema(macd, 9)

        for window in SMA_WINDOWS:
            feature_map[f"volsma_{window}d"] = _safe_series_ratio(
                volume.rolling(window, min_periods=window).mean(),
                volume,
                neutral=1.0,
            )
        volume_ema_12 = _paper_ema(volume, 12)
        volume_ema_26 = _paper_ema(volume, 26)
        volume_macd = _safe_series_ratio(
            volume_ema_12 - volume_ema_26,
            volume_ema_12,
            neutral=0.0,
        )
        feature_map["volmacd"] = volume_macd
        feature_map["volmacd_diff_signal"] = volume_macd - _paper_ema(volume_macd, 9)

        money_flow_multiplier = _safe_series_ratio(
            (close - low) - (high - close),
            high - low,
            neutral=0.0,
        )
        accumulation_distribution = money_flow_multiplier * volume
        feature_map["chaikin"] = _safe_series_ratio(
            accumulation_distribution.rolling(21, min_periods=21).sum(),
            volume.rolling(21, min_periods=21).sum(),
            neutral=0.0,
        )

        bollinger_middle_unscaled = close.rolling(20, min_periods=20).mean()
        bollinger_sigma = close.rolling(20, min_periods=20).std(ddof=0)
        bollinger_low = (bollinger_middle_unscaled - 2.0 * bollinger_sigma) / close
        bollinger_mid = bollinger_middle_unscaled / close
        bollinger_high = (bollinger_middle_unscaled + 2.0 * bollinger_sigma) / close
        feature_map["boll_low"] = bollinger_low
        feature_map["boll_mid"] = bollinger_mid
        feature_map["boll_high"] = bollinger_high
        feature_map["boll_width"] = _safe_series_ratio(
            bollinger_high - bollinger_low,
            bollinger_mid,
            neutral=0.0,
        )

        for feature, name in enumerate(CTREND_FEATURE_NAMES):
            values[:, pair, feature] = feature_map[name].to_numpy(dtype=np.float64)
    return values


def _safe_series_ratio(
    numerator: pd.Series,
    denominator: pd.Series,
    *,
    neutral: float,
) -> pd.Series:
    result = numerator / denominator.replace(0.0, np.nan)
    both_finite = numerator.notna() & denominator.notna()
    return result.where(denominator != 0.0, neutral).where(both_finite)


def _paper_ema(series: pd.Series, length: int) -> pd.Series:
    """EMA with the CTREND supplement's alpha=1/(1+L)."""

    return series.ewm(alpha=1.0 / (1.0 + length), adjust=False, min_periods=1).mean()


def _utc_timestamp(value: str | pd.Timestamp, *, name: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    if timestamp != timestamp.normalize():
        raise ValueError(f"{name} must be a UTC day open")
    return timestamp


def _validation_indices(
    panel: DailyPanel,
    validation_start: str | pd.Timestamp,
    validation_end: str | pd.Timestamp,
) -> tuple[int, int, pd.Timestamp, pd.Timestamp]:
    start = _utc_timestamp(validation_start, name="validation_start")
    end = _utc_timestamp(validation_end, name="validation_end")
    if end <= start:
        raise ValueError("validation_end must be after validation_start")
    start_locations = np.flatnonzero(panel.timestamps == start)
    end_locations = np.flatnonzero(panel.timestamps == end)
    if len(start_locations) != 1 or len(end_locations) != 1:
        raise ValueError("panel must include validation_start and exclusive-end open")
    return int(start_locations[0]), int(end_locations[0]), start, end


def _cross_sectional_rank(values: np.ndarray) -> np.ndarray:
    ranked = np.full(values.shape, np.nan, dtype=np.float64)
    for feature in range(values.shape[1]):
        column = values[:, feature]
        finite = np.isfinite(column)
        count = int(finite.sum())
        if count == 0:
            continue
        if count == 1:
            ranked[finite, feature] = 0.0
            continue
        ranks = pd.Series(column[finite]).rank(method="average").to_numpy(dtype=np.float64)
        ranked[finite, feature] = (ranks - 1.0) / (count - 1.0) - 0.5
    return ranked


def _fit_ctrend_elastic_net(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[ElasticNet, float, float, int]:
    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("invalid pooled CTREND training arrays")
    best: tuple[float, float, ElasticNet, int] | None = None
    for alpha in CTREND_ALPHA_GRID:
        model = ElasticNet(
            alpha=alpha,
            l1_ratio=0.5,
            fit_intercept=True,
            max_iter=100_000,
            tol=1e-5,
            selection="cyclic",
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x, y)
        if any(issubclass(item.category, ConvergenceWarning) for item in caught):
            # Fail closed for a numerically unstable alpha instead of ranking
            # coefficients that did not satisfy the solver's convergence test.
            continue
        residual = y - model.predict(x)
        rss = max(float(np.dot(residual, residual)), np.finfo(np.float64).tiny)
        nonzero = int(np.count_nonzero(np.abs(model.coef_) > 1e-12))
        parameter_count = nonzero + 1
        sample_count = len(y)
        aic = sample_count * np.log(rss / sample_count) + 2.0 * parameter_count
        if sample_count > parameter_count + 1:
            aicc = aic + (
                2.0 * parameter_count * (parameter_count + 1)
                / (sample_count - parameter_count - 1)
            )
        else:
            aicc = np.inf
        candidate = (float(aicc), alpha, model, nonzero)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    if best is None:
        raise RuntimeError("CTREND alpha grid is empty")
    return best[2], float(best[1]), float(best[0]), int(best[3])


def _weekly_ctrend_samples(
    panel: DailyPanel,
    features: np.ndarray,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    mondays = np.flatnonzero(panel.timestamps.dayofweek == 0)
    index_by_timestamp = {timestamp: index for index, timestamp in enumerate(panel.timestamps)}
    for start_index in mondays:
        if start_index == 0:
            continue
        label_end_time = panel.timestamps[start_index] + pd.Timedelta(days=7)
        end_index = index_by_timestamp.get(label_end_time)
        ranked = _cross_sectional_rank(features[start_index - 1])
        target = (
            None
            if end_index is None
            else panel.open[end_index] / panel.open[start_index] - 1.0
        )
        if not bool(np.isfinite(ranked).all()):
            continue
        if target is not None and not bool(np.isfinite(target).all()):
            continue
        samples.append(
            {
                "start_index": int(start_index),
                "execution_time": panel.timestamps[start_index],
                "label_end": label_end_time,
                "x": ranked,
                "y": (
                    None
                    if target is None
                    else target.astype(np.float64, copy=False)
                ),
            }
        )
    return samples


def build_ctrend_weights(
    panel: DailyPanel,
    validation_start: str | pd.Timestamp,
    validation_end: str | pd.Timestamp,
    gate_round_trip_cost_bps: float = 21.0,
) -> dict[str, StrategyWeights]:
    start_index, end_index, start, end = _validation_indices(
        panel, validation_start, validation_end
    )
    if gate_round_trip_cost_bps < 0.0:
        raise ValueError("gate round-trip cost must be nonnegative")
    features = build_ctrend_features(panel)
    samples = _weekly_ctrend_samples(panel, features)
    forecasts: list[dict[str, Any]] = []
    for sample in samples:
        execution_time = sample["execution_time"]
        history = [
            row
            for row in samples
            if row["y"] is not None and row["label_end"] < execution_time
        ]
        if len(history) < 52:
            continue
        training = history[-52:]
        x = np.concatenate([row["x"] for row in training], axis=0)
        y = np.concatenate([row["y"] for row in training], axis=0)
        model, alpha, aicc, nonzero = _fit_ctrend_elastic_net(x, y)
        forecast = model.predict(sample["x"])
        forecasts.append(
            {
                "forecast_time": execution_time,
                "label_end": training[-1]["label_end"],
                "training_weeks": 52,
                "alpha": alpha,
                "aicc": aicc,
                "nonzero_features": nonzero,
                "forecast": forecast,
            }
        )
    prior = [row for row in forecasts if row["forecast_time"] <= start]
    future = [row for row in forecasts if start < row["forecast_time"] < end]
    selected_forecasts = ([prior[-1]] if prior else []) + future
    if not selected_forecasts:
        raise ValueError("CTREND requires 52 complete labeled weeks before validation")

    output: dict[str, StrategyWeights] = {}
    for strategy_id in ("ctrend_top2", "ctrend_top1_net_gate"):
        weights = np.zeros((len(panel.timestamps), len(panel.symbols)), dtype=np.float64)
        rows: list[dict[str, Any]] = []
        current = np.zeros(len(panel.symbols), dtype=np.float64)
        cursor = start_index
        for position, forecast_row in enumerate(selected_forecasts):
            forecast_time = forecast_row["forecast_time"]
            execution_time = start if position == 0 and forecast_time <= start else forecast_time
            execution_index = int(np.flatnonzero(panel.timestamps == execution_time)[0])
            if execution_index > cursor:
                weights[cursor:execution_index] = current
            forecasts_by_pair = np.asarray(forecast_row["forecast"], dtype=np.float64)
            order = np.argsort(-forecasts_by_pair, kind="stable")
            current = np.zeros(len(panel.symbols), dtype=np.float64)
            if strategy_id == "ctrend_top2":
                current[order[:2]] = 0.5
            elif forecasts_by_pair[order[0]] > gate_round_trip_cost_bps / 10_000.0:
                current[order[0]] = 1.0
            cursor = execution_index
            rows.append(
                {
                    "strategy_id": strategy_id,
                    "forecast_time": forecast_time,
                    "execution_time": execution_time,
                    "label_end": forecast_row["label_end"],
                    "training_weeks": 52,
                    "alpha": forecast_row["alpha"],
                    "aicc": forecast_row["aicc"],
                    "nonzero_features": forecast_row["nonzero_features"],
                    "selected_symbols": ",".join(
                        panel.symbols[index] for index in np.flatnonzero(current > 0.0)
                    )
                    or "NO_TRADE",
                    "maximum_forecast": float(forecasts_by_pair[order[0]]),
                }
            )
        weights[cursor : end_index + 1] = current
        output[strategy_id] = StrategyWeights(
            strategy_id=strategy_id,
            weights=weights,
            decisions=pd.DataFrame(rows),
            metadata={
                "training_weeks": 52,
                "l1_ratio": 0.5,
                "alpha_grid": CTREND_ALPHA_GRID,
                "feature_names": CTREND_FEATURE_NAMES,
                "gate_round_trip_cost_bps": gate_round_trip_cost_bps,
            },
        )
    return output


def build_donchian_weights(
    panel: DailyPanel,
    validation_start: str | pd.Timestamp,
    validation_end: str | pd.Timestamp,
) -> StrategyWeights:
    start_index, end_index, start, end = _validation_indices(
        panel, validation_start, validation_end
    )
    pair_count = len(panel.symbols)
    horizon_count = len(DONCHIAN_HORIZONS)
    active = np.zeros((pair_count, horizon_count), dtype=bool)
    entry_index = np.full((pair_count, horizon_count), -1, dtype=np.int64)
    trailing_stop = np.full((pair_count, horizon_count), np.nan, dtype=np.float64)
    accepted = np.zeros(pair_count, dtype=np.float64)
    full_weights = np.zeros((len(panel.timestamps), pair_count), dtype=np.float64)
    daily_returns = pd.DataFrame(panel.close, index=panel.timestamps).pct_change(fill_method=None)
    volatility = (
        daily_returns.rolling(90, min_periods=90).std(ddof=1) * np.sqrt(365.0)
    ).to_numpy(dtype=np.float64)
    rows: list[dict[str, Any]] = []

    for signal_index in range(len(panel.timestamps) - 1):
        state_changed = np.zeros(pair_count, dtype=bool)
        actions: list[tuple[int, int, str, float]] = []
        for pair in range(pair_count):
            price = panel.close[signal_index, pair]
            for horizon_index, horizon in enumerate(DONCHIAN_HORIZONS):
                if signal_index + 1 < horizon:
                    continue
                window = panel.close[signal_index - horizon + 1 : signal_index + 1, pair]
                channel_high = float(np.max(window))
                channel_low = float(np.min(window))
                midpoint = (channel_high + channel_low) / 2.0
                if active[pair, horizon_index]:
                    # Today's midpoint updates tomorrow's stop.  The completed close can
                    # only be tested against the stop carried into this day.
                    carried_stop = float(trailing_stop[pair, horizon_index])
                    if (
                        signal_index > entry_index[pair, horizon_index]
                        and price <= carried_stop
                    ):
                        active[pair, horizon_index] = False
                        entry_index[pair, horizon_index] = -1
                        actions.append((pair, horizon, "exit", carried_stop))
                        trailing_stop[pair, horizon_index] = np.nan
                        state_changed[pair] = True
                    else:
                        trailing_stop[pair, horizon_index] = max(carried_stop, midpoint)
                    continue
                if price >= channel_high:
                    active[pair, horizon_index] = True
                    entry_index[pair, horizon_index] = signal_index
                    trailing_stop[pair, horizon_index] = midpoint
                    actions.append((pair, horizon, "enter", midpoint))
                    state_changed[pair] = True

        vol = volatility[signal_index]
        scale = np.ones(pair_count, dtype=np.float64)
        positive_volatility = np.isfinite(vol) & (vol > 0.0)
        scale[positive_volatility] = np.minimum(1.0, 0.25 / vol[positive_volatility])
        candidate = active.mean(axis=1, dtype=np.float64) * scale / pair_count
        for pair in range(pair_count):
            denominator = max(abs(accepted[pair]), 1e-12)
            resize = abs(candidate[pair] - accepted[pair]) / denominator > 0.20
            if state_changed[pair] or resize:
                accepted[pair] = candidate[pair]
        execution_index = signal_index + 1
        full_weights[execution_index] = accepted
        execution_time = panel.timestamps[execution_index]
        if start <= execution_time < end:
            for pair, horizon, action, stop in actions:
                rows.append(
                    {
                        "strategy_id": "donchian_ensemble",
                        "signal_time": panel.timestamps[signal_index],
                        "execution_time": execution_time,
                        "symbol": panel.symbols[pair],
                        "horizon": horizon,
                        "action": action,
                        "trailing_stop": stop,
                        "asset_target_weight": float(accepted[pair]),
                    }
                )

    weights = np.zeros_like(full_weights)
    weights[start_index : end_index + 1] = full_weights[start_index : end_index + 1]
    return StrategyWeights(
        "donchian_ensemble",
        weights,
        pd.DataFrame(rows),
        {
            "horizons": DONCHIAN_HORIZONS,
            "volatility_window_days": 90,
            "annualized_target_volatility": 0.25,
            "asset_sleeve": 1.0 / pair_count,
            "volatility_resize_threshold": 0.20,
        },
    )


def build_tsmom_weights(
    panel: DailyPanel,
    validation_start: str | pd.Timestamp,
    validation_end: str | pd.Timestamp,
) -> dict[str, StrategyWeights]:
    start_index, end_index, start, end = _validation_indices(
        panel, validation_start, validation_end
    )
    close_returns = pd.DataFrame(panel.close, index=panel.timestamps).pct_change(fill_method=None)
    annualized_volatility = (
        close_returns.rolling(90, min_periods=90).std(ddof=1) * np.sqrt(365.0)
    ).to_numpy(dtype=np.float64)
    trailing = {
        window: panel.close / np.roll(panel.close, window, axis=0) - 1.0
        for window in (30, 90, 365)
    }
    for window, matrix in trailing.items():
        matrix[:window] = np.nan

    output: dict[str, StrategyWeights] = {}
    for strategy_id in ("tsmom_12m_long_cash", "tsmom_blend_1_3_12_long_cash"):
        weights = np.zeros((len(panel.timestamps), len(panel.symbols)), dtype=np.float64)
        rows: list[dict[str, Any]] = []
        month_end_indices = [
            index
            for index in range(len(panel.timestamps) - 1)
            if panel.timestamps[index].month != panel.timestamps[index + 1].month
        ]
        signals: list[tuple[int, np.ndarray, np.ndarray]] = []
        for signal_index in month_end_indices:
            if not np.isfinite(trailing[365][signal_index]).all():
                continue
            if strategy_id == "tsmom_12m_long_cash":
                eligible = trailing[365][signal_index] > 0.0
            else:
                signs = np.sign(
                    np.vstack(
                        [
                            trailing[30][signal_index],
                            trailing[90][signal_index],
                            trailing[365][signal_index],
                        ]
                    )
                )
                eligible = signs.mean(axis=0) > 0.0
            target = _capped_inverse_volatility_weights(
                eligible,
                annualized_volatility[signal_index],
                cap=0.25,
            )
            signals.append((signal_index, target, eligible))

        start_is_month_end = (
            start_index < len(panel.timestamps) - 1
            and panel.timestamps[start_index].month != panel.timestamps[start_index + 1].month
        )
        applicable: list[tuple[int, np.ndarray, np.ndarray]] = []
        if not start_is_month_end:
            prior = [signal for signal in signals if signal[0] < start_index]
            if prior:
                applicable.append(prior[-1])
        applicable.extend(
            signal for signal in signals if start_index <= signal[0] < end_index
        )
        current = np.zeros(len(panel.symbols), dtype=np.float64)
        cursor = start_index
        for signal_index, target, eligible in applicable:
            execution_index = max(start_index, signal_index + 1)
            if execution_index > end_index:
                continue
            if execution_index > cursor:
                weights[cursor:execution_index] = current
            current = target.copy()
            cursor = execution_index
            rows.append(
                {
                    "strategy_id": strategy_id,
                    "signal_time": panel.timestamps[signal_index],
                    "execution_time": panel.timestamps[execution_index],
                    "eligible_symbols": ",".join(
                        panel.symbols[index] for index in np.flatnonzero(eligible)
                    )
                    or "NO_TRADE",
                    "target_exposure": float(current.sum()),
                }
            )
        weights[cursor : end_index + 1] = current
        output[strategy_id] = StrategyWeights(
            strategy_id,
            weights,
            pd.DataFrame(rows),
            {
                "volatility_window_days": 90,
                "annualization_days": 365,
                "per_pair_cap": 0.25,
            },
        )
    return output


def _capped_inverse_volatility_weights(
    eligible: np.ndarray,
    volatility: np.ndarray,
    *,
    cap: float,
) -> np.ndarray:
    weights = np.zeros(len(eligible), dtype=np.float64)
    valid = eligible & np.isfinite(volatility) & (volatility > 0.0)
    if not bool(valid.any()):
        return weights
    inverse = 1.0 / volatility[valid]
    normalized = inverse / inverse.sum()
    weights[np.flatnonzero(valid)] = np.minimum(normalized, cap)
    return weights


def build_benchmark_weights(
    panel: DailyPanel,
    validation_start: str | pd.Timestamp,
    validation_end: str | pd.Timestamp,
) -> dict[str, StrategyWeights]:
    start_index, end_index, start, _ = _validation_indices(
        panel, validation_start, validation_end
    )
    shape = (len(panel.timestamps), len(panel.symbols))
    output: dict[str, StrategyWeights] = {}
    for strategy_id, initial in (
        ("equal_weight_buy_hold", np.full(len(panel.symbols), 1.0 / len(panel.symbols))),
        (
            "btc_buy_hold",
            np.asarray([1.0] + [0.0] * (len(panel.symbols) - 1), dtype=np.float64),
        ),
        ("no_trade", np.zeros(len(panel.symbols), dtype=np.float64)),
    ):
        weights = np.zeros(shape, dtype=np.float64)
        weights[start_index : end_index + 1] = initial
        output[strategy_id] = StrategyWeights(
            strategy_id,
            weights,
            pd.DataFrame(
                [
                    {
                        "strategy_id": strategy_id,
                        "execution_time": start,
                        "action": "initial_allocation" if initial.sum() else "cash",
                        "target_exposure": float(initial.sum()),
                    }
                ]
            ),
            {"rebalance": False},
        )

    regime_weights = np.zeros(shape, dtype=np.float64)
    monthly_signals: list[tuple[int, np.ndarray, float, int | None]] = []
    for signal_index in range(30, len(panel.timestamps) - 1):
        if panel.timestamps[signal_index].month == panel.timestamps[signal_index + 1].month:
            continue
        returns = panel.close[signal_index] / panel.close[signal_index - 30] - 1.0
        market_return = float(returns.mean())
        target = np.zeros(len(panel.symbols), dtype=np.float64)
        winner: int | None = None
        if market_return > 0.0:
            winner = int(np.argmax(returns))
            target[winner] = 1.0
        monthly_signals.append((signal_index, target, market_return, winner))
    prior = [signal for signal in monthly_signals if signal[0] < start_index]
    applicable = ([prior[-1]] if prior else []) + [
        signal for signal in monthly_signals if start_index <= signal[0] < end_index
    ]
    current = np.zeros(len(panel.symbols), dtype=np.float64)
    cursor = start_index
    regime_rows: list[dict[str, Any]] = []
    for position, (signal_index, target, market_return, winner) in enumerate(applicable):
        execution_index = (
            start_index if position == 0 and signal_index < start_index else signal_index + 1
        )
        if execution_index > end_index:
            continue
        if execution_index > cursor:
            regime_weights[cursor:execution_index] = current
        current = target.copy()
        cursor = execution_index
        regime_rows.append(
            {
                "strategy_id": "regime_rotation_30d_top1",
                "signal_time": panel.timestamps[signal_index],
                "execution_time": panel.timestamps[execution_index],
                "market_return_30d": market_return,
                "selected_symbol": panel.symbols[winner] if winner is not None else "NO_TRADE",
            }
        )
    regime_weights[cursor : end_index + 1] = current
    output["regime_rotation_30d_top1"] = StrategyWeights(
        "regime_rotation_30d_top1",
        regime_weights,
        pd.DataFrame(regime_rows),
        {"formation_days": 30, "market_threshold": 0.0, "top_k": 1},
    )
    return output


def build_strategy_weights(
    panel: DailyPanel,
    validation_start: str | pd.Timestamp,
    validation_end: str | pd.Timestamp,
    gate_round_trip_cost_bps: float = 21.0,
) -> dict[str, StrategyWeights]:
    combined: dict[str, StrategyWeights] = {}
    combined.update(
        build_ctrend_weights(
            panel,
            validation_start,
            validation_end,
            gate_round_trip_cost_bps=gate_round_trip_cost_bps,
        )
    )
    donchian = build_donchian_weights(panel, validation_start, validation_end)
    combined[donchian.strategy_id] = donchian
    combined.update(build_tsmom_weights(panel, validation_start, validation_end))
    combined.update(build_benchmark_weights(panel, validation_start, validation_end))
    if set(combined) != set(STRATEGY_IDS):
        raise RuntimeError(f"strategy family mismatch: {sorted(combined)}")
    ordered = {strategy_id: combined[strategy_id] for strategy_id in STRATEGY_IDS}
    expected_shape = (len(panel.timestamps), len(panel.symbols))
    for strategy in ordered.values():
        values = np.asarray(strategy.weights, dtype=np.float64)
        if values.shape != expected_shape or not bool(np.isfinite(values).all()):
            raise ValueError(f"{strategy.strategy_id} has invalid weight shape or values")
        if bool((values < -1e-12).any() or (values > 1.0 + 1e-12).any()):
            raise ValueError(f"{strategy.strategy_id} violates long-only weights")
        if bool((values.sum(axis=1) > 1.0 + 1e-12).any()):
            raise ValueError(f"{strategy.strategy_id} exceeds fully funded exposure")
    return ordered


def run_portfolio(
    panel: DailyPanel,
    strategy: StrategyWeights,
    validation_start: str | pd.Timestamp,
    validation_end: str | pd.Timestamp,
    round_trip_cost_bps: float,
    starting_equity: float = 100.0,
) -> PortfolioResult:
    start_index, end_index, _, end = _validation_indices(
        panel, validation_start, validation_end
    )
    if round_trip_cost_bps < 0.0 or starting_equity <= 0.0:
        raise ValueError("cost must be nonnegative and starting equity must be positive")
    raw_targets = np.asarray(strategy.weights, dtype=np.float64)
    expected_shape = (len(panel.timestamps), len(panel.symbols))
    if raw_targets.shape != expected_shape or not bool(np.isfinite(raw_targets).all()):
        raise ValueError("strategy weights must match the complete daily panel")
    if bool((raw_targets < -1e-12).any() or (raw_targets.sum(axis=1) > 1.0 + 1e-12).any()):
        raise ValueError("strategy weights must be long-only and fully funded")

    equity = float(starting_equity)
    gross_equity = float(starting_equity)
    current_weights = np.zeros(len(panel.symbols), dtype=np.float64)
    previous_target = np.zeros(len(panel.symbols), dtype=np.float64)
    one_way_fee_rate = round_trip_cost_bps / 2.0 / 10_000.0
    rows: list[dict[str, Any]] = []
    exposure_observations: list[float] = []
    pair_exposure = np.zeros(len(panel.symbols), dtype=np.float64)
    decision_times: set[pd.Timestamp] = set()
    if "execution_time" in strategy.decisions.columns:
        decision_times = set(
            pd.to_datetime(strategy.decisions["execution_time"], utc=True, errors="raise")
        )

    for index in range(start_index, end_index + 1):
        equity_before = equity
        gross_before = gross_equity
        terminal = index == end_index
        requested = (
            np.zeros(len(panel.symbols), dtype=np.float64)
            if terminal
            else raw_targets[index]
        )
        forced_rebalance = panel.timestamps[index] in decision_times
        target_changed = index == start_index or forced_rebalance or not np.allclose(
            requested,
            previous_target,
            rtol=0.0,
            atol=1e-14,
        )
        if terminal or target_changed:
            turnover = float(np.abs(requested - current_weights).sum())
            current_weights = requested.copy()
        else:
            turnover = 0.0
        weights_at_open = current_weights.copy()
        fee_bps = round_trip_cost_bps / 2.0 * turnover
        fee_usdt = equity * one_way_fee_rate * turnover
        equity = max(0.0, equity - fee_usdt)

        gross_return = 0.0
        if not terminal:
            open_return = panel.open[index + 1] / panel.open[index] - 1.0
            gross_return = float(np.dot(current_weights, open_return))
            exposure = float(current_weights.sum())
            exposure_observations.append(exposure)
            pair_exposure += current_weights
            equity *= 1.0 + gross_return
            gross_equity *= 1.0 + gross_return
            cash_weight = 1.0 - exposure
            asset_values = current_weights * (1.0 + open_return)
            denominator = cash_weight + float(asset_values.sum())
            current_weights = (
                asset_values / denominator
                if denominator > 0.0
                else np.zeros_like(asset_values)
            )
        else:
            exposure = 0.0

        net_return = equity / equity_before - 1.0
        gross_daily_return = gross_equity / gross_before - 1.0
        row: dict[str, Any] = {
            "timestamp": panel.timestamps[index],
            "equity": equity,
            "gross_equity": gross_equity,
            "net_return_bps": net_return * 10_000.0,
            "gross_return_bps": gross_daily_return * 10_000.0,
            "turnover": turnover,
            "fee_bps": fee_bps,
            "fee_usdt": fee_usdt,
            "exposure": exposure,
            "terminal_liquidation": terminal,
        }
        for pair, symbol in enumerate(panel.symbols):
            row[f"weight_{symbol}"] = 0.0 if terminal else float(weights_at_open[pair])
        rows.append(row)
        previous_target = requested.copy()

    daily = pd.DataFrame(rows)
    running_peak = np.maximum.accumulate(
        np.concatenate(
            [np.asarray([starting_equity], dtype=np.float64), daily["equity"].to_numpy()]
        )
    )[1:]
    daily["drawdown_bps"] = (daily["equity"] / running_peak - 1.0) * 10_000.0
    scored = daily.loc[~daily["terminal_liquidation"]].copy()
    daily_returns = scored["net_return_bps"].to_numpy(dtype=np.float64) / 10_000.0
    annualized_volatility = (
        float(np.std(daily_returns, ddof=1) * np.sqrt(365.0)) if len(daily_returns) > 1 else 0.0
    )
    mean_return = float(np.mean(daily_returns)) if len(daily_returns) else 0.0
    sharpe = (
        float(mean_return / np.std(daily_returns, ddof=1) * np.sqrt(365.0))
        if len(daily_returns) > 1 and np.std(daily_returns, ddof=1) > 0.0
        else 0.0
    )
    active = scored["exposure"] > 0.0
    positive_active_rate = (
        float((scored.loc[active, "net_return_bps"] > 0.0).mean()) if bool(active.any()) else 0.0
    )
    monthly_growth = (
        scored.set_index("timestamp")["net_return_bps"]
        .div(10_000.0)
        .add(1.0)
        .resample("ME")
        .prod()
        .sub(1.0)
    )
    total_pair_exposure = float(pair_exposure.sum())
    pair_concentration = (
        float(pair_exposure.max() / total_pair_exposure) if total_pair_exposure > 0.0 else 0.0
    )
    summary: dict[str, Any] = {
        "strategy_id": strategy.strategy_id,
        "round_trip_cost_bps": float(round_trip_cost_bps),
        "starting_equity": float(starting_equity),
        "ending_equity": equity,
        "net_compounded_return_bps": (equity / starting_equity - 1.0) * 10_000.0,
        "gross_compounded_return_bps": (gross_equity / starting_equity - 1.0) * 10_000.0,
        "fee_drag_bps": float(daily["fee_bps"].sum()),
        "realized_fee_drag_bps": (gross_equity - equity) / starting_equity * 10_000.0,
        "fees_paid_usdt": float(daily["fee_usdt"].sum()),
        "one_way_turnover": float(daily["turnover"].sum()),
        "transaction_events": int((daily["turnover"] > 1e-14).sum()),
        "maximum_drawdown_bps": float(daily["drawdown_bps"].min()),
        "annualized_volatility": annualized_volatility,
        "annualized_sharpe": sharpe,
        "average_exposure": float(np.mean(exposure_observations)) if exposure_observations else 0.0,
        "maximum_exposure": float(np.max(exposure_observations)) if exposure_observations else 0.0,
        "positive_active_day_rate": positive_active_rate,
        "positive_months": int((monthly_growth > 0.0).sum()),
        "months": int(len(monthly_growth)),
        "pair_concentration": pair_concentration,
        "scored_days": end_index - start_index,
        "operational_action": "NO_TRADE",
    }
    decisions = strategy.decisions.copy()
    if "execution_time" in decisions.columns:
        execution_times = pd.to_datetime(decisions["execution_time"], utc=True, errors="raise")
        decisions["terminal_suppressed"] = execution_times >= end

    return PortfolioResult(
        strategy.strategy_id,
        float(round_trip_cost_bps),
        daily,
        decisions,
        summary,
    )


def run_cost_scenarios(
    panel: DailyPanel,
    weights: Mapping[str, StrategyWeights],
    validation_start: str | pd.Timestamp,
    validation_end: str | pd.Timestamp,
    costs: Sequence[float] = ROUND_TRIP_COST_SCENARIOS_BPS,
    starting_equity: float = 100.0,
) -> ComparisonResults:
    scenario_results: dict[float, dict[str, PortfolioResult]] = {}
    for raw_cost in costs:
        cost = float(raw_cost)
        if cost < 0.0 or cost in scenario_results:
            raise ValueError("cost scenarios must be unique and nonnegative")
        scenario_results[cost] = {
            strategy_id: run_portfolio(
                panel,
                strategy,
                validation_start,
                validation_end,
                round_trip_cost_bps=cost,
                starting_equity=starting_equity,
            )
            for strategy_id, strategy in weights.items()
        }
    return ComparisonResults(dict(weights), scenario_results)


def write_artifacts(
    out: str | Path,
    comparison: ComparisonResults,
    *,
    provenance: Mapping[str, Any] | None = None,
    frozen_config: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    daily_parts: list[pd.DataFrame] = []
    decision_parts: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []
    for cost, strategies in comparison.scenarios.items():
        for strategy_id, result in strategies.items():
            daily = result.daily.copy()
            daily.insert(0, "round_trip_cost_bps", cost)
            daily.insert(0, "strategy_id", strategy_id)
            daily_parts.append(daily)
            decisions = result.decisions.copy()
            if not decisions.empty:
                if "strategy_id" not in decisions:
                    decisions.insert(0, "strategy_id", strategy_id)
                decisions.insert(1, "round_trip_cost_bps", cost)
                decision_parts.append(decisions)
            summary_rows.append(dict(result.summary))

    daily_path = root / "daily-equity.csv"
    pd.concat(daily_parts, ignore_index=True).to_csv(daily_path, index=False)
    paths["daily_equity"] = str(daily_path)

    base_cost = 21.0 if 21.0 in comparison.scenarios else min(comparison.scenarios)
    weight_parts: list[pd.DataFrame] = []
    for strategy_id, result in comparison.scenarios[base_cost].items():
        columns = ["timestamp", *(f"weight_{symbol}" for symbol in SYMBOLS)]
        frame = result.daily.loc[:, columns].copy()
        frame.insert(0, "strategy_id", strategy_id)
        weight_parts.append(frame)
    weights_path = root / "daily-weights.csv"
    pd.concat(weight_parts, ignore_index=True).to_csv(weights_path, index=False)
    paths["daily_weights"] = str(weights_path)

    decisions_path = root / "decisions.csv"
    if decision_parts:
        pd.concat(decision_parts, ignore_index=True, sort=False).to_csv(decisions_path, index=False)
    else:
        pd.DataFrame(columns=["strategy_id", "round_trip_cost_bps"]).to_csv(
            decisions_path, index=False
        )
    paths["decisions"] = str(decisions_path)

    scenario_summary = pd.DataFrame(summary_rows).sort_values(
        ["round_trip_cost_bps", "net_compounded_return_bps"],
        ascending=[True, False],
    )
    scenario_path = root / "scenario-summary.csv"
    scenario_summary.to_csv(scenario_path, index=False)
    paths["scenario_summary"] = str(scenario_path)

    leaderboard = scenario_summary.loc[
        scenario_summary["round_trip_cost_bps"] == base_cost
    ].sort_values("net_compounded_return_bps", ascending=False)
    leaderboard_path = root / "leaderboard.csv"
    leaderboard.to_csv(leaderboard_path, index=False)
    paths["leaderboard"] = str(leaderboard_path)

    # Deterministic, report-ready visual comparisons.  Plotting is kept inside
    # the research artifact writer and never enters strategy or execution code.
    matplotlib_cache = Path("/tmp/quantbot-matplotlib-cache")
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(12, 7))
    for strategy_id, result in comparison.scenarios[base_cost].items():
        axis.plot(result.daily["timestamp"], result.daily["equity"], label=strategy_id)
    axis.set_title(f"Published strategy comparison — {base_cost:g} bps round trip")
    axis.set_xlabel("UTC date")
    axis.set_ylabel("Equity from 100 USDT")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7, ncol=2)
    figure.autofmt_xdate()
    figure.tight_layout()
    equity_plot = root / "equity-curves.png"
    figure.savefig(equity_plot, dpi=160)
    plt.close(figure)
    paths["equity_plot"] = str(equity_plot)

    pivot = scenario_summary.pivot(
        index="strategy_id",
        columns="round_trip_cost_bps",
        values="net_compounded_return_bps",
    ).loc[list(comparison.weights)]
    figure, axis = plt.subplots(figsize=(12, 7))
    pivot.plot(kind="bar", ax=axis)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_title("Net compounded return under transaction-cost stress")
    axis.set_xlabel("Strategy")
    axis.set_ylabel("Net return (bps)")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(title="Round trip (bps)")
    figure.tight_layout()
    stress_plot = root / "cost-stress.png"
    figure.savefig(stress_plot, dpi=160)
    plt.close(figure)
    paths["cost_stress_plot"] = str(stress_plot)

    if provenance is not None:
        provenance_path = root / "provenance.json"
        provenance_path.write_text(
            json.dumps(provenance, indent=2, sort_keys=True, default=_json_default) + "\n",
            encoding="utf-8",
        )
        paths["provenance"] = str(provenance_path)
    if frozen_config is not None:
        config_path = root / "frozen-config.json"
        config_path.write_text(
            json.dumps(frozen_config, indent=2, sort_keys=True, default=_json_default) + "\n",
            encoding="utf-8",
        )
        paths["frozen_config"] = str(config_path)
    return paths


def _json_default(value: object) -> object:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"cannot JSON encode {type(value).__name__}")
