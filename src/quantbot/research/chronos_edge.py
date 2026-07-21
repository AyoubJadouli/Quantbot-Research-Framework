from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score

HORIZON_BARS = (3, 6, 9, 12, 24, 36, 48)
TAKE_PROFIT_BPS = (40, 50, 60, 80, 100)
STOP_LOSS_BPS = (20, 30, 40, 60, 80)

FEATURE_COLUMNS = (
    "return_1_bps",
    "return_3_bps",
    "return_6_bps",
    "return_12_bps",
    "return_24_bps",
    "return_48_bps",
    "volatility_6_bps",
    "volatility_12_bps",
    "volatility_24_bps",
    "volatility_48_bps",
    "range_6_bps",
    "range_12_bps",
    "range_24_bps",
    "range_48_bps",
    "position_12",
    "position_48",
    "volume_z_12",
    "volume_z_48",
    "quote_volume_z_48",
    "body_bps",
    "upper_wick_bps",
    "lower_wick_bps",
    "ema_12_distance_bps",
    "ema_48_distance_bps",
    "ema_cross_bps",
    "rsi_14",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
)


@dataclass(frozen=True)
class ChronosEdgeConfig:
    round_trip_fee_bps: float = 20.0
    minimum_gross_win_bps: float = 40.0
    minimum_net_win_bps: float = 19.0
    seed: int = 20260701
    max_iter: int = 180
    learning_rate: float = 0.045
    max_leaf_nodes: int = 31
    l2_regularization: float = 0.10


def _rolling_zscore(values: pd.Series, window: int) -> pd.Series:
    mean = values.rolling(window, min_periods=max(3, window // 4)).mean()
    std = values.rolling(window, min_periods=max(3, window // 4)).std().replace(0, np.nan)
    return ((values - mean) / std).fillna(0.0)


def add_causal_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.sort_values("timestamp").copy()
    close = out["close"].astype(float).replace(0, np.nan)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    open_price = out["open"].astype(float)
    volume = out["volume"].astype(float)
    quote_volume = out.get("quote_volume", close * volume).astype(float)
    one_return = close.pct_change().fillna(0.0)
    for bars in (1, 3, 6, 12, 24, 48):
        out[f"return_{bars}_bps"] = (close / close.shift(bars) - 1.0).fillna(0.0) * 10_000.0
    for bars in (6, 12, 24, 48):
        out[f"volatility_{bars}_bps"] = (
            one_return.rolling(bars, min_periods=max(3, bars // 4)).std().fillna(0.0) * 10_000.0
        )
        rolling_high = high.rolling(bars, min_periods=max(3, bars // 4)).max()
        rolling_low = low.rolling(bars, min_periods=max(3, bars // 4)).min()
        out[f"range_{bars}_bps"] = ((rolling_high - rolling_low) / close * 10_000.0).fillna(0.0)
        if bars in (12, 48):
            width = (rolling_high - rolling_low).replace(0, np.nan)
            out[f"position_{bars}"] = ((close - rolling_low) / width).fillna(0.5).clip(0.0, 1.0)
    out["volume_z_12"] = _rolling_zscore(volume, 12)
    out["volume_z_48"] = _rolling_zscore(volume, 48)
    out["quote_volume_z_48"] = _rolling_zscore(quote_volume, 48)
    out["body_bps"] = ((close - open_price) / close * 10_000.0).fillna(0.0)
    out["upper_wick_bps"] = ((high - np.maximum(open_price, close)) / close * 10_000.0).fillna(0.0)
    out["lower_wick_bps"] = ((np.minimum(open_price, close) - low) / close * 10_000.0).fillna(0.0)
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_48 = close.ewm(span=48, adjust=False).mean()
    out["ema_12_distance_bps"] = ((close - ema_12) / close * 10_000.0).fillna(0.0)
    out["ema_48_distance_bps"] = ((close - ema_48) / close * 10_000.0).fillna(0.0)
    out["ema_cross_bps"] = ((ema_12 - ema_48) / close * 10_000.0).fillna(0.0)
    delta = close.diff().fillna(0.0)
    gain = delta.clip(lower=0).rolling(14, min_periods=3).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=3).mean().replace(0, np.nan)
    out["rsi_14"] = (100.0 - 100.0 / (1.0 + gain / loss)).fillna(50.0)
    timestamps = pd.to_datetime(out["timestamp"], utc=True)
    hour = timestamps.dt.hour + timestamps.dt.minute / 60.0
    day = timestamps.dt.dayofweek
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["day_sin"] = np.sin(2.0 * np.pi * day / 7.0)
    out["day_cos"] = np.cos(2.0 * np.pi * day / 7.0)
    for column in FEATURE_COLUMNS:
        out[column] = out[column].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out


def add_interval_oracle_labels(
    frame: pd.DataFrame,
    config: ChronosEdgeConfig,
) -> pd.DataFrame:
    out = frame.copy()
    n = len(out)
    entry = out["open"].astype(float).shift(-1).to_numpy()
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    close = out["close"].astype(float)
    future_high = np.column_stack([high.shift(-step).to_numpy() for step in range(1, 49)])
    future_low = np.column_stack([low.shift(-step).to_numpy() for step in range(1, 49)])
    future_close = np.column_stack([close.shift(-step).to_numpy() for step in range(1, 49)])
    valid = np.isfinite(entry) & np.isfinite(future_close[:, -1]) & (entry > 0)

    tp_first_bar: dict[int, np.ndarray] = {}
    sl_first_bar: dict[int, np.ndarray] = {}
    sentinel = 10_000
    for tp_bps in TAKE_PROFIT_BPS:
        hits = future_high >= entry[:, None] * (1.0 + tp_bps / 10_000.0)
        first = np.where(hits.any(axis=1), hits.argmax(axis=1) + 1, sentinel)
        tp_first_bar[tp_bps] = first
    for sl_bps in STOP_LOSS_BPS:
        hits = future_low <= entry[:, None] * (1.0 - sl_bps / 10_000.0)
        first = np.where(hits.any(axis=1), hits.argmax(axis=1) + 1, sentinel)
        sl_first_bar[sl_bps] = first

    best_net = np.full(n, -np.inf)
    best_horizon = np.zeros(n, dtype=np.int16)
    best_tp = np.zeros(n, dtype=np.int16)
    best_sl = np.zeros(n, dtype=np.int16)
    best_outcome = np.zeros(n, dtype=np.int8)  # 1=TP, 2=SL, 3=timeout
    best_hold_bars = np.zeros(n, dtype=np.int16)

    for horizon in HORIZON_BARS:
        timeout_gross = (future_close[:, horizon - 1] / entry - 1.0) * 10_000.0
        for tp_bps in TAKE_PROFIT_BPS:
            tp_bar = tp_first_bar[tp_bps]
            for sl_bps in STOP_LOSS_BPS:
                sl_bar = sl_first_bar[sl_bps]
                tp_first = (tp_bar <= horizon) & (tp_bar < sl_bar)
                sl_first = (sl_bar <= horizon) & (sl_bar <= tp_bar)
                gross = np.where(tp_first, tp_bps, np.where(sl_first, -sl_bps, timeout_gross))
                net = gross - config.round_trip_fee_bps
                outcome = np.where(tp_first, 1, np.where(sl_first, 2, 3))
                hold = np.where(tp_first, tp_bar, np.where(sl_first, sl_bar, horizon))
                tied = np.isfinite(best_net) & np.isclose(net, best_net)
                better = valid & (
                    (net > best_net + 1e-9)
                    | (tied & ((hold < best_hold_bars) | (best_hold_bars == 0)))
                )
                best_net[better] = net[better]
                best_horizon[better] = horizon
                best_tp[better] = tp_bps
                best_sl[better] = sl_bps
                best_outcome[better] = outcome[better]
                best_hold_bars[better] = hold[better]

    future_max_bps = np.full(n, np.nan)
    for horizon in HORIZON_BARS:
        selected = valid & (best_horizon == horizon)
        if selected.any():
            peak = np.nanmax(future_high[selected, :horizon], axis=1)
            future_max_bps[selected] = (peak / entry[selected] - 1.0) * 10_000.0
    viable = (
        valid
        & (best_outcome == 1)
        & (best_tp >= config.minimum_gross_win_bps)
        & (best_net >= config.minimum_net_win_bps)
    )
    out["next_open"] = entry
    out["oracle_viable"] = viable.astype(int)
    out["oracle_horizon_bars"] = best_horizon
    out["oracle_horizon_minutes"] = best_horizon * 5
    out["oracle_tp_bps"] = best_tp
    out["oracle_sl_bps"] = best_sl
    out["oracle_outcome"] = best_outcome
    out["oracle_hold_bars"] = best_hold_bars
    out["oracle_net_bps"] = np.where(valid, best_net, np.nan)
    out["future_max_bps_in_interval"] = future_max_bps
    return out


def build_long_dataset(candles: pd.DataFrame, config: ChronosEdgeConfig) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    symbols = sorted(candles["symbol"].unique())
    for symbol in symbols:
        symbol_frame = candles[candles["symbol"] == symbol].copy()
        featured = add_causal_features(symbol_frame)
        labeled = add_interval_oracle_labels(featured, config)
        for known_symbol in symbols:
            labeled[f"symbol_{known_symbol}"] = float(symbol == known_symbol)
        frames.append(labeled)
    long = pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"])
    return long.dropna(
        subset=["next_open", "oracle_net_bps", "future_max_bps_in_interval"]
    ).reset_index(drop=True)


def _fit_classifier(x: pd.DataFrame, y: pd.Series, config: ChronosEdgeConfig):
    if y.nunique() < 2:
        model = DummyClassifier(strategy="constant", constant=int(y.iloc[0]))
    else:
        model = HistGradientBoostingClassifier(
            max_iter=config.max_iter,
            learning_rate=config.learning_rate,
            max_leaf_nodes=config.max_leaf_nodes,
            l2_regularization=config.l2_regularization,
            class_weight="balanced",
            random_state=config.seed,
        )
    return model.fit(x, y.astype(int))


def _fit_regressor(x: pd.DataFrame, y: pd.Series, config: ChronosEdgeConfig):
    if y.nunique() < 2:
        model = DummyRegressor(strategy="mean")
    else:
        model = HistGradientBoostingRegressor(
            max_iter=config.max_iter,
            learning_rate=config.learning_rate,
            max_leaf_nodes=config.max_leaf_nodes,
            l2_regularization=config.l2_regularization,
            random_state=config.seed,
        )
    return model.fit(x, y.astype(float))


def _positive_probability(model: Any, x: pd.DataFrame) -> np.ndarray:
    probabilities = model.predict_proba(x)
    classes = list(model.classes_)
    return probabilities[:, classes.index(1)] if 1 in classes else np.zeros(len(x))


def train_models(
    train: pd.DataFrame,
    feature_columns: list[str],
    config: ChronosEdgeConfig,
) -> dict[str, Any]:
    viable = train[train["oracle_viable"] == 1]
    if len(viable) < 100:
        raise ValueError("training period has fewer than 100 viable interval labels")
    return {
        "viability": _fit_classifier(train[feature_columns], train["oracle_viable"], config),
        "horizon": _fit_classifier(viable[feature_columns], viable["oracle_horizon_bars"], config),
        "take_profit": _fit_classifier(viable[feature_columns], viable["oracle_tp_bps"], config),
        "stop_loss": _fit_classifier(viable[feature_columns], viable["oracle_sl_bps"], config),
        "future_max": _fit_regressor(
            viable[feature_columns], viable["future_max_bps_in_interval"], config
        ),
        "expected_net": _fit_regressor(train[feature_columns], train["oracle_net_bps"], config),
    }


def predict_models(
    models: dict[str, Any],
    frame: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    x = frame[feature_columns]
    predictions = frame[
        ["timestamp", "symbol", "next_open", "oracle_viable", "oracle_net_bps"]
    ].copy()
    predictions["viability_probability"] = _positive_probability(models["viability"], x)
    predictions["predicted_horizon_bars"] = models["horizon"].predict(x).astype(int)
    predictions["predicted_horizon_minutes"] = predictions["predicted_horizon_bars"] * 5
    predictions["predicted_tp_bps"] = models["take_profit"].predict(x).astype(int)
    predictions["predicted_sl_bps"] = models["stop_loss"].predict(x).astype(int)
    predictions["predicted_future_max_bps"] = models["future_max"].predict(x)
    predictions["predicted_oracle_net_bps"] = models["expected_net"].predict(x)
    return predictions


def backtest_predictions(
    predictions: pd.DataFrame,
    candles: dict[str, pd.DataFrame],
    threshold: float,
    config: ChronosEdgeConfig,
    starting_cash: float = 100.0,
) -> tuple[dict[str, Any], pd.DataFrame]:
    accepted_predictions = predictions[
        (predictions["viability_probability"] >= threshold)
        & (predictions["predicted_tp_bps"] >= config.minimum_gross_win_bps)
        & (predictions["predicted_oracle_net_bps"] >= config.minimum_net_win_bps)
    ]
    by_timestamp = accepted_predictions.sort_values(
        ["timestamp", "viability_probability"], ascending=[True, False]
    ).groupby("timestamp", sort=True)
    positions = {
        symbol: frame.sort_values("timestamp").reset_index(drop=True)
        for symbol, frame in candles.items()
    }
    timestamp_to_index = {
        symbol: {timestamp: index for index, timestamp in enumerate(frame["timestamp"])}
        for symbol, frame in positions.items()
    }
    cash = starting_cash
    high_water = starting_cash
    max_drawdown = 0.0
    available_after = pd.Timestamp("1900-01-01", tz="UTC")
    trades: list[dict[str, Any]] = []
    for timestamp, candidates in by_timestamp:
        timestamp = pd.Timestamp(timestamp)
        if timestamp <= available_after:
            continue
        candidate = candidates.iloc[0]
        symbol = str(candidate["symbol"])
        frame = positions[symbol]
        index = timestamp_to_index[symbol].get(timestamp)
        horizon = int(candidate["predicted_horizon_bars"])
        if index is None or index + horizon >= len(frame):
            continue
        entry_index = index + 1
        entry_price = float(frame.iloc[entry_index]["open"])
        tp_bps = float(candidate["predicted_tp_bps"])
        sl_bps = float(candidate["predicted_sl_bps"])
        target = entry_price * (1.0 + tp_bps / 10_000.0)
        stop = entry_price * (1.0 - sl_bps / 10_000.0)
        exit_price = float(frame.iloc[index + horizon]["close"])
        exit_index = index + horizon
        reason = "dynamic_timeout"
        for offset in range(1, horizon + 1):
            bar = frame.iloc[index + offset]
            if float(bar["low"]) <= stop:
                exit_price = stop
                exit_index = index + offset
                reason = "dynamic_stop"
                break
            if float(bar["high"]) >= target:
                exit_price = target
                exit_index = index + offset
                reason = "dynamic_take_profit"
                break
        gross_bps = (exit_price / entry_price - 1.0) * 10_000.0
        net_bps = gross_bps - config.round_trip_fee_bps
        previous_cash = cash
        cash *= 1.0 + net_bps / 10_000.0
        high_water = max(high_water, cash)
        max_drawdown = max(max_drawdown, (high_water - cash) / high_water * 10_000.0)
        exit_timestamp = pd.Timestamp(frame.iloc[exit_index]["timestamp"])
        available_after = exit_timestamp
        trades.append(
            {
                "symbol": symbol,
                "signal_time": timestamp,
                "entry_time": frame.iloc[entry_index]["timestamp"],
                "exit_time": exit_timestamp,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "predicted_probability": float(candidate["viability_probability"]),
                "predicted_horizon_minutes": horizon * 5,
                "predicted_tp_bps": tp_bps,
                "predicted_sl_bps": sl_bps,
                "predicted_future_max_bps": float(candidate["predicted_future_max_bps"]),
                "predicted_oracle_net_bps": float(candidate["predicted_oracle_net_bps"]),
                "gross_bps": gross_bps,
                "net_bps": net_bps,
                "pnl_quote": cash - previous_cash,
                "reason": reason,
                "equity": cash,
            }
        )
    trades_frame = pd.DataFrame(trades)
    wins = int(
        (trades_frame.get("net_bps", pd.Series(dtype=float)) >= config.minimum_net_win_bps).sum()
    )
    summary = {
        "starting_cash": starting_cash,
        "ending_cash": cash,
        "total_return_bps": (cash / starting_cash - 1.0) * 10_000.0,
        "max_drawdown_bps": max_drawdown,
        "trades": len(trades_frame),
        "wins_at_least_19bps": wins,
        "win_rate_at_least_19bps": wins / len(trades_frame) if len(trades_frame) else 0.0,
        "average_net_bps": (float(trades_frame["net_bps"].mean()) if len(trades_frame) else 0.0),
        "threshold": threshold,
    }
    return summary, trades_frame


def select_validation_threshold(
    frontier: pd.DataFrame,
    minimum_trades: int = 10,
) -> tuple[float, float | None]:
    """Select only a profitable active policy; otherwise freeze NO_TRADE."""
    active = frontier[frontier["trades"] >= minimum_trades]
    diagnostic_threshold: float | None = None
    if not active.empty:
        diagnostic_threshold = float(
            active.sort_values(
                ["total_return_bps", "max_drawdown_bps", "threshold"],
                ascending=[False, True, False],
            ).iloc[0]["threshold"]
        )
    profitable = active[(active["total_return_bps"] > 0) & (active["average_net_bps"] > 0)]
    if profitable.empty:
        return 1.0, diagnostic_threshold
    selected = float(
        profitable.sort_values(
            ["total_return_bps", "max_drawdown_bps", "threshold"],
            ascending=[False, True, False],
        ).iloc[0]["threshold"]
    )
    return selected, diagnostic_threshold


def validation_metrics(
    models: dict[str, Any],
    validation: pd.DataFrame,
    feature_columns: list[str],
    config: ChronosEdgeConfig,
) -> dict[str, Any]:
    probability = _positive_probability(models["viability"], validation[feature_columns])
    target = validation["oracle_viable"].astype(int)
    return {
        "viability_roc_auc": (
            float(roc_auc_score(target, probability)) if target.nunique() > 1 else None
        ),
        "viability_average_precision": (
            float(average_precision_score(target, probability)) if target.nunique() > 1 else None
        ),
        "future_max_mae_bps_on_viable": (
            float(
                mean_absolute_error(
                    validation.loc[target == 1, "future_max_bps_in_interval"],
                    models["future_max"].predict(validation.loc[target == 1, feature_columns]),
                )
            )
            if (target == 1).any()
            else None
        ),
        "config": asdict(config),
    }
