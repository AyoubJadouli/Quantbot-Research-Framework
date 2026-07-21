from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_SYMBOLS = (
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

RETURN_WINDOWS = (1, 5, 15, 30, 60, 240, 1440)
VOLATILITY_WINDOWS = (5, 15, 60, 240, 1440)
RANGE_WINDOWS = (5, 15, 60, 240, 1440)
ZSCORE_WINDOWS = (15, 60, 240, 1440)
FIXED_EXIT_MINUTES = (5, 15, 30, 60)

BASE_FEATURE_COLUMNS = (
    *(f"return_{window}_bps" for window in RETURN_WINDOWS),
    *(f"volatility_{window}_bps" for window in VOLATILITY_WINDOWS),
    *(f"range_{window}_bps" for window in RANGE_WINDOWS),
    *(f"volume_z_{window}" for window in ZSCORE_WINDOWS),
    *(f"quote_volume_z_{window}" for window in ZSCORE_WINDOWS),
    "log_quote_volume",
    "taker_buy_ratio",
    "trade_count_z_60",
    "body_bps",
    "upper_wick_bps",
    "lower_wick_bps",
    "rsi_14",
    "ema_9_21_gap_bps",
    "bollinger_z_20",
)

CROSS_SECTION_FEATURE_COLUMNS = (
    "rank_return_15",
    "rank_return_60",
    "rank_return_240",
    "rank_volatility_60",
    "rank_log_quote_volume",
    "market_mean_return_15_bps",
    "market_mean_return_60_bps",
    "market_breadth_return_15",
    "market_breadth_return_60",
    "market_mean_volatility_60_bps",
)

FEATURE_COLUMNS = (*BASE_FEATURE_COLUMNS, *CROSS_SECTION_FEATURE_COLUMNS)
TARGET_ONLY_TOKENS = (
    "future_",
    "target_",
    "winner_",
    "oracle_",
    "best_close_",
    "terminal_net_",
    "mfe_",
    "mae_",
)


@dataclass(frozen=True)
class OverWinerConfig:
    interval_minutes: int = 1
    maximum_holding_minutes: int = 60
    round_trip_cost_bps: float = 21.0
    minimum_oracle_net_bps: float = 0.0
    net_target_bps: float = 30.0
    gross_stop_bps: float = 50.0
    expected_symbol_count: int = 10

    def __post_init__(self) -> None:
        if self.interval_minutes != 1:
            raise ValueError("OverWiner v1 requires one-minute candles")
        if self.maximum_holding_minutes < 1:
            raise ValueError("maximum_holding_minutes must be positive")
        if self.round_trip_cost_bps < 0 or self.round_trip_cost_bps >= 10_000:
            raise ValueError("round_trip_cost_bps must be in [0, 10000)")
        if self.expected_symbol_count < 1:
            raise ValueError("expected_symbol_count must be positive")


@dataclass(frozen=True)
class SynchronizedPanel:
    timestamps: np.ndarray
    symbols: tuple[str, ...]
    features: np.ndarray
    availability: np.ndarray
    open_prices: np.ndarray
    high_prices: np.ndarray
    low_prices: np.ndarray
    close_prices: np.ndarray
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS

    def __post_init__(self) -> None:
        row_count = len(self.timestamps)
        pair_count = len(self.symbols)
        expected_pair_shape = (row_count, pair_count)
        if self.features.shape != (row_count, pair_count, len(self.feature_columns)):
            raise ValueError("feature tensor shape does not match timestamps/pairs/schema")
        for name, values in (
            ("availability", self.availability),
            ("open_prices", self.open_prices),
            ("high_prices", self.high_prices),
            ("low_prices", self.low_prices),
            ("close_prices", self.close_prices),
        ):
            if values.shape != expected_pair_shape:
                raise ValueError(f"{name} shape does not match timestamps/pairs")


@dataclass(frozen=True)
class OverWinerTargets:
    terminal_net_bps: np.ndarray
    best_net_by_exit_minute: np.ndarray
    best_pair_by_exit_minute: np.ndarray
    best_close_net_bps: np.ndarray
    best_close_exit_minute: np.ndarray
    mfe_net_bps_60: np.ndarray
    mae_net_bps_60: np.ndarray
    target_first_minute: np.ndarray
    stop_first_minute: np.ndarray
    policy_outcome: np.ndarray
    timeout_net_bps_60: np.ndarray
    winner_symbol_id: np.ndarray
    label_mask: np.ndarray


@dataclass(frozen=True)
class OracleResult:
    summary: dict[str, Any]
    trades: pd.DataFrame
    monthly: pd.DataFrame
    equity: pd.DataFrame
    action_pair: np.ndarray
    action_holding_minutes: np.ndarray


def _rolling_zscore(values: pd.Series, window: int) -> pd.Series:
    minimum = window
    mean = values.rolling(window, min_periods=minimum).mean()
    std = values.rolling(window, min_periods=minimum).std().replace(0.0, np.nan)
    return (values - mean) / std


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    relative = gain / loss.replace(0.0, np.nan)
    result = 100.0 - 100.0 / (1.0 + relative)
    result = result.mask((loss == 0.0) & (gain > 0.0), 100.0)
    result = result.mask((gain == 0.0) & (loss > 0.0), 0.0)
    return result.mask((gain == 0.0) & (loss == 0.0), 50.0)


def add_causal_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add features that depend only on the current and earlier completed candles."""
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"candle frame is missing required columns: {missing}")
    out = frame.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out = out.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    open_price = pd.to_numeric(out["open"], errors="coerce").astype(float)
    high = pd.to_numeric(out["high"], errors="coerce").astype(float)
    low = pd.to_numeric(out["low"], errors="coerce").astype(float)
    close = pd.to_numeric(out["close"], errors="coerce").astype(float).replace(0.0, np.nan)
    volume = pd.to_numeric(out["volume"], errors="coerce").astype(float)
    quote_volume = pd.to_numeric(
        out.get("quote_volume", close * volume), errors="coerce"
    ).astype(float)
    trade_count = pd.to_numeric(
        out.get("trade_count", pd.Series(0.0, index=out.index)), errors="coerce"
    ).astype(float)
    taker_base = pd.to_numeric(
        out.get("taker_base", pd.Series(np.nan, index=out.index)), errors="coerce"
    ).astype(float)

    minute_return = close.pct_change()
    for window in RETURN_WINDOWS:
        out[f"return_{window}_bps"] = (close / close.shift(window) - 1.0) * 10_000.0
    for window in VOLATILITY_WINDOWS:
        out[f"volatility_{window}_bps"] = (
            minute_return.rolling(window, min_periods=window).std() * 10_000.0
        )
    for window in RANGE_WINDOWS:
        rolling_high = high.rolling(window, min_periods=window).max()
        rolling_low = low.rolling(window, min_periods=window).min()
        out[f"range_{window}_bps"] = (rolling_high / rolling_low - 1.0) * 10_000.0
    for window in ZSCORE_WINDOWS:
        out[f"volume_z_{window}"] = _rolling_zscore(volume, window)
        out[f"quote_volume_z_{window}"] = _rolling_zscore(quote_volume, window)

    out["log_quote_volume"] = np.log1p(quote_volume.clip(lower=0.0))
    out["taker_buy_ratio"] = (taker_base / volume.replace(0.0, np.nan)).clip(0.0, 1.0)
    out["taker_buy_ratio"] = out["taker_buy_ratio"].fillna(0.5)
    out["trade_count_z_60"] = _rolling_zscore(trade_count, 60)
    out["body_bps"] = (close / open_price.replace(0.0, np.nan) - 1.0) * 10_000.0
    out["upper_wick_bps"] = (
        (high - np.maximum(open_price, close)) / close * 10_000.0
    )
    out["lower_wick_bps"] = (
        (np.minimum(open_price, close) - low) / close * 10_000.0
    )
    out["rsi_14"] = _rsi(close)
    ema_9 = close.ewm(span=9, adjust=False).mean()
    ema_21 = close.ewm(span=21, adjust=False).mean()
    out["ema_9_21_gap_bps"] = (ema_9 / ema_21 - 1.0) * 10_000.0
    rolling_mean = close.rolling(20, min_periods=20).mean()
    rolling_std = close.rolling(20, min_periods=20).std().replace(0.0, np.nan)
    out["bollinger_z_20"] = ((close - rolling_mean) / rolling_std).fillna(
        (close - rolling_mean).where(rolling_mean.isna(), 0.0)
    )
    out[list(BASE_FEATURE_COLUMNS)] = out[list(BASE_FEATURE_COLUMNS)].replace(
        [np.inf, -np.inf], np.nan
    )
    return out


def _cross_section_rank(values: np.ndarray, availability: np.ndarray) -> np.ndarray:
    if values.shape != availability.shape:
        raise ValueError("rank values and availability must share shape")
    masked = np.where(availability & np.isfinite(values), values, np.nan)
    frame = pd.DataFrame(masked)
    ranks = frame.rank(axis=1, method="average", pct=True, na_option="keep")
    return np.asarray(ranks.to_numpy(dtype="float32"), dtype="float32")


def build_synchronized_panel(
    candles: Mapping[str, pd.DataFrame],
    symbols: Sequence[str],
    decision_start: str | pd.Timestamp,
    decision_end: str | pd.Timestamp,
    *,
    require_complete: bool = True,
) -> SynchronizedPanel:
    """Build one timestamp-aligned ten-pair tensor from per-symbol candle frames."""
    ordered_symbols = tuple(str(symbol).upper() for symbol in symbols)
    if len(set(ordered_symbols)) != len(ordered_symbols):
        raise ValueError("symbols must be unique")
    start = pd.Timestamp(decision_start)
    end = pd.Timestamp(decision_end)
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
    if end <= start:
        raise ValueError("decision_end must be after decision_start")
    index = pd.date_range(start, end, freq="1min", inclusive="left")
    row_count = len(index)
    pair_count = len(ordered_symbols)
    base = np.full((row_count, pair_count, len(BASE_FEATURE_COLUMNS)), np.nan, dtype="float32")
    availability = np.zeros((row_count, pair_count), dtype=bool)
    prices = {
        name: np.full((row_count, pair_count), np.nan, dtype="float64")
        for name in ("open", "high", "low", "close")
    }

    for pair_index, symbol in enumerate(ordered_symbols):
        if symbol not in candles:
            if require_complete:
                raise ValueError(f"missing candle frame for {symbol}")
            continue
        featured = add_causal_features(candles[symbol]).set_index("timestamp").reindex(index)
        raw_valid = featured[["open", "high", "low", "close", "volume"]].notna().all(axis=1)
        feature_values = featured[list(BASE_FEATURE_COLUMNS)].to_numpy(dtype="float32", copy=True)
        feature_valid = np.isfinite(feature_values).all(axis=1)
        availability[:, pair_index] = raw_valid.to_numpy() & feature_valid
        base[:, pair_index, :] = feature_values
        for name in prices:
            prices[name][:, pair_index] = pd.to_numeric(
                featured[name], errors="coerce"
            ).to_numpy(dtype="float64")

    if require_complete and not availability.all():
        missing_count = int((~availability).sum())
        first = np.argwhere(~availability)[0]
        raise ValueError(
            "synchronized panel is incomplete: "
            f"missing_cells={missing_count} first={index[first[0]].isoformat()} "
            f"symbol={ordered_symbols[first[1]]}"
        )

    base_index = {name: position for position, name in enumerate(BASE_FEATURE_COLUMNS)}
    cross = np.full(
        (row_count, pair_count, len(CROSS_SECTION_FEATURE_COLUMNS)), np.nan,
        dtype="float32",
    )
    rank_sources = (
        ("return_15_bps", 0),
        ("return_60_bps", 1),
        ("return_240_bps", 2),
        ("volatility_60_bps", 3),
        ("log_quote_volume", 4),
    )
    for source, destination in rank_sources:
        cross[:, :, destination] = _cross_section_rank(
            base[:, :, base_index[source]], availability
        )

    market_sources = (
        ("return_15_bps", 5, "mean"),
        ("return_60_bps", 6, "mean"),
        ("return_15_bps", 7, "breadth"),
        ("return_60_bps", 8, "breadth"),
        ("volatility_60_bps", 9, "mean"),
    )
    for source, destination, statistic in market_sources:
        values = np.where(availability, base[:, :, base_index[source]], np.nan)
        if statistic == "breadth":
            count = np.sum(np.isfinite(values), axis=1)
            aggregate = np.divide(
                np.sum(values > 0.0, axis=1),
                count,
                out=np.full(row_count, np.nan, dtype="float64"),
                where=count > 0,
            )
        else:
            with np.errstate(invalid="ignore"):
                aggregate = np.nanmean(values, axis=1)
        cross[:, :, destination] = np.repeat(
            aggregate[:, None].astype("float32"), pair_count, axis=1
        )

    features = np.concatenate([base, cross], axis=2).astype("float32", copy=False)
    features[~availability] = np.nan
    banned = [
        name
        for name in FEATURE_COLUMNS
        if any(token in name for token in TARGET_ONLY_TOKENS)
    ]
    if banned:
        raise RuntimeError(f"future target leaked into feature schema: {banned}")
    return SynchronizedPanel(
        timestamps=index.to_numpy(dtype="datetime64[ns]"),
        symbols=ordered_symbols,
        features=features,
        availability=availability,
        open_prices=prices["open"],
        high_prices=prices["high"],
        low_prices=prices["low"],
        close_prices=prices["close"],
    )


def build_outcome_targets(
    panel: SynchronizedPanel,
    config: OverWinerConfig,
) -> OverWinerTargets:
    """Create future targets; callers must store them separately from causal features."""
    row_count, pair_count = panel.open_prices.shape
    if pair_count != config.expected_symbol_count:
        raise ValueError(
            f"expected {config.expected_symbol_count} symbols, received {pair_count}"
        )
    horizon = config.maximum_holding_minutes
    fixed_positions = {minute: index for index, minute in enumerate(FIXED_EXIT_MINUTES)}
    if any(minute > horizon for minute in FIXED_EXIT_MINUTES):
        raise ValueError("fixed exit minutes must not exceed maximum_holding_minutes")

    terminal = np.full(
        (row_count, pair_count, len(FIXED_EXIT_MINUTES)), np.nan, dtype="float32"
    )
    best_by_minute = np.full((row_count, horizon), np.nan, dtype="float32")
    pair_by_minute = np.full((row_count, horizon), -1, dtype="int8")
    best_close = np.full((row_count, pair_count), -np.inf, dtype="float32")
    best_exit = np.full((row_count, pair_count), -1, dtype="int16")
    running_high = np.full((row_count, pair_count), -np.inf, dtype="float64")
    running_low = np.full((row_count, pair_count), np.inf, dtype="float64")
    mfe = np.full((row_count, pair_count), np.nan, dtype="float32")
    mae = np.full((row_count, pair_count), np.nan, dtype="float32")
    target_first = np.full((row_count, pair_count), -1, dtype="int16")
    stop_first = np.full((row_count, pair_count), -1, dtype="int16")
    timeout = np.full((row_count, pair_count), np.nan, dtype="float32")
    pair_label_mask = np.zeros((row_count, pair_count), dtype=bool)
    path_valid = np.ones((row_count, pair_count), dtype=bool)

    entry = panel.open_prices[1:]
    entry_available = panel.availability[1:]
    target_multiplier = 1.0 + (
        config.net_target_bps + config.round_trip_cost_bps
    ) / 10_000.0
    stop_multiplier = 1.0 - config.gross_stop_bps / 10_000.0
    for minute in range(1, horizon + 1):
        length = row_count - minute
        if length <= 0:
            break
        entry_slice = entry[:length]
        valid = (
            entry_available[:length]
            & panel.availability[minute : minute + length]
            & np.isfinite(entry_slice)
            & (entry_slice > 0.0)
        )
        path_valid[:length] &= valid
        path_valid[length:] = False
        exit_close = panel.close_prices[minute : minute + length]
        net = (exit_close / entry_slice - 1.0) * 10_000.0 - config.round_trip_cost_bps
        net = np.where(valid, net, np.nan)
        if minute in fixed_positions:
            terminal[:length, :, fixed_positions[minute]] = net.astype("float32")

        high = panel.high_prices[minute : minute + length]
        low = panel.low_prices[minute : minute + length]
        running_high[:length] = np.maximum(running_high[:length], np.where(valid, high, -np.inf))
        running_low[:length] = np.minimum(running_low[:length], np.where(valid, low, np.inf))

        better = valid & (net > best_close[:length])
        best_close[:length][better] = net[better].astype("float32")
        best_exit[:length][better] = minute

        safe = np.where(valid, net, -np.inf)
        pair_choice = np.argmax(safe, axis=1)
        row_choice = safe[np.arange(length), pair_choice]
        row_valid = np.isfinite(row_choice) & (row_choice > -np.inf)
        best_by_minute[:length, minute - 1] = np.where(
            row_valid, row_choice, np.nan
        ).astype("float32")
        pair_by_minute[:length, minute - 1] = np.where(
            row_valid, pair_choice, -1
        ).astype("int8")

        target_hit = valid & (high >= entry_slice * target_multiplier)
        stop_hit = valid & (low <= entry_slice * stop_multiplier)
        unset_stop = stop_first[:length] < 0
        stop_first[:length][unset_stop & stop_hit] = minute
        unset_target = target_first[:length] < 0
        # A collision in the same minute belongs to the stop, so it is not a target-first event.
        target_first[:length][unset_target & target_hit & ~stop_hit] = minute

        if minute == horizon:
            timeout[:length] = net.astype("float32")
            pair_label_mask[:length] = path_valid[:length]

    entry_padded = np.full_like(panel.open_prices, np.nan)
    entry_padded[:-1] = entry
    valid_mfe = pair_label_mask & np.isfinite(running_high) & np.isfinite(entry_padded)
    valid_mae = pair_label_mask & np.isfinite(running_low) & np.isfinite(entry_padded)
    mfe[valid_mfe] = (
        (running_high[valid_mfe] / entry_padded[valid_mfe] - 1.0) * 10_000.0
        - config.round_trip_cost_bps
    ).astype("float32")
    mae[valid_mae] = (
        (running_low[valid_mae] / entry_padded[valid_mae] - 1.0) * 10_000.0
        - config.round_trip_cost_bps
    ).astype("float32")
    best_close[~np.isfinite(best_close)] = np.nan

    policy = np.full((row_count, pair_count), -1, dtype="int8")
    fully_labeled = pair_label_mask
    target_seen = target_first > 0
    stop_seen = stop_first > 0
    policy[fully_labeled] = 2  # timeout
    policy[fully_labeled & stop_seen & (~target_seen | (stop_first <= target_first))] = 1
    policy[fully_labeled & target_seen & (~stop_seen | (target_first < stop_first))] = 0

    winner = np.full(row_count, -1, dtype="int8")
    row_mask = pair_label_mask.all(axis=1) & panel.availability.all(axis=1)
    safe_best = np.where(np.isfinite(best_close), best_close, -np.inf)
    pair_choice = np.argmax(safe_best, axis=1)
    row_best = safe_best[np.arange(row_count), pair_choice]
    take = row_mask & (row_best > config.minimum_oracle_net_bps)
    winner[take] = pair_choice[take].astype("int8")
    return OverWinerTargets(
        terminal_net_bps=terminal,
        best_net_by_exit_minute=best_by_minute,
        best_pair_by_exit_minute=pair_by_minute,
        best_close_net_bps=best_close,
        best_close_exit_minute=best_exit,
        mfe_net_bps_60=mfe,
        mae_net_bps_60=mae,
        target_first_minute=target_first,
        stop_first_minute=stop_first,
        policy_outcome=policy,
        timeout_net_bps_60=timeout,
        winner_symbol_id=winner,
        label_mask=pair_label_mask,
    )


def _safe_expm1_bps(log_growth: float) -> float | None:
    if log_growth > np.log(np.finfo("float64").max) - 2.0:
        return None
    return float(np.expm1(log_growth) * 10_000.0)


def optimize_oracle_upper_bound(
    panel: SynchronizedPanel,
    targets: OverWinerTargets,
    config: OverWinerConfig,
    *,
    starting_cash: float = 100.0,
) -> OracleResult:
    """Solve the best non-overlapping bounded trade path with full future knowledge.

    This is a label/diagnostic upper bound. It is not a causal strategy backtest.
    """
    row_count = len(panel.timestamps)
    horizon = config.maximum_holding_minutes
    if targets.best_net_by_exit_minute.shape != (row_count, horizon):
        raise ValueError("target horizon matrix does not match panel/config")

    future_value = np.zeros(row_count + 1, dtype="float64")
    action_pair = np.full(row_count, -1, dtype="int8")
    action_holding = np.zeros(row_count, dtype="int16")
    holding_minutes = np.arange(1, horizon + 1, dtype="int64")
    for decision in range(row_count - 2, -1, -1):
        available_horizons = min(horizon, row_count - 1 - decision)
        no_trade = future_value[decision + 1]
        net = targets.best_net_by_exit_minute[decision, :available_horizons].astype("float64")
        factor = 1.0 + net / 10_000.0
        future_indices = decision + holding_minutes[:available_horizons]
        candidates = np.where(
            np.isfinite(net) & (net > config.minimum_oracle_net_bps) & (factor > 0.0),
            np.log(factor) + future_value[future_indices],
            -np.inf,
        )
        best_offset = int(np.argmax(candidates))
        best_value = float(candidates[best_offset])
        if best_value > no_trade + 1e-12:
            action_holding[decision] = best_offset + 1
            action_pair[decision] = targets.best_pair_by_exit_minute[
                decision, best_offset
            ]
            future_value[decision] = best_value
        else:
            future_value[decision] = no_trade

    timestamp_index = pd.to_datetime(panel.timestamps, utc=True)
    trades: list[dict[str, Any]] = []
    equity_rows: list[dict[str, Any]] = [
        {
            "timestamp": timestamp_index[0],
            "log_equity": float(np.log(starting_cash)),
            "log10_equity": float(np.log10(starting_cash)),
        }
    ]
    log_equity = float(np.log(starting_cash))
    decision = 0
    while decision < row_count - 1:
        pair_index = int(action_pair[decision])
        hold = int(action_holding[decision])
        if pair_index < 0 or hold <= 0:
            decision += 1
            continue
        exit_index = decision + hold
        if exit_index >= row_count:
            break
        entry_price = panel.open_prices[decision + 1, pair_index]
        exit_price = panel.close_prices[exit_index, pair_index]
        net_bps = float(
            (exit_price / entry_price - 1.0) * 10_000.0
            - config.round_trip_cost_bps
        )
        trade_factor = 1.0 + net_bps / 10_000.0
        if not np.isfinite(trade_factor) or trade_factor <= 0.0:
            raise RuntimeError("oracle selected an invalid trade factor")
        before = log_equity
        log_equity += float(np.log(trade_factor))
        symbol = panel.symbols[pair_index]
        trades.append(
            {
                "signal_time": timestamp_index[decision],
                "entry_time": timestamp_index[decision + 1],
                "exit_time": timestamp_index[exit_index],
                "symbol": symbol,
                "pair_index": pair_index,
                "holding_minutes": hold,
                "entry_price": float(entry_price),
                "exit_price": float(exit_price),
                "gross_bps": net_bps + config.round_trip_cost_bps,
                "fee_bps": config.round_trip_cost_bps,
                "net_bps": net_bps,
                "log_equity_before": before,
                "log_equity_after": log_equity,
                "log10_equity_after": log_equity / np.log(10.0),
            }
        )
        equity_rows.append(
            {
                "timestamp": timestamp_index[exit_index],
                "log_equity": log_equity,
                "log10_equity": log_equity / np.log(10.0),
            }
        )
        decision = exit_index

    trade_frame = pd.DataFrame(trades)
    equity_frame = pd.DataFrame(equity_rows)
    monthly_rows: list[dict[str, Any]] = []
    if not trade_frame.empty:
        exits = pd.to_datetime(trade_frame["exit_time"], utc=True)
        for month, group in trade_frame.groupby(exits.dt.strftime("%Y-%m"), sort=True):
            month_log = float(np.log1p(group["net_bps"].astype(float) / 10_000.0).sum())
            monthly_rows.append(
                {
                    "month": month,
                    "trades": int(len(group)),
                    "wins": int((group["net_bps"] > 0.0).sum()),
                    "log_return": month_log,
                    "return_bps": _safe_expm1_bps(month_log),
                    "fees_bps_total": float(len(group) * config.round_trip_cost_bps),
                }
            )
    monthly = pd.DataFrame(monthly_rows)

    hold_factors = (
        panel.close_prices[-1] / panel.open_prices[1] - config.round_trip_cost_bps / 10_000.0
    )
    hold_factors = hold_factors[np.isfinite(hold_factors) & (hold_factors > 0.0)]
    equal_weight_factor = float(np.mean(hold_factors)) if len(hold_factors) else 1.0
    log_growth = log_equity - float(np.log(starting_cash))
    return_bps = _safe_expm1_bps(log_growth)
    ending_cash = (
        float(np.exp(log_equity))
        if log_equity < np.log(np.finfo("float64").max) - 2.0
        else None
    )
    net_series = trade_frame.get("net_bps", pd.Series(dtype=float)).astype(float)
    hold_series = trade_frame.get("holding_minutes", pd.Series(dtype=float)).astype(float)
    gross_series = trade_frame.get("gross_bps", pd.Series(dtype=float)).astype(float)
    summary = {
        "name": "OverWiner 60-minute clairvoyant oracle upper bound",
        "research_only": True,
        "causal_strategy_result": False,
        "deployment_ready": False,
        "operational_decision": "NO_TRADE_UNTIL_CAUSAL_MODEL_IS_TRAINED_AND_VALIDATED",
        "starting_cash": starting_cash,
        "ending_cash": ending_cash,
        "ending_cash_log10": log_equity / np.log(10.0),
        "total_log_return": log_growth,
        "total_return_bps": return_bps,
        "trades": int(len(trade_frame)),
        "wins": int((net_series > 0.0).sum()),
        "losses": int((net_series <= 0.0).sum()),
        "win_rate": float((net_series > 0.0).mean()) if len(net_series) else 0.0,
        "average_net_bps": float(net_series.mean()) if len(net_series) else 0.0,
        "median_net_bps": float(net_series.median()) if len(net_series) else 0.0,
        "average_gross_bps": float(gross_series.mean()) if len(gross_series) else 0.0,
        "average_holding_minutes": float(hold_series.mean()) if len(hold_series) else 0.0,
        "median_holding_minutes": float(hold_series.median()) if len(hold_series) else 0.0,
        "p90_holding_minutes": (
            float(hold_series.quantile(0.90)) if len(hold_series) else 0.0
        ),
        "exposure_fraction": (
            float(hold_series.sum() / max(row_count - 1, 1)) if len(hold_series) else 0.0
        ),
        "fees_bps_total": float(len(trade_frame) * config.round_trip_cost_bps),
        "equal_weight_hold_return_bps": (equal_weight_factor - 1.0) * 10_000.0,
        "maximum_holding_minutes": horizon,
        "round_trip_cost_bps": config.round_trip_cost_bps,
        "warning": (
            "Uses future prices to choose pair and exit. This is a label ceiling, not achievable "
            "or out-of-sample model performance. Candle-only costs omit spread and slippage."
        ),
    }
    return OracleResult(
        summary=summary,
        trades=trade_frame,
        monthly=monthly,
        equity=equity_frame,
        action_pair=action_pair,
        action_holding_minutes=action_holding,
    )
