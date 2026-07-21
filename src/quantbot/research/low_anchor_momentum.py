"""Pure one-minute OHLC research core for the frozen low-anchor profiles.

The module accepts already-loaded arrays and has no archive, network, exchange,
credential, broker, or order dependency.  It models one global capital slot and
returns research evidence only; even a passing historical gate remains
operational ``NO_TRADE``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

PAIR_COUNT: Final[int] = 10
ONE_MINUTE_NS: Final[int] = 60_000_000_000
UTC_DAY_NS: Final[int] = 1_440 * ONE_MINUTE_NS

SIGNAL_LOOKBACK_MINUTES: Final[int] = 120
ANCHOR_LOOKBACK_MINUTES: Final[int] = 60
SIGNAL_THRESHOLD_BPS: Final[float] = 50.0
PENDING_BARS: Final[int] = 30
COMMON_LATEST_RESOLUTION_OFFSET: Final[int] = 209
TAKE_PROFIT_BPS: Final[float] = 40.0
TRAIL_DISTANCE_BPS: Final[float] = 20.0
BASE_ROUND_TRIP_COST_BPS: Final[float] = 21.0
ADDITIONAL_STRESS_BPS: Final[float] = 10.0

BOOTSTRAP_RESAMPLES: Final[int] = 10_000
BOOTSTRAP_SEED: Final[int] = 20_260_782
BOOTSTRAP_CONFIDENCE: Final[float] = 0.998

MINIMUM_COMPLETED_TRADES: Final[int] = 100
MINIMUM_POSITIVE_STRESSED_MONTHS: Final[int] = 12
MAXIMUM_DRAWDOWN_BPS: Final[float] = 1_000.0
MAXIMUM_SYMBOL_TRADE_SHARE: Final[float] = 0.40

FROZEN_DECISION_START_NS: Final[int] = int(
    np.datetime64("2025-04-01T00:00:00", "ns").astype(np.int64)
)
FROZEN_DECISION_STOP_NS: Final[int] = int(
    np.datetime64("2026-07-01T00:00:00", "ns").astype(np.int64)
)
FROZEN_MONTHS: Final[tuple[str, ...]] = (
    "2025-04",
    "2025-05",
    "2025-06",
    "2025-07",
    "2025-08",
    "2025-09",
    "2025-10",
    "2025-11",
    "2025-12",
    "2026-01",
    "2026-02",
    "2026-03",
    "2026-04",
    "2026-05",
    "2026-06",
)
FROZEN_BLOCKS: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    ("apr_aug_2025", FROZEN_MONTHS[0:5]),
    ("sep_2025_jan_2026", FROZEN_MONTHS[5:10]),
    ("feb_jun_2026", FROZEN_MONTHS[10:15]),
)

ProfileName = Literal[
    "primary_above_low_fixed_3h",
    "above_low_dynamic_trail_3h",
    "above_low_fixed_3m",
    "below_low_fixed_3h",
    "above_low_trade_through_3h",
]
ExitMode = Literal["fixed_target", "dynamic_trail"]
AttemptStatus = Literal["filled", "expired"]
FillKind = Literal["open_cross", "limit_touch", "limit_trade_through"]
ExitReason = Literal[
    "fixed_target_open",
    "fixed_target_touch",
    "fixed_target_trade_through",
    "dynamic_trail_gap",
    "dynamic_trail_touch",
    "timeout_3m",
    "timeout_180m",
]

PROFILE_NAMES: Final[tuple[ProfileName, ...]] = (
    "primary_above_low_fixed_3h",
    "above_low_dynamic_trail_3h",
    "above_low_fixed_3m",
    "below_low_fixed_3h",
    "above_low_trade_through_3h",
)
_PROFILE_PARAMETERS: Final[dict[ProfileName, tuple[float, ExitMode, int, float, float]]] = {
    "primary_above_low_fixed_3h": (20.0, "fixed_target", 180, 0.0, 0.0),
    "above_low_dynamic_trail_3h": (20.0, "dynamic_trail", 180, 0.0, 0.0),
    "above_low_fixed_3m": (20.0, "fixed_target", 3, 0.0, 0.0),
    "below_low_fixed_3h": (-20.0, "fixed_target", 180, 0.0, 0.0),
    "above_low_trade_through_3h": (20.0, "fixed_target", 180, 1.0, 1.0),
}

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _readonly_float(values: np.ndarray, *, name: str) -> FloatArray:
    raw = np.asarray(values)
    if raw.dtype.kind != "f":
        raise TypeError(f"{name} must use a floating-point dtype")
    result = np.array(raw, dtype=np.float64, copy=True)
    if not bool(np.isfinite(result).all()):
        raise ValueError(f"{name} must contain only finite values")
    result.setflags(write=False)
    return result


def _readonly_integer(values: np.ndarray, *, name: str) -> IntArray:
    raw = np.asarray(values)
    if raw.dtype.kind not in "iu" or raw.dtype.kind == "b":
        raise TypeError(f"{name} must use an integer dtype")
    result = np.array(raw, dtype=np.int64, copy=True)
    result.setflags(write=False)
    return result


def _profile_name(value: str) -> ProfileName:
    if value not in PROFILE_NAMES:
        raise ValueError(f"profile name must be one of {PROFILE_NAMES}")
    return value


@dataclass(frozen=True)
class LowAnchorConfig:
    signal_lookback_minutes: int = SIGNAL_LOOKBACK_MINUTES
    anchor_lookback_minutes: int = ANCHOR_LOOKBACK_MINUTES
    signal_threshold_bps: float = SIGNAL_THRESHOLD_BPS
    pending_bars: int = PENDING_BARS
    common_latest_resolution_offset: int = COMMON_LATEST_RESOLUTION_OFFSET
    take_profit_bps: float = TAKE_PROFIT_BPS
    trail_distance_bps: float = TRAIL_DISTANCE_BPS
    base_round_trip_cost_bps: float = BASE_ROUND_TRIP_COST_BPS
    additional_stress_bps: float = ADDITIONAL_STRESS_BPS
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES
    bootstrap_seed: int = BOOTSTRAP_SEED
    bootstrap_confidence: float = BOOTSTRAP_CONFIDENCE
    minimum_completed_trades: int = MINIMUM_COMPLETED_TRADES
    minimum_positive_stressed_months: int = MINIMUM_POSITIVE_STRESSED_MONTHS
    maximum_drawdown_bps: float = MAXIMUM_DRAWDOWN_BPS
    maximum_symbol_trade_share: float = MAXIMUM_SYMBOL_TRADE_SHARE

    def __post_init__(self) -> None:
        expected = (
            SIGNAL_LOOKBACK_MINUTES,
            ANCHOR_LOOKBACK_MINUTES,
            SIGNAL_THRESHOLD_BPS,
            PENDING_BARS,
            COMMON_LATEST_RESOLUTION_OFFSET,
            TAKE_PROFIT_BPS,
            TRAIL_DISTANCE_BPS,
            BASE_ROUND_TRIP_COST_BPS,
            ADDITIONAL_STRESS_BPS,
            BOOTSTRAP_RESAMPLES,
            BOOTSTRAP_SEED,
            BOOTSTRAP_CONFIDENCE,
            MINIMUM_COMPLETED_TRADES,
            MINIMUM_POSITIVE_STRESSED_MONTHS,
            MAXIMUM_DRAWDOWN_BPS,
            MAXIMUM_SYMBOL_TRADE_SHARE,
        )
        actual = (
            self.signal_lookback_minutes,
            self.anchor_lookback_minutes,
            self.signal_threshold_bps,
            self.pending_bars,
            self.common_latest_resolution_offset,
            self.take_profit_bps,
            self.trail_distance_bps,
            self.base_round_trip_cost_bps,
            self.additional_stress_bps,
            self.bootstrap_resamples,
            self.bootstrap_seed,
            self.bootstrap_confidence,
            self.minimum_completed_trades,
            self.minimum_positive_stressed_months,
            self.maximum_drawdown_bps,
            self.maximum_symbol_trade_share,
        )
        if actual != expected:
            raise ValueError("low-anchor research configuration is frozen")


@dataclass(frozen=True)
class LowAnchorProfile:
    name: ProfileName
    entry_offset_bps: float
    exit_mode: ExitMode
    maximum_hold_minutes: int
    entry_trade_through_bps: float = 0.0
    exit_trade_through_bps: float = 0.0

    def __post_init__(self) -> None:
        active = _profile_name(self.name)
        expected = _PROFILE_PARAMETERS[active]
        actual = (
            self.entry_offset_bps,
            self.exit_mode,
            self.maximum_hold_minutes,
            self.entry_trade_through_bps,
            self.exit_trade_through_bps,
        )
        if actual != expected:
            raise ValueError(f"profile {active} differs from its frozen definition")


FROZEN_PROFILES: Final[tuple[LowAnchorProfile, ...]] = tuple(
    LowAnchorProfile(name, *parameters) for name, parameters in _PROFILE_PARAMETERS.items()
)


def profile_by_name(name: str) -> LowAnchorProfile:
    active = _profile_name(name)
    return FROZEN_PROFILES[PROFILE_NAMES.index(active)]


@dataclass(frozen=True)
class MarketBars:
    timestamps_ns: IntArray
    opens: FloatArray
    highs: FloatArray
    lows: FloatArray
    closes: FloatArray
    symbols: tuple[str, ...]
    decision_start_ns: int
    decision_stop_ns: int

    def __post_init__(self) -> None:
        timestamps = _readonly_integer(self.timestamps_ns, name="timestamps_ns")
        opens = _readonly_float(self.opens, name="opens")
        highs = _readonly_float(self.highs, name="highs")
        lows = _readonly_float(self.lows, name="lows")
        closes = _readonly_float(self.closes, name="closes")
        rows = len(timestamps)
        if timestamps.shape != (rows,) or rows < SIGNAL_LOOKBACK_MINUTES:
            raise ValueError("timestamps must be a one-dimensional history of at least 120 rows")
        if bool(np.any(timestamps < 0)):
            raise ValueError("timestamps cannot predate the Unix epoch")
        if rows > 1 and not bool(np.all(np.diff(timestamps) == ONE_MINUTE_NS)):
            raise ValueError("timestamps must be a contiguous one-minute grid")
        expected_shape = (rows, PAIR_COUNT)
        if any(values.shape != expected_shape for values in (opens, highs, lows, closes)):
            raise ValueError("OHLC arrays must all have shape [time, 10]")
        if bool(
            np.any(opens <= 0.0)
            or np.any(highs <= 0.0)
            or np.any(lows <= 0.0)
            or np.any(closes <= 0.0)
        ):
            raise ValueError("OHLC values must be strictly positive")
        if bool(
            np.any(highs < opens)
            or np.any(highs < closes)
            or np.any(highs < lows)
            or np.any(lows > opens)
            or np.any(lows > closes)
        ):
            raise ValueError("OHLC high/low invariants are violated")
        symbols = tuple(str(value) for value in self.symbols)
        if (
            len(symbols) != PAIR_COUNT
            or len(set(symbols)) != PAIR_COUNT
            or any(not value or value.strip() != value for value in symbols)
        ):
            raise ValueError("symbols must contain ten unique, non-empty names")
        start = int(self.decision_start_ns)
        stop = int(self.decision_stop_ns)
        if start % ONE_MINUTE_NS != 0 or stop % ONE_MINUTE_NS != 0 or stop <= start:
            raise ValueError("decision bounds must be ordered UTC-minute timestamps")
        start_index = int(np.searchsorted(timestamps, start))
        if start_index >= rows or int(timestamps[start_index]) != start:
            raise ValueError("decision_start_ns must be present in the timestamp grid")
        stop_index = int(np.searchsorted(timestamps, stop))
        if stop_index < rows:
            if int(timestamps[stop_index]) != stop:
                raise ValueError("decision_stop_ns must align to the timestamp grid")
        elif stop != int(timestamps[-1]) + ONE_MINUTE_NS:
            raise ValueError("decision_stop_ns cannot exceed the available grid")
        if start_index < SIGNAL_LOOKBACK_MINUTES - 1:
            raise ValueError("decision start requires 119 completed history rows")
        object.__setattr__(self, "timestamps_ns", timestamps)
        object.__setattr__(self, "opens", opens)
        object.__setattr__(self, "highs", highs)
        object.__setattr__(self, "lows", lows)
        object.__setattr__(self, "closes", closes)
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(self, "decision_start_ns", start)
        object.__setattr__(self, "decision_stop_ns", stop)

    @property
    def decision_start_index(self) -> int:
        return int(np.searchsorted(self.timestamps_ns, self.decision_start_ns))

    @property
    def decision_stop_index(self) -> int:
        return int(np.searchsorted(self.timestamps_ns, self.decision_stop_ns))


@dataclass(frozen=True)
class CausalSignalInputs:
    trailing_2h_return_bps: FloatArray
    trailing_1h_low: FloatArray

    def __post_init__(self) -> None:
        returns = _readonly_float(
            self.trailing_2h_return_bps,
            name="trailing_2h_return_bps",
        )
        lows = _readonly_float(self.trailing_1h_low, name="trailing_1h_low")
        if returns.ndim != 2 or returns.shape[1] != PAIR_COUNT or lows.shape != returns.shape:
            raise ValueError("causal signal arrays must share shape [time, 10]")
        if bool(np.any(lows <= 0.0)):
            raise ValueError("causal trailing lows must be positive")
        object.__setattr__(self, "trailing_2h_return_bps", returns)
        object.__setattr__(self, "trailing_1h_low", lows)


@dataclass(frozen=True)
class EntryAttempt:
    attempt_index: int
    profile_name: ProfileName
    signal_index: int
    signal_time_ns: int
    pair_index: int
    symbol: str
    trailing_2h_return_bps: float
    trailing_1h_low: float
    limit_price: float
    active_start_index: int
    active_start_time_ns: int
    expiry_index: int
    expiry_time_ns: int
    status: AttemptStatus
    fill_index: int | None
    fill_time_ns: int | None
    fill_price: float | None
    fill_kind: FillKind | None


@dataclass(frozen=True)
class LowAnchorTrade:
    attempt_index: int
    profile_name: ProfileName
    pair_index: int
    symbol: str
    signal_index: int
    signal_time_ns: int
    entry_index: int
    entry_time_ns: int
    exit_index: int
    exit_bar_open_time_ns: int
    exit_effective_time_ns: int
    entry_price: float
    target_price: float
    exit_price: float
    exit_reason: ExitReason
    holding_bars: int
    holding_minutes: int
    gross_return_bps: float
    net_return_bps: float
    stressed_net_return_bps: float
    final_trailing_stop: float | None
    base_round_trip_cost_bps: float = BASE_ROUND_TRIP_COST_BPS
    additional_stress_bps: float = ADDITIONAL_STRESS_BPS

    @property
    def exit_time_ns(self) -> int:
        """Compatibility alias for the frozen attribution timestamp."""

        return self.exit_bar_open_time_ns


@dataclass(frozen=True)
class PerformanceSummary:
    trades: int
    wins: int
    win_rate: float
    sum_return_bps: float
    mean_return_bps: float
    median_return_bps: float
    compounded_return_bps: float
    maximum_drawdown_bps: float
    symbol_trade_counts: tuple[int, ...]
    symbol_trade_shares: tuple[float, ...]
    maximum_symbol_trade_share: float


@dataclass(frozen=True)
class PeriodPerformance:
    period_id: str
    months: tuple[str, ...]
    trades: int
    base_sum_return_bps: float
    base_compounded_return_bps: float
    stressed_sum_return_bps: float
    stressed_compounded_return_bps: float
    positive_stressed_compounded_return: bool


@dataclass(frozen=True)
class DailyLogGrowthBootstrap:
    calendar_days: int
    active_exit_days: int
    trades: int
    observed_mean_daily_log_growth: float
    lower_mean_daily_log_growth: float
    bootstrap_standard_error: float
    confidence_level: float = BOOTSTRAP_CONFIDENCE
    resamples: int = BOOTSTRAP_RESAMPLES
    seed: int = BOOTSTRAP_SEED
    weighting: str = "equal_weight_all_utc_calendar_days_including_zero_exit_days"


@dataclass(frozen=True)
class LowAnchorGateDecision:
    passed: bool
    reasons: tuple[str, ...]
    minimum_completed_trades: int = MINIMUM_COMPLETED_TRADES
    minimum_positive_stressed_months: int = MINIMUM_POSITIVE_STRESSED_MONTHS
    maximum_drawdown_bps: float = MAXIMUM_DRAWDOWN_BPS
    maximum_symbol_trade_share: float = MAXIMUM_SYMBOL_TRADE_SHARE
    required_bootstrap_lower_bound_exclusive: float = 0.0


@dataclass(frozen=True)
class ProfileResult:
    profile: LowAnchorProfile
    attempts: tuple[EntryAttempt, ...]
    trades: tuple[LowAnchorTrade, ...]
    attempt_count: int
    filled_attempts: int
    expired_attempts: int
    fill_rate: float
    tail_cutoff_index: int
    tail_cutoff_time_ns: int
    base_performance: PerformanceSummary
    stressed_performance: PerformanceSummary
    monthly_performance: tuple[PeriodPerformance, ...]
    block_performance: tuple[PeriodPerformance, ...]
    stressed_daily_bootstrap: DailyLogGrowthBootstrap
    gate: LowAnchorGateDecision
    research_only: bool = True
    post_hoc_exploratory_only: bool = True
    trade_authorized: bool = False
    operational_action: str = "NO_TRADE"


def prepare_causal_inputs(market: MarketBars) -> CausalSignalInputs:
    rows = len(market.timestamps_ns)
    returns = np.zeros((rows, PAIR_COUNT), dtype=np.float64)
    returns[SIGNAL_LOOKBACK_MINUTES - 1 :] = (
        market.closes[SIGNAL_LOOKBACK_MINUTES - 1 :]
        / market.opens[: -(SIGNAL_LOOKBACK_MINUTES - 1)]
        - 1.0
    ) * 10_000.0
    lows = np.ones((rows, PAIR_COUNT), dtype=np.float64)
    windows = sliding_window_view(
        market.lows,
        window_shape=ANCHOR_LOOKBACK_MINUTES,
        axis=0,
    )
    lows[ANCHOR_LOOKBACK_MINUTES - 1 :] = windows.min(axis=-1)
    return CausalSignalInputs(
        trailing_2h_return_bps=returns,
        trailing_1h_low=lows,
    )


def _entry_fill(
    market: MarketBars,
    pair: int,
    limit_price: float,
    start: int,
    expiry: int,
    trade_through_bps: float,
) -> tuple[int, float, FillKind] | None:
    threshold = limit_price * (1.0 - trade_through_bps / 10_000.0)
    for index in range(start, expiry + 1):
        opening = float(market.opens[index, pair])
        if opening <= limit_price:
            return index, opening, "open_cross"
        if float(market.lows[index, pair]) <= threshold:
            kind: FillKind = "limit_trade_through" if trade_through_bps > 0.0 else "limit_touch"
            return index, limit_price, kind
    return None


def _fixed_exit(
    market: MarketBars,
    profile: LowAnchorProfile,
    pair: int,
    entry_index: int,
    target_price: float,
) -> tuple[int, float, ExitReason, float | None]:
    timeout_index = entry_index + profile.maximum_hold_minutes - 1
    threshold = target_price * (1.0 + profile.exit_trade_through_bps / 10_000.0)
    for index in range(entry_index + 1, timeout_index + 1):
        opening = float(market.opens[index, pair])
        if opening >= target_price:
            return index, target_price, "fixed_target_open", None
        if float(market.highs[index, pair]) >= threshold:
            reason: ExitReason = (
                "fixed_target_trade_through"
                if profile.exit_trade_through_bps > 0.0
                else "fixed_target_touch"
            )
            return index, target_price, reason, None
        if index == timeout_index:
            reason = "timeout_3m" if profile.maximum_hold_minutes == 3 else "timeout_180m"
            return index, float(market.closes[index, pair]), reason, None
    raise RuntimeError("fixed exit failed to resolve inside the frozen timeout")


def _dynamic_exit(
    market: MarketBars,
    profile: LowAnchorProfile,
    pair: int,
    entry_index: int,
    target_price: float,
) -> tuple[int, float, ExitReason, float | None]:
    timeout_index = entry_index + profile.maximum_hold_minutes - 1
    entry_close = float(market.closes[entry_index, pair])
    armed = entry_close >= target_price
    highest_close = entry_close if armed else 0.0
    trailing_stop = (
        max(target_price, highest_close * (1.0 - TRAIL_DISTANCE_BPS / 10_000.0)) if armed else None
    )
    for index in range(entry_index + 1, timeout_index + 1):
        if trailing_stop is not None:
            opening = float(market.opens[index, pair])
            if opening <= trailing_stop:
                return index, opening, "dynamic_trail_gap", trailing_stop
            if float(market.lows[index, pair]) <= trailing_stop:
                return index, trailing_stop, "dynamic_trail_touch", trailing_stop
        if index == timeout_index:
            return (
                index,
                float(market.closes[index, pair]),
                "timeout_180m",
                trailing_stop,
            )
        completed_close = float(market.closes[index, pair])
        if trailing_stop is None:
            if completed_close >= target_price:
                highest_close = completed_close
                trailing_stop = max(
                    target_price,
                    highest_close * (1.0 - TRAIL_DISTANCE_BPS / 10_000.0),
                )
        else:
            highest_close = max(highest_close, completed_close)
            trailing_stop = max(
                trailing_stop,
                target_price,
                highest_close * (1.0 - TRAIL_DISTANCE_BPS / 10_000.0),
            )
    raise RuntimeError("dynamic exit failed to resolve inside the frozen timeout")


def _compounded_return_bps(values: np.ndarray) -> float:
    returns = np.asarray(values, dtype=np.float64)
    if returns.ndim != 1 or not bool(np.isfinite(returns).all()):
        raise ValueError("returns must be a finite one-dimensional array")
    if not len(returns):
        return 0.0
    factors = 1.0 + returns / 10_000.0
    if bool(np.any(factors <= 0.0)):
        raise ValueError("return path implies a non-positive equity factor")
    total_log = float(np.log(factors).sum())
    if total_log >= float(np.log(np.finfo(np.float64).max)):
        raise ValueError("compounded return is non-finite")
    result = float(np.expm1(total_log) * 10_000.0)
    if not np.isfinite(result):
        raise ValueError("compounded return is non-finite")
    return result


def _maximum_drawdown_bps(values: np.ndarray) -> float:
    returns = np.asarray(values, dtype=np.float64)
    if not len(returns):
        return 0.0
    factors = 1.0 + returns / 10_000.0
    if not bool(np.isfinite(factors).all()) or bool(np.any(factors <= 0.0)):
        raise ValueError("return path implies a non-positive equity factor")
    log_equity = np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(np.log(factors))))
    peaks = np.maximum.accumulate(log_equity)
    result = float(np.max(-np.expm1(log_equity - peaks)) * 10_000.0)
    if not np.isfinite(result):
        raise ValueError("maximum drawdown is non-finite")
    return result


def _performance(trades: Sequence[LowAnchorTrade], *, stressed: bool) -> PerformanceSummary:
    values = np.asarray(
        [trade.stressed_net_return_bps if stressed else trade.net_return_bps for trade in trades],
        dtype=np.float64,
    )
    if not len(values):
        return PerformanceSummary(
            trades=0,
            wins=0,
            win_rate=0.0,
            sum_return_bps=0.0,
            mean_return_bps=0.0,
            median_return_bps=0.0,
            compounded_return_bps=0.0,
            maximum_drawdown_bps=0.0,
            symbol_trade_counts=(0,) * PAIR_COUNT,
            symbol_trade_shares=(0.0,) * PAIR_COUNT,
            maximum_symbol_trade_share=0.0,
        )
    pairs = np.asarray([trade.pair_index for trade in trades], dtype=np.int64)
    counts = np.bincount(pairs, minlength=PAIR_COUNT).astype(np.int64, copy=False)
    shares = counts.astype(np.float64) / len(values)
    wins = int(np.sum(values > 0.0))
    return PerformanceSummary(
        trades=len(values),
        wins=wins,
        win_rate=wins / len(values),
        sum_return_bps=float(values.sum()),
        mean_return_bps=float(values.mean()),
        median_return_bps=float(np.median(values)),
        compounded_return_bps=_compounded_return_bps(values),
        maximum_drawdown_bps=_maximum_drawdown_bps(values),
        symbol_trade_counts=tuple(int(value) for value in counts),
        symbol_trade_shares=tuple(float(value) for value in shares),
        maximum_symbol_trade_share=float(shares.max()),
    )


def _month_key(timestamp_ns: int) -> str:
    return str(np.datetime64(timestamp_ns, "ns").astype("datetime64[M]"))


def _calendar_months(start_ns: int, stop_ns: int) -> tuple[str, ...]:
    first = np.datetime64(start_ns, "ns").astype("datetime64[M]")
    final = np.datetime64(stop_ns - 1, "ns").astype("datetime64[M]")
    count = int(final.astype(np.int64) - first.astype(np.int64)) + 1
    return tuple(str(first + index) for index in range(count))


def _period(
    period_id: str,
    months: tuple[str, ...],
    trades: Sequence[LowAnchorTrade],
) -> PeriodPerformance:
    selected = tuple(trade for trade in trades if _month_key(trade.exit_bar_open_time_ns) in months)
    base = np.asarray([trade.net_return_bps for trade in selected], dtype=np.float64)
    stress = np.asarray(
        [trade.stressed_net_return_bps for trade in selected],
        dtype=np.float64,
    )
    stressed_compounded = _compounded_return_bps(stress)
    return PeriodPerformance(
        period_id=period_id,
        months=months,
        trades=len(selected),
        base_sum_return_bps=float(base.sum()),
        base_compounded_return_bps=_compounded_return_bps(base),
        stressed_sum_return_bps=float(stress.sum()),
        stressed_compounded_return_bps=stressed_compounded,
        positive_stressed_compounded_return=stressed_compounded > 0.0,
    )


def daily_log_growth_bootstrap(
    market: MarketBars,
    trades: Sequence[LowAnchorTrade],
    *,
    config: LowAnchorConfig | None = None,
) -> DailyLogGrowthBootstrap:
    active = config or LowAnchorConfig()
    start_day = market.decision_start_ns // UTC_DAY_NS
    final_day = (market.decision_stop_ns - 1) // UTC_DAY_NS
    days = np.arange(start_day, final_day + 1, dtype=np.int64)
    daily_growth = np.zeros(len(days), dtype=np.float64)
    day_lookup = {int(day): index for index, day in enumerate(days)}
    active_days: set[int] = set()
    for trade in trades:
        factor = 1.0 + trade.stressed_net_return_bps / 10_000.0
        if not np.isfinite(factor) or factor <= 0.0:
            raise ValueError("stressed trade implies a non-positive equity factor")
        day = trade.exit_bar_open_time_ns // UTC_DAY_NS
        if day not in day_lookup:
            raise ValueError("trade exit lies outside the decision calendar")
        daily_growth[day_lookup[day]] += float(np.log(factor))
        active_days.add(day)
    generator = np.random.default_rng(active.bootstrap_seed)
    samples = generator.integers(
        0,
        len(days),
        size=(active.bootstrap_resamples, len(days)),
        endpoint=False,
    )
    means = daily_growth[samples].mean(axis=1)
    alpha = 1.0 - active.bootstrap_confidence
    return DailyLogGrowthBootstrap(
        calendar_days=len(days),
        active_exit_days=len(active_days),
        trades=len(trades),
        observed_mean_daily_log_growth=float(daily_growth.mean()),
        lower_mean_daily_log_growth=float(np.quantile(means, alpha, method="lower")),
        bootstrap_standard_error=float(means.std(ddof=1)),
    )


def evaluate_gate(
    market: MarketBars,
    base: PerformanceSummary,
    stressed: PerformanceSummary,
    monthly: Sequence[PeriodPerformance],
    blocks: Sequence[PeriodPerformance],
    bootstrap: DailyLogGrowthBootstrap,
    *,
    config: LowAnchorConfig | None = None,
) -> LowAnchorGateDecision:
    active = config or LowAnchorConfig()
    reasons: list[str] = []
    if (
        market.decision_start_ns != FROZEN_DECISION_START_NS
        or market.decision_stop_ns != FROZEN_DECISION_STOP_NS
    ):
        reasons.append("decision_window_not_frozen_15_months")
    if tuple(row.period_id for row in monthly) != FROZEN_MONTHS:
        reasons.append("monthly_partition_mismatch")
    if tuple((row.period_id, row.months) for row in blocks) != FROZEN_BLOCKS:
        reasons.append("five_month_block_partition_mismatch")
    if base.trades < active.minimum_completed_trades:
        reasons.append("insufficient_completed_trades")
    if base.compounded_return_bps <= 0.0:
        reasons.append("base_compounded_return_not_positive")
    if stressed.compounded_return_bps <= 0.0:
        reasons.append("stressed_compounded_return_not_positive")
    if bootstrap.lower_mean_daily_log_growth <= 0.0:
        reasons.append("stressed_daily_log_bootstrap_lower_bound_not_positive")
    positive_months = sum(row.positive_stressed_compounded_return for row in monthly)
    if positive_months < active.minimum_positive_stressed_months:
        reasons.append("insufficient_positive_stressed_months")
    if any(not row.positive_stressed_compounded_return for row in blocks):
        reasons.append("stressed_five_month_block_not_positive")
    if base.maximum_drawdown_bps > active.maximum_drawdown_bps:
        reasons.append("maximum_drawdown_exceeds_1000bps")
    if base.maximum_symbol_trade_share > active.maximum_symbol_trade_share:
        reasons.append("maximum_symbol_trade_share_exceeds_0p40")
    return LowAnchorGateDecision(passed=not reasons, reasons=tuple(reasons))


def run_profile(
    market: MarketBars,
    profile: LowAnchorProfile | str,
    *,
    causal_inputs: CausalSignalInputs | None = None,
    config: LowAnchorConfig | None = None,
) -> ProfileResult:
    active_config = config or LowAnchorConfig()
    active_profile = profile_by_name(profile) if isinstance(profile, str) else profile
    # Re-run strict profile validation even if a caller forged a dataclass-like object.
    active_profile = LowAnchorProfile(
        active_profile.name,
        active_profile.entry_offset_bps,
        active_profile.exit_mode,
        active_profile.maximum_hold_minutes,
        active_profile.entry_trade_through_bps,
        active_profile.exit_trade_through_bps,
    )
    causal = causal_inputs or prepare_causal_inputs(market)
    expected_shape = (len(market.timestamps_ns), PAIR_COUNT)
    if (
        causal.trailing_2h_return_bps.shape != expected_shape
        or causal.trailing_1h_low.shape != expected_shape
    ):
        raise ValueError("causal signal inputs do not align to market rows")

    attempts: list[EntryAttempt] = []
    trades: list[LowAnchorTrade] = []
    cursor = market.decision_start_index
    stop = market.decision_stop_index
    tail_cutoff = stop - COMMON_LATEST_RESOLUTION_OFFSET
    while cursor < stop:
        if cursor + COMMON_LATEST_RESOLUTION_OFFSET >= stop:
            break
        pair_returns = causal.trailing_2h_return_bps[cursor]
        pair = int(np.argmax(pair_returns))
        signal_return = float(pair_returns[pair])
        if signal_return <= active_config.signal_threshold_bps:
            cursor += 1
            continue
        anchor = float(causal.trailing_1h_low[cursor, pair])
        limit_price = anchor * (1.0 + active_profile.entry_offset_bps / 10_000.0)
        active_start = cursor + 1
        expiry = cursor + active_config.pending_bars
        fill = _entry_fill(
            market,
            pair,
            limit_price,
            active_start,
            expiry,
            active_profile.entry_trade_through_bps,
        )
        attempt_index = len(attempts)
        if fill is None:
            attempts.append(
                EntryAttempt(
                    attempt_index=attempt_index,
                    profile_name=active_profile.name,
                    signal_index=cursor,
                    signal_time_ns=int(market.timestamps_ns[cursor]),
                    pair_index=pair,
                    symbol=market.symbols[pair],
                    trailing_2h_return_bps=signal_return,
                    trailing_1h_low=anchor,
                    limit_price=limit_price,
                    active_start_index=active_start,
                    active_start_time_ns=int(market.timestamps_ns[active_start]),
                    expiry_index=expiry,
                    expiry_time_ns=int(market.timestamps_ns[expiry]),
                    status="expired",
                    fill_index=None,
                    fill_time_ns=None,
                    fill_price=None,
                    fill_kind=None,
                )
            )
            # The expiry close is now completed and may immediately signal.
            cursor = expiry
            continue

        entry_index, entry_price, fill_kind = fill
        attempts.append(
            EntryAttempt(
                attempt_index=attempt_index,
                profile_name=active_profile.name,
                signal_index=cursor,
                signal_time_ns=int(market.timestamps_ns[cursor]),
                pair_index=pair,
                symbol=market.symbols[pair],
                trailing_2h_return_bps=signal_return,
                trailing_1h_low=anchor,
                limit_price=limit_price,
                active_start_index=active_start,
                active_start_time_ns=int(market.timestamps_ns[active_start]),
                expiry_index=expiry,
                expiry_time_ns=int(market.timestamps_ns[expiry]),
                status="filled",
                fill_index=entry_index,
                fill_time_ns=int(market.timestamps_ns[entry_index]),
                fill_price=entry_price,
                fill_kind=fill_kind,
            )
        )
        target_price = entry_price * (1.0 + active_config.take_profit_bps / 10_000.0)
        if active_profile.exit_mode == "fixed_target":
            exit_index, exit_price, exit_reason, final_trail = _fixed_exit(
                market,
                active_profile,
                pair,
                entry_index,
                target_price,
            )
        else:
            exit_index, exit_price, exit_reason, final_trail = _dynamic_exit(
                market,
                active_profile,
                pair,
                entry_index,
                target_price,
            )
        gross = (exit_price / entry_price - 1.0) * 10_000.0
        net = gross - active_config.base_round_trip_cost_bps
        stressed = net - active_config.additional_stress_bps
        if not bool(np.isfinite((gross, net, stressed)).all()):
            raise ValueError("trade economics became non-finite")
        if 1.0 + stressed / 10_000.0 <= 0.0:
            raise ValueError("stressed trade implies a non-positive equity factor")
        trades.append(
            LowAnchorTrade(
                attempt_index=attempt_index,
                profile_name=active_profile.name,
                pair_index=pair,
                symbol=market.symbols[pair],
                signal_index=cursor,
                signal_time_ns=int(market.timestamps_ns[cursor]),
                entry_index=entry_index,
                entry_time_ns=int(market.timestamps_ns[entry_index]),
                exit_index=exit_index,
                exit_bar_open_time_ns=int(market.timestamps_ns[exit_index]),
                exit_effective_time_ns=int(market.timestamps_ns[exit_index])
                + (
                    0
                    if exit_reason in ("fixed_target_open", "dynamic_trail_gap")
                    else ONE_MINUTE_NS
                ),
                entry_price=entry_price,
                target_price=target_price,
                exit_price=exit_price,
                exit_reason=exit_reason,
                holding_bars=exit_index - entry_index + 1,
                holding_minutes=(
                    int(market.timestamps_ns[exit_index])
                    + (
                        0
                        if exit_reason in ("fixed_target_open", "dynamic_trail_gap")
                        else ONE_MINUTE_NS
                    )
                    - int(market.timestamps_ns[entry_index])
                )
                // ONE_MINUTE_NS,
                gross_return_bps=gross,
                net_return_bps=net,
                stressed_net_return_bps=stressed,
                final_trailing_stop=final_trail,
            )
        )
        # The exit bar close may immediately produce the next signal.
        cursor = exit_index

    trade_by_attempt = {trade.attempt_index: trade for trade in trades}
    for previous, current in zip(attempts[:-1], attempts[1:], strict=True):
        previous_free = (
            previous.expiry_index
            if previous.status == "expired"
            else trade_by_attempt[previous.attempt_index].exit_index
        )
        if current.signal_index < previous_free:
            raise RuntimeError("attempts overlap the one global capital slot")
    for trade in trades:
        if trade.exit_index <= trade.entry_index:
            raise RuntimeError("same-bar entry and exit is forbidden")

    base = _performance(trades, stressed=False)
    stressed_performance = _performance(trades, stressed=True)
    months = _calendar_months(market.decision_start_ns, market.decision_stop_ns)
    monthly = tuple(_period(month, (month,), trades) for month in months)
    if months == FROZEN_MONTHS:
        block_specs = FROZEN_BLOCKS
    else:
        generic_blocks = tuple(
            tuple(months[start : start + 5]) for start in range(0, len(months), 5)
        )
        block_specs = tuple(
            (f"{values[0]}_to_{values[-1]}", values) for values in generic_blocks if values
        )
    blocks = tuple(_period(period_id, values, trades) for period_id, values in block_specs)
    bootstrap = daily_log_growth_bootstrap(market, trades, config=active_config)
    gate = evaluate_gate(
        market,
        base,
        stressed_performance,
        monthly,
        blocks,
        bootstrap,
        config=active_config,
    )
    filled = sum(attempt.status == "filled" for attempt in attempts)
    expired = len(attempts) - filled
    cutoff_time = int(market.timestamps_ns[max(market.decision_start_index, tail_cutoff)])
    return ProfileResult(
        profile=active_profile,
        attempts=tuple(attempts),
        trades=tuple(trades),
        attempt_count=len(attempts),
        filled_attempts=filled,
        expired_attempts=expired,
        fill_rate=filled / len(attempts) if attempts else 0.0,
        tail_cutoff_index=tail_cutoff,
        tail_cutoff_time_ns=cutoff_time,
        base_performance=base,
        stressed_performance=stressed_performance,
        monthly_performance=monthly,
        block_performance=blocks,
        stressed_daily_bootstrap=bootstrap,
        gate=gate,
    )


def run_all_profiles(
    market: MarketBars,
    *,
    config: LowAnchorConfig | None = None,
) -> tuple[ProfileResult, ...]:
    active = config or LowAnchorConfig()
    causal = prepare_causal_inputs(market)
    return tuple(
        run_profile(market, profile, causal_inputs=causal, config=active)
        for profile in FROZEN_PROFILES
    )


def terminal_status(results: Sequence[ProfileResult]) -> str:
    normalized = tuple(results)
    if tuple(result.profile.name for result in normalized) != PROFILE_NAMES:
        raise ValueError("terminal status requires all five frozen profiles in order")
    if any(
        result.trade_authorized or result.operational_action != "NO_TRADE" for result in normalized
    ):
        raise ValueError("low-anchor research can never authorize trading")
    if any(result.gate.passed for result in normalized):
        return "EXPLORATORY_LOW_ANCHOR_SIGNAL_REQUIRES_PROSPECTIVE_CONFIRMATION"
    return "NO_SUPPORTED_LOW_ANCHOR_MOMENTUM_PROFILE"


__all__ = [
    "ADDITIONAL_STRESS_BPS",
    "ANCHOR_LOOKBACK_MINUTES",
    "BASE_ROUND_TRIP_COST_BPS",
    "BOOTSTRAP_CONFIDENCE",
    "BOOTSTRAP_RESAMPLES",
    "BOOTSTRAP_SEED",
    "COMMON_LATEST_RESOLUTION_OFFSET",
    "CausalSignalInputs",
    "DailyLogGrowthBootstrap",
    "EntryAttempt",
    "FROZEN_BLOCKS",
    "FROZEN_DECISION_START_NS",
    "FROZEN_DECISION_STOP_NS",
    "FROZEN_MONTHS",
    "FROZEN_PROFILES",
    "LowAnchorConfig",
    "LowAnchorGateDecision",
    "LowAnchorProfile",
    "LowAnchorTrade",
    "MAXIMUM_DRAWDOWN_BPS",
    "MAXIMUM_SYMBOL_TRADE_SHARE",
    "MINIMUM_COMPLETED_TRADES",
    "MINIMUM_POSITIVE_STRESSED_MONTHS",
    "MarketBars",
    "ONE_MINUTE_NS",
    "PAIR_COUNT",
    "PENDING_BARS",
    "PROFILE_NAMES",
    "PeriodPerformance",
    "PerformanceSummary",
    "ProfileName",
    "ProfileResult",
    "SIGNAL_LOOKBACK_MINUTES",
    "SIGNAL_THRESHOLD_BPS",
    "TAKE_PROFIT_BPS",
    "TRAIL_DISTANCE_BPS",
    "UTC_DAY_NS",
    "daily_log_growth_bootstrap",
    "evaluate_gate",
    "prepare_causal_inputs",
    "profile_by_name",
    "run_all_profiles",
    "run_profile",
    "terminal_status",
]
