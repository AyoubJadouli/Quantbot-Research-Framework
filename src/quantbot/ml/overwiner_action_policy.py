from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from quantbot.ml.overwiner_cadence import TimingActionVocabulary

PAIR_COUNT = 10
ACTION_COUNT = 140
ONE_MINUTE_NS = 60_000_000_000
MINUTES_PER_UTC_DAY = 1_440
BASE_ROUND_TRIP_COST_BPS = 21.0
DEFAULT_EXTRA_SAFETY_BPS = 10.0
DEFAULT_COOLDOWN_MINUTES = 5
DEFAULT_MAX_ENTRIES_PER_UTC_DAY = 4

DECEMBER_START_NS = int(np.datetime64("2025-12-01T00:00:00", "ns").astype(np.int64))
JANUARY_START_NS = int(np.datetime64("2026-01-01T00:00:00", "ns").astype(np.int64))
FEBRUARY_START_NS = int(np.datetime64("2026-02-01T00:00:00", "ns").astype(np.int64))


@dataclass(frozen=True)
class CompactActionPredictions:
    """One model-selected pair/action candidate for every completed minute.

    The frame contains forecasts only. Execution validity and future prices are
    deliberately supplied through :class:`ActionExecutionData`, which keeps
    count-only cadence calibration independent of realized returns.
    """

    timestamps: np.ndarray
    pair_indices: np.ndarray
    action_ids: np.ndarray
    raw_lower_quantile_bps: np.ndarray

    def __post_init__(self) -> None:
        timestamps = np.asarray(self.timestamps)
        pairs = np.asarray(self.pair_indices)
        actions = np.asarray(self.action_ids)
        lower = np.asarray(self.raw_lower_quantile_bps)
        rows = len(timestamps)
        if rows < 1 or timestamps.shape != (rows,) or timestamps.dtype != np.dtype("int64"):
            raise ValueError("timestamps must be a non-empty one-dimensional int64 array")
        if rows > 1 and np.any(np.diff(timestamps) != ONE_MINUTE_NS):
            raise ValueError("compact action predictions must be contiguous one-minute rows")
        if bool(np.any(timestamps >= FEBRUARY_START_NS)):
            raise ValueError("February-June predictions are forbidden in this campaign")
        if pairs.shape != (rows,) or pairs.dtype.kind not in "iu":
            raise ValueError("pair_indices must be a one-dimensional integer array")
        if bool(np.any((pairs < 0) | (pairs >= PAIR_COUNT))):
            raise ValueError("pair_indices must be in 0..9")
        if actions.shape != (rows,) or actions.dtype.kind not in "iu":
            raise ValueError("action_ids must be a one-dimensional integer array")
        if bool(np.any((actions < 1) | (actions > ACTION_COUNT))):
            raise ValueError("action_ids must be in 1..140")
        if lower.shape != (rows,) or lower.dtype.kind != "f":
            raise ValueError("raw_lower_quantile_bps must be a one-dimensional float array")
        if not bool(np.isfinite(lower).all()):
            raise ValueError("raw lower quantiles must be finite")


@dataclass(frozen=True)
class ActionExecutionData:
    """Future execution evidence aligned to a compact prediction frame."""

    store_row_indices: np.ndarray
    candidate_valid: np.ndarray
    open_prices: np.ndarray
    close_prices: np.ndarray
    symbols: tuple[str, ...]
    vocabulary: TimingActionVocabulary

    def __post_init__(self) -> None:
        rows = np.asarray(self.store_row_indices)
        valid = np.asarray(self.candidate_valid)
        opens = np.asarray(self.open_prices)
        closes = np.asarray(self.close_prices)
        if rows.ndim != 1 or rows.dtype != np.dtype("int64") or len(rows) < 1:
            raise ValueError("store_row_indices must be a non-empty int64 vector")
        if bool(np.any(rows < 0)) or (len(rows) > 1 and np.any(np.diff(rows) != 1)):
            raise ValueError("store_row_indices must be non-negative contiguous rows")
        if valid.shape != rows.shape or valid.dtype != np.dtype("bool"):
            raise ValueError("candidate_valid must be bool and align to store_row_indices")
        if opens.ndim != 2 or opens.shape[1] != PAIR_COUNT or closes.shape != opens.shape:
            raise ValueError("execution prices must have shape [store_time, 10]")
        if opens.dtype.kind not in "fiu" or closes.dtype.kind not in "fiu":
            raise TypeError("execution prices must use numeric dtypes")
        if len(self.symbols) != PAIR_COUNT or len(set(self.symbols)) != PAIR_COUNT:
            raise ValueError("execution data requires ten unique symbols")
        if (
            len(self.vocabulary.actions) != ACTION_COUNT
            or self.vocabulary.maximum_lookahead_minutes != 68
        ):
            raise ValueError("execution data requires the frozen 140-action vocabulary")
        final_required = int(rows[-1]) + self.vocabulary.maximum_lookahead_minutes
        if final_required >= len(opens):
            raise ValueError("execution prices lack the complete 68-minute lookahead")


@dataclass(frozen=True)
class SelectionCorrection:
    quantile_level: float
    correction_bps: float
    selected_candidate_count: int
    raw_lower_bound_coverage: float
    corrected_lower_bound_coverage: float


@dataclass(frozen=True)
class ActionUtilityCountData:
    """Prediction-only policy inputs; this object cannot contain realized returns."""

    timestamps: np.ndarray
    safe_lcb_bps: np.ndarray
    reservation_minutes: np.ndarray

    def __post_init__(self) -> None:
        timestamps = np.asarray(self.timestamps)
        safe = np.asarray(self.safe_lcb_bps)
        durations = np.asarray(self.reservation_minutes)
        rows = len(timestamps)
        if timestamps.shape != (rows,) or timestamps.dtype != np.dtype("int64") or rows < 1:
            raise ValueError("count timestamps must be a non-empty int64 vector")
        if rows > 1 and np.any(np.diff(timestamps) != ONE_MINUTE_NS):
            raise ValueError("count timestamps must be contiguous one-minute rows")
        if bool(np.any(timestamps >= FEBRUARY_START_NS)):
            raise ValueError("February-June count inputs are forbidden")
        if safe.shape != (rows,) or safe.dtype.kind != "f" or not bool(np.isfinite(safe).all()):
            raise ValueError("safe_lcb_bps must be a finite float vector")
        if durations.shape != (rows,) or durations.dtype.kind not in "iu":
            raise ValueError("reservation_minutes must be an integer vector")
        if bool(np.any(durations < 1)):
            raise ValueError("reservation durations must be positive")

    @property
    def utility_rate_bps_per_minute(self) -> np.ndarray:
        return np.asarray(self.safe_lcb_bps, dtype=np.float64) / np.asarray(
            self.reservation_minutes, dtype=np.float64
        )

    @property
    def calendar_days(self) -> int:
        day = np.asarray(self.timestamps, dtype=np.int64) // (
            MINUTES_PER_UTC_DAY * ONE_MINUTE_NS
        )
        return int(len(np.unique(day)))


@dataclass(frozen=True)
class ActionUtilityCountResult:
    threshold: float
    trades: int
    trades_per_utc_day: float
    active_utc_days: int
    selected_indices: tuple[int, ...]


@dataclass(frozen=True)
class ActionUtilityCadenceCalibration:
    target_trades_per_utc_day: float
    threshold: float
    december_trades: int
    achieved_trades_per_utc_day: float
    absolute_cadence_error: float
    candidate_threshold_count: int
    search_mode: str


@dataclass(frozen=True)
class ActionUtilityTrade:
    signal_index: int
    store_signal_index: int
    signal_time_ns: int
    entry_time_ns: int
    exit_close_time_ns: int
    pair_index: int
    symbol: str
    action_id: int
    entry_delay_minutes: int
    actual_exit_offset_minutes: int
    reservation_minutes: int
    raw_lower_quantile_bps: float
    corrected_lower_bound_bps: float
    safe_lcb_bps: float
    utility_rate_bps_per_minute: float
    realized_net_bps: float
    base_round_trip_cost_bps_already_included: float = BASE_ROUND_TRIP_COST_BPS


@dataclass(frozen=True)
class ActionUtilityStressPerformance:
    extra_round_trip_bps: float
    trades: int
    wins: int
    win_rate: float | None
    sum_net_bps: float
    compounded_return_bps: float
    maximum_drawdown_bps: float


@dataclass(frozen=True)
class ConcentrationRow:
    key: str
    trades: int
    trade_share: float
    wins: int
    sum_net_bps: float


@dataclass(frozen=True)
class ActionUtilityReplayResult:
    threshold: float
    target_trades_per_utc_day: float | None
    calendar_days: int
    trades: tuple[ActionUtilityTrade, ...]
    trade_count: int
    trades_per_utc_day: float
    active_utc_days: int
    active_day_fraction: float
    wins: int
    win_rate: float | None
    sum_net_bps: float
    compounded_return_bps: float
    maximum_drawdown_bps: float
    occupied_exposure_fraction: float
    by_symbol: tuple[ConcentrationRow, ...]
    by_action: tuple[ConcentrationRow, ...]
    contributing_symbol_count: int
    distinct_action_count: int
    maximum_symbol_trade_share: float
    maximum_action_trade_share: float
    selected_lower_bound_coverage: float | None
    nominal_lower_bound_coverage: float
    invalid_execution_abstentions: int
    stresses: tuple[ActionUtilityStressPerformance, ...]


@dataclass(frozen=True)
class ActionUtilityGateDecision:
    passed: bool
    reasons: tuple[str, ...]
    cadence_band: str
    cadence_lower: float
    cadence_upper: float
    active_day_fraction_floor: float


def _correction_bps(correction: SelectionCorrection | float) -> float:
    value = (
        correction.correction_bps
        if isinstance(correction, SelectionCorrection)
        else float(correction)
    )
    if not np.isfinite(value) or value < 0.0:
        raise ValueError("selection correction must be finite and non-negative")
    return value


def _validate_vocabulary(vocabulary: TimingActionVocabulary) -> None:
    if len(vocabulary.actions) != ACTION_COUNT or vocabulary.maximum_lookahead_minutes != 68:
        raise ValueError("policy requires the frozen 140-action, 68-minute vocabulary")


def _action_arrays(
    predictions: CompactActionPredictions,
    vocabulary: TimingActionVocabulary,
) -> tuple[np.ndarray, np.ndarray]:
    _validate_vocabulary(vocabulary)
    delays = np.empty(len(predictions.timestamps), dtype=np.int16)
    exits = np.empty(len(predictions.timestamps), dtype=np.int16)
    for action_id in np.unique(np.asarray(predictions.action_ids, dtype=np.int64)):
        action = vocabulary.action(int(action_id))
        selected = np.asarray(predictions.action_ids) == action_id
        delays[selected] = action.entry_delay_minutes
        exits[selected] = action.actual_exit_offset_minutes
    return delays, exits


def _validate_prediction_lookahead(
    predictions: CompactActionPredictions,
    vocabulary: TimingActionVocabulary,
    *,
    end_exclusive_ns: int,
) -> tuple[np.ndarray, np.ndarray]:
    delays, exits = _action_arrays(predictions, vocabulary)
    # Source timestamps identify candle opens. The selected exit is the close
    # of candle t+offset, one minute after that candle's timestamp.
    exit_close = np.asarray(predictions.timestamps, dtype=np.int64) + (
        exits.astype(np.int64) + 1
    ) * ONE_MINUTE_NS
    if bool(np.any(exit_close > end_exclusive_ns)):
        raise ValueError("selected action would read beyond the permitted period")
    return delays, exits


def _require_december(predictions: CompactActionPredictions) -> None:
    timestamps = np.asarray(predictions.timestamps, dtype=np.int64)
    if bool(np.any(timestamps < DECEMBER_START_NS) or np.any(timestamps >= JANUARY_START_NS)):
        raise ValueError("December calibration requires only December 2025 predictions")


def _candidate_net_returns(
    predictions: CompactActionPredictions,
    execution_data: ActionExecutionData,
    *,
    period_end_ns: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(predictions.timestamps) != len(execution_data.store_row_indices):
        raise ValueError("predictions and execution rows do not align")
    delays, exits = _validate_prediction_lookahead(
        predictions,
        execution_data.vocabulary,
        end_exclusive_ns=period_end_ns,
    )
    stores = np.asarray(execution_data.store_row_indices, dtype=np.int64)
    pairs = np.asarray(predictions.pair_indices, dtype=np.int64)
    entries = stores + delays.astype(np.int64) + 1
    exit_rows = stores + exits.astype(np.int64)
    in_bounds = (
        (entries >= 0)
        & (exit_rows >= 0)
        & (entries < len(execution_data.open_prices))
        & (exit_rows < len(execution_data.close_prices))
    )
    executable = np.asarray(execution_data.candidate_valid, dtype=bool) & in_bounds
    net = np.full(len(stores), np.nan, dtype=np.float64)
    selected = np.flatnonzero(executable)
    if len(selected):
        entry = np.asarray(execution_data.open_prices)[entries[selected], pairs[selected]].astype(
            np.float64, copy=False
        )
        exit_price = np.asarray(execution_data.close_prices)[
            exit_rows[selected], pairs[selected]
        ].astype(np.float64, copy=False)
        valid_price = (
            np.isfinite(entry)
            & np.isfinite(exit_price)
            & (entry > 0.0)
            & (exit_price > 0.0)
        )
        executable[selected[~valid_price]] = False
        usable = selected[valid_price]
        net[usable] = (
            exit_price[valid_price] / entry[valid_price] - 1.0
        ) * 10_000.0 - BASE_ROUND_TRIP_COST_BPS
    return net, executable


def calibrate_selection_correction(
    predictions: CompactActionPredictions,
    execution_data: ActionExecutionData,
    q: float = 0.90,
) -> SelectionCorrection:
    """Fit a one-sided correction to December row-best selected residuals."""

    if not np.isfinite(q) or not 0.0 < q < 1.0:
        raise ValueError("correction quantile must be in (0, 1)")
    _require_december(predictions)
    realized, executable = _candidate_net_returns(
        predictions,
        execution_data,
        period_end_ns=JANUARY_START_NS,
    )
    if not bool(executable.any()):
        raise ValueError("selection correction has no executable December candidates")
    raw = np.asarray(predictions.raw_lower_quantile_bps, dtype=np.float64)[executable]
    actual = realized[executable]
    residual = raw - actual
    correction = max(0.0, float(np.quantile(residual, q, method="higher")))
    corrected = raw - correction
    return SelectionCorrection(
        quantile_level=float(q),
        correction_bps=correction,
        selected_candidate_count=len(actual),
        raw_lower_bound_coverage=float(np.mean(actual >= raw)),
        corrected_lower_bound_coverage=float(np.mean(actual >= corrected)),
    )


def prepare_action_utility_count_data(
    predictions: CompactActionPredictions,
    vocabulary: TimingActionVocabulary,
    correction: SelectionCorrection | float,
    *,
    extra_safety_bps: float = DEFAULT_EXTRA_SAFETY_BPS,
) -> ActionUtilityCountData:
    """Convert forecasts to safe count inputs without accepting any return data."""

    correction_value = _correction_bps(correction)
    if not np.isfinite(extra_safety_bps) or extra_safety_bps < 0.0:
        raise ValueError("extra safety friction must be finite and non-negative")
    _, exits = _validate_prediction_lookahead(
        predictions,
        vocabulary,
        end_exclusive_ns=FEBRUARY_START_NS,
    )
    safe = (
        np.asarray(predictions.raw_lower_quantile_bps, dtype=np.float64)
        - correction_value
        - float(extra_safety_bps)
    )
    return ActionUtilityCountData(
        timestamps=np.array(predictions.timestamps, dtype=np.int64, copy=True),
        safe_lcb_bps=safe,
        reservation_minutes=exits,
    )


def _validate_policy_limits(cooldown_minutes: int, max_entries_per_utc_day: int) -> None:
    if (
        isinstance(cooldown_minutes, bool)
        or not isinstance(cooldown_minutes, (int, np.integer))
        or cooldown_minutes < 0
    ):
        raise ValueError("cooldown_minutes must be a non-negative integer")
    if (
        isinstance(max_entries_per_utc_day, bool)
        or not isinstance(max_entries_per_utc_day, (int, np.integer))
        or max_entries_per_utc_day < 1
    ):
        raise ValueError("max_entries_per_utc_day must be a positive integer")


def replay_action_utility_count(
    data: ActionUtilityCountData,
    threshold: float,
    *,
    cooldown_minutes: int = DEFAULT_COOLDOWN_MINUTES,
    max_entries_per_utc_day: int = DEFAULT_MAX_ENTRIES_PER_UTC_DAY,
) -> ActionUtilityCountResult:
    """Replay only prediction counts, with no execution-price argument."""

    if not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError("utility-rate threshold must be finite and non-negative")
    _validate_policy_limits(cooldown_minutes, max_entries_per_utc_day)
    safe = np.asarray(data.safe_lcb_bps, dtype=np.float64)
    rates = data.utility_rate_bps_per_minute
    durations = np.asarray(data.reservation_minutes, dtype=np.int64)
    timestamps = np.asarray(data.timestamps, dtype=np.int64)
    day_ns = MINUTES_PER_UTC_DAY * ONE_MINUTE_NS
    entries_by_day: dict[int, int] = {}
    selected: list[int] = []
    cursor = 0
    while cursor < len(timestamps):
        day = int(timestamps[cursor] // day_ns)
        day_entries = entries_by_day.get(day, 0)
        eligible = safe[cursor] > 0.0 and rates[cursor] >= threshold
        if not eligible or day_entries >= max_entries_per_utc_day:
            cursor += 1
            continue
        selected.append(cursor)
        entries_by_day[day] = day_entries + 1
        cursor += int(durations[cursor]) + int(cooldown_minutes)
    active_days = len({int(timestamps[index] // day_ns) for index in selected})
    trades = len(selected)
    return ActionUtilityCountResult(
        threshold=float(threshold),
        trades=trades,
        trades_per_utc_day=trades / data.calendar_days,
        active_utc_days=active_days,
        selected_indices=tuple(selected),
    )


def _bounded_threshold_grid(
    data: ActionUtilityCountData,
    maximum_thresholds: int,
) -> tuple[np.ndarray, str]:
    if maximum_thresholds < 3:
        raise ValueError("maximum_thresholds must be at least three")
    safe = np.asarray(data.safe_lcb_bps, dtype=np.float64)
    scores = np.asarray(data.utility_rate_bps_per_minute, dtype=np.float64)[safe > 0.0]
    if not len(scores):
        return np.asarray([1.0, 0.0], dtype=np.float64), "no_cash_positive_candidates"
    unique = np.unique(scores)[::-1]
    above = np.nextafter(float(unique[0]), np.inf)
    if not np.isfinite(above):
        raise ValueError("utility rates are too large to construct a finite threshold")
    full = np.unique(np.concatenate(([above], unique, [0.0])))[::-1]
    if len(full) <= maximum_thresholds:
        return full, "exact_all_unique_heterogeneous_durations"

    # Durations can change which later rows remain reachable, so trade counts
    # need not be monotone in the threshold. Evaluate a deterministic bounded
    # grid exhaustively rather than applying a binary search assumption.
    interior_budget = maximum_thresholds - 2
    chosen = np.unique(
        np.linspace(0, len(unique) - 1, interior_budget, dtype=np.int64)
    )
    bounded = np.unique(np.concatenate(([above], unique[chosen], [0.0])))[::-1]
    if len(bounded) > maximum_thresholds:
        raise RuntimeError("bounded threshold construction exceeded its declared limit")
    return bounded, "bounded_deterministic_heterogeneous_grid"


def calibrate_action_utility_cadences(
    data: ActionUtilityCountData,
    target_trades_per_utc_day: Sequence[float] = (0.75, 1.5, 3.0),
    *,
    maximum_thresholds: int = 4_096,
    cooldown_minutes: int = DEFAULT_COOLDOWN_MINUTES,
    max_entries_per_utc_day: int = DEFAULT_MAX_ENTRIES_PER_UTC_DAY,
) -> tuple[ActionUtilityCadenceCalibration, ...]:
    """Fit December thresholds using prediction counts and durations only."""

    timestamps = np.asarray(data.timestamps, dtype=np.int64)
    if bool(np.any(timestamps < DECEMBER_START_NS) or np.any(timestamps >= JANUARY_START_NS)):
        raise ValueError("cadence thresholds may be calibrated only on December 2025")
    targets = tuple(float(value) for value in target_trades_per_utc_day)
    if not targets or any(not np.isfinite(value) or value <= 0.0 for value in targets):
        raise ValueError("target cadences must be finite and positive")
    _validate_policy_limits(cooldown_minutes, max_entries_per_utc_day)
    thresholds, search_mode = _bounded_threshold_grid(data, maximum_thresholds)
    results = tuple(
        replay_action_utility_count(
            data,
            float(threshold),
            cooldown_minutes=cooldown_minutes,
            max_entries_per_utc_day=max_entries_per_utc_day,
        )
        for threshold in thresholds
    )
    calibrations: list[ActionUtilityCadenceCalibration] = []
    for target in targets:
        selected = min(
            results,
            key=lambda item: (
                abs(item.trades_per_utc_day - target),
                -item.threshold,
                item.trades,
            ),
        )
        calibrations.append(
            ActionUtilityCadenceCalibration(
                target_trades_per_utc_day=target,
                threshold=selected.threshold,
                december_trades=selected.trades,
                achieved_trades_per_utc_day=selected.trades_per_utc_day,
                absolute_cadence_error=abs(selected.trades_per_utc_day - target),
                candidate_threshold_count=len(thresholds),
                search_mode=search_mode,
            )
        )
    return tuple(calibrations)


def _compounded_return_bps(net_bps: np.ndarray) -> float:
    if not len(net_bps):
        return 0.0
    factors = 1.0 + np.asarray(net_bps, dtype=np.float64) / 10_000.0
    if bool(np.any(~np.isfinite(factors) | (factors <= 0.0))):
        raise ValueError("trade return implies a non-positive equity factor")
    growth = float(np.log(factors).sum())
    if growth > np.log(np.finfo(np.float64).max) - 2.0:
        return float("inf")
    return float(np.expm1(growth) * 10_000.0)


def _maximum_drawdown_bps(net_bps: np.ndarray) -> float:
    if not len(net_bps):
        return 0.0
    factors = 1.0 + np.asarray(net_bps, dtype=np.float64) / 10_000.0
    if bool(np.any(~np.isfinite(factors) | (factors <= 0.0))):
        raise ValueError("trade return implies a non-positive equity factor")
    log_equity = np.cumsum(np.log(factors))
    peaks = np.maximum.accumulate(np.concatenate((np.zeros(1), log_equity)))[1:]
    return float(np.max(-np.expm1(log_equity - peaks)) * 10_000.0)


def _stress_performance(
    net_bps: np.ndarray,
    extra_bps: float,
) -> ActionUtilityStressPerformance:
    if not np.isfinite(extra_bps) or extra_bps < 0.0:
        raise ValueError("extra stress must be finite and non-negative")
    stressed = np.asarray(net_bps, dtype=np.float64) - float(extra_bps)
    wins = int(np.sum(stressed > 0.0))
    return ActionUtilityStressPerformance(
        extra_round_trip_bps=float(extra_bps),
        trades=len(stressed),
        wins=wins,
        win_rate=wins / len(stressed) if len(stressed) else None,
        sum_net_bps=float(stressed.sum()),
        compounded_return_bps=_compounded_return_bps(stressed),
        maximum_drawdown_bps=_maximum_drawdown_bps(stressed),
    )


def _concentration(
    trades: Sequence[ActionUtilityTrade],
    keys: Sequence[str],
    key_for_trade: Callable[[ActionUtilityTrade], str],
) -> tuple[ConcentrationRow, ...]:
    total = len(trades)
    rows: list[ConcentrationRow] = []
    for key in keys:
        selected = np.asarray(
            [
                trade.realized_net_bps
                for trade in trades
                if key_for_trade(trade) == key
            ],
            dtype=np.float64,
        )
        if not len(selected):
            continue
        rows.append(
            ConcentrationRow(
                key=key,
                trades=len(selected),
                trade_share=len(selected) / total,
                wins=int(np.sum(selected > 0.0)),
                sum_net_bps=float(selected.sum()),
            )
        )
    return tuple(rows)


def replay_action_utility(
    predictions: CompactActionPredictions,
    execution_data: ActionExecutionData,
    correction: SelectionCorrection | float,
    threshold: float,
    *,
    target_trades_per_utc_day: float | None = None,
    nominal_lower_bound_coverage: float | None = None,
    extra_safety_bps: float = DEFAULT_EXTRA_SAFETY_BPS,
    extra_stress_bps: Sequence[float] = (5.0, 10.0, 20.0),
    cooldown_minutes: int = DEFAULT_COOLDOWN_MINUTES,
    max_entries_per_utc_day: int = DEFAULT_MAX_ENTRIES_PER_UTC_DAY,
) -> ActionUtilityReplayResult:
    """Replay a frozen lower-bound policy with one capital slot."""

    if not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError("utility-rate threshold must be finite and non-negative")
    _validate_policy_limits(cooldown_minutes, max_entries_per_utc_day)
    correction_value = _correction_bps(correction)
    nominal = (
        correction.quantile_level
        if nominal_lower_bound_coverage is None and isinstance(correction, SelectionCorrection)
        else nominal_lower_bound_coverage
    )
    if nominal is None:
        nominal = 0.90
    if not np.isfinite(nominal) or not 0.0 < nominal < 1.0:
        raise ValueError("nominal lower-bound coverage must be in (0, 1)")
    count_data = prepare_action_utility_count_data(
        predictions,
        execution_data.vocabulary,
        correction_value,
        extra_safety_bps=extra_safety_bps,
    )
    realized, executable = _candidate_net_returns(
        predictions,
        execution_data,
        period_end_ns=FEBRUARY_START_NS,
    )
    delays, exits = _action_arrays(predictions, execution_data.vocabulary)
    rates = count_data.utility_rate_bps_per_minute
    safe = np.asarray(count_data.safe_lcb_bps, dtype=np.float64)
    raw = np.asarray(predictions.raw_lower_quantile_bps, dtype=np.float64)
    timestamps = np.asarray(predictions.timestamps, dtype=np.int64)
    stores = np.asarray(execution_data.store_row_indices, dtype=np.int64)
    pairs = np.asarray(predictions.pair_indices, dtype=np.int64)
    action_ids = np.asarray(predictions.action_ids, dtype=np.int64)
    day_ns = MINUTES_PER_UTC_DAY * ONE_MINUTE_NS
    entries_by_day: dict[int, int] = {}
    trades: list[ActionUtilityTrade] = []
    invalid = 0
    cursor = 0
    while cursor < len(timestamps):
        day = int(timestamps[cursor] // day_ns)
        day_entries = entries_by_day.get(day, 0)
        eligible = safe[cursor] > 0.0 and rates[cursor] >= threshold
        if not eligible or day_entries >= max_entries_per_utc_day:
            cursor += 1
            continue
        if not bool(executable[cursor]):
            invalid += 1
            cursor += 1
            continue
        pair = int(pairs[cursor])
        action_id = int(action_ids[cursor])
        delay = int(delays[cursor])
        exit_offset = int(exits[cursor])
        signal_time = int(timestamps[cursor])
        corrected = float(raw[cursor] - correction_value)
        trades.append(
            ActionUtilityTrade(
                signal_index=cursor,
                store_signal_index=int(stores[cursor]),
                signal_time_ns=signal_time,
                entry_time_ns=signal_time + (delay + 1) * ONE_MINUTE_NS,
                exit_close_time_ns=signal_time + (exit_offset + 1) * ONE_MINUTE_NS,
                pair_index=pair,
                symbol=execution_data.symbols[pair],
                action_id=action_id,
                entry_delay_minutes=delay,
                actual_exit_offset_minutes=exit_offset,
                reservation_minutes=exit_offset,
                raw_lower_quantile_bps=float(raw[cursor]),
                corrected_lower_bound_bps=corrected,
                safe_lcb_bps=float(safe[cursor]),
                utility_rate_bps_per_minute=float(rates[cursor]),
                realized_net_bps=float(realized[cursor]),
            )
        )
        entries_by_day[day] = day_entries + 1
        cursor += exit_offset + int(cooldown_minutes)

    for previous, current in zip(trades[:-1], trades[1:], strict=True):
        minimum_next_decision = previous.exit_close_time_ns + cooldown_minutes * ONE_MINUTE_NS
        current_decision = current.signal_time_ns + ONE_MINUTE_NS
        if current_decision < minimum_next_decision:
            raise RuntimeError("action-utility replay violated slot or cooldown ordering")

    net = np.asarray([trade.realized_net_bps for trade in trades], dtype=np.float64)
    corrected_bounds = np.asarray(
        [trade.corrected_lower_bound_bps for trade in trades], dtype=np.float64
    )
    selected_coverage = (
        float(np.mean(net >= corrected_bounds)) if len(trades) else None
    )
    signal_days = {trade.signal_time_ns // day_ns for trade in trades}
    symbol_rows = _concentration(trades, execution_data.symbols, lambda trade: trade.symbol)
    action_rows = _concentration(
        trades,
        tuple(str(action_id) for action_id in sorted({trade.action_id for trade in trades})),
        lambda trade: str(trade.action_id),
    )
    stresses = tuple(float(value) for value in extra_stress_bps)
    if len(set(stresses)) != len(stresses):
        raise ValueError("stress levels must be unique")
    calendar_days = count_data.calendar_days
    return ActionUtilityReplayResult(
        threshold=float(threshold),
        target_trades_per_utc_day=target_trades_per_utc_day,
        calendar_days=calendar_days,
        trades=tuple(trades),
        trade_count=len(trades),
        trades_per_utc_day=len(trades) / calendar_days,
        active_utc_days=len(signal_days),
        active_day_fraction=len(signal_days) / calendar_days,
        wins=int(np.sum(net > 0.0)),
        win_rate=float(np.mean(net > 0.0)) if len(net) else None,
        sum_net_bps=float(net.sum()),
        compounded_return_bps=_compounded_return_bps(net),
        maximum_drawdown_bps=_maximum_drawdown_bps(net),
        occupied_exposure_fraction=float(
            sum(trade.reservation_minutes for trade in trades)
        )
        / (calendar_days * MINUTES_PER_UTC_DAY),
        by_symbol=symbol_rows,
        by_action=action_rows,
        contributing_symbol_count=len(symbol_rows),
        distinct_action_count=len(action_rows),
        maximum_symbol_trade_share=max(
            (row.trade_share for row in symbol_rows), default=0.0
        ),
        maximum_action_trade_share=max(
            (row.trade_share for row in action_rows), default=0.0
        ),
        selected_lower_bound_coverage=selected_coverage,
        nominal_lower_bound_coverage=float(nominal),
        invalid_execution_abstentions=invalid,
        stresses=tuple(_stress_performance(net, value) for value in stresses),
    )


def _cadence_band(target: float) -> tuple[str, float, float, float, bool]:
    if np.isclose(target, 0.75):
        return "daily", 0.5, 1.0, 0.40, False
    if np.isclose(target, 1.5):
        return "moderate", 1.0, 2.0, 0.60, False
    if np.isclose(target, 3.0):
        return "frequent", 2.0, 4.0, 0.75, True
    raise ValueError("gate target must be one of 0.75, 1.5, or 3.0 trades/day")


def evaluate_action_utility_gate(
    result: ActionUtilityReplayResult,
    *,
    candidate_pinball_improved: bool,
    minimum_trades: int = 30,
    minimum_contributing_symbols: int = 4,
    minimum_distinct_actions: int = 3,
    maximum_symbol_trade_share: float = 0.40,
    maximum_action_trade_share: float = 0.40,
    maximum_drawdown_bps: float = 500.0,
    required_extra_stress_bps: float = 10.0,
) -> ActionUtilityGateDecision:
    if result.target_trades_per_utc_day is None:
        raise ValueError("gate evaluation requires a declared target cadence")
    band, lower, upper, active_floor, upper_inclusive = _cadence_band(
        result.target_trades_per_utc_day
    )
    if minimum_trades < 1 or minimum_contributing_symbols < 1 or minimum_distinct_actions < 1:
        raise ValueError("minimum gate counts must be positive")
    if not 0.0 < maximum_symbol_trade_share <= 1.0:
        raise ValueError("maximum symbol share must be in (0, 1]")
    if not 0.0 < maximum_action_trade_share <= 1.0:
        raise ValueError("maximum action share must be in (0, 1]")
    if not np.isfinite(maximum_drawdown_bps) or maximum_drawdown_bps < 0.0:
        raise ValueError("maximum drawdown must be finite and non-negative")
    stress = next(
        (
            item
            for item in result.stresses
            if np.isclose(item.extra_round_trip_bps, required_extra_stress_bps)
        ),
        None,
    )
    if stress is None:
        raise ValueError("required stress result is absent")

    reasons: list[str] = []
    if not candidate_pinball_improved:
        reasons.append("action_surface_pinball_not_improved")
    cadence_high = (
        result.trades_per_utc_day > upper
        if upper_inclusive
        else result.trades_per_utc_day >= upper
    )
    if result.trades_per_utc_day < lower or cadence_high:
        reasons.append("cadence_outside_declared_band")
    if result.active_day_fraction < active_floor:
        reasons.append("active_day_fraction_below_band_floor")
    if result.trade_count < minimum_trades:
        reasons.append("insufficient_trades")
    if result.contributing_symbol_count < minimum_contributing_symbols:
        reasons.append("insufficient_contributing_symbols")
    if result.distinct_action_count < minimum_distinct_actions:
        reasons.append("insufficient_action_diversity")
    if result.maximum_symbol_trade_share > maximum_symbol_trade_share:
        reasons.append("maximum_symbol_share_exceeded")
    if result.maximum_action_trade_share > maximum_action_trade_share:
        reasons.append("maximum_action_share_exceeded")
    if result.maximum_drawdown_bps > maximum_drawdown_bps:
        reasons.append("maximum_drawdown_exceeded")
    if stress.compounded_return_bps <= 0.0:
        reasons.append("non_positive_required_stress_return")
    if result.selected_lower_bound_coverage is None or (
        result.selected_lower_bound_coverage < result.nominal_lower_bound_coverage
    ):
        reasons.append("selected_lower_bound_undercoverage")
    if result.invalid_execution_abstentions:
        reasons.append("invalid_execution_abstentions")
    return ActionUtilityGateDecision(
        passed=not reasons,
        reasons=tuple(reasons),
        cadence_band=band,
        cadence_lower=lower,
        cadence_upper=upper,
        active_day_fraction_floor=active_floor,
    )


__all__ = [
    "ACTION_COUNT",
    "ActionExecutionData",
    "ActionUtilityCadenceCalibration",
    "ActionUtilityCountData",
    "ActionUtilityCountResult",
    "ActionUtilityGateDecision",
    "ActionUtilityReplayResult",
    "ActionUtilityStressPerformance",
    "ActionUtilityTrade",
    "BASE_ROUND_TRIP_COST_BPS",
    "CompactActionPredictions",
    "ConcentrationRow",
    "DEFAULT_COOLDOWN_MINUTES",
    "DEFAULT_EXTRA_SAFETY_BPS",
    "DEFAULT_MAX_ENTRIES_PER_UTC_DAY",
    "DECEMBER_START_NS",
    "FEBRUARY_START_NS",
    "JANUARY_START_NS",
    "ONE_MINUTE_NS",
    "PAIR_COUNT",
    "SelectionCorrection",
    "calibrate_action_utility_cadences",
    "calibrate_selection_correction",
    "evaluate_action_utility_gate",
    "prepare_action_utility_count_data",
    "replay_action_utility",
    "replay_action_utility_count",
]
