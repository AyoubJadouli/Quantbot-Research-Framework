"""Leakage-resistant validation and fixed-horizon backtesting for OverWiner.

This module deliberately consumes only model predictions and the physically separate
``terminal_net_bps`` target.  The target already represents next-open entry, future-close
exit, and the complete 21 bps round-trip fee.  No oracle best-pair or best-exit field is
accepted here.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Literal

import numpy as np

from quantbot.ml.overwiner import ONE_MINUTE_NS, PAIR_COUNT

DEFAULT_HORIZONS_MINUTES = (5, 15, 30, 60)
ROUND_TRIP_COST_BPS = 21.0
PredictionSplit = Literal["validation", "test", "realtime"]
BacktestStatus = Literal["ACTIVE", "NO_TRADE"]


def _as_timestamp_ns(value: int | np.integer | np.datetime64 | datetime) -> int:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError("datetime boundaries must be timezone-aware")
        return int(value.astimezone(UTC).timestamp() * 1_000_000_000)
    if isinstance(value, np.datetime64):
        return int(value.astype("datetime64[ns]").astype(np.int64))
    return int(value)


def _validate_timestamps(timestamps: np.ndarray) -> np.ndarray:
    values = np.asarray(timestamps)
    if values.ndim != 1 or values.dtype != np.dtype("int64"):
        raise ValueError("timestamps must be one-dimensional int64 UTC nanoseconds")
    if len(values) > 1 and bool(np.any(np.diff(values) <= 0)):
        raise ValueError("timestamps must be strictly increasing")
    return values


def _validate_horizons(horizons: Sequence[int]) -> tuple[int, ...]:
    if any(
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        for value in horizons
    ):
        raise ValueError("horizons_minutes must contain integers")
    values = tuple(int(value) for value in horizons)
    if not values or any(value < 1 for value in values):
        raise ValueError("horizons_minutes must contain positive values")
    if tuple(sorted(set(values))) != values:
        raise ValueError("horizons_minutes must be unique and strictly increasing")
    return values


@dataclass(frozen=True)
class PurgedTimeSplit:
    """Chronological train/calibration/test indices with label-horizon purges."""

    train_idx: np.ndarray
    calibration_idx: np.ndarray
    test_idx: np.ndarray
    purged_idx: np.ndarray
    calibration_start_ns: int
    test_start_ns: int
    test_end_ns: int | None
    purge_minutes: int
    label_horizon_minutes: int


def make_purged_time_split(
    timestamps: np.ndarray,
    *,
    calibration_start: int | np.integer | np.datetime64 | datetime,
    test_start: int | np.integer | np.datetime64 | datetime,
    test_end: int | np.integer | np.datetime64 | datetime | None = None,
    label_horizon_minutes: int = 60,
    purge_minutes: int | None = None,
    require_non_empty: bool = True,
) -> PurgedTimeSplit:
    """Create a timestamp-based split whose earlier labels cannot cross a boundary.

    The half-open regions are ``train``, purge, ``calibration``, purge, and ``test``.
    Purging is at least as long as the maximum future label horizon.
    """

    values = _validate_timestamps(timestamps)
    if label_horizon_minutes < 1:
        raise ValueError("label_horizon_minutes must be positive")
    purge = label_horizon_minutes if purge_minutes is None else int(purge_minutes)
    if purge < label_horizon_minutes:
        raise ValueError("purge_minutes must cover the full label horizon")

    calibration_ns = _as_timestamp_ns(calibration_start)
    test_ns = _as_timestamp_ns(test_start)
    end_ns = _as_timestamp_ns(test_end) if test_end is not None else None
    if test_ns <= calibration_ns or (end_ns is not None and end_ns <= test_ns):
        raise ValueError("split boundaries must be strictly chronological")

    purge_ns = purge * ONE_MINUTE_NS
    train_end = calibration_ns - purge_ns
    calibration_end = test_ns - purge_ns
    if calibration_end <= calibration_ns:
        raise ValueError("calibration interval is empty after purging")

    train_idx = np.flatnonzero(values < train_end)
    calibration_idx = np.flatnonzero(
        (values >= calibration_ns) & (values < calibration_end)
    )
    test_mask = values >= test_ns
    if end_ns is not None:
        test_mask &= values < end_ns
    test_idx = np.flatnonzero(test_mask)
    purged_idx = np.flatnonzero(
        ((values >= train_end) & (values < calibration_ns))
        | ((values >= calibration_end) & (values < test_ns))
    )
    if require_non_empty and (
        len(train_idx) == 0 or len(calibration_idx) == 0 or len(test_idx) == 0
    ):
        raise ValueError("train, calibration, and test regions must all be non-empty")
    return PurgedTimeSplit(
        train_idx=train_idx,
        calibration_idx=calibration_idx,
        test_idx=test_idx,
        purged_idx=purged_idx,
        calibration_start_ns=calibration_ns,
        test_start_ns=test_ns,
        test_end_ns=end_ns,
        purge_minutes=purge,
        label_horizon_minutes=label_horizon_minutes,
    )


@dataclass(frozen=True)
class PredictionFrame:
    """Neural-model prediction contract aligned to decision timestamps.

    All four prediction tensors use ``[time, pair, horizon]``.  The conservative
    ``q10_net_bps`` is the conservative pair-ranking value. ``mean_net_bps``,
    ``p_positive``, and ``p_net_ge_30`` provide independently tunable validation gates.
    Return tensors are executable net bps after the same 21 bps round-trip cost as the
    targets. A row is eligible only when all ten pair entries are valid, preserving
    fail-closed cross-pair ranking.
    """

    timestamps: np.ndarray
    symbols: tuple[str, ...]
    horizons_minutes: tuple[int, ...]
    mean_net_bps: np.ndarray
    q10_net_bps: np.ndarray
    p_positive: np.ndarray
    p_net_ge_30: np.ndarray
    data_valid: np.ndarray
    split: PredictionSplit
    model_id: str

    def validate(self) -> None:
        timestamps = _validate_timestamps(self.timestamps)
        horizons = _validate_horizons(self.horizons_minutes)
        if (
            len(self.symbols) != PAIR_COUNT
            or any(not isinstance(symbol, str) for symbol in self.symbols)
            or len(set(self.symbols)) != PAIR_COUNT
        ):
            raise ValueError(f"symbols must contain exactly {PAIR_COUNT} unique names")
        if any(not symbol for symbol in self.symbols):
            raise ValueError("symbol names cannot be empty")
        if self.split not in ("validation", "test", "realtime"):
            raise ValueError("split must be validation, test, or realtime")
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id cannot be empty")

        shape = (len(timestamps), PAIR_COUNT, len(horizons))
        prediction_arrays = {
            "mean_net_bps": np.asarray(self.mean_net_bps),
            "q10_net_bps": np.asarray(self.q10_net_bps),
            "p_positive": np.asarray(self.p_positive),
            "p_net_ge_30": np.asarray(self.p_net_ge_30),
        }
        for name, values in prediction_arrays.items():
            if values.shape != shape:
                raise ValueError(f"{name} must have shape [time, 10, horizon]")
            if not np.issubdtype(values.dtype, np.number):
                raise ValueError(f"{name} must use a numeric dtype")
        valid = np.asarray(self.data_valid)
        if valid.shape != (len(timestamps), PAIR_COUNT) or valid.dtype != np.dtype("bool"):
            raise ValueError("data_valid must be bool with shape [time, 10]")

        finite_required = np.broadcast_to(valid[:, :, None], shape)
        for name in ("mean_net_bps", "q10_net_bps"):
            values = prediction_arrays[name]
            if bool(np.any(finite_required & ~np.isfinite(values))):
                raise ValueError(f"valid {name} entries must be finite")
        for name in ("p_positive", "p_net_ge_30"):
            probability = prediction_arrays[name]
            bad_probability = (
                ~np.isfinite(probability) | (probability < 0.0) | (probability > 1.0)
            )
            if bool(np.any(finite_required & bad_probability)):
                raise ValueError(f"valid {name} entries must be finite and in [0, 1]")
        incoherent = prediction_arrays["p_net_ge_30"] > prediction_arrays["p_positive"]
        if bool(np.any(finite_required & incoherent)):
            raise ValueError("p_net_ge_30 cannot exceed p_positive")


@dataclass(frozen=True)
class PolicyCandidate:
    horizon_minutes: int
    minimum_mean_net_bps: float
    minimum_q10_net_bps: float
    minimum_p_positive: float
    minimum_p_net_ge_30: float

    def validate(self) -> None:
        if (
            isinstance(self.horizon_minutes, (bool, np.bool_))
            or not isinstance(self.horizon_minutes, (int, np.integer))
            or self.horizon_minutes < 1
        ):
            raise ValueError("policy horizon_minutes must be positive")
        for name, value in (
            ("minimum_mean_net_bps", self.minimum_mean_net_bps),
            ("minimum_q10_net_bps", self.minimum_q10_net_bps),
        ):
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
        for name, value in (
            ("minimum_p_positive", self.minimum_p_positive),
            ("minimum_p_net_ge_30", self.minimum_p_net_ge_30),
        ):
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")


def policy_candidate_grid(
    *,
    horizons_minutes: Iterable[int],
    mean_net_thresholds_bps: Iterable[float],
    q10_net_thresholds_bps: Iterable[float],
    p_positive_thresholds: Iterable[float],
    p_net_ge_30_thresholds: Iterable[float],
) -> tuple[PolicyCandidate, ...]:
    horizons = tuple(horizons_minutes)
    mean_thresholds = tuple(mean_net_thresholds_bps)
    q10_thresholds = tuple(q10_net_thresholds_bps)
    positive_thresholds = tuple(p_positive_thresholds)
    thirty_thresholds = tuple(p_net_ge_30_thresholds)
    candidates = tuple(
        PolicyCandidate(
            int(horizon),
            float(mean_threshold),
            float(q10_threshold),
            float(positive_threshold),
            float(thirty_threshold),
        )
        for horizon in horizons
        for mean_threshold in mean_thresholds
        for q10_threshold in q10_thresholds
        for positive_threshold in positive_thresholds
        for thirty_threshold in thirty_thresholds
    )
    if not candidates:
        raise ValueError("candidate grid cannot be empty")
    for candidate in candidates:
        candidate.validate()
    if len(set(candidates)) != len(candidates):
        raise ValueError("candidate grid contains duplicates")
    return candidates


@dataclass(frozen=True)
class CalibrationMetrics:
    count: int
    positive_rate: float | None
    mean_probability: float | None
    brier_score: float | None
    log_loss: float | None
    expected_calibration_error: float | None
    maximum_calibration_error: float | None


def binary_calibration_metrics(
    outcomes: Sequence[bool] | np.ndarray,
    probabilities: Sequence[float] | np.ndarray,
    *,
    bins: int = 10,
) -> CalibrationMetrics:
    """Return proper-score and reliability metrics for binary net-win predictions."""

    actual = np.asarray(outcomes)
    predicted = np.asarray(probabilities, dtype=np.float64)
    if actual.ndim != 1 or predicted.ndim != 1 or actual.shape != predicted.shape:
        raise ValueError("outcomes and probabilities must be aligned one-dimensional arrays")
    if bins < 2:
        raise ValueError("bins must be at least two")
    if len(actual) == 0:
        return CalibrationMetrics(0, None, None, None, None, None, None)
    if not bool(np.all((actual == 0) | (actual == 1))):
        raise ValueError("outcomes must be binary")
    if not bool(np.isfinite(predicted).all()) or bool(
        np.any((predicted < 0.0) | (predicted > 1.0))
    ):
        raise ValueError("probabilities must be finite and in [0, 1]")

    truth = actual.astype(np.float64)
    clipped = np.clip(predicted, 1e-12, 1.0 - 1e-12)
    brier = float(np.mean((predicted - truth) ** 2))
    log_loss = float(-np.mean(truth * np.log(clipped) + (1.0 - truth) * np.log1p(-clipped)))
    # Multiplication by ``bins`` puts probability 1.0 in the final bin.
    bin_index = np.minimum((predicted * bins).astype(np.int64), bins - 1)
    ece = 0.0
    maximum_error = 0.0
    for index in range(bins):
        mask = bin_index == index
        if not bool(mask.any()):
            continue
        error = abs(float(np.mean(truth[mask])) - float(np.mean(predicted[mask])))
        ece += float(np.mean(mask)) * error
        maximum_error = max(maximum_error, error)
    return CalibrationMetrics(
        count=len(actual),
        positive_rate=float(np.mean(truth)),
        mean_probability=float(np.mean(predicted)),
        brier_score=brier,
        log_loss=log_loss,
        expected_calibration_error=ece,
        maximum_calibration_error=maximum_error,
    )


@dataclass(frozen=True)
class BacktestTrade:
    signal_index: int
    signal_time_ns: int
    entry_time_ns: int
    exit_time_ns: int
    symbol_id: int
    symbol: str
    horizon_minutes: int
    predicted_mean_net_bps: float
    predicted_q10_net_bps: float
    predicted_p_positive: float
    predicted_p_net_ge_30: float
    realized_net_bps: float
    round_trip_cost_bps_already_included: float = ROUND_TRIP_COST_BPS


@dataclass(frozen=True)
class PeriodPerformance:
    key: str
    trades: int
    wins: int
    sum_net_bps: float
    compounded_return_bps: float
    trade_share: float
    absolute_net_share: float


@dataclass(frozen=True)
class BacktestResult:
    status: BacktestStatus
    reason: str
    trades: tuple[BacktestTrade, ...]
    total_return_bps: float
    total_log_return: float
    sum_net_bps: float
    win_rate: float
    maximum_drawdown_bps: float
    exposure_fraction: float
    positive_calibration: CalibrationMetrics
    net_ge_30_calibration: CalibrationMetrics
    monthly: tuple[PeriodPerformance, ...]
    by_symbol: tuple[PeriodPerformance, ...]
    maximum_month_trade_share: float
    maximum_symbol_trade_share: float
    considered_rows: int
    invalid_or_abstained_rows: int


@dataclass(frozen=True)
class FrozenPolicy:
    enabled: bool
    candidate: PolicyCandidate | None
    selected_on_model_id: str
    validation_start_ns: int | None
    validation_end_ns: int | None
    candidate_count: int
    reason: str


@dataclass(frozen=True)
class SelectionConstraints:
    minimum_trades: int = 10
    minimum_total_return_bps: float = 0.0
    maximum_drawdown_bps: float | None = None
    maximum_brier_score: float | None = None
    maximum_calibration_error: float | None = None
    maximum_symbol_trade_share: float = 1.0
    maximum_month_trade_share: float = 1.0
    minimum_distinct_months: int = 1

    def validate(self) -> None:
        if self.minimum_trades < 1 or self.minimum_distinct_months < 1:
            raise ValueError("minimum trade/month constraints must be positive")
        if not np.isfinite(self.minimum_total_return_bps):
            raise ValueError("minimum_total_return_bps must be finite")
        for name, value in (
            ("maximum_drawdown_bps", self.maximum_drawdown_bps),
            ("maximum_brier_score", self.maximum_brier_score),
            ("maximum_calibration_error", self.maximum_calibration_error),
        ):
            if value is not None and (not np.isfinite(value) or value < 0.0):
                raise ValueError(f"{name} must be non-negative and finite")
        for name, value in (
            ("maximum_symbol_trade_share", self.maximum_symbol_trade_share),
            ("maximum_month_trade_share", self.maximum_month_trade_share),
        ):
            if not np.isfinite(value) or not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")


@dataclass(frozen=True)
class CandidateEvaluation:
    candidate: PolicyCandidate
    accepted: bool
    rejection_reasons: tuple[str, ...]
    result: BacktestResult


@dataclass(frozen=True)
class ValidationSelection:
    policy: FrozenPolicy
    evaluations: tuple[CandidateEvaluation, ...]


def _safe_compounded_return_bps(net_bps: np.ndarray) -> tuple[float, float]:
    if len(net_bps) == 0:
        return 0.0, 0.0
    factors = 1.0 + net_bps / 10_000.0
    if bool(np.any(~np.isfinite(factors) | (factors <= 0.0))):
        raise ValueError("realized net return implies an invalid non-positive equity factor")
    log_return = float(np.log(factors).sum())
    if log_return > np.log(np.finfo(np.float64).max) - 2.0:
        return float("inf"), log_return
    return float(np.expm1(log_return) * 10_000.0), log_return


def _maximum_drawdown_bps(net_bps: np.ndarray) -> float:
    if len(net_bps) == 0:
        return 0.0
    factors = 1.0 + net_bps / 10_000.0
    log_equity = np.cumsum(np.log(factors))
    peaks = np.maximum.accumulate(np.concatenate((np.zeros(1), log_equity)))[1:]
    drawdowns = -np.expm1(log_equity - peaks)
    return float(np.max(drawdowns) * 10_000.0)


def _month_key(timestamp_ns: int) -> str:
    value = np.datetime64(int(timestamp_ns), "ns")
    return str(value.astype("datetime64[M]"))


def _period_performance(
    trades: Sequence[BacktestTrade], *, by: Literal["month", "symbol"]
) -> tuple[PeriodPerformance, ...]:
    if not trades:
        return ()
    groups: dict[str, list[BacktestTrade]] = {}
    for trade in trades:
        key = _month_key(trade.exit_time_ns) if by == "month" else trade.symbol
        groups.setdefault(key, []).append(trade)
    total_absolute_net = sum(abs(trade.realized_net_bps) for trade in trades)
    rows: list[PeriodPerformance] = []
    for key, group in sorted(groups.items()):
        net = np.asarray([trade.realized_net_bps for trade in group], dtype=np.float64)
        compounded, _ = _safe_compounded_return_bps(net)
        absolute = float(np.abs(net).sum())
        rows.append(
            PeriodPerformance(
                key=key,
                trades=len(group),
                wins=int(np.sum(net > 0.0)),
                sum_net_bps=float(net.sum()),
                compounded_return_bps=compounded,
                trade_share=len(group) / len(trades),
                absolute_net_share=(absolute / total_absolute_net if total_absolute_net else 0.0),
            )
        )
    return tuple(rows)


def _no_trade_result(reason: str, considered_rows: int = 0) -> BacktestResult:
    return BacktestResult(
        status="NO_TRADE",
        reason=reason,
        trades=(),
        total_return_bps=0.0,
        total_log_return=0.0,
        sum_net_bps=0.0,
        win_rate=0.0,
        maximum_drawdown_bps=0.0,
        exposure_fraction=0.0,
        positive_calibration=binary_calibration_metrics([], []),
        net_ge_30_calibration=binary_calibration_metrics([], []),
        monthly=(),
        by_symbol=(),
        maximum_month_trade_share=0.0,
        maximum_symbol_trade_share=0.0,
        considered_rows=considered_rows,
        invalid_or_abstained_rows=considered_rows,
    )


def _validate_realized_targets(
    frame: PredictionFrame,
    terminal_net_bps: np.ndarray,
    realized_horizons_minutes: Sequence[int],
    cost_bps_already_included: float,
) -> tuple[np.ndarray, tuple[int, ...]]:
    if cost_bps_already_included != ROUND_TRIP_COST_BPS:
        raise ValueError(
            f"terminal_net_bps must include exactly {ROUND_TRIP_COST_BPS:g} bps round-trip cost"
        )
    horizons = _validate_horizons(realized_horizons_minutes)
    realized = np.asarray(terminal_net_bps)
    expected_shape = (len(frame.timestamps), PAIR_COUNT, len(horizons))
    if realized.shape != expected_shape:
        raise ValueError("terminal_net_bps must have shape [time, 10, realized_horizon]")
    if not np.issubdtype(realized.dtype, np.number):
        raise ValueError("terminal_net_bps must use a numeric dtype")
    if bool(np.any(np.isinf(realized))):
        raise ValueError("terminal_net_bps cannot contain infinite values")
    return realized, horizons


def _run_candidate_backtest(
    frame: PredictionFrame,
    terminal_net_bps: np.ndarray,
    candidate: PolicyCandidate,
    *,
    realized_horizons_minutes: tuple[int, ...],
    calibration_bins: int,
) -> BacktestResult:
    candidate.validate()
    realized = terminal_net_bps
    realized_horizons = realized_horizons_minutes
    if candidate.horizon_minutes not in frame.horizons_minutes:
        raise ValueError("policy horizon is absent from the prediction frame")
    if candidate.horizon_minutes not in realized_horizons:
        raise ValueError("policy horizon is absent from terminal_net_bps")

    prediction_horizon = frame.horizons_minutes.index(candidate.horizon_minutes)
    realized_horizon = realized_horizons.index(candidate.horizon_minutes)
    timestamps = np.asarray(frame.timestamps)
    mean_net = np.asarray(frame.mean_net_bps)
    q10_net = np.asarray(frame.q10_net_bps)
    p_positive = np.asarray(frame.p_positive)
    p_net_ge_30 = np.asarray(frame.p_net_ge_30)
    validity = np.asarray(frame.data_valid)
    trades: list[BacktestTrade] = []
    considered = 0
    abstained = 0
    cursor = 0
    row_count = len(timestamps)
    horizon = candidate.horizon_minutes

    row_mean = mean_net[:, :, prediction_horizon]
    row_q10 = q10_net[:, :, prediction_horizon]
    row_positive = p_positive[:, :, prediction_horizon]
    row_thirty = p_net_ge_30[:, :, prediction_horizon]
    eligible = (
        (row_mean >= candidate.minimum_mean_net_bps)
        & (row_q10 >= candidate.minimum_q10_net_bps)
        & (row_positive >= candidate.minimum_p_positive)
        & (row_thirty >= candidate.minimum_p_net_ge_30)
    )

    # Build the unbroken-path mask in O(T), once per candidate, instead of slicing
    # each horizon inside the sequential position loop.
    path_valid = np.zeros(row_count, dtype=bool)
    possible_starts = row_count - horizon
    if possible_starts > 0:
        bad_step = np.diff(timestamps) != ONE_MINUTE_NS
        cumulative_bad = np.concatenate(
            (np.zeros(1, dtype=np.int64), np.cumsum(bad_step, dtype=np.int64))
        )
        starts = np.arange(possible_starts, dtype=np.int64)
        path_valid[:possible_starts] = (
            cumulative_bad[starts + horizon] - cumulative_bad[starts] == 0
        )
    eligible &= (validity.all(axis=1) & path_valid)[:, None]

    # Conservative lexicographic pair rank: q10, mean, P(net>0), P(net>=30), then
    # declared symbol order. Ten vector passes avoid a Python loop over every minute.
    best_pair = np.full(row_count, -1, dtype=np.int16)
    best_q10 = np.full(row_count, -np.inf, dtype=np.float64)
    best_mean = np.full(row_count, -np.inf, dtype=np.float64)
    best_positive = np.full(row_count, -np.inf, dtype=np.float64)
    best_thirty = np.full(row_count, -np.inf, dtype=np.float64)
    for pair_index in range(PAIR_COUNT):
        q10_value = row_q10[:, pair_index]
        mean_value = row_mean[:, pair_index]
        positive_value = row_positive[:, pair_index]
        thirty_value = row_thirty[:, pair_index]
        better = eligible[:, pair_index] & (
            (best_pair < 0)
            | (q10_value > best_q10)
            | (
                (q10_value == best_q10)
                & (
                    (mean_value > best_mean)
                    | (
                        (mean_value == best_mean)
                        & (
                            (positive_value > best_positive)
                            | (
                                (positive_value == best_positive)
                                & (thirty_value > best_thirty)
                            )
                        )
                    )
                )
            )
        )
        best_pair[better] = pair_index
        best_q10[better] = q10_value[better]
        best_mean[better] = mean_value[better]
        best_positive[better] = positive_value[better]
        best_thirty[better] = thirty_value[better]

    chosen_realized = np.full(row_count, np.nan, dtype=np.float64)
    chosen_rows = np.flatnonzero(best_pair >= 0)
    if len(chosen_rows):
        chosen_realized[chosen_rows] = realized[
            chosen_rows, best_pair[chosen_rows], realized_horizon
        ]
    executable = (
        (best_pair >= 0)
        & np.isfinite(chosen_realized)
        & (chosen_realized > -10_000.0)
    )

    while cursor < row_count:
        considered += 1
        signal_index = cursor
        if not bool(executable[signal_index]):
            # Missing execution evidence for the predicted winner may never trigger
            # hindsight fallback to the second-ranked pair.
            abstained += 1
            cursor += 1
            continue

        pair = int(best_pair[signal_index])
        realized_net = float(chosen_realized[signal_index])
        trades.append(
            BacktestTrade(
                signal_index=signal_index,
                signal_time_ns=int(timestamps[signal_index]),
                entry_time_ns=int(timestamps[signal_index] + ONE_MINUTE_NS),
                exit_time_ns=int(timestamps[signal_index + horizon]),
                symbol_id=pair,
                symbol=frame.symbols[pair],
                horizon_minutes=horizon,
                predicted_mean_net_bps=float(row_mean[signal_index, pair]),
                predicted_q10_net_bps=float(row_q10[signal_index, pair]),
                predicted_p_positive=float(row_positive[signal_index, pair]),
                predicted_p_net_ge_30=float(row_thirty[signal_index, pair]),
                realized_net_bps=realized_net,
            )
        )
        # The next signal may be formed on the exit close and enters one minute later.
        cursor = signal_index + horizon

    if not trades:
        result = _no_trade_result("no row passed the frozen policy and data gates", considered)
        return replace(result, invalid_or_abstained_rows=abstained)

    # Defensive invariant: a later next-open entry must be strictly after the prior exit.
    for previous, current in zip(trades[:-1], trades[1:], strict=True):
        if current.entry_time_ns <= previous.exit_time_ns:
            raise RuntimeError("backtest produced overlapping positions")
    net = np.asarray([trade.realized_net_bps for trade in trades], dtype=np.float64)
    compounded, log_return = _safe_compounded_return_bps(net)
    positive_calibration = binary_calibration_metrics(
        net > 0.0,
        np.asarray([trade.predicted_p_positive for trade in trades]),
        bins=calibration_bins,
    )
    net_ge_30_calibration = binary_calibration_metrics(
        net >= 30.0,
        np.asarray([trade.predicted_p_net_ge_30 for trade in trades]),
        bins=calibration_bins,
    )
    monthly = _period_performance(trades, by="month")
    by_symbol = _period_performance(trades, by="symbol")
    observed_minutes = (
        max(1, int((timestamps[-1] - timestamps[0]) // ONE_MINUTE_NS))
        if len(timestamps) > 1
        else 1
    )
    return BacktestResult(
        status="ACTIVE",
        reason="at least one causal fixed-horizon trade passed all gates",
        trades=tuple(trades),
        total_return_bps=compounded,
        total_log_return=log_return,
        sum_net_bps=float(net.sum()),
        win_rate=float(np.mean(net > 0.0)),
        maximum_drawdown_bps=_maximum_drawdown_bps(net),
        exposure_fraction=min(1.0, len(trades) * horizon / observed_minutes),
        positive_calibration=positive_calibration,
        net_ge_30_calibration=net_ge_30_calibration,
        monthly=monthly,
        by_symbol=by_symbol,
        maximum_month_trade_share=max(row.trade_share for row in monthly),
        maximum_symbol_trade_share=max(row.trade_share for row in by_symbol),
        considered_rows=considered,
        invalid_or_abstained_rows=abstained,
    )


def _constraint_rejections(
    result: BacktestResult, constraints: SelectionConstraints
) -> tuple[str, ...]:
    reasons: list[str] = []
    if len(result.trades) < constraints.minimum_trades:
        reasons.append("insufficient_trades")
    if result.total_return_bps <= constraints.minimum_total_return_bps:
        reasons.append("non_positive_or_insufficient_return")
    if (
        constraints.maximum_drawdown_bps is not None
        and result.maximum_drawdown_bps > constraints.maximum_drawdown_bps
    ):
        reasons.append("drawdown_limit")
    if (
        constraints.maximum_brier_score is not None
        and (
            result.positive_calibration.brier_score is None
            or result.positive_calibration.brier_score > constraints.maximum_brier_score
        )
    ):
        reasons.append("brier_limit")
    if (
        constraints.maximum_calibration_error is not None
        and (
            result.positive_calibration.expected_calibration_error is None
            or result.positive_calibration.expected_calibration_error
            > constraints.maximum_calibration_error
        )
    ):
        reasons.append("calibration_error_limit")
    if result.maximum_symbol_trade_share > constraints.maximum_symbol_trade_share:
        reasons.append("symbol_concentration_limit")
    if result.maximum_month_trade_share > constraints.maximum_month_trade_share:
        reasons.append("month_concentration_limit")
    if len(result.monthly) < constraints.minimum_distinct_months:
        reasons.append("insufficient_distinct_months")
    return tuple(reasons)


def select_policy_on_validation(
    predictions: PredictionFrame,
    terminal_net_bps: np.ndarray,
    candidates: Sequence[PolicyCandidate],
    *,
    constraints: SelectionConstraints | None = None,
    realized_horizons_minutes: Sequence[int] = DEFAULT_HORIZONS_MINUTES,
    cost_bps_already_included: float = ROUND_TRIP_COST_BPS,
    calibration_bins: int = 10,
) -> ValidationSelection:
    """Tune horizon and thresholds strictly on a frame marked ``validation``.

    If no candidate passes every capital-preservation constraint, the frozen output is
    disabled and therefore always produces ``NO_TRADE``.
    """

    predictions.validate()
    active_constraints = SelectionConstraints() if constraints is None else constraints
    active_constraints.validate()
    if predictions.split != "validation":
        raise ValueError("policy selection is allowed only on a validation prediction frame")
    if not candidates:
        raise ValueError("at least one policy candidate is required")
    if len(set(candidates)) != len(candidates):
        raise ValueError("policy candidates must be unique")
    realized, realized_horizons = _validate_realized_targets(
        predictions,
        terminal_net_bps,
        realized_horizons_minutes,
        cost_bps_already_included,
    )

    evaluations: list[CandidateEvaluation] = []
    for candidate in candidates:
        result = _run_candidate_backtest(
            predictions,
            realized,
            candidate,
            realized_horizons_minutes=realized_horizons,
            calibration_bins=calibration_bins,
        )
        rejections = _constraint_rejections(result, active_constraints)
        evaluations.append(
            CandidateEvaluation(
                candidate=candidate,
                accepted=not rejections,
                rejection_reasons=rejections,
                result=result,
            )
        )

    accepted = [evaluation for evaluation in evaluations if evaluation.accepted]
    start_ns = int(predictions.timestamps[0]) if len(predictions.timestamps) else None
    end_ns = int(predictions.timestamps[-1]) if len(predictions.timestamps) else None
    if not accepted:
        policy = FrozenPolicy(
            enabled=False,
            candidate=None,
            selected_on_model_id=predictions.model_id,
            validation_start_ns=start_ns,
            validation_end_ns=end_ns,
            candidate_count=len(candidates),
            reason="NO_TRADE: no validation candidate passed all constraints",
        )
    else:
        # Compounded log return is stable for very large gains.  Tie-break toward lower
        # drawdown, lower concentration, fewer trades, then the declared grid order.
        order = {candidate: index for index, candidate in enumerate(candidates)}
        best = max(
            accepted,
            key=lambda evaluation: (
                evaluation.result.total_log_return,
                -evaluation.result.maximum_drawdown_bps,
                -evaluation.result.maximum_symbol_trade_share,
                -len(evaluation.result.trades),
                -order[evaluation.candidate],
            ),
        )
        policy = FrozenPolicy(
            enabled=True,
            candidate=best.candidate,
            selected_on_model_id=predictions.model_id,
            validation_start_ns=start_ns,
            validation_end_ns=end_ns,
            candidate_count=len(candidates),
            reason="frozen from validation-only horizon/threshold selection",
        )
    return ValidationSelection(policy=policy, evaluations=tuple(evaluations))


def backtest_fixed_horizon(
    predictions: PredictionFrame,
    terminal_net_bps: np.ndarray,
    policy: FrozenPolicy,
    *,
    realized_horizons_minutes: Sequence[int] = DEFAULT_HORIZONS_MINUTES,
    cost_bps_already_included: float = ROUND_TRIP_COST_BPS,
    calibration_bins: int = 10,
) -> BacktestResult:
    """Apply a validation-frozen policy to a later test frame.

    Exactly one highest-scoring pair or ``NO_TRADE`` is chosen per decision.  Position
    overlap is impossible because the cursor advances to the fixed-horizon exit.  This
    function never subtracts fees: ``terminal_net_bps`` already includes all 21 bps.
    """

    predictions.validate()
    if not policy.enabled or policy.candidate is None:
        return _no_trade_result(policy.reason, len(predictions.timestamps))
    if predictions.model_id != policy.selected_on_model_id:
        return _no_trade_result("NO_TRADE: prediction model does not match frozen policy")
    if predictions.split == "validation":
        return _no_trade_result(
            "NO_TRADE: frozen policy evaluation requires later test/realtime data"
        )
    validated_realized_horizons = _validate_horizons(realized_horizons_minutes)
    required_gap_ns = max(validated_realized_horizons) * ONE_MINUTE_NS
    if (
        policy.validation_end_ns is None
        or len(predictions.timestamps) == 0
        or int(predictions.timestamps[0]) - policy.validation_end_ns <= required_gap_ns
    ):
        return _no_trade_result(
            "NO_TRADE: evaluation does not follow the purged validation horizon"
        )
    realized, realized_horizons = _validate_realized_targets(
        predictions,
        terminal_net_bps,
        validated_realized_horizons,
        cost_bps_already_included,
    )
    return _run_candidate_backtest(
        predictions,
        realized,
        policy.candidate,
        realized_horizons_minutes=realized_horizons,
        calibration_bins=calibration_bins,
    )


__all__ = [
    "DEFAULT_HORIZONS_MINUTES",
    "ROUND_TRIP_COST_BPS",
    "BacktestResult",
    "BacktestStatus",
    "BacktestTrade",
    "CalibrationMetrics",
    "CandidateEvaluation",
    "FrozenPolicy",
    "PeriodPerformance",
    "PolicyCandidate",
    "PredictionFrame",
    "PredictionSplit",
    "PurgedTimeSplit",
    "SelectionConstraints",
    "ValidationSelection",
    "backtest_fixed_horizon",
    "binary_calibration_metrics",
    "make_purged_time_split",
    "policy_candidate_grid",
    "select_policy_on_validation",
]
