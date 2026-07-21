"""Pure causal geometry for the four-hour extrema research experiment.

The module accepts validated one-minute arrays and produces research labels only.
It has no archive, network, exchange, credential, broker, or order dependency.
Future extrema are kept in the target object and never enter causal features.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

SYMBOLS: Final[tuple[str, ...]] = (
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
PAIR_COUNT: Final[int] = len(SYMBOLS)
ONE_MINUTE_NS: Final[int] = 60_000_000_000
LOOKBACK_MINUTES: Final[int] = 240
RANGE_GATE_BPS: Final[float] = 80.0
ENTRY_OFFSETS: Final[tuple[int, int, int]] = (1, 2, 3)
PEAK_START_OFFSET: Final[int] = 3
PEAK_STOP_OFFSET: Final[int] = 237
EXIT_OFFSETS: Final[tuple[int, int, int]] = (1, 2, 3)
MAX_EVENT_SPAN: Final[int] = 240
PURGE_ROWS: Final[int] = 241
BASE_ROUND_TRIP_COST_BPS: Final[float] = 21.0

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
FloatMatrix3 = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]
BoolMatrix3 = tuple[
    tuple[bool, bool, bool],
    tuple[bool, bool, bool],
    tuple[bool, bool, bool],
]


def _readonly_float(values: np.ndarray, *, name: str, finite: bool = True) -> FloatArray:
    raw = np.asarray(values)
    if raw.dtype.kind != "f":
        raise TypeError(f"{name} must use a floating-point dtype")
    result = np.array(raw, dtype=np.float64, copy=True)
    if finite and not bool(np.isfinite(result).all()):
        raise ValueError(f"{name} must contain only finite values")
    result.setflags(write=False)
    return result


def _readonly_int(values: np.ndarray, *, name: str) -> IntArray:
    raw = np.asarray(values)
    if raw.dtype.kind not in "iu" or raw.dtype.kind == "b":
        raise TypeError(f"{name} must use an integer dtype")
    result = np.array(raw, dtype=np.int64, copy=True)
    result.setflags(write=False)
    return result


def _readonly_bool(values: np.ndarray, *, name: str) -> BoolArray:
    raw = np.asarray(values)
    if raw.dtype.kind != "b":
        raise TypeError(f"{name} must use a boolean dtype")
    result = np.array(raw, dtype=np.bool_, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class MinuteBars:
    """Contiguous synchronized one-minute OHLC for the frozen ten-pair universe."""

    timestamps_ns: IntArray
    symbols: tuple[str, ...]
    opens: FloatArray
    highs: FloatArray
    lows: FloatArray
    closes: FloatArray

    def __post_init__(self) -> None:
        timestamps = _readonly_int(self.timestamps_ns, name="timestamps_ns")
        opens = _readonly_float(self.opens, name="opens")
        highs = _readonly_float(self.highs, name="highs")
        lows = _readonly_float(self.lows, name="lows")
        closes = _readonly_float(self.closes, name="closes")
        rows = len(timestamps)
        if timestamps.shape != (rows,) or rows < LOOKBACK_MINUTES:
            raise ValueError("timestamps must contain at least 240 one-minute rows")
        if rows > 1 and not bool(np.all(np.diff(timestamps) == ONE_MINUTE_NS)):
            raise ValueError("timestamps must be a contiguous one-minute grid")
        if bool(np.any(timestamps < 0)):
            raise ValueError("timestamps cannot predate the Unix epoch")
        expected = (rows, PAIR_COUNT)
        if any(values.shape != expected for values in (opens, highs, lows, closes)):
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
            raise ValueError("OHLC envelope invariants are violated")
        symbols = tuple(str(value) for value in self.symbols)
        if symbols != SYMBOLS:
            raise ValueError("symbols must match the frozen ten-pair universe and order")
        object.__setattr__(self, "timestamps_ns", timestamps)
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(self, "opens", opens)
        object.__setattr__(self, "highs", highs)
        object.__setattr__(self, "lows", lows)
        object.__setattr__(self, "closes", closes)


@dataclass(frozen=True)
class CausalExtremaFeatures:
    """Four-hour statistics computed only from completed rows through each timestamp."""

    valid: BoolArray
    trailing_high: FloatArray
    trailing_low: FloatArray
    median_close: FloatArray
    range4_bps: FloatArray
    close_location: FloatArray
    latest_low_index: IntArray
    latest_high_index: IntArray
    minutes_since_low: IntArray
    minutes_since_high: IntArray
    low_age_fraction: FloatArray
    high_age_fraction: FloatArray
    range_gate: BoolArray
    low_event: BoolArray

    def __post_init__(self) -> None:
        valid = _readonly_bool(self.valid, name="valid")
        if valid.ndim != 2 or valid.shape[1] != PAIR_COUNT:
            raise ValueError("feature arrays must have shape [time, 10]")
        shape = valid.shape
        float_names = (
            "trailing_high",
            "trailing_low",
            "median_close",
            "range4_bps",
            "close_location",
            "low_age_fraction",
            "high_age_fraction",
        )
        for name in float_names:
            float_value = _readonly_float(getattr(self, name), name=name, finite=False)
            if float_value.shape != shape:
                raise ValueError("feature arrays must share shape [time, 10]")
            if not bool(np.isfinite(float_value[valid]).all()):
                raise ValueError(f"{name} must be finite where features are valid")
            object.__setattr__(self, name, float_value)
        for name in (
            "latest_low_index",
            "latest_high_index",
            "minutes_since_low",
            "minutes_since_high",
        ):
            int_value = _readonly_int(getattr(self, name), name=name)
            if int_value.shape != shape:
                raise ValueError("feature arrays must share shape [time, 10]")
            object.__setattr__(self, name, int_value)
        for name in ("range_gate", "low_event"):
            bool_value = _readonly_bool(getattr(self, name), name=name)
            if bool_value.shape != shape or bool(np.any(bool_value & ~valid)):
                raise ValueError(f"{name} must be a subset of valid rows")
            object.__setattr__(self, name, bool_value)
        object.__setattr__(self, "valid", valid)


@dataclass(frozen=True)
class ExtremaEvent:
    """One complete target-only low event in stable time/pair order."""

    anchor_index: int
    anchor_time_ns: int
    pair_index: int
    symbol: str
    range4_bps: float
    entry_indices: tuple[int, int, int]
    entry_decision_indices: tuple[int, int, int]
    entry_available: tuple[bool, bool, bool]
    peak_index: int
    peak_time_ns: int
    exit_indices: tuple[int, int, int]
    exit_decision_indices: tuple[int, int, int]
    net21_bps: FloatMatrix3
    joint_acceptable: BoolMatrix3
    entry_acceptable: tuple[bool, bool, bool]
    exit_acceptable: tuple[bool, bool, bool]
    best_entry_net21_bps: tuple[float, float, float]
    no_opportunity: bool


@dataclass(frozen=True)
class ExtremaTargets:
    """Dense deterministic target arrays plus a compact complete-event table."""

    event_mask: BoolArray
    event_valid: BoolArray
    no_opportunity: BoolArray
    entry_indices: IntArray
    entry_available: BoolArray
    peak_indices: IntArray
    exit_indices: IntArray
    net21_bps: FloatArray
    joint_acceptable: BoolArray
    entry_acceptable: BoolArray
    exit_acceptable: BoolArray
    best_entry_net21_bps: FloatArray
    events: tuple[ExtremaEvent, ...]

    def __post_init__(self) -> None:
        event_mask = _readonly_bool(self.event_mask, name="event_mask")
        if event_mask.ndim != 2 or event_mask.shape[1] != PAIR_COUNT:
            raise ValueError("event masks must have shape [time, 10]")
        base = event_mask.shape
        shapes = {
            "event_valid": base,
            "no_opportunity": base,
            "entry_indices": (*base, 3),
            "entry_available": (*base, 3),
            "peak_indices": base,
            "exit_indices": (*base, 3),
            "net21_bps": (*base, 3, 3),
            "joint_acceptable": (*base, 3, 3),
            "entry_acceptable": (*base, 3),
            "exit_acceptable": (*base, 3),
            "best_entry_net21_bps": (*base, 3),
        }
        bool_names = (
            "event_valid",
            "no_opportunity",
            "entry_available",
            "joint_acceptable",
            "entry_acceptable",
            "exit_acceptable",
        )
        for name in bool_names:
            bool_value = _readonly_bool(getattr(self, name), name=name)
            if bool_value.shape != shapes[name]:
                raise ValueError(f"{name} has the wrong shape")
            object.__setattr__(self, name, bool_value)
        for name in ("entry_indices", "peak_indices", "exit_indices"):
            int_value = _readonly_int(getattr(self, name), name=name)
            if int_value.shape != shapes[name]:
                raise ValueError(f"{name} has the wrong shape")
            object.__setattr__(self, name, int_value)
        for name in ("net21_bps", "best_entry_net21_bps"):
            float_value = _readonly_float(getattr(self, name), name=name, finite=False)
            if float_value.shape != shapes[name]:
                raise ValueError(f"{name} has the wrong shape")
            object.__setattr__(self, name, float_value)
        event_valid = self.event_valid
        no_opportunity = self.no_opportunity
        if bool(np.any(event_valid & ~event_mask)):
            raise ValueError("event_valid must be a subset of event_mask")
        if bool(np.any(no_opportunity & ~event_valid)):
            raise ValueError("no_opportunity requires a complete valid event")
        object.__setattr__(self, "event_mask", event_mask)
        object.__setattr__(self, "events", tuple(self.events))


def build_causal_features(bars: MinuteBars) -> CausalExtremaFeatures:
    """Compute the frozen median-normalized four-hour features."""

    rows = len(bars.timestamps_ns)
    shape = (rows, PAIR_COUNT)
    valid = np.zeros(shape, dtype=np.bool_)
    valid[LOOKBACK_MINUTES - 1 :] = True
    trailing_high = np.full(shape, np.nan, dtype=np.float64)
    trailing_low = np.full(shape, np.nan, dtype=np.float64)
    median_close = np.full(shape, np.nan, dtype=np.float64)
    range4_bps = np.full(shape, np.nan, dtype=np.float64)
    close_location = np.full(shape, np.nan, dtype=np.float64)
    latest_low_index = np.full(shape, -1, dtype=np.int64)
    latest_high_index = np.full(shape, -1, dtype=np.int64)
    minutes_since_low = np.full(shape, -1, dtype=np.int64)
    minutes_since_high = np.full(shape, -1, dtype=np.int64)
    low_age_fraction = np.full(shape, np.nan, dtype=np.float64)
    high_age_fraction = np.full(shape, np.nan, dtype=np.float64)

    target = slice(LOOKBACK_MINUTES - 1, None)
    current = np.arange(LOOKBACK_MINUTES - 1, rows, dtype=np.int64)

    def latest_indices(values: FloatArray, *, minimum: bool) -> IntArray:
        result = np.full(rows, -1, dtype=np.int64)
        candidates: deque[int] = deque()
        for index, value in enumerate(values):
            if minimum:
                while candidates and value <= values[candidates[-1]]:
                    candidates.pop()
            else:
                while candidates and value >= values[candidates[-1]]:
                    candidates.pop()
            candidates.append(index)
            expired = index - LOOKBACK_MINUTES
            while candidates and candidates[0] <= expired:
                candidates.popleft()
            if index >= LOOKBACK_MINUTES - 1:
                result[index] = candidates[0]
        return result

    # Rolling median over a 260k x 10 panel is memory-prohibitive with a
    # stride-window materialization. Pandas' bounded rolling kernels plus the
    # O(T) monotone deques keep peak memory proportional to the input panel.
    for pair in range(PAIR_COUNT):
        high_values = (
            pd.Series(bars.highs[:, pair])
            .rolling(LOOKBACK_MINUTES, min_periods=LOOKBACK_MINUTES)
            .max()
            .to_numpy(dtype=np.float64)
        )
        low_values = (
            pd.Series(bars.lows[:, pair])
            .rolling(LOOKBACK_MINUTES, min_periods=LOOKBACK_MINUTES)
            .min()
            .to_numpy(dtype=np.float64)
        )
        median_values = (
            pd.Series(bars.closes[:, pair])
            .rolling(LOOKBACK_MINUTES, min_periods=LOOKBACK_MINUTES)
            .median()
            .to_numpy(dtype=np.float64)
        )
        trailing_high[:, pair] = high_values
        trailing_low[:, pair] = low_values
        median_close[:, pair] = median_values
        range4_bps[:, pair] = 10_000.0 * (high_values - low_values) / median_values
        denominator = high_values - low_values
        np.divide(
            bars.closes[:, pair] - low_values,
            denominator,
            out=close_location[:, pair],
            where=denominator != 0.0,
        )
        flat = valid[:, pair] & (denominator == 0.0)
        close_location[flat, pair] = 0.5
        low_absolute = latest_indices(bars.lows[:, pair], minimum=True)
        high_absolute = latest_indices(bars.highs[:, pair], minimum=False)
        latest_low_index[:, pair] = low_absolute
        latest_high_index[:, pair] = high_absolute
        low_ages = current - low_absolute[target]
        high_ages = current - high_absolute[target]
        minutes_since_low[target, pair] = low_ages
        minutes_since_high[target, pair] = high_ages
        low_age_fraction[target, pair] = low_ages / float(LOOKBACK_MINUTES - 1)
        high_age_fraction[target, pair] = high_ages / float(LOOKBACK_MINUTES - 1)

    # Keep the strict threshold stable when an exact 80-bps decimal range is
    # represented a few floating ulps above 80.
    range_gate = valid & (range4_bps > RANGE_GATE_BPS + 1e-9)
    row_indices = np.arange(rows, dtype=np.int64)[:, None]
    low_event = range_gate & (latest_low_index == row_indices)
    return CausalExtremaFeatures(
        valid=valid,
        trailing_high=trailing_high,
        trailing_low=trailing_low,
        median_close=median_close,
        range4_bps=range4_bps,
        close_location=close_location,
        latest_low_index=latest_low_index,
        latest_high_index=latest_high_index,
        minutes_since_low=minutes_since_low,
        minutes_since_high=minutes_since_high,
        low_age_fraction=low_age_fraction,
        high_age_fraction=high_age_fraction,
        range_gate=range_gate,
        low_event=low_event,
    )


def _float_matrix3(values: FloatArray) -> FloatMatrix3:
    return tuple(tuple(float(value) for value in row) for row in values)  # type: ignore[return-value]


def _bool_matrix3(values: BoolArray) -> BoolMatrix3:
    return tuple(tuple(bool(value) for value in row) for row in values)  # type: ignore[return-value]


def build_extrema_targets(
    bars: MinuteBars,
    features: CausalExtremaFeatures | None = None,
) -> ExtremaTargets:
    """Build target-only three-entry/three-exit geometry at 21 bps.

    A structurally complete event has a numeric matrix even when every cell is
    nonpositive.  Incomplete tails retain NaN/sentinel arrays and are not
    relabeled as ``NO_OPPORTUNITY``.
    """

    causal = build_causal_features(bars) if features is None else features
    rows = len(bars.timestamps_ns)
    base = (rows, PAIR_COUNT)
    if causal.valid.shape != base:
        raise ValueError("features do not match the supplied bars")
    event_mask = np.array(causal.low_event, copy=True)
    event_valid = np.zeros(base, dtype=np.bool_)
    no_opportunity = np.zeros(base, dtype=np.bool_)
    entry_indices = np.full((*base, 3), -1, dtype=np.int64)
    entry_available = np.zeros((*base, 3), dtype=np.bool_)
    peak_indices = np.full(base, -1, dtype=np.int64)
    exit_indices = np.full((*base, 3), -1, dtype=np.int64)
    net21_bps = np.full((*base, 3, 3), np.nan, dtype=np.float64)
    joint_acceptable = np.zeros((*base, 3, 3), dtype=np.bool_)
    entry_acceptable = np.zeros((*base, 3), dtype=np.bool_)
    exit_acceptable = np.zeros((*base, 3), dtype=np.bool_)
    best_entry = np.full((*base, 3), np.nan, dtype=np.float64)
    events: list[ExtremaEvent] = []

    for anchor, pair in np.argwhere(event_mask):
        m = int(anchor)
        pidx = int(pair)
        if m + MAX_EVENT_SPAN >= rows:
            continue
        event_valid[m, pidx] = True
        entries = np.asarray([m + value for value in ENTRY_OFFSETS], dtype=np.int64)
        decisions = entries - 1
        available = np.asarray(
            [
                bool(
                    causal.range_gate[decision, pidx]
                    and causal.latest_low_index[decision, pidx] == m
                )
                for decision in decisions
            ],
            dtype=np.bool_,
        )
        peak_values = bars.highs[m + PEAK_START_OFFSET : m + PEAK_STOP_OFFSET + 1, pidx]
        reverse_offset = int(np.argmax(peak_values[::-1]))
        peak = m + PEAK_STOP_OFFSET - reverse_offset
        exits = np.asarray([peak + value for value in EXIT_OFFSETS], dtype=np.int64)
        entry_prices = bars.opens[entries, pidx]
        exit_prices = bars.opens[exits, pidx]
        one_way_fee = BASE_ROUND_TRIP_COST_BPS / 2.0 / 10_000.0
        matrix = (
            exit_prices[None, :]
            / entry_prices[:, None]
            * (1.0 - one_way_fee) ** 2
            - 1.0
        ) * 10_000.0
        acceptable = (matrix > 0.0) & available[:, None]
        entry_ok = acceptable.any(axis=1)
        exit_ok = acceptable.any(axis=0)
        best = matrix.max(axis=1)
        best[~available] = np.nan
        empty = not bool(acceptable.any())

        entry_indices[m, pidx] = entries
        entry_available[m, pidx] = available
        peak_indices[m, pidx] = peak
        exit_indices[m, pidx] = exits
        net21_bps[m, pidx] = matrix
        joint_acceptable[m, pidx] = acceptable
        entry_acceptable[m, pidx] = entry_ok
        exit_acceptable[m, pidx] = exit_ok
        best_entry[m, pidx] = best
        no_opportunity[m, pidx] = empty
        entry_tuple = tuple(int(value) for value in entries)
        decision_tuple = tuple(int(value) for value in decisions)
        exit_tuple = tuple(int(value) for value in exits)
        exit_decisions = tuple(value - 1 for value in exit_tuple)
        events.append(
            ExtremaEvent(
                anchor_index=m,
                anchor_time_ns=int(bars.timestamps_ns[m]),
                pair_index=pidx,
                symbol=bars.symbols[pidx],
                range4_bps=float(causal.range4_bps[m, pidx]),
                entry_indices=entry_tuple,  # type: ignore[arg-type]
                entry_decision_indices=decision_tuple,  # type: ignore[arg-type]
                entry_available=tuple(bool(value) for value in available),  # type: ignore[arg-type]
                peak_index=peak,
                peak_time_ns=int(bars.timestamps_ns[peak]),
                exit_indices=exit_tuple,  # type: ignore[arg-type]
                exit_decision_indices=exit_decisions,  # type: ignore[arg-type]
                net21_bps=_float_matrix3(matrix),
                joint_acceptable=_bool_matrix3(acceptable),
                entry_acceptable=tuple(bool(value) for value in entry_ok),  # type: ignore[arg-type]
                exit_acceptable=tuple(bool(value) for value in exit_ok),  # type: ignore[arg-type]
                best_entry_net21_bps=tuple(float(value) for value in best),  # type: ignore[arg-type]
                no_opportunity=empty,
            )
        )

    return ExtremaTargets(
        event_mask=event_mask,
        event_valid=event_valid,
        no_opportunity=no_opportunity,
        entry_indices=entry_indices,
        entry_available=entry_available,
        peak_indices=peak_indices,
        exit_indices=exit_indices,
        net21_bps=net21_bps,
        joint_acceptable=joint_acceptable,
        entry_acceptable=entry_acceptable,
        exit_acceptable=exit_acceptable,
        best_entry_net21_bps=best_entry,
        events=tuple(events),
    )


def purged_train_mask(
    row_count: int,
    boundary_index: int,
    *,
    start_index: int = 0,
    purge_rows: int = PURGE_ROWS,
) -> BoolArray:
    """Return anchors whose ``m+240`` timestamp is strictly before a boundary."""

    if row_count <= 0:
        raise ValueError("row_count must be positive")
    if not 0 <= start_index <= boundary_index <= row_count:
        raise ValueError("indices must satisfy 0 <= start <= boundary <= row_count")
    if purge_rows != PURGE_ROWS:
        raise ValueError("the chronological purge is frozen at 241 rows")
    mask = np.zeros(row_count, dtype=np.bool_)
    inclusive_stop = boundary_index - purge_rows
    if inclusive_stop >= start_index:
        mask[start_index : inclusive_stop + 1] = True
    mask.setflags(write=False)
    return mask


__all__ = [
    "BASE_ROUND_TRIP_COST_BPS",
    "CausalExtremaFeatures",
    "ENTRY_OFFSETS",
    "EXIT_OFFSETS",
    "ExtremaEvent",
    "ExtremaTargets",
    "LOOKBACK_MINUTES",
    "MAX_EVENT_SPAN",
    "MinuteBars",
    "PAIR_COUNT",
    "PURGE_ROWS",
    "RANGE_GATE_BPS",
    "SYMBOLS",
    "build_causal_features",
    "build_extrema_targets",
    "purged_train_mask",
]
