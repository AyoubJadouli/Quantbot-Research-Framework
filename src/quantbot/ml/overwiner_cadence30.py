"""Pure forced-30-minute OverWiner policy and economic evaluation.

This module deliberately has no dataset, checkpoint, exchange, broker, or order
dependency.  Callers must supply causal policy inputs and an *eligible-only*
realized net-return cube.  The supplied realized values already include the
frozen 21 bps round-trip cost; this module never subtracts that cost again.

The economic screen is post-hoc research only.  A passing diagnostic still
maps to ``NO_TRADE`` and requires separately predeclared prospective evidence.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

PAIR_COUNT: Final[int] = 10
CANONICAL_ACTION_COUNT: Final[int] = 140
DECISION_CADENCE_MINUTES: Final[int] = 30
MAXIMUM_ELIGIBLE_EXIT_OFFSET_MINUTES: Final[int] = 29
ONE_MINUTE_NS: Final[int] = 60_000_000_000
UTC_DAY_NS: Final[int] = 1_440 * ONE_MINUTE_NS
DECISION_CADENCE_NS: Final[int] = DECISION_CADENCE_MINUTES * ONE_MINUTE_NS
TRADES_PER_COMPLETE_UTC_DAY: Final[int] = 48

INCLUDED_BASE_ROUND_TRIP_COST_BPS: Final[float] = 21.0
ADDITIONAL_STRESS_BPS: Final[float] = 10.0

BOOTSTRAP_RESAMPLES: Final[int] = 10_000
BOOTSTRAP_SEED: Final[int] = 20_260_772
BOOTSTRAP_CONFIDENCE: Final[float] = 0.9916666666666667
MAXIMUM_FOLD_DRAWDOWN_BPS: Final[float] = 1_000.0
MAXIMUM_SYMBOL_TRADE_SHARE: Final[float] = 0.35

EXPECTED_FOLD_SLOTS: Final[dict[str, int]] = {
    "july": 1_488,
    "september": 1_440,
    "november": 1_440,
}
EXPECTED_FOLD_BOUNDS_NS: Final[dict[str, tuple[int, int]]] = {
    "july": (
        int(np.datetime64("2025-07-01T00:00:00", "ns").astype(np.int64)),
        int(np.datetime64("2025-08-01T00:00:00", "ns").astype(np.int64)),
    ),
    "september": (
        int(np.datetime64("2025-09-01T00:00:00", "ns").astype(np.int64)),
        int(np.datetime64("2025-10-01T00:00:00", "ns").astype(np.int64)),
    ),
    "november": (
        int(np.datetime64("2025-11-01T00:00:00", "ns").astype(np.int64)),
        int(np.datetime64("2025-12-01T00:00:00", "ns").astype(np.int64)),
    ),
}
EXPECTED_TOTAL_DAYS: Final[int] = 91
EXPECTED_TOTAL_TRADES: Final[int] = 4_368

PolicyName = Literal[
    "small_gru_argmax",
    "fit_constant_argmax",
    "return15_momentum",
    "return15_reversal",
    "return60_momentum",
    "return60_reversal",
]
POLICY_NAMES: Final[tuple[PolicyName, ...]] = (
    "small_gru_argmax",
    "fit_constant_argmax",
    "return15_momentum",
    "return15_reversal",
    "return60_momentum",
    "return60_reversal",
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _readonly_integer(values: np.ndarray, *, name: str) -> IntArray:
    raw = np.asarray(values)
    if raw.dtype.kind not in "iu" or raw.dtype.kind == "b":
        raise TypeError(f"{name} must use an integer dtype")
    result = np.array(raw, dtype=np.int64, copy=True)
    result.setflags(write=False)
    return result


def _readonly_float(values: np.ndarray, *, name: str) -> FloatArray:
    raw = np.asarray(values)
    if raw.dtype.kind != "f":
        raise TypeError(f"{name} must use a floating-point dtype")
    result = np.array(raw, dtype=np.float64, copy=True)
    if not bool(np.isfinite(result).all()):
        raise ValueError(f"{name} must contain only finite values")
    result.setflags(write=False)
    return result


def _policy_name(value: str) -> PolicyName:
    if value not in POLICY_NAMES:
        raise ValueError(f"policy_name must be one of {POLICY_NAMES}")
    return value


def validate_30minute_lattice(timestamps_ns: np.ndarray) -> tuple[int, ...]:
    """Validate complete UTC days on an exact, UTC-aligned 30-minute lattice.

    The returned integers are the ordered UTC-day IDs.  Partial days, duplicate
    slots, gaps, and off-grid timestamps fail closed.
    """

    timestamps = _readonly_integer(timestamps_ns, name="timestamps_ns")
    if timestamps.ndim != 1 or len(timestamps) == 0:
        raise ValueError("timestamps_ns must be a non-empty one-dimensional array")
    if bool(np.any(timestamps < 0)):
        raise ValueError("timestamps_ns cannot predate the Unix epoch")
    if bool(np.any(timestamps % DECISION_CADENCE_NS != 0)):
        raise ValueError("decision timestamps must align to UTC 30-minute boundaries")
    if len(timestamps) > 1 and not bool(np.all(np.diff(timestamps) == DECISION_CADENCE_NS)):
        raise ValueError("decision timestamps must form an exact 30-minute lattice")
    days, counts = np.unique(timestamps // UTC_DAY_NS, return_counts=True)
    if not bool(np.all(counts == TRADES_PER_COMPLETE_UTC_DAY)):
        raise ValueError("every represented UTC day must contain exactly 48 slots")
    return tuple(int(value) for value in days)


@dataclass(frozen=True)
class Cadence30ActionSpace:
    """Canonical action offsets and the safely derived <=29-minute subset."""

    exit_offset_minutes: IntArray
    eligible_action_indices: IntArray

    @classmethod
    def from_exit_offsets(cls, exit_offset_minutes: np.ndarray) -> Cadence30ActionSpace:
        offsets = _readonly_integer(
            exit_offset_minutes,
            name="exit_offset_minutes",
        )
        if offsets.shape != (CANONICAL_ACTION_COUNT,):
            raise ValueError("exit_offset_minutes must describe exactly 140 actions")
        if bool(np.any(offsets <= 0)):
            raise ValueError("every action exit offset must be positive")
        eligible = np.flatnonzero(offsets <= MAXIMUM_ELIGIBLE_EXIT_OFFSET_MINUTES).astype(
            np.int64, copy=False
        )
        if len(eligible) == 0:
            raise ValueError("the action vocabulary contains no <=29-minute action")
        eligible = np.array(eligible, dtype=np.int64, copy=True)
        eligible.setflags(write=False)
        return cls(exit_offset_minutes=offsets, eligible_action_indices=eligible)

    def __post_init__(self) -> None:
        offsets = _readonly_integer(
            self.exit_offset_minutes,
            name="exit_offset_minutes",
        )
        eligible = _readonly_integer(
            self.eligible_action_indices,
            name="eligible_action_indices",
        )
        if offsets.shape != (CANONICAL_ACTION_COUNT,):
            raise ValueError("exit_offset_minutes must describe exactly 140 actions")
        if bool(np.any(offsets <= 0)):
            raise ValueError("every action exit offset must be positive")
        expected = np.flatnonzero(offsets <= MAXIMUM_ELIGIBLE_EXIT_OFFSET_MINUTES).astype(
            np.int64, copy=False
        )
        if eligible.ndim != 1 or not np.array_equal(eligible, expected):
            raise ValueError("eligible action indices must be exactly those with exit <=29")
        if len(eligible) == 0:
            raise ValueError("the eligible action subset cannot be empty")
        object.__setattr__(self, "exit_offset_minutes", offsets)
        object.__setattr__(self, "eligible_action_indices", eligible)

    @property
    def eligible_count(self) -> int:
        return int(len(self.eligible_action_indices))

    @property
    def eligible_action_ids(self) -> IntArray:
        values = np.asarray(self.eligible_action_indices, dtype=np.int64) + 1
        values.setflags(write=False)
        return values

    @property
    def eligible_exit_offset_minutes(self) -> IntArray:
        values = np.asarray(
            self.exit_offset_minutes[self.eligible_action_indices],
            dtype=np.int64,
        )
        values.setflags(write=False)
        return values


@dataclass(frozen=True)
class Cadence30FoldArrays:
    """Pure supplied arrays for one fold.

    All three-dimensional surfaces are eligible-only and end in ``[10, E]``.
    In particular, ``realized_net_bps`` must not contain ineligible outcomes.
    Its values already include the 21 bps round-trip cost.
    """

    fold_id: str
    timestamps_ns: IntArray
    small_gru_expected_net_bps: FloatArray
    fit_constant_net_bps: FloatArray
    return15: FloatArray
    return60: FloatArray
    realized_net_bps: FloatArray

    def __post_init__(self) -> None:
        if not self.fold_id or self.fold_id.strip() != self.fold_id:
            raise ValueError("fold_id must be a non-empty trimmed string")
        timestamps = _readonly_integer(self.timestamps_ns, name="timestamps_ns")
        validate_30minute_lattice(timestamps)
        slots = len(timestamps)

        small_gru = _readonly_float(
            self.small_gru_expected_net_bps,
            name="small_gru_expected_net_bps",
        )
        realized = _readonly_float(
            self.realized_net_bps,
            name="realized_net_bps",
        )
        if small_gru.ndim != 3 or small_gru.shape[:2] != (slots, PAIR_COUNT):
            raise ValueError("small_gru_expected_net_bps must have shape [slots, 10, E]")
        if small_gru.shape[2] < 1:
            raise ValueError("eligible-only score surfaces cannot have zero actions")
        if realized.shape != small_gru.shape:
            raise ValueError("realized_net_bps must match the eligible-only GRU surface shape")
        if bool(np.any(realized <= -10_000.0)):
            raise ValueError("realized net return implies a non-positive equity factor")

        constant = _readonly_float(
            self.fit_constant_net_bps,
            name="fit_constant_net_bps",
        )
        expected_constant_shape = (PAIR_COUNT, int(small_gru.shape[2]))
        if constant.shape == (slots, *expected_constant_shape):
            first = constant[0]
            if not bool(np.all(constant == first[None, ...])):
                raise ValueError("a fit-only constant surface cannot vary by slot")
            constant = np.array(first, dtype=np.float64, copy=True)
            constant.setflags(write=False)
        elif constant.shape != expected_constant_shape:
            raise ValueError("fit_constant_net_bps must have shape [10, E]")

        return15 = _readonly_float(self.return15, name="return15")
        return60 = _readonly_float(self.return60, name="return60")
        if return15.shape != (slots, PAIR_COUNT):
            raise ValueError("return15 must have shape [slots, 10]")
        if return60.shape != (slots, PAIR_COUNT):
            raise ValueError("return60 must have shape [slots, 10]")

        object.__setattr__(self, "timestamps_ns", timestamps)
        object.__setattr__(self, "small_gru_expected_net_bps", small_gru)
        object.__setattr__(self, "fit_constant_net_bps", constant)
        object.__setattr__(self, "return15", return15)
        object.__setattr__(self, "return60", return60)
        object.__setattr__(self, "realized_net_bps", realized)

    @property
    def slots(self) -> int:
        return int(len(self.timestamps_ns))

    @property
    def eligible_action_count(self) -> int:
        return int(self.small_gru_expected_net_bps.shape[2])


@dataclass(frozen=True)
class Cadence30Selection:
    policy_name: PolicyName
    pair_indices: IntArray
    eligible_action_positions: IntArray
    action_indices: IntArray
    action_ids: IntArray
    exit_offset_minutes: IntArray

    def __post_init__(self) -> None:
        _policy_name(self.policy_name)
        arrays = tuple(
            _readonly_integer(values, name=name)
            for name, values in (
                ("pair_indices", self.pair_indices),
                ("eligible_action_positions", self.eligible_action_positions),
                ("action_indices", self.action_indices),
                ("action_ids", self.action_ids),
                ("exit_offset_minutes", self.exit_offset_minutes),
            )
        )
        lengths = {len(values) for values in arrays if values.ndim == 1}
        if any(values.ndim != 1 for values in arrays) or len(lengths) != 1:
            raise ValueError("selection arrays must be aligned one-dimensional arrays")
        pair, eligible, action, action_id, exits = arrays
        if bool(np.any((pair < 0) | (pair >= PAIR_COUNT))):
            raise ValueError("selected pair index is outside 0..9")
        if bool(np.any(eligible < 0)):
            raise ValueError("eligible action position cannot be negative")
        if bool(np.any((action < 0) | (action >= CANONICAL_ACTION_COUNT))):
            raise ValueError("selected action index is outside 0..139")
        if not np.array_equal(action_id, action + 1):
            raise ValueError("selected action IDs must equal zero-based indices plus one")
        if bool(np.any((exits <= 0) | (exits > MAXIMUM_ELIGIBLE_EXIT_OFFSET_MINUTES))):
            raise ValueError("every selected action must exit within its 30-minute slot")
        for field, values in zip(
            (
                "pair_indices",
                "eligible_action_positions",
                "action_indices",
                "action_ids",
                "exit_offset_minutes",
            ),
            arrays,
            strict=True,
        ):
            object.__setattr__(self, field, values)


@dataclass(frozen=True)
class Cadence30Trade:
    fold_id: str
    policy_name: PolicyName
    decision_time_ns: int
    exit_time_ns: int
    pair_index: int
    eligible_action_position: int
    action_index: int
    action_id: int
    exit_offset_minutes: int
    realized_net_bps: float
    stressed_net_bps: float
    base_round_trip_cost_bps_already_included: float = INCLUDED_BASE_ROUND_TRIP_COST_BPS


@dataclass(frozen=True)
class Cadence30Performance:
    trades: int
    utc_days: int
    minimum_trades_per_utc_day: int
    maximum_trades_per_utc_day: int
    wins: int
    win_rate: float
    sum_net_bps: float
    mean_net_bps: float
    median_net_bps: float
    compounded_return_bps: float
    maximum_drawdown_bps: float
    symbol_trade_counts: tuple[int, ...]
    symbol_trade_shares: tuple[float, ...]
    maximum_symbol_trade_share: float


@dataclass(frozen=True)
class Cadence30Bootstrap:
    utc_days: int
    observations: int
    observed_mean_bps: float
    lower_mean_bps: float
    bootstrap_standard_error_bps: float
    confidence_level: float = BOOTSTRAP_CONFIDENCE
    resamples: int = BOOTSTRAP_RESAMPLES
    seed: int = BOOTSTRAP_SEED
    weighting: str = "equal_weight_per_utc_day"


@dataclass(frozen=True)
class Cadence30FoldResult:
    fold_id: str
    policy_name: PolicyName
    trades: tuple[Cadence30Trade, ...]
    base_performance: Cadence30Performance
    stressed_performance: Cadence30Performance
    complete_30minute_cadence: bool
    non_overlapping: bool


@dataclass(frozen=True)
class Cadence30GateDecision:
    passed: bool
    reasons: tuple[str, ...]
    required_total_trades: int = EXPECTED_TOTAL_TRADES
    required_total_utc_days: int = EXPECTED_TOTAL_DAYS
    required_trades_per_utc_day: int = TRADES_PER_COMPLETE_UTC_DAY
    required_stress_bps: float = ADDITIONAL_STRESS_BPS
    required_bootstrap_lower_mean_bps_exclusive: float = 0.0
    maximum_fold_drawdown_bps: float = MAXIMUM_FOLD_DRAWDOWN_BPS
    maximum_symbol_trade_share: float = MAXIMUM_SYMBOL_TRADE_SHARE


@dataclass(frozen=True)
class Cadence30PolicyResult:
    policy_name: PolicyName
    folds: tuple[Cadence30FoldResult, ...]
    pooled_base_performance: Cadence30Performance
    pooled_stressed_performance: Cadence30Performance
    stressed_daily_bootstrap: Cadence30Bootstrap
    gate: Cadence30GateDecision
    research_only: bool = True
    trade_authorized: bool = False
    operational_action: str = "NO_TRADE"


@dataclass(frozen=True)
class Cadence30OracleSummary:
    """Interpretation-only hindsight ceiling; never a policy or gate candidate."""

    fold_id: str
    slots: int
    best_pair_indices: IntArray
    best_eligible_action_positions: IntArray
    best_action_indices: IntArray
    best_action_ids: IntArray
    best_realized_net_bps: FloatArray
    positive_net21_slots: int
    fraction_any_positive_net21: float
    mean_best_realized_net_bps: float
    median_best_realized_net_bps: float

    def __post_init__(self) -> None:
        if not self.fold_id or self.fold_id.strip() != self.fold_id:
            raise ValueError("oracle fold_id must be a non-empty trimmed string")
        pairs = _readonly_integer(self.best_pair_indices, name="best_pair_indices")
        positions = _readonly_integer(
            self.best_eligible_action_positions,
            name="best_eligible_action_positions",
        )
        action_indices = _readonly_integer(
            self.best_action_indices,
            name="best_action_indices",
        )
        action_ids = _readonly_integer(self.best_action_ids, name="best_action_ids")
        best = _readonly_float(
            self.best_realized_net_bps,
            name="best_realized_net_bps",
        )
        arrays = (pairs, positions, action_indices, action_ids, best)
        if self.slots < 1 or any(values.shape != (self.slots,) for values in arrays):
            raise ValueError("oracle arrays must align to its slot count")
        if bool(np.any((pairs < 0) | (pairs >= PAIR_COUNT))):
            raise ValueError("oracle pair index is outside 0..9")
        if bool(np.any(positions < 0)):
            raise ValueError("oracle eligible action position cannot be negative")
        if not np.array_equal(action_ids, action_indices + 1):
            raise ValueError("oracle action IDs must equal zero-based indices plus one")
        expected_positive = int(np.sum(best > 0.0))
        if self.positive_net21_slots != expected_positive:
            raise ValueError("oracle positive-slot count does not match its net-21 values")
        if not np.isclose(
            self.fraction_any_positive_net21,
            expected_positive / self.slots,
        ):
            raise ValueError("oracle positive-slot fraction is inconsistent")
        if not np.isclose(self.mean_best_realized_net_bps, best.mean()):
            raise ValueError("oracle mean is inconsistent")
        if not np.isclose(self.median_best_realized_net_bps, np.median(best)):
            raise ValueError("oracle median is inconsistent")
        for field, values in zip(
            (
                "best_pair_indices",
                "best_eligible_action_positions",
                "best_action_indices",
                "best_action_ids",
                "best_realized_net_bps",
            ),
            arrays,
            strict=True,
        ):
            object.__setattr__(self, field, values)


def _validate_fold_action_shape(
    fold: Cadence30FoldArrays,
    actions: Cadence30ActionSpace,
) -> None:
    if fold.eligible_action_count != actions.eligible_count:
        raise ValueError("fold surfaces must contain exactly the action-space <=29-minute subset")


def select_policy(
    fold: Cadence30FoldArrays,
    actions: Cadence30ActionSpace,
    policy_name: str,
) -> Cadence30Selection:
    """Select one pair/action per slot using causal inputs only.

    This function intentionally never reads ``fold.realized_net_bps``.  Numpy's
    first-maximum/first-minimum behavior plus ascending eligible action order
    implements the frozen lowest-pair then lowest-action tie break.
    """

    active = _policy_name(policy_name)
    _validate_fold_action_shape(fold, actions)
    slots = fold.slots
    eligible_count = actions.eligible_count

    if active == "small_gru_argmax":
        flat = fold.small_gru_expected_net_bps.reshape(slots, -1)
        winners = np.argmax(flat, axis=1)
        pairs = winners // eligible_count
        action_positions = winners % eligible_count
    elif active == "fit_constant_argmax":
        winner = int(np.argmax(fold.fit_constant_net_bps.reshape(-1)))
        pairs = np.full(slots, winner // eligible_count, dtype=np.int64)
        action_positions = np.full(
            slots,
            winner % eligible_count,
            dtype=np.int64,
        )
    else:
        pair_returns = fold.return15 if active.startswith("return15") else fold.return60
        if active.endswith("momentum"):
            pairs = np.argmax(pair_returns, axis=1)
        else:
            pairs = np.argmin(pair_returns, axis=1)
        action_positions = np.argmax(
            fold.fit_constant_net_bps[pairs],
            axis=1,
        )

    pairs = np.asarray(pairs, dtype=np.int64)
    action_positions = np.asarray(action_positions, dtype=np.int64)
    action_indices = np.asarray(
        actions.eligible_action_indices[action_positions],
        dtype=np.int64,
    )
    action_ids = action_indices + 1
    exits = np.asarray(actions.exit_offset_minutes[action_indices], dtype=np.int64)
    return Cadence30Selection(
        policy_name=active,
        pair_indices=pairs,
        eligible_action_positions=action_positions,
        action_indices=action_indices,
        action_ids=action_ids,
        exit_offset_minutes=exits,
    )


def compounded_return_bps(net_bps: np.ndarray) -> float:
    values = _readonly_float(net_bps, name="net_bps")
    if values.ndim != 1:
        raise ValueError("net_bps must be one-dimensional")
    if len(values) == 0:
        return 0.0
    factors = 1.0 + values / 10_000.0
    if bool(np.any(factors <= 0.0)):
        raise ValueError("net return implies a non-positive equity factor")
    total_log_return = float(np.log(factors).sum())
    maximum_log = float(np.log(np.finfo(np.float64).max))
    if total_log_return >= maximum_log:
        raise ValueError("compounded return is not finite")
    result = float(np.expm1(total_log_return) * 10_000.0)
    if not np.isfinite(result):
        raise ValueError("compounded return is not finite")
    return result


def maximum_drawdown_bps(net_bps: np.ndarray) -> float:
    values = _readonly_float(net_bps, name="net_bps")
    if values.ndim != 1:
        raise ValueError("net_bps must be one-dimensional")
    if len(values) == 0:
        return 0.0
    factors = 1.0 + values / 10_000.0
    if bool(np.any(factors <= 0.0)):
        raise ValueError("net return implies a non-positive equity factor")
    equity = np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(np.log(factors))))
    peaks = np.maximum.accumulate(equity)
    drawdowns = -np.expm1(equity - peaks)
    result = float(np.max(drawdowns) * 10_000.0)
    if not np.isfinite(result):
        raise ValueError("maximum drawdown is not finite")
    return result


def _performance(
    timestamps_ns: np.ndarray,
    pair_indices: np.ndarray,
    net_bps: np.ndarray,
) -> Cadence30Performance:
    timestamps = _readonly_integer(timestamps_ns, name="timestamps_ns")
    pairs = _readonly_integer(pair_indices, name="pair_indices")
    net = _readonly_float(net_bps, name="net_bps")
    if timestamps.ndim != 1 or pairs.shape != timestamps.shape or net.shape != timestamps.shape:
        raise ValueError("performance arrays must be aligned and one-dimensional")
    if len(net) == 0:
        raise ValueError("cadence performance requires at least one trade")
    if bool(np.any((pairs < 0) | (pairs >= PAIR_COUNT))):
        raise ValueError("performance pair index is outside 0..9")
    _, daily_counts = np.unique(timestamps // UTC_DAY_NS, return_counts=True)
    pair_counts = np.bincount(pairs, minlength=PAIR_COUNT).astype(np.int64, copy=False)
    shares = pair_counts.astype(np.float64) / len(net)
    wins = int(np.sum(net > 0.0))
    result = Cadence30Performance(
        trades=len(net),
        utc_days=len(daily_counts),
        minimum_trades_per_utc_day=int(daily_counts.min()),
        maximum_trades_per_utc_day=int(daily_counts.max()),
        wins=wins,
        win_rate=wins / len(net),
        sum_net_bps=float(net.sum()),
        mean_net_bps=float(net.mean()),
        median_net_bps=float(np.median(net)),
        compounded_return_bps=compounded_return_bps(net),
        maximum_drawdown_bps=maximum_drawdown_bps(net),
        symbol_trade_counts=tuple(int(value) for value in pair_counts),
        symbol_trade_shares=tuple(float(value) for value in shares),
        maximum_symbol_trade_share=float(shares.max()),
    )
    numeric = (
        result.win_rate,
        result.sum_net_bps,
        result.mean_net_bps,
        result.median_net_bps,
        result.compounded_return_bps,
        result.maximum_drawdown_bps,
        result.maximum_symbol_trade_share,
        *result.symbol_trade_shares,
    )
    if not all(np.isfinite(value) for value in numeric):
        raise ValueError("cadence performance contains a non-finite metric")
    return result


def daily_cluster_bootstrap_lower_bound(
    timestamps_ns: np.ndarray,
    stressed_net_bps: np.ndarray,
) -> Cadence30Bootstrap:
    """Return the frozen one-sided lower bound over equal-weight UTC days."""

    timestamps = _readonly_integer(timestamps_ns, name="timestamps_ns")
    values = _readonly_float(stressed_net_bps, name="stressed_net_bps")
    if timestamps.ndim != 1 or values.shape != timestamps.shape or len(values) == 0:
        raise ValueError("bootstrap inputs must be aligned non-empty vectors")
    day_ids = timestamps // UTC_DAY_NS
    days, counts = np.unique(day_ids, return_counts=True)
    if not bool(np.all(counts == TRADES_PER_COMPLETE_UTC_DAY)):
        raise ValueError("bootstrap requires exactly 48 observations per UTC day")
    daily_means = np.asarray(
        [values[day_ids == day].mean() for day in days],
        dtype=np.float64,
    )
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    samples = generator.integers(
        0,
        len(days),
        size=(BOOTSTRAP_RESAMPLES, len(days)),
        endpoint=False,
    )
    bootstrap_means = daily_means[samples].mean(axis=1)
    alpha = 1.0 - BOOTSTRAP_CONFIDENCE
    result = Cadence30Bootstrap(
        utc_days=len(days),
        observations=len(values),
        observed_mean_bps=float(values.mean()),
        lower_mean_bps=float(np.quantile(bootstrap_means, alpha, method="lower")),
        bootstrap_standard_error_bps=float(bootstrap_means.std(ddof=1)),
    )
    if not all(
        np.isfinite(value)
        for value in (
            result.observed_mean_bps,
            result.lower_mean_bps,
            result.bootstrap_standard_error_bps,
        )
    ):
        raise ValueError("bootstrap result contains a non-finite metric")
    return result


def evaluate_fold(
    fold: Cadence30FoldArrays,
    actions: Cadence30ActionSpace,
    policy_name: str,
) -> Cadence30FoldResult:
    selection = select_policy(fold, actions, policy_name)
    slots = np.arange(fold.slots, dtype=np.int64)
    base = np.asarray(
        fold.realized_net_bps[
            slots,
            selection.pair_indices,
            selection.eligible_action_positions,
        ],
        dtype=np.float64,
    )
    # The 21 bps cost is already included in `base`.  This is the only
    # economic adjustment made by the core.
    stressed = base - ADDITIONAL_STRESS_BPS
    exit_times = np.asarray(fold.timestamps_ns, dtype=np.int64) + (
        selection.exit_offset_minutes * ONE_MINUTE_NS
    )
    non_overlapping = bool(
        len(exit_times) < 2
        or np.all(exit_times[:-1] < np.asarray(fold.timestamps_ns[1:], dtype=np.int64))
    )
    if not non_overlapping:
        raise ValueError("selected actions overlap the next 30-minute slot")
    trades = tuple(
        Cadence30Trade(
            fold_id=fold.fold_id,
            policy_name=selection.policy_name,
            decision_time_ns=int(fold.timestamps_ns[index]),
            exit_time_ns=int(exit_times[index]),
            pair_index=int(selection.pair_indices[index]),
            eligible_action_position=int(selection.eligible_action_positions[index]),
            action_index=int(selection.action_indices[index]),
            action_id=int(selection.action_ids[index]),
            exit_offset_minutes=int(selection.exit_offset_minutes[index]),
            realized_net_bps=float(base[index]),
            stressed_net_bps=float(stressed[index]),
        )
        for index in range(fold.slots)
    )
    days = validate_30minute_lattice(fold.timestamps_ns)
    base_performance = _performance(
        fold.timestamps_ns,
        selection.pair_indices,
        base,
    )
    stressed_performance = _performance(
        fold.timestamps_ns,
        selection.pair_indices,
        stressed,
    )
    complete = (
        len(trades) == fold.slots
        and len(days) == base_performance.utc_days
        and base_performance.minimum_trades_per_utc_day == TRADES_PER_COMPLETE_UTC_DAY
        and base_performance.maximum_trades_per_utc_day == TRADES_PER_COMPLETE_UTC_DAY
    )
    if not complete:
        raise ValueError("fold did not produce exactly one trade in every 30-minute slot")
    return Cadence30FoldResult(
        fold_id=fold.fold_id,
        policy_name=selection.policy_name,
        trades=trades,
        base_performance=base_performance,
        stressed_performance=stressed_performance,
        complete_30minute_cadence=True,
        non_overlapping=True,
    )


def interpretation_oracle_summary(
    fold: Cadence30FoldArrays,
    actions: Cadence30ActionSpace,
) -> Cadence30OracleSummary:
    """Describe the eligible hindsight ceiling without creating a candidate.

    This helper is intentionally separate from :func:`select_policy`, has no
    policy name, and returns no gate decision.  It may only be used to explain
    whether an eligible positive-net-21 outcome existed in each slot.
    """

    _validate_fold_action_shape(fold, actions)
    flat = fold.realized_net_bps.reshape(fold.slots, -1)
    winners = np.argmax(flat, axis=1).astype(np.int64, copy=False)
    pairs = winners // actions.eligible_count
    positions = winners % actions.eligible_count
    action_indices = np.asarray(
        actions.eligible_action_indices[positions],
        dtype=np.int64,
    )
    best = np.asarray(flat[np.arange(fold.slots), winners], dtype=np.float64)
    positives = int(np.sum(best > 0.0))
    return Cadence30OracleSummary(
        fold_id=fold.fold_id,
        slots=fold.slots,
        best_pair_indices=pairs,
        best_eligible_action_positions=positions,
        best_action_indices=action_indices,
        best_action_ids=action_indices + 1,
        best_realized_net_bps=best,
        positive_net21_slots=positives,
        fraction_any_positive_net21=positives / fold.slots,
        mean_best_realized_net_bps=float(best.mean()),
        median_best_realized_net_bps=float(np.median(best)),
    )


def _expected_fold_boundary_matches(result: Cadence30FoldResult) -> bool:
    expected = EXPECTED_FOLD_BOUNDS_NS.get(result.fold_id)
    if expected is None or not result.trades:
        return False
    first, stop = expected
    return (
        result.trades[0].decision_time_ns == first
        and result.trades[-1].decision_time_ns == stop - DECISION_CADENCE_NS
    )


def _gate(
    folds: tuple[Cadence30FoldResult, ...],
    pooled_base: Cadence30Performance,
    pooled_stressed: Cadence30Performance,
    bootstrap: Cadence30Bootstrap,
) -> Cadence30GateDecision:
    reasons: list[str] = []
    by_id = {fold.fold_id: fold for fold in folds}
    if len(by_id) != len(folds) or set(by_id) != set(EXPECTED_FOLD_SLOTS):
        reasons.append("frozen_fold_set_mismatch")
    for fold_id, expected_slots in EXPECTED_FOLD_SLOTS.items():
        fold = by_id.get(fold_id)
        if fold is None:
            continue
        if len(fold.trades) != expected_slots:
            reasons.append(f"{fold_id}_trade_count_mismatch")
        if not _expected_fold_boundary_matches(fold):
            reasons.append(f"{fold_id}_timestamp_boundary_mismatch")
        if not fold.complete_30minute_cadence:
            reasons.append(f"{fold_id}_cadence_incomplete")
        if not fold.non_overlapping:
            reasons.append(f"{fold_id}_overlap_detected")
        if fold.stressed_performance.mean_net_bps <= 0.0:
            reasons.append(f"{fold_id}_stressed_mean_not_positive")
        if fold.stressed_performance.compounded_return_bps <= 0.0:
            reasons.append(f"{fold_id}_stressed_compounded_return_not_positive")
        if fold.base_performance.maximum_drawdown_bps > MAXIMUM_FOLD_DRAWDOWN_BPS:
            reasons.append(f"{fold_id}_base_drawdown_exceeds_1000bps")

    if pooled_base.trades != EXPECTED_TOTAL_TRADES:
        reasons.append("pooled_trade_count_not_4368")
    if pooled_base.utc_days != EXPECTED_TOTAL_DAYS:
        reasons.append("pooled_utc_days_not_91")
    if (
        pooled_base.minimum_trades_per_utc_day != TRADES_PER_COMPLETE_UTC_DAY
        or pooled_base.maximum_trades_per_utc_day != TRADES_PER_COMPLETE_UTC_DAY
    ):
        reasons.append("not_exactly_48_trades_per_utc_day")
    if pooled_stressed.mean_net_bps <= 0.0:
        reasons.append("pooled_stressed_mean_not_positive")
    if bootstrap.lower_mean_bps <= 0.0:
        reasons.append("stressed_daily_bootstrap_lower_bound_not_positive")
    if pooled_base.maximum_symbol_trade_share > MAXIMUM_SYMBOL_TRADE_SHARE:
        reasons.append("maximum_symbol_trade_share_exceeds_0p35")
    return Cadence30GateDecision(passed=not reasons, reasons=tuple(reasons))


def evaluate_policy(
    folds: Sequence[Cadence30FoldArrays],
    actions: Cadence30ActionSpace,
    policy_name: str,
) -> Cadence30PolicyResult:
    """Evaluate one frozen policy and apply the exact Plan-0052 gate."""

    active = _policy_name(policy_name)
    normalized = tuple(folds)
    if not normalized:
        raise ValueError("policy evaluation requires at least one fold")
    if len({fold.fold_id for fold in normalized}) != len(normalized):
        raise ValueError("fold IDs must be unique")
    ordered = tuple(sorted(normalized, key=lambda fold: int(fold.timestamps_ns[0])))
    results = tuple(evaluate_fold(fold, actions, active) for fold in ordered)
    trades = tuple(trade for fold in results for trade in fold.trades)
    timestamps = np.asarray(
        [trade.decision_time_ns for trade in trades],
        dtype=np.int64,
    )
    if len(timestamps) > 1 and not bool(np.all(np.diff(timestamps) > 0)):
        raise ValueError("fold decisions must be globally chronological and disjoint")
    pairs = np.asarray([trade.pair_index for trade in trades], dtype=np.int64)
    base = np.asarray([trade.realized_net_bps for trade in trades], dtype=np.float64)
    stressed = np.asarray([trade.stressed_net_bps for trade in trades], dtype=np.float64)
    pooled_base = _performance(timestamps, pairs, base)
    pooled_stressed = _performance(timestamps, pairs, stressed)
    bootstrap = daily_cluster_bootstrap_lower_bound(timestamps, stressed)
    decision = _gate(results, pooled_base, pooled_stressed, bootstrap)
    return Cadence30PolicyResult(
        policy_name=active,
        folds=results,
        pooled_base_performance=pooled_base,
        pooled_stressed_performance=pooled_stressed,
        stressed_daily_bootstrap=bootstrap,
        gate=decision,
    )


def evaluate_all_policies(
    folds: Sequence[Cadence30FoldArrays],
    actions: Cadence30ActionSpace,
) -> tuple[Cadence30PolicyResult, ...]:
    """Evaluate exactly the six frozen policies; no policy search is accepted."""

    return tuple(evaluate_policy(folds, actions, name) for name in POLICY_NAMES)


def terminal_status(results: Sequence[Cadence30PolicyResult]) -> str:
    normalized = tuple(results)
    if tuple(result.policy_name for result in normalized) != POLICY_NAMES:
        raise ValueError("terminal status requires all six frozen policies in order")
    if any(
        result.trade_authorized or result.operational_action != "NO_TRADE" for result in normalized
    ):
        raise ValueError("cadence diagnostics can never authorize trading")
    if any(result.gate.passed for result in normalized):
        return "EXPLORATORY_30MIN_SIGNAL_REQUIRES_PROSPECTIVE_CONFIRMATION"
    return "NO_FEE_POSITIVE_30MIN_CADENCE"


__all__ = [
    "ADDITIONAL_STRESS_BPS",
    "BOOTSTRAP_CONFIDENCE",
    "BOOTSTRAP_RESAMPLES",
    "BOOTSTRAP_SEED",
    "CANONICAL_ACTION_COUNT",
    "Cadence30ActionSpace",
    "Cadence30Bootstrap",
    "Cadence30FoldArrays",
    "Cadence30FoldResult",
    "Cadence30GateDecision",
    "Cadence30OracleSummary",
    "Cadence30Performance",
    "Cadence30PolicyResult",
    "Cadence30Selection",
    "Cadence30Trade",
    "DECISION_CADENCE_MINUTES",
    "DECISION_CADENCE_NS",
    "EXPECTED_FOLD_BOUNDS_NS",
    "EXPECTED_FOLD_SLOTS",
    "EXPECTED_TOTAL_DAYS",
    "EXPECTED_TOTAL_TRADES",
    "INCLUDED_BASE_ROUND_TRIP_COST_BPS",
    "MAXIMUM_ELIGIBLE_EXIT_OFFSET_MINUTES",
    "MAXIMUM_FOLD_DRAWDOWN_BPS",
    "MAXIMUM_SYMBOL_TRADE_SHARE",
    "ONE_MINUTE_NS",
    "PAIR_COUNT",
    "POLICY_NAMES",
    "PolicyName",
    "TRADES_PER_COMPLETE_UTC_DAY",
    "UTC_DAY_NS",
    "compounded_return_bps",
    "daily_cluster_bootstrap_lower_bound",
    "evaluate_all_policies",
    "evaluate_fold",
    "evaluate_policy",
    "interpretation_oracle_summary",
    "maximum_drawdown_bps",
    "select_policy",
    "terminal_status",
    "validate_30minute_lattice",
]
