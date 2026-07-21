from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from quantbot.ml.overwiner import ONE_MINUTE_NS, PAIR_COUNT

BASE_ROUND_TRIP_COST_BPS = 21.0
OPPORTUNITY_SURFACE_SCHEMA_VERSION = "overwiner.opportunity-surface.targets.v1"
SET_VALUED_POINT_SCHEMA_VERSION = "overwiner.near-optimal-points.targets.v1"


def _integer_axis(
    values: Sequence[int],
    *,
    name: str,
    minimum: int | None = None,
) -> tuple[int, ...]:
    axis = tuple(values)
    if not axis:
        raise ValueError(f"{name} cannot be empty")
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in axis):
        raise TypeError(f"{name} must contain only integers")
    normalized = tuple(int(value) for value in axis)
    if tuple(sorted(set(normalized))) != normalized:
        raise ValueError(f"{name} must be unique and strictly increasing")
    if minimum is not None and normalized[0] < minimum:
        raise ValueError(f"{name} values must be at least {minimum}")
    return normalized


def _float_axis(
    values: Sequence[float],
    *,
    name: str,
    minimum: float,
) -> tuple[float, ...]:
    axis = tuple(float(value) for value in values)
    if not axis:
        raise ValueError(f"{name} cannot be empty")
    if not np.isfinite(np.asarray(axis, dtype=np.float64)).all():
        raise ValueError(f"{name} must contain only finite values")
    if tuple(sorted(set(axis))) != axis:
        raise ValueError(f"{name} must be unique and strictly increasing")
    if axis[0] < minimum:
        raise ValueError(f"{name} values must be at least {minimum:g}")
    return axis


@dataclass(frozen=True)
class OpportunitySurfaceSchema:
    """Frozen target grid for implementation-robust OverWiner research.

    A row at index ``t`` is a decision made after candle ``t`` has closed. For
    delay ``d``, holding time ``h``, and exit jitter ``j``, the paper entry is
    ``open[t + d + 1]`` and the paper exit is ``close[t + d + h + j]``.
    Every output remains a future target and must never be included in realtime
    model inputs.
    """

    schema_version: ClassVar[str] = OPPORTUNITY_SURFACE_SCHEMA_VERSION
    expected_pair_count: int = PAIR_COUNT
    interval_minutes: int = 1
    base_round_trip_cost_bps: float = BASE_ROUND_TRIP_COST_BPS
    entry_delays_minutes: tuple[int, ...] = (0, 1, 2, 3, 5)
    holding_minutes: tuple[int, ...] = (5, 15, 30, 60)
    exit_jitters_minutes: tuple[int, ...] = (-3, -2, -1, 0, 1, 2, 3)
    extra_friction_bps: tuple[float, ...] = (0.0, 5.0, 10.0, 20.0)

    def __post_init__(self) -> None:
        if self.expected_pair_count != PAIR_COUNT:
            raise ValueError(f"OverWiner opportunity surfaces require exactly {PAIR_COUNT} pairs")
        if self.interval_minutes != 1:
            raise ValueError("OverWiner opportunity surfaces require one-minute candles")
        if not np.isfinite(self.base_round_trip_cost_bps) or not np.isclose(
            self.base_round_trip_cost_bps,
            BASE_ROUND_TRIP_COST_BPS,
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError(
                f"base_round_trip_cost_bps must remain {BASE_ROUND_TRIP_COST_BPS:g}"
            )

        delays = _integer_axis(
            self.entry_delays_minutes,
            name="entry_delays_minutes",
            minimum=0,
        )
        holdings = _integer_axis(
            self.holding_minutes,
            name="holding_minutes",
            minimum=1,
        )
        jitters = _integer_axis(
            self.exit_jitters_minutes,
            name="exit_jitters_minutes",
        )
        stresses = _float_axis(
            self.extra_friction_bps,
            name="extra_friction_bps",
            minimum=0.0,
        )
        if 0 not in delays or 0 not in jitters or 0.0 not in stresses:
            raise ValueError("delay, jitter, and friction axes must retain their zero baselines")
        if any(holding + jitter < 1 for holding in holdings for jitter in jitters):
            raise ValueError("every exit close must be at or after its entry candle")

        object.__setattr__(self, "entry_delays_minutes", delays)
        object.__setattr__(self, "holding_minutes", holdings)
        object.__setattr__(self, "exit_jitters_minutes", jitters)
        object.__setattr__(self, "extra_friction_bps", stresses)

    @property
    def maximum_lookahead_minutes(self) -> int:
        """Largest future candle offset referenced by any configured cell."""

        return max(
            delay + holding + jitter
            for delay in self.entry_delays_minutes
            for holding in self.holding_minutes
            for jitter in self.exit_jitters_minutes
        )

    @property
    def minimum_lookahead_minutes(self) -> int:
        return min(
            delay + holding + jitter
            for delay in self.entry_delays_minutes
            for holding in self.holding_minutes
            for jitter in self.exit_jitters_minutes
        )

    @property
    def purge_minutes(self) -> int:
        """Minimum split purge implied by the furthest target reference."""

        return self.maximum_lookahead_minutes

    @property
    def value_shape_tail(self) -> tuple[int, int, int, int, int]:
        return (
            self.expected_pair_count,
            len(self.entry_delays_minutes),
            len(self.holding_minutes),
            len(self.exit_jitters_minutes),
            len(self.extra_friction_bps),
        )

    @property
    def mask_shape_tail(self) -> tuple[int, int, int, int]:
        return self.value_shape_tail[:-1]

    def metadata(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "axis_order": [
                "decision_time",
                "pair",
                "entry_delay",
                "holding_time",
                "exit_jitter",
                "extra_friction",
            ],
            "entry_delays_minutes": list(self.entry_delays_minutes),
            "holding_minutes": list(self.holding_minutes),
            "exit_jitters_minutes": list(self.exit_jitters_minutes),
            "extra_friction_bps": list(self.extra_friction_bps),
            "base_round_trip_cost_bps": self.base_round_trip_cost_bps,
            "maximum_lookahead_minutes": self.maximum_lookahead_minutes,
            "purge_minutes": self.purge_minutes,
            "value_shape_tail": list(self.value_shape_tail),
            "mask_shape_tail": list(self.mask_shape_tail),
            "entry_price": "next open after configured delay",
            "exit_price": "future close at delay + holding time + jitter",
            "authority": "target_only_no_policy_selection",
        }


@dataclass(frozen=True)
class OpportunitySurfaceTargets:
    """Dense target chunk retaining all actions and implementation stresses."""

    schema: OpportunitySurfaceSchema
    decision_indices: np.ndarray
    decision_timestamps_ns: np.ndarray
    net_return_bps: np.ndarray
    valid_mask: np.ndarray

    def __post_init__(self) -> None:
        indices = np.asarray(self.decision_indices)
        timestamps = np.asarray(self.decision_timestamps_ns)
        values = np.asarray(self.net_return_bps)
        mask = np.asarray(self.valid_mask)
        if indices.ndim != 1 or indices.dtype != np.dtype("int64"):
            raise ValueError("decision_indices must be one-dimensional int64")
        if len(indices) > 1 and np.any(np.diff(indices) != 1):
            raise ValueError("decision_indices must be strictly contiguous")
        if timestamps.shape != indices.shape or timestamps.dtype != np.dtype("int64"):
            raise ValueError("decision_timestamps_ns must be int64 and match decision_indices")
        expected_values = (len(indices), *self.schema.value_shape_tail)
        expected_mask = (len(indices), *self.schema.mask_shape_tail)
        if values.shape != expected_values or values.dtype != np.dtype("float32"):
            raise ValueError(
                f"net_return_bps must have float32 shape {expected_values}, received {values.shape}"
            )
        if mask.shape != expected_mask or mask.dtype != np.dtype("bool"):
            raise ValueError(f"valid_mask must have bool shape {expected_mask}")
        expanded_mask = np.broadcast_to(mask[..., None], values.shape)
        if bool(np.any(expanded_mask & ~np.isfinite(values))):
            raise ValueError("valid opportunity-surface cells must be finite")
        if bool(np.any(~expanded_mask & ~np.isnan(values))):
            raise ValueError("invalid opportunity-surface cells must be NaN")

    @property
    def complete_surface_mask(self) -> np.ndarray:
        """Whether every implementation cell is labeled for each row and pair."""

        return np.asarray(self.valid_mask.all(axis=(-3, -2, -1)), dtype=bool)


@dataclass(frozen=True)
class OpportunitySurfaceSummary:
    """Per-row, per-pair diagnostics; this object never selects a pair."""

    eerv_bps: np.ndarray
    robust_positive_fraction: np.ndarray
    complete_surface_mask: np.ndarray

    def __post_init__(self) -> None:
        if self.eerv_bps.shape != self.robust_positive_fraction.shape:
            raise ValueError("opportunity-surface summary shapes do not match")
        if self.eerv_bps.shape != self.complete_surface_mask.shape:
            raise ValueError("complete_surface_mask shape does not match summaries")
        if self.eerv_bps.dtype != np.dtype("float32"):
            raise ValueError("eerv_bps must use float32")
        if self.robust_positive_fraction.dtype != np.dtype("float32"):
            raise ValueError("robust_positive_fraction must use float32")
        if self.complete_surface_mask.dtype != np.dtype("bool"):
            raise ValueError("complete_surface_mask must use bool")


@dataclass(frozen=True)
class NearOptimalPointConfig:
    """Frozen rules for a per-pair set of acceptable buy/sell target points.

    The first valid slot is the anchor. An alternative is admissible when it
    is within the configured regret and is either near the anchor (within one
    entry minute and three exit minutes by default) or is no earlier on both
    coordinates. Rankings use baseline-cost net return, then later entry, then
    later exit. This target-only rule never compares or selects across pairs.
    """

    schema_version: ClassVar[str] = SET_VALUED_POINT_SCHEMA_VERSION
    maximum_additional_points: int = 5
    minimum_net_bps: float = 0.0
    maximum_regret_bps: float = 20.0
    nearby_entry_minutes: int = 1
    nearby_exit_minutes: int = 3

    def __post_init__(self) -> None:
        if (
            isinstance(self.maximum_additional_points, bool)
            or not isinstance(self.maximum_additional_points, (int, np.integer))
            or self.maximum_additional_points < 0
        ):
            raise ValueError("maximum_additional_points must be a non-negative integer")
        if self.maximum_additional_points >= np.iinfo(np.int16).max:
            raise ValueError("maximum_additional_points is too large for the output schema")
        if not np.isfinite(self.minimum_net_bps) or self.minimum_net_bps < 0.0:
            raise ValueError("minimum_net_bps must be finite and non-negative")
        if not np.isfinite(self.maximum_regret_bps) or self.maximum_regret_bps < 0.0:
            raise ValueError("maximum_regret_bps must be finite and non-negative")
        for name, value in (
            ("nearby_entry_minutes", self.nearby_entry_minutes),
            ("nearby_exit_minutes", self.nearby_exit_minutes),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")

    @property
    def point_capacity(self) -> int:
        return 1 + int(self.maximum_additional_points)

    def is_admissible_alternative(
        self,
        *,
        anchor_entry_delay: int,
        anchor_exit_offset: int,
        candidate_entry_delay: int,
        candidate_exit_offset: int,
    ) -> bool:
        nearby = (
            abs(candidate_entry_delay - anchor_entry_delay) <= self.nearby_entry_minutes
            and abs(candidate_exit_offset - anchor_exit_offset) <= self.nearby_exit_minutes
        )
        no_earlier = (
            candidate_entry_delay >= anchor_entry_delay
            and candidate_exit_offset >= anchor_exit_offset
        )
        return nearby or no_earlier

    def metadata(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "maximum_additional_points": self.maximum_additional_points,
            "point_capacity": self.point_capacity,
            "minimum_net_bps": self.minimum_net_bps,
            "minimum_net_comparison": "strictly_greater_than",
            "maximum_regret_bps": self.maximum_regret_bps,
            "nearby_entry_minutes": self.nearby_entry_minutes,
            "nearby_exit_minutes": self.nearby_exit_minutes,
            "tie_break": "later_entry_then_later_exit",
            "point_identity": "entry_delay_and_actual_exit_offset",
            "cost_basis": f"baseline_{BASE_ROUND_TRIP_COST_BPS:g}_bps_round_trip",
            "authority": "target_only_no_pair_selection_no_runtime_action",
        }


@dataclass(frozen=True)
class SetValuedOpportunityTargets:
    """Anchor plus bounded near-optimal points for every row and pair."""

    surface_schema: OpportunitySurfaceSchema
    point_config: NearOptimalPointConfig
    decision_indices: np.ndarray
    decision_timestamps_ns: np.ndarray
    valid_counts: np.ndarray
    valid_mask: np.ndarray
    entry_delay_minutes: np.ndarray
    exit_offset_minutes: np.ndarray
    net_return_bps: np.ndarray
    regret_bps: np.ndarray
    anchor_flag: np.ndarray

    def __post_init__(self) -> None:
        indices = np.asarray(self.decision_indices)
        timestamps = np.asarray(self.decision_timestamps_ns)
        counts = np.asarray(self.valid_counts)
        mask = np.asarray(self.valid_mask)
        entry = np.asarray(self.entry_delay_minutes)
        exit_offset = np.asarray(self.exit_offset_minutes)
        net = np.asarray(self.net_return_bps)
        regret = np.asarray(self.regret_bps)
        anchor = np.asarray(self.anchor_flag)
        rows = len(indices)
        pair_shape = (rows, self.surface_schema.expected_pair_count)
        point_shape = (*pair_shape, self.point_config.point_capacity)
        if indices.shape != (rows,) or indices.dtype != np.dtype("int64"):
            raise ValueError("decision_indices must be one-dimensional int64")
        if len(indices) > 1 and np.any(np.diff(indices) != 1):
            raise ValueError("decision_indices must be strictly contiguous")
        if timestamps.shape != (rows,) or timestamps.dtype != np.dtype("int64"):
            raise ValueError("decision_timestamps_ns must be int64 and match decisions")
        if counts.shape != pair_shape or counts.dtype != np.dtype("int16"):
            raise ValueError(f"valid_counts must have int16 shape {pair_shape}")
        if np.any(counts < 0) or np.any(counts > self.point_config.point_capacity):
            raise ValueError("valid_counts are outside the configured point capacity")
        for name, values, dtype in (
            ("valid_mask", mask, np.dtype("bool")),
            ("entry_delay_minutes", entry, np.dtype("int16")),
            ("exit_offset_minutes", exit_offset, np.dtype("int16")),
            ("net_return_bps", net, np.dtype("float32")),
            ("regret_bps", regret, np.dtype("float32")),
            ("anchor_flag", anchor, np.dtype("bool")),
        ):
            if values.shape != point_shape or values.dtype != dtype:
                raise ValueError(f"{name} must have {dtype} shape {point_shape}")

        expected_mask = np.arange(self.point_config.point_capacity) < counts[..., None]
        if not np.array_equal(mask, expected_mask):
            raise ValueError("valid point slots must be contiguous and match valid_counts")
        if not np.array_equal(mask.sum(axis=-1), counts):
            raise ValueError("valid_counts must equal the number of valid point slots")
        if bool(np.any(mask & ((entry < 0) | (exit_offset < 0)))):
            raise ValueError("valid point offsets must be non-negative")
        if bool(np.any(~mask & ((entry != -1) | (exit_offset != -1)))):
            raise ValueError("invalid point offsets must use the -1 sentinel")
        if bool(np.any(mask & (~np.isfinite(net) | ~np.isfinite(regret)))):
            raise ValueError("valid point returns and regrets must be finite")
        if bool(np.any(~mask & (~np.isnan(net) | ~np.isnan(regret)))):
            raise ValueError("invalid point returns and regrets must be NaN")
        if bool(np.any(mask & (net <= self.point_config.minimum_net_bps))):
            raise ValueError("valid points must be strictly above minimum_net_bps")
        if bool(
            np.any(
                mask
                & ((regret < 0.0) | (regret > self.point_config.maximum_regret_bps + 1e-4))
            )
        ):
            raise ValueError("valid point regret is outside the configured range")
        expected_anchor = np.zeros(point_shape, dtype=bool)
        expected_anchor[..., 0] = counts > 0
        if not np.array_equal(anchor, expected_anchor):
            raise ValueError("every non-empty point set must have exactly one anchor in slot zero")

        allowed_delays = set(self.surface_schema.entry_delays_minutes)
        possible_offsets = {
            delay: {
                delay + holding + jitter
                for holding in self.surface_schema.holding_minutes
                for jitter in self.surface_schema.exit_jitters_minutes
            }
            for delay in self.surface_schema.entry_delays_minutes
        }
        for row in range(rows):
            for pair in range(self.surface_schema.expected_pair_count):
                count = int(counts[row, pair])
                if count == 0:
                    continue
                anchor_net = float(net[row, pair, 0])
                anchor_entry = int(entry[row, pair, 0])
                anchor_exit = int(exit_offset[row, pair, 0])
                seen: set[tuple[int, int]] = set()
                previous_rank: tuple[float, int, int] | None = None
                for point in range(count):
                    point_entry = int(entry[row, pair, point])
                    point_exit = int(exit_offset[row, pair, point])
                    point_net = float(net[row, pair, point])
                    point_regret = float(regret[row, pair, point])
                    if point_entry not in allowed_delays:
                        raise ValueError("point entry delay is absent from the surface schema")
                    if point_exit not in possible_offsets[point_entry]:
                        raise ValueError("point exit offset is absent from the surface schema")
                    identity = (point_entry, point_exit)
                    if identity in seen:
                        raise ValueError("buy/sell points must be distinct")
                    seen.add(identity)
                    expected_regret = max(anchor_net - point_net, 0.0)
                    if not np.isclose(point_regret, expected_regret, rtol=0.0, atol=1e-4):
                        raise ValueError("point regret does not match anchor net return")
                    if point == 0:
                        if not np.isclose(point_regret, 0.0, rtol=0.0, atol=1e-6):
                            raise ValueError("anchor regret must be zero")
                    elif not self.point_config.is_admissible_alternative(
                        anchor_entry_delay=anchor_entry,
                        anchor_exit_offset=anchor_exit,
                        candidate_entry_delay=point_entry,
                        candidate_exit_offset=point_exit,
                    ):
                        raise ValueError(
                            "alternative point is neither nearby nor later than anchor"
                        )
                    rank = (point_net, point_entry, point_exit)
                    if previous_rank is not None and rank > previous_rank:
                        raise ValueError("points violate deterministic net/later tie ordering")
                    previous_rank = rank


def _timestamps_to_ns(timestamps: np.ndarray, expected_rows: int) -> np.ndarray:
    values = np.asarray(timestamps)
    if values.ndim != 1 or len(values) != expected_rows:
        raise ValueError("timestamps must be one-dimensional and match price rows")
    if np.issubdtype(values.dtype, np.datetime64):
        normalized = values.astype("datetime64[ns]").astype(np.int64)
    elif values.dtype == np.dtype("int64"):
        normalized = values
    else:
        raise ValueError("timestamps must be datetime64 or int64 UTC nanoseconds")
    if len(normalized) and np.any(normalized == np.iinfo(np.int64).min):
        raise ValueError("timestamps cannot contain NaT")
    if len(normalized) > 1 and np.any(np.diff(normalized) <= 0):
        raise ValueError("timestamps must be strictly increasing")
    return np.asarray(normalized, dtype=np.int64)


def _validate_inputs(
    *,
    open_prices: np.ndarray,
    close_prices: np.ndarray,
    availability: np.ndarray,
    timestamps: np.ndarray,
    schema: OpportunitySurfaceSchema,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    opens = np.asarray(open_prices)
    closes = np.asarray(close_prices)
    available = np.asarray(availability)
    expected_tail = (schema.expected_pair_count,)
    if opens.ndim != 2 or opens.shape[1:] != expected_tail:
        raise ValueError(f"open_prices must have shape [time, {schema.expected_pair_count}]")
    if closes.shape != opens.shape:
        raise ValueError("close_prices must match open_prices shape")
    if opens.dtype.kind not in "fiu" or closes.dtype.kind not in "fiu":
        raise TypeError("open_prices and close_prices must use numeric dtypes")
    if available.shape != opens.shape or available.dtype != np.dtype("bool"):
        raise ValueError("availability must be bool and match price shape")
    if bool(np.isinf(opens).any()) or bool(np.isinf(closes).any()):
        raise ValueError("prices cannot contain infinity")
    invalid_available_prices = available & (
        ~np.isfinite(opens) | ~np.isfinite(closes) | (opens <= 0.0) | (closes <= 0.0)
    )
    if bool(invalid_available_prices.any()):
        raise ValueError("available price rows must contain finite positive opens and closes")
    timestamps_ns = _timestamps_to_ns(timestamps, len(opens))
    return opens, closes, available, timestamps_ns


@dataclass(frozen=True)
class _PreparedSurfaceInputs:
    opens: np.ndarray
    closes: np.ndarray
    timestamps_ns: np.ndarray
    unavailable_prefix: np.ndarray
    broken_edge_prefix: np.ndarray

    @property
    def row_count(self) -> int:
        return len(self.opens)


def _prepare_surface_inputs(
    *,
    open_prices: np.ndarray,
    close_prices: np.ndarray,
    availability: np.ndarray,
    timestamps: np.ndarray,
    schema: OpportunitySurfaceSchema,
) -> _PreparedSurfaceInputs:
    opens, closes, available, timestamps_ns = _validate_inputs(
        open_prices=open_prices,
        close_prices=close_prices,
        availability=availability,
        timestamps=timestamps,
        schema=schema,
    )
    unavailable_prefix = np.zeros(
        (len(opens) + 1, schema.expected_pair_count), dtype=np.int32
    )
    np.cumsum(~available, axis=0, dtype=np.int32, out=unavailable_prefix[1:])
    broken_edge = np.zeros(len(opens), dtype=bool)
    if len(opens) > 1:
        broken_edge[1:] = np.diff(timestamps_ns) != ONE_MINUTE_NS
    broken_edge_prefix = np.zeros(len(opens) + 1, dtype=np.int32)
    np.cumsum(broken_edge, dtype=np.int32, out=broken_edge_prefix[1:])
    return _PreparedSurfaceInputs(
        opens=opens,
        closes=closes,
        timestamps_ns=timestamps_ns,
        unavailable_prefix=unavailable_prefix,
        broken_edge_prefix=broken_edge_prefix,
    )


def _build_prepared_target_range(
    prepared: _PreparedSurfaceInputs,
    schema: OpportunitySurfaceSchema,
    *,
    start: int,
    stop: int,
) -> OpportunitySurfaceTargets:
    if start < 0 or stop < start or stop > prepared.row_count:
        raise IndexError("invalid decision index range")
    decision_indices = np.arange(start, stop, dtype=np.int64)
    value_shape = (len(decision_indices), *schema.value_shape_tail)
    mask_shape = (len(decision_indices), *schema.mask_shape_tail)
    net_return_bps = np.full(value_shape, np.nan, dtype=np.float32)
    valid_mask = np.zeros(mask_shape, dtype=bool)
    stress = np.asarray(schema.extra_friction_bps, dtype=np.float64)

    for delay_axis, delay in enumerate(schema.entry_delays_minutes):
        entry_offset = delay + 1
        for holding_axis, holding in enumerate(schema.holding_minutes):
            for jitter_axis, jitter in enumerate(schema.exit_jitters_minutes):
                exit_offset = delay + holding + jitter
                in_bounds = decision_indices + exit_offset < prepared.row_count
                if not bool(in_bounds.any()):
                    continue
                local_rows = np.flatnonzero(in_bounds)
                decisions = decision_indices[local_rows]
                entries = decisions + entry_offset
                exits = decisions + exit_offset

                unavailable_count = (
                    prepared.unavailable_prefix[exits + 1]
                    - prepared.unavailable_prefix[decisions]
                )
                path_available = unavailable_count == 0
                path_contiguous = (
                    prepared.broken_edge_prefix[exits + 1]
                    - prepared.broken_edge_prefix[decisions + 1]
                ) == 0
                valid = path_available & path_contiguous[:, None]
                gross_bps = (
                    prepared.closes[exits].astype(np.float64, copy=False)
                    / prepared.opens[entries].astype(np.float64, copy=False)
                    - 1.0
                ) * 10_000.0
                net_bps = (
                    gross_bps[..., None]
                    - schema.base_round_trip_cost_bps
                    - stress[None, None, :]
                )
                net_bps = np.where(valid[..., None], net_bps, np.nan)
                net_return_bps[
                    local_rows,
                    :,
                    delay_axis,
                    holding_axis,
                    jitter_axis,
                    :,
                ] = net_bps.astype(np.float32)
                valid_mask[
                    local_rows,
                    :,
                    delay_axis,
                    holding_axis,
                    jitter_axis,
                ] = valid

    return OpportunitySurfaceTargets(
        schema=schema,
        decision_indices=decision_indices,
        decision_timestamps_ns=prepared.timestamps_ns[start:stop],
        net_return_bps=net_return_bps,
        valid_mask=valid_mask,
    )


def build_opportunity_surface_targets(
    *,
    open_prices: np.ndarray,
    close_prices: np.ndarray,
    availability: np.ndarray,
    timestamps: np.ndarray,
    schema: OpportunitySurfaceSchema | None = None,
    decision_start: int = 0,
    decision_stop: int | None = None,
) -> OpportunitySurfaceTargets:
    """Build a dense target-only chunk without choosing a hindsight winner.

    Invalid cells are represented by ``NaN`` and ``valid_mask=False``. A cell
    is valid only when every pair candle from the completed decision candle to
    that cell's exit is available and all intervening timestamps are exactly
    one minute apart. ``decision_start``/``decision_stop`` make the materialized
    tensor chunkable for the 15-month panel.
    """

    active_schema = schema or OpportunitySurfaceSchema()
    prepared = _prepare_surface_inputs(
        open_prices=open_prices,
        close_prices=close_prices,
        availability=availability,
        timestamps=timestamps,
        schema=active_schema,
    )
    stop = prepared.row_count if decision_stop is None else int(decision_stop)
    start = int(decision_start)
    return _build_prepared_target_range(
        prepared,
        active_schema,
        start=start,
        stop=stop,
    )


def iter_opportunity_surface_target_chunks(
    *,
    open_prices: np.ndarray,
    close_prices: np.ndarray,
    availability: np.ndarray,
    timestamps: np.ndarray,
    chunk_size: int,
    schema: OpportunitySurfaceSchema | None = None,
) -> Iterator[OpportunitySurfaceTargets]:
    """Yield bounded dense chunks in chronological decision order."""

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    active_schema = schema or OpportunitySurfaceSchema()
    prepared = _prepare_surface_inputs(
        open_prices=open_prices,
        close_prices=close_prices,
        availability=availability,
        timestamps=timestamps,
        schema=active_schema,
    )
    for start in range(0, prepared.row_count, chunk_size):
        yield _build_prepared_target_range(
            prepared,
            active_schema,
            start=start,
            stop=min(start + chunk_size, prepared.row_count),
        )


def summarize_opportunity_surface(
    lower_surface_bps: np.ndarray,
    valid_mask: np.ndarray,
    *,
    schema: OpportunitySurfaceSchema,
    buffer_bps: float = 0.0,
    cell_weights: np.ndarray | None = None,
) -> OpportunitySurfaceSummary:
    """Compute per-action EERV without an argmax or cross-pair pooling.

    ``lower_surface_bps`` may be the realized target surface for diagnostics or
    a simultaneous calibrated lower surface for policy research. Production
    interpretation requires the latter. Leading dimensions are retained; for
    standard targets they are ``[decision_time, pair]``.
    """

    surface = np.asarray(lower_surface_bps)
    mask = np.asarray(valid_mask)
    expected_value_tail = schema.value_shape_tail[1:]
    expected_mask_tail = schema.mask_shape_tail[1:]
    if (
        surface.ndim < 5
        or surface.shape[-5] != schema.expected_pair_count
        or surface.shape[-4:] != expected_value_tail
    ):
        raise ValueError(
            "lower_surface_bps trailing dimensions must be "
            "[10 pairs, entry_delay, holding_time, exit_jitter, extra_friction]"
        )
    expected_mask_shape = (*surface.shape[:-4], *expected_mask_tail)
    if mask.shape != expected_mask_shape or mask.dtype != np.dtype("bool"):
        raise ValueError("valid_mask shape or dtype does not match lower_surface_bps")
    expanded_mask = np.broadcast_to(mask[..., None], surface.shape)
    if bool(np.any(expanded_mask & ~np.isfinite(surface))):
        raise ValueError("valid lower-surface cells must be finite")
    if not np.isfinite(buffer_bps):
        raise ValueError("buffer_bps must be finite")

    cell_shape = expected_value_tail
    if cell_weights is None:
        weights = np.full(cell_shape, 1.0 / np.prod(cell_shape), dtype=np.float64)
    else:
        weights = np.asarray(cell_weights, dtype=np.float64)
        if weights.shape != cell_shape:
            raise ValueError(f"cell_weights must have shape {cell_shape}")
        if not np.isfinite(weights).all() or bool(np.any(weights < 0.0)):
            raise ValueError("cell_weights must be finite and non-negative")
        if not np.isclose(float(weights.sum()), 1.0, rtol=0.0, atol=1e-8):
            raise ValueError("cell_weights must be pre-normalized to sum to one")

    leading_axes = tuple(range(surface.ndim - 4, surface.ndim))
    complete = np.asarray(mask.all(axis=(-3, -2, -1)), dtype=bool)
    weighted_surplus = np.maximum(surface.astype(np.float64) - buffer_bps, 0.0) * weights
    eerv = weighted_surplus.sum(axis=leading_axes)
    robust_fraction = ((surface > buffer_bps) * weights).sum(axis=leading_axes)
    eerv = np.where(complete, eerv, np.nan).astype(np.float32)
    robust_fraction = np.where(complete, robust_fraction, np.nan).astype(np.float32)
    return OpportunitySurfaceSummary(
        eerv_bps=eerv,
        robust_positive_fraction=robust_fraction,
        complete_surface_mask=complete,
    )


def extract_near_optimal_opportunity_points(
    targets: OpportunitySurfaceTargets,
    *,
    config: NearOptimalPointConfig | None = None,
) -> SetValuedOpportunityTargets:
    """Extract a set-valued, per-pair target from a complete realized surface.

    Only the zero-extra-friction slice is used because it already includes the
    enforced 21 bps baseline round-trip cost. Cells sharing the same entry
    delay and actual exit offset are one buy/sell point even when multiple
    hold/jitter combinations encode them. Incomplete row/pair surfaces produce
    an empty set rather than selecting among the remaining future outcomes.
    """

    # Arrays inside a frozen dataclass remain mutable, so validate again at the
    # trust boundary before deriving a new target artifact.
    targets.__post_init__()
    point_config = config or NearOptimalPointConfig()
    schema = targets.schema
    zero_friction_axis = schema.extra_friction_bps.index(0.0)
    all_exit_offsets = [
        delay + holding + jitter
        for delay in schema.entry_delays_minutes
        for holding in schema.holding_minutes
        for jitter in schema.exit_jitters_minutes
    ]
    if max(all_exit_offsets, default=0) >= np.iinfo(np.int16).max:
        raise ValueError("surface offsets are too large for the point-target schema")

    rows = len(targets.decision_indices)
    pair_shape = (rows, schema.expected_pair_count)
    point_shape = (*pair_shape, point_config.point_capacity)
    counts = np.zeros(pair_shape, dtype=np.int16)
    mask = np.zeros(point_shape, dtype=bool)
    entry = np.full(point_shape, -1, dtype=np.int16)
    exit_offset = np.full(point_shape, -1, dtype=np.int16)
    net = np.full(point_shape, np.nan, dtype=np.float32)
    regret = np.full(point_shape, np.nan, dtype=np.float32)
    anchor = np.zeros(point_shape, dtype=bool)
    complete = targets.complete_surface_mask

    for row in range(rows):
        for pair in range(schema.expected_pair_count):
            if not bool(complete[row, pair]):
                continue
            distinct: dict[tuple[int, int], float] = {}
            for delay_axis, delay in enumerate(schema.entry_delays_minutes):
                for holding_axis, holding in enumerate(schema.holding_minutes):
                    for jitter_axis, jitter in enumerate(schema.exit_jitters_minutes):
                        point_exit = delay + holding + jitter
                        point_identity = (delay, point_exit)
                        point_net = float(
                            targets.net_return_bps[
                                row,
                                pair,
                                delay_axis,
                                holding_axis,
                                jitter_axis,
                                zero_friction_axis,
                            ]
                        )
                        previous = distinct.get(point_identity)
                        if previous is not None and not np.isclose(
                            previous,
                            point_net,
                            rtol=0.0,
                            atol=1e-4,
                        ):
                            raise ValueError(
                                "duplicate hold/jitter encodings disagree for one buy/sell point"
                            )
                        distinct[point_identity] = point_net

            ranked = sorted(
                (
                    (point_net, point_entry, point_exit)
                    for (point_entry, point_exit), point_net in distinct.items()
                    if point_net > point_config.minimum_net_bps
                ),
                reverse=True,
            )
            if not ranked:
                continue
            anchor_net, anchor_entry, anchor_exit = ranked[0]
            alternatives = [
                point
                for point in ranked[1:]
                if anchor_net - point[0] <= point_config.maximum_regret_bps
                and point_config.is_admissible_alternative(
                    anchor_entry_delay=anchor_entry,
                    anchor_exit_offset=anchor_exit,
                    candidate_entry_delay=point[1],
                    candidate_exit_offset=point[2],
                )
            ][: point_config.maximum_additional_points]
            retained = [ranked[0], *alternatives]
            count = len(retained)
            counts[row, pair] = count
            mask[row, pair, :count] = True
            anchor[row, pair, 0] = True
            for point_axis, (point_net, point_entry, point_exit) in enumerate(retained):
                entry[row, pair, point_axis] = point_entry
                exit_offset[row, pair, point_axis] = point_exit
                net[row, pair, point_axis] = point_net
                regret[row, pair, point_axis] = max(anchor_net - point_net, 0.0)

    return SetValuedOpportunityTargets(
        surface_schema=schema,
        point_config=point_config,
        decision_indices=np.array(targets.decision_indices, dtype=np.int64, copy=True),
        decision_timestamps_ns=np.array(
            targets.decision_timestamps_ns, dtype=np.int64, copy=True
        ),
        valid_counts=counts,
        valid_mask=mask,
        entry_delay_minutes=entry,
        exit_offset_minutes=exit_offset,
        net_return_bps=net,
        regret_bps=regret,
        anchor_flag=anchor,
    )


__all__ = [
    "BASE_ROUND_TRIP_COST_BPS",
    "OPPORTUNITY_SURFACE_SCHEMA_VERSION",
    "SET_VALUED_POINT_SCHEMA_VERSION",
    "NearOptimalPointConfig",
    "OpportunitySurfaceSchema",
    "OpportunitySurfaceSummary",
    "OpportunitySurfaceTargets",
    "SetValuedOpportunityTargets",
    "build_opportunity_surface_targets",
    "extract_near_optimal_opportunity_points",
    "iter_opportunity_surface_target_chunks",
    "summarize_opportunity_surface",
]
