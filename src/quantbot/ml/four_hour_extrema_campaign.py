from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from quantbot.ml.four_hour_extrema_lstm import (
    DEFAULT_SEED,
    FEATURE_COUNT,
    PAIR_COUNT,
    QUANTILE_LEVELS,
    FourHourExtremaPredictions,
)
from quantbot.research.four_hour_extrema import CausalExtremaFeatures, ExtremaTargets

BASE_FEATURE_COUNT = 44
APPENDED_FEATURE_NAMES = (
    "median_range_240_bps",
    "close_location_240",
    "minutes_since_low_240_scaled",
    "minutes_since_high_240_scaled",
)


@dataclass(frozen=True)
class FourHourFeaturePanel:
    features: NDArray[np.float32]
    availability: NDArray[np.bool_]
    feature_names: tuple[str, ...]


@dataclass(frozen=True)
class DenseExtremaSupervision:
    entry_targets: NDArray[np.float32]
    exit_targets: NDArray[np.float32]
    net_targets_bps: NDArray[np.float32]
    entry_mask: NDArray[np.bool_]
    exit_mask: NDArray[np.bool_]
    quantile_mask: NDArray[np.bool_]
    event_mask: NDArray[np.bool_]
    end_indices: NDArray[np.int64]
    reducer_metadata: DenseReducerMetadata


@dataclass(frozen=True)
class DenseReducerMetadata:
    entry_reducer: str
    exit_reducer: str
    net_reducer: str
    entry_overlap_writes: int
    exit_overlap_writes: int
    entry_conflicting_cells: int
    exit_conflicting_cells: int
    net_conflicting_cells: int
    limitation: str

    def to_dict(self) -> dict[str, object]:
        return {
            "entry_reducer": self.entry_reducer,
            "exit_reducer": self.exit_reducer,
            "net_reducer": self.net_reducer,
            "entry_overlap_writes": self.entry_overlap_writes,
            "exit_overlap_writes": self.exit_overlap_writes,
            "entry_conflicting_cells": self.entry_conflicting_cells,
            "exit_conflicting_cells": self.exit_conflicting_cells,
            "net_conflicting_cells": self.net_conflicting_cells,
            "limitation": self.limitation,
        }


@dataclass(frozen=True)
class EventGroupSelection:
    event_mask: NDArray[np.bool_]
    end_indices: NDArray[np.int64]
    selected_groups: tuple[tuple[int, int], ...]
    selected_supervision_rows: int
    total_groups: int
    maximum_rows: int
    seed: int

    @property
    def selected_group_count(self) -> int:
        return len(self.selected_groups)


@dataclass(frozen=True)
class PredictiveMetrics:
    entry_count: int
    exit_count: int
    quantile_count: int
    entry_brier: float | None
    exit_brier: float | None
    entry_ece: float | None
    exit_ece: float | None
    quantile_pinball_bps: tuple[float | None, ...]
    mean_quantile_pinball_bps: float | None
    quantile_coverage: tuple[float | None, ...]
    mean_absolute_coverage_error: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "entry_count": self.entry_count,
            "exit_count": self.exit_count,
            "quantile_count": self.quantile_count,
            "entry_brier": self.entry_brier,
            "exit_brier": self.exit_brier,
            "entry_ece": self.entry_ece,
            "exit_ece": self.exit_ece,
            "quantile_pinball_bps": {
                f"q{int(level * 100):02d}": value
                for level, value in zip(
                    QUANTILE_LEVELS, self.quantile_pinball_bps, strict=True
                )
            },
            "mean_quantile_pinball_bps": self.mean_quantile_pinball_bps,
            "quantile_coverage": {
                f"q{int(level * 100):02d}": value
                for level, value in zip(
                    QUANTILE_LEVELS, self.quantile_coverage, strict=True
                )
            },
            "mean_absolute_coverage_error": self.mean_absolute_coverage_error,
        }


@dataclass(frozen=True)
class PolicyThresholds:
    entry_probability: float
    exit_probability: float
    q10_net_bps: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.entry_probability <= 1.0:
            raise ValueError("entry_probability must be in [0, 1]")
        if not 0.0 <= self.exit_probability <= 1.0:
            raise ValueError("exit_probability must be in [0, 1]")
        if not math.isfinite(self.q10_net_bps):
            raise ValueError("q10_net_bps must be finite")


@dataclass(frozen=True)
class PolicySelectionCriteria:
    calibration_cost_bps: float = 31.0
    minimum_trades: int = 10
    minimum_compounded_return_bps: float = 0.0
    maximum_drawdown_bps: float = 500.0
    maximum_pair_trade_share: float = 0.50

    def __post_init__(self) -> None:
        if self.calibration_cost_bps < 0.0 or not math.isfinite(
            self.calibration_cost_bps
        ):
            raise ValueError("calibration_cost_bps must be finite and non-negative")
        if self.minimum_trades < 0:
            raise ValueError("minimum_trades cannot be negative")
        if not math.isfinite(self.minimum_compounded_return_bps):
            raise ValueError("minimum_compounded_return_bps must be finite")
        if self.maximum_drawdown_bps < 0.0 or not math.isfinite(
            self.maximum_drawdown_bps
        ):
            raise ValueError("maximum_drawdown_bps must be finite and non-negative")
        if not 0.0 <= self.maximum_pair_trade_share <= 1.0:
            raise ValueError("maximum_pair_trade_share must be in [0, 1]")


@dataclass(frozen=True)
class PolicyEvaluation:
    thresholds: PolicyThresholds
    round_trip_cost_bps: float
    trade_count: int
    compounded_return_bps: float
    sum_net_bps: float
    maximum_drawdown_bps: float
    maximum_pair_trade_share: float

    def __post_init__(self) -> None:
        finite = (
            self.round_trip_cost_bps,
            self.compounded_return_bps,
            self.sum_net_bps,
            self.maximum_drawdown_bps,
            self.maximum_pair_trade_share,
        )
        if not all(math.isfinite(value) for value in finite):
            raise ValueError("policy evaluation metrics must be finite")
        if self.round_trip_cost_bps < 0.0:
            raise ValueError("round_trip_cost_bps cannot be negative")
        if self.trade_count < 0:
            raise ValueError("trade_count cannot be negative")
        if self.maximum_drawdown_bps < 0.0:
            raise ValueError("maximum_drawdown_bps cannot be negative")
        if not 0.0 <= self.maximum_pair_trade_share <= 1.0:
            raise ValueError("maximum_pair_trade_share must be in [0, 1]")


@dataclass(frozen=True)
class PolicySelection:
    selected: PolicyEvaluation | None
    best_active_diagnostic: PolicyEvaluation | None
    eligible_count: int

    @property
    def no_trade(self) -> bool:
        return self.selected is None


def _require_shape(name: str, values: np.ndarray, shape: tuple[int, ...]) -> None:
    if values.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")


def build_48_feature_panel(
    base_features: np.ndarray,
    extrema: CausalExtremaFeatures,
    *,
    base_availability: np.ndarray | None = None,
    base_feature_names: Sequence[str] | None = None,
) -> FourHourFeaturePanel:
    """Append the four frozen causal extrema fields to a base 44-feature panel."""

    base = np.asarray(base_features)
    if base.ndim != 3 or base.shape[1:] != (PAIR_COUNT, BASE_FEATURE_COUNT):
        raise ValueError(
            f"base_features must have shape [T, {PAIR_COUNT}, {BASE_FEATURE_COUNT}]"
        )
    if base.dtype != np.dtype("float32"):
        raise ValueError("base_features must use float32 dtype")
    rows = len(base)
    panel_shape = (rows, PAIR_COUNT)
    valid = np.asarray(extrema.valid, dtype=bool)
    _require_shape("extrema.valid", valid, panel_shape)
    appended_columns = (
        np.asarray(extrema.range4_bps, dtype=np.float64),
        np.asarray(extrema.close_location, dtype=np.float64),
        np.asarray(extrema.low_age_fraction, dtype=np.float64),
        np.asarray(extrema.high_age_fraction, dtype=np.float64),
    )
    for name, values in zip(APPENDED_FEATURE_NAMES, appended_columns, strict=True):
        _require_shape(name, values, panel_shape)
        if bool(np.any(valid & ~np.isfinite(values))):
            raise ValueError(f"valid extrema feature {name!r} must be finite")
    appended = np.stack(appended_columns, axis=-1).astype(np.float32)

    finite_base = np.all(np.isfinite(base), axis=-1)
    if base_availability is None:
        base_available = finite_base
    else:
        base_available = np.asarray(base_availability, dtype=bool)
        _require_shape("base_availability", base_available, panel_shape)
        if bool(np.any(base_available & ~finite_base)):
            raise ValueError("available base features must be finite")
    appended_finite = np.all(np.isfinite(appended), axis=-1)
    availability = base_available & valid & appended_finite
    features = np.concatenate((base, appended), axis=-1).astype(np.float32, copy=False)
    if features.shape != (rows, PAIR_COUNT, FEATURE_COUNT):
        raise RuntimeError("constructed feature panel does not match the frozen schema")

    if base_feature_names is None:
        names = tuple(f"base_feature_{index:02d}" for index in range(BASE_FEATURE_COUNT))
    else:
        names = tuple(str(name) for name in base_feature_names)
        if len(names) != BASE_FEATURE_COUNT or len(set(names)) != len(names):
            raise ValueError("base_feature_names must contain 44 unique names")
        if any(not name for name in names):
            raise ValueError("base feature names cannot be empty")
    return FourHourFeaturePanel(
        features=features,
        availability=np.asarray(availability, dtype=bool),
        feature_names=names + APPENDED_FEATURE_NAMES,
    )


def _validate_target_schema(targets: ExtremaTargets) -> tuple[int, int]:
    event_mask = np.asarray(targets.event_mask)
    if event_mask.ndim != 2 or event_mask.shape[1] != PAIR_COUNT:
        raise ValueError(f"event_mask must have shape [T, {PAIR_COUNT}]")
    rows, pairs = event_mask.shape
    panel = (rows, pairs)
    points = (rows, pairs, 3)
    matrix = (rows, pairs, 3, 3)
    fields = (
        ("event_valid", np.asarray(targets.event_valid), panel),
        ("no_opportunity", np.asarray(targets.no_opportunity), panel),
        ("entry_indices", np.asarray(targets.entry_indices), points),
        ("entry_available", np.asarray(targets.entry_available), points),
        ("peak_indices", np.asarray(targets.peak_indices), panel),
        ("exit_indices", np.asarray(targets.exit_indices), points),
        ("net21_bps", np.asarray(targets.net21_bps), matrix),
        ("joint_acceptable", np.asarray(targets.joint_acceptable), matrix),
        ("entry_acceptable", np.asarray(targets.entry_acceptable), points),
        ("exit_acceptable", np.asarray(targets.exit_acceptable), points),
        ("best_entry_net21_bps", np.asarray(targets.best_entry_net21_bps), points),
    )
    for name, values, expected in fields:
        _require_shape(name, values, expected)
    return rows, pairs


def _complete_event_mask(targets: ExtremaTargets) -> NDArray[np.bool_]:
    complete = np.asarray(targets.event_mask, dtype=bool) & np.asarray(
        targets.event_valid, dtype=bool
    )
    return np.asarray(complete, dtype=bool)


def _group_decision_rows(targets: ExtremaTargets, anchor: int, pair: int) -> tuple[int, ...]:
    rows = len(targets.event_mask)
    entry_indices = np.asarray(targets.entry_indices[anchor, pair], dtype=np.int64)
    entry_available = np.asarray(targets.entry_available[anchor, pair], dtype=bool)
    exit_indices = np.asarray(targets.exit_indices[anchor, pair], dtype=np.int64)
    entry_decisions = entry_indices[entry_available] - 1
    exit_decisions = exit_indices - 1
    decisions = np.concatenate((entry_decisions, exit_decisions))
    if len(decisions) == 0 or bool(np.any((decisions < 0) | (decisions >= rows))):
        raise ValueError("complete event contains invalid decision-row indices")
    return tuple(sorted(set(int(value) for value in decisions)))


def _group_digest(seed: int, anchor_time_ns: int, pair: int) -> bytes:
    payload = f"{seed}|{anchor_time_ns}|{pair}".encode()
    return hashlib.sha256(payload).digest()


def select_complete_event_groups(
    targets: ExtremaTargets,
    *,
    maximum_rows: int,
    seed: int = DEFAULT_SEED,
) -> EventGroupSelection:
    """Select whole anchor/pair groups while capping unique model decision rows."""

    rows, _ = _validate_target_schema(targets)
    if maximum_rows < 1:
        raise ValueError("maximum_rows must be positive")
    complete = _complete_event_mask(targets)
    anchors, pairs = np.nonzero(complete)
    groups = [(int(anchor), int(pair)) for anchor, pair in zip(anchors, pairs, strict=True)]
    events = {(event.anchor_index, event.pair_index): event for event in targets.events}
    if len(events) != len(targets.events) or set(events) != set(groups):
        raise ValueError("targets.events must describe every complete anchor/pair group exactly")
    group_rows = {
        group: _group_decision_rows(targets, group[0], group[1]) for group in groups
    }
    all_rows = sorted({row for decision_rows in group_rows.values() for row in decision_rows})
    selected_rows: set[int]
    selected_supervision_rows: int
    if len(all_rows) <= maximum_rows:
        selected_groups = groups
        selected_rows = set(all_rows)
        selected_supervision_rows = len(selected_rows)
    else:
        ordered = sorted(
            groups,
            key=lambda group: (
                _group_digest(seed, events[group].anchor_time_ns, group[1]),
                events[group].anchor_time_ns,
                group[1],
            ),
        )
        selected_groups = []
        selected_rows = set()
        for group in ordered:
            candidate_rows = set(group_rows[group])
            combined_rows = selected_rows | candidate_rows
            if len(combined_rows) > maximum_rows:
                break
            selected_groups.append(group)
            selected_rows = combined_rows
        selected_supervision_rows = len(selected_rows)
    selected_groups.sort()
    selected_mask = np.zeros((rows, PAIR_COUNT), dtype=bool)
    for anchor, pair in selected_groups:
        selected_mask[anchor, pair] = True
    return EventGroupSelection(
        event_mask=selected_mask,
        end_indices=np.asarray(sorted(selected_rows), dtype=np.int64),
        selected_groups=tuple(selected_groups),
        selected_supervision_rows=selected_supervision_rows,
        total_groups=len(groups),
        maximum_rows=maximum_rows,
        seed=seed,
    )


def dense_supervision_from_targets(
    targets: ExtremaTargets,
    *,
    selected_event_mask: np.ndarray | None = None,
) -> DenseExtremaSupervision:
    """Align next-open executions to their preceding model decision rows."""

    rows, _ = _validate_target_schema(targets)
    complete = _complete_event_mask(targets)
    if selected_event_mask is None:
        selected = complete
    else:
        selected = np.asarray(selected_event_mask, dtype=bool)
        _require_shape("selected_event_mask", selected, complete.shape)
        if bool(np.any(selected & ~complete)):
            raise ValueError("selected_event_mask contains an incomplete event")
    anchors, pairs = np.nonzero(selected)

    entry_targets = np.zeros((rows, PAIR_COUNT), dtype=np.float32)
    exit_targets = np.zeros_like(entry_targets)
    net_targets = np.zeros_like(entry_targets)
    entry_mask = np.zeros((rows, PAIR_COUNT), dtype=bool)
    exit_mask = np.zeros_like(entry_mask)
    quantile_mask = np.zeros_like(entry_mask)
    entry_write_count = np.zeros((rows, PAIR_COUNT), dtype=np.int32)
    entry_positive_count = np.zeros_like(entry_write_count)
    exit_write_count = np.zeros_like(entry_write_count)
    exit_positive_count = np.zeros_like(entry_write_count)
    net_minimum = np.full((rows, PAIR_COUNT), np.inf, dtype=np.float64)
    net_maximum = np.full((rows, PAIR_COUNT), -np.inf, dtype=np.float64)

    if len(anchors):
        entry_indices = np.asarray(targets.entry_indices[anchors, pairs], dtype=np.int64)
        entry_available = np.asarray(targets.entry_available[anchors, pairs], dtype=bool)
        entry_acceptable = np.asarray(targets.entry_acceptable[anchors, pairs], dtype=bool)
        best_net = np.asarray(targets.best_entry_net21_bps[anchors, pairs], dtype=np.float64)
        entry_pair = np.broadcast_to(pairs[:, None], entry_indices.shape)
        valid_entry = entry_available
        entry_decision = entry_indices[valid_entry] - 1
        entry_pair_flat = entry_pair[valid_entry]
        if bool(
            np.any((entry_decision < 0) | (entry_decision >= rows))
            or np.any(~np.isfinite(best_net[valid_entry]))
        ):
            raise ValueError("complete event contains invalid entry supervision")
        np.logical_or.at(entry_mask, (entry_decision, entry_pair_flat), True)
        np.add.at(entry_write_count, (entry_decision, entry_pair_flat), 1)
        np.add.at(
            entry_positive_count,
            (entry_decision, entry_pair_flat),
            entry_acceptable[valid_entry].astype(np.int32),
        )
        np.logical_or.at(
            entry_targets,
            (entry_decision, entry_pair_flat),
            entry_acceptable[valid_entry].astype(np.float32),
        )
        np.logical_or.at(quantile_mask, (entry_decision, entry_pair_flat), True)
        net_accumulator = np.full((rows, PAIR_COUNT), -np.inf, dtype=np.float64)
        np.maximum.at(
            net_accumulator,
            (entry_decision, entry_pair_flat),
            best_net[valid_entry],
        )
        np.minimum.at(
            net_minimum,
            (entry_decision, entry_pair_flat),
            best_net[valid_entry],
        )
        np.maximum.at(
            net_maximum,
            (entry_decision, entry_pair_flat),
            best_net[valid_entry],
        )
        net_targets[quantile_mask] = net_accumulator[quantile_mask].astype(np.float32)

        exit_indices = np.asarray(targets.exit_indices[anchors, pairs], dtype=np.int64)
        exit_acceptable = np.asarray(targets.exit_acceptable[anchors, pairs], dtype=bool)
        exit_pair = np.broadcast_to(pairs[:, None], exit_indices.shape)
        exit_decision = exit_indices.reshape(-1) - 1
        exit_pair_flat = exit_pair.reshape(-1)
        if bool(np.any((exit_decision < 0) | (exit_decision >= rows))):
            raise ValueError("complete event contains invalid exit supervision")
        np.logical_or.at(exit_mask, (exit_decision, exit_pair_flat), True)
        np.add.at(exit_write_count, (exit_decision, exit_pair_flat), 1)
        np.add.at(
            exit_positive_count,
            (exit_decision, exit_pair_flat),
            exit_acceptable.reshape(-1).astype(np.int32),
        )
        np.logical_or.at(
            exit_targets,
            (exit_decision, exit_pair_flat),
            exit_acceptable.reshape(-1).astype(np.float32),
        )

    end_indices = np.flatnonzero(
        np.any(entry_mask | exit_mask | quantile_mask, axis=1)
    ).astype(np.int64)
    entry_conflict = (entry_positive_count > 0) & (
        entry_positive_count < entry_write_count
    )
    exit_conflict = (exit_positive_count > 0) & (exit_positive_count < exit_write_count)
    net_conflict = (entry_write_count > 1) & ~np.isclose(
        net_minimum, net_maximum, rtol=0.0, atol=1e-6
    )
    reducer_metadata = DenseReducerMetadata(
        entry_reducer="logical_or",
        exit_reducer="logical_or",
        net_reducer="maximum_best_net_bps",
        entry_overlap_writes=int(np.maximum(entry_write_count - 1, 0).sum()),
        exit_overlap_writes=int(np.maximum(exit_write_count - 1, 0).sum()),
        entry_conflicting_cells=int(entry_conflict.sum()),
        exit_conflicting_cells=int(exit_conflict.sum()),
        net_conflicting_cells=int(net_conflict.sum()),
        limitation=(
            "The exit head is generic and has no event or held-position identity; duplicate "
            "event labels use logical OR. Position-specific profitability remains enforced by "
            "the paper backtest's strictly-positive current-net guard at 31 bps."
        ),
    )
    return DenseExtremaSupervision(
        entry_targets=entry_targets,
        exit_targets=exit_targets,
        net_targets_bps=net_targets,
        entry_mask=entry_mask,
        exit_mask=exit_mask,
        quantile_mask=quantile_mask,
        event_mask=np.asarray(selected, dtype=bool),
        end_indices=end_indices,
        reducer_metadata=reducer_metadata,
    )


def _masked_binary_metrics(
    probabilities: NDArray[np.float64],
    targets: NDArray[np.float64],
    mask: NDArray[np.bool_],
    calibration_bins: int,
) -> tuple[int, float | None, float | None]:
    selected_probability = probabilities[mask]
    selected_target = targets[mask]
    count = len(selected_probability)
    if count == 0:
        return 0, None, None
    if bool(
        np.any(~np.isfinite(selected_probability))
        or np.any((selected_probability < 0.0) | (selected_probability > 1.0))
        or np.any(~np.isfinite(selected_target))
        or np.any((selected_target < 0.0) | (selected_target > 1.0))
    ):
        raise ValueError("valid probabilities and binary targets must be finite and in [0, 1]")
    brier = float(np.mean(np.square(selected_probability - selected_target)))
    bin_index = np.minimum(
        (selected_probability * calibration_bins).astype(np.int64), calibration_bins - 1
    )
    ece = 0.0
    for index in range(calibration_bins):
        in_bin = bin_index == index
        if bool(np.any(in_bin)):
            weight = float(np.mean(in_bin))
            gap = abs(
                float(np.mean(selected_probability[in_bin]))
                - float(np.mean(selected_target[in_bin]))
            )
            ece += weight * gap
    return count, brier, ece


def _validate_dense_supervision(supervision: DenseExtremaSupervision) -> int:
    entry_targets = np.asarray(supervision.entry_targets)
    if entry_targets.ndim != 2 or entry_targets.shape[1] != PAIR_COUNT:
        raise ValueError(f"dense supervision must have shape [T, {PAIR_COUNT}]")
    expected = entry_targets.shape
    fields = (
        ("exit_targets", np.asarray(supervision.exit_targets)),
        ("net_targets_bps", np.asarray(supervision.net_targets_bps)),
        ("entry_mask", np.asarray(supervision.entry_mask)),
        ("exit_mask", np.asarray(supervision.exit_mask)),
        ("quantile_mask", np.asarray(supervision.quantile_mask)),
        ("event_mask", np.asarray(supervision.event_mask)),
    )
    for name, values in fields:
        _require_shape(name, values, expected)
    return len(entry_targets)


def compute_predictive_metrics(
    predictions: FourHourExtremaPredictions,
    supervision: DenseExtremaSupervision,
    *,
    calibration_bins: int = 10,
) -> PredictiveMetrics:
    if calibration_bins < 1:
        raise ValueError("calibration_bins must be positive")
    indices = np.asarray(predictions.end_indices, dtype=np.int64)
    rows = _validate_dense_supervision(supervision)
    if len(indices) and (int(indices.min()) < 0 or int(indices.max()) >= rows):
        raise IndexError("prediction end index is outside the supervision panel")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("prediction end indices must be unique")
    prediction_shape = (len(indices), PAIR_COUNT)
    entry_probability = np.asarray(predictions.entry_probability, dtype=np.float64)
    exit_probability = np.asarray(predictions.exit_probability, dtype=np.float64)
    quantiles = np.asarray(predictions.net_quantiles_bps, dtype=np.float64)
    _require_shape("entry_probability", entry_probability, prediction_shape)
    _require_shape("exit_probability", exit_probability, prediction_shape)
    _require_shape(
        "net_quantiles_bps", quantiles, (*prediction_shape, len(QUANTILE_LEVELS))
    )

    entry_mask = np.asarray(supervision.entry_mask[indices], dtype=bool)
    exit_mask = np.asarray(supervision.exit_mask[indices], dtype=bool)
    quantile_mask = np.asarray(supervision.quantile_mask[indices], dtype=bool)
    entry_count, entry_brier, entry_ece = _masked_binary_metrics(
        entry_probability,
        np.asarray(supervision.entry_targets[indices], dtype=np.float64),
        entry_mask,
        calibration_bins,
    )
    exit_count, exit_brier, exit_ece = _masked_binary_metrics(
        exit_probability,
        np.asarray(supervision.exit_targets[indices], dtype=np.float64),
        exit_mask,
        calibration_bins,
    )

    target = np.asarray(supervision.net_targets_bps[indices], dtype=np.float64)
    quantile_count = int(np.sum(quantile_mask))
    if entry_count == 0 or exit_count == 0 or quantile_count == 0:
        raise ValueError("predictive metrics require non-empty entry, exit, and quantile masks")
    crossing = np.diff(quantiles, axis=-1) < 0.0
    if bool(np.any(crossing & quantile_mask[..., None])):
        raise ValueError("valid quantile forecasts must be monotone")
    pinball: list[float | None] = []
    coverage: list[float | None] = []
    for position, level in enumerate(QUANTILE_LEVELS):
        forecast = quantiles[..., position][quantile_mask]
        observed = target[quantile_mask]
        if len(observed) == 0:
            pinball.append(None)
            coverage.append(None)
            continue
        if bool(np.any(~np.isfinite(forecast)) or np.any(~np.isfinite(observed))):
            raise ValueError("valid quantile forecasts and targets must be finite")
        error = observed - forecast
        loss = np.maximum(level * error, (level - 1.0) * error)
        pinball.append(float(np.mean(loss)))
        coverage.append(float(np.mean(observed <= forecast)))
    finite_pinball = [value for value in pinball if value is not None]
    finite_coverage_error = [
        abs(value - level)
        for level, value in zip(QUANTILE_LEVELS, coverage, strict=True)
        if value is not None
    ]
    return PredictiveMetrics(
        entry_count=entry_count,
        exit_count=exit_count,
        quantile_count=quantile_count,
        entry_brier=entry_brier,
        exit_brier=exit_brier,
        entry_ece=entry_ece,
        exit_ece=exit_ece,
        quantile_pinball_bps=tuple(pinball),
        mean_quantile_pinball_bps=float(np.mean(finite_pinball)),
        quantile_coverage=tuple(coverage),
        mean_absolute_coverage_error=float(np.mean(finite_coverage_error)),
    )


def enumerate_policy_thresholds(
    entry_probability_thresholds: Sequence[float],
    exit_probability_thresholds: Sequence[float],
    q10_net_thresholds_bps: Sequence[float],
) -> tuple[PolicyThresholds, ...]:
    entries = sorted(set(float(value) for value in entry_probability_thresholds))
    exits = sorted(set(float(value) for value in exit_probability_thresholds))
    q10_values = sorted(set(float(value) for value in q10_net_thresholds_bps))
    if not entries or not exits or not q10_values:
        raise ValueError("each policy-threshold dimension must be non-empty")
    return tuple(
        PolicyThresholds(entry, exit_threshold, q10)
        for entry, exit_threshold, q10 in itertools.product(entries, exits, q10_values)
    )


def policy_is_eligible(
    evaluation: PolicyEvaluation,
    criteria: PolicySelectionCriteria,
) -> bool:
    return bool(
        math.isclose(
            evaluation.round_trip_cost_bps,
            criteria.calibration_cost_bps,
            rel_tol=0.0,
            abs_tol=1e-9,
        )
        and evaluation.trade_count >= criteria.minimum_trades
        and evaluation.compounded_return_bps
        > criteria.minimum_compounded_return_bps
        and evaluation.maximum_drawdown_bps <= criteria.maximum_drawdown_bps
        and evaluation.maximum_pair_trade_share <= criteria.maximum_pair_trade_share
    )


def _matches_calibration_cost(
    evaluation: PolicyEvaluation, criteria: PolicySelectionCriteria
) -> bool:
    return math.isclose(
        evaluation.round_trip_cost_bps,
        criteria.calibration_cost_bps,
        rel_tol=0.0,
        abs_tol=1e-9,
    )


def policy_order_key(evaluation: PolicyEvaluation) -> tuple[float, ...]:
    """Ascending key implementing the frozen best-to-worst policy order."""

    thresholds = evaluation.thresholds
    return (
        -evaluation.compounded_return_bps,
        -evaluation.sum_net_bps,
        evaluation.maximum_drawdown_bps,
        -float(evaluation.trade_count),
        -thresholds.entry_probability,
        -thresholds.exit_probability,
        -thresholds.q10_net_bps,
    )


def order_policy_evaluations(
    evaluations: Sequence[PolicyEvaluation],
) -> tuple[PolicyEvaluation, ...]:
    return tuple(sorted(evaluations, key=policy_order_key))


def select_policy_evaluation(
    evaluations: Sequence[PolicyEvaluation],
    criteria: PolicySelectionCriteria,
) -> PolicySelection:
    calibration_rows = tuple(
        evaluation
        for evaluation in evaluations
        if _matches_calibration_cost(evaluation, criteria)
    )
    ordered = order_policy_evaluations(calibration_rows)
    eligible = tuple(
        evaluation for evaluation in ordered if policy_is_eligible(evaluation, criteria)
    )
    return PolicySelection(
        selected=eligible[0] if eligible else None,
        best_active_diagnostic=ordered[0] if ordered else None,
        eligible_count=len(eligible),
    )
