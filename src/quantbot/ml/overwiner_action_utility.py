from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Final, Literal, cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from quantbot.ml.overwiner import PAIR_COUNT
from quantbot.ml.overwiner_cadence import (
    BASE_ROUND_TRIP_COST_BPS,
    TimingActionVocabulary,
)
from quantbot.ml.overwiner_set_target_store import OverWinerSetTargetStore

ACTION_QUANTILE_LEVELS: Final[tuple[float, ...]] = (0.10, 0.25, 0.50, 0.75, 0.90)
ACTION_COORDINATE_NAMES: Final[tuple[str, ...]] = (
    "entry_delay",
    "exit_offset",
    "holding_time",
    "reservation_time",
)
ACTION_TARGET_SCALE_BPS: Final[float] = 100.0

ActionUtilityOutputs = dict[str, torch.Tensor]
ExpectedNetOutputs = dict[str, torch.Tensor]
LossReduction = Literal["mean", "sum"]


def _readonly_array(values: np.ndarray, dtype: np.dtype[Any]) -> np.ndarray:
    result = np.array(values, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _validate_quantile_levels(levels: Sequence[float]) -> tuple[float, ...]:
    normalized = tuple(float(level) for level in levels)
    if not normalized:
        raise ValueError("at least one action quantile level is required")
    if any(not np.isfinite(level) or not 0.0 < level < 1.0 for level in normalized):
        raise ValueError("action quantile levels must be finite and in (0, 1)")
    if any(
        right <= left
        for left, right in zip(normalized[:-1], normalized[1:], strict=True)
    ):
        raise ValueError("action quantile levels must be strictly increasing")
    return normalized


@dataclass(frozen=True)
class ActionCoordinateTable:
    """Validated action IDs and normalized timing coordinates.

    Positions are zero-based model indices. ``action_ids`` retain the persisted
    one-based vocabulary IDs so crossing the storage/model boundary is explicit.
    A reservation starts at the signal and ends at the declared exit close.
    """

    action_ids: np.ndarray
    entry_delay_minutes: np.ndarray
    exit_offset_minutes: np.ndarray
    maximum_lookahead_minutes: int

    def __post_init__(self) -> None:
        action_ids = np.asarray(self.action_ids)
        delays = np.asarray(self.entry_delay_minutes)
        exits = np.asarray(self.exit_offset_minutes)
        if action_ids.ndim != 1 or len(action_ids) < 1:
            raise ValueError("action_ids must be a non-empty vector")
        if delays.shape != action_ids.shape or exits.shape != action_ids.shape:
            raise ValueError("action coordinate vectors must have matching shapes")
        if (
            action_ids.dtype.kind not in "iu"
            or delays.dtype.kind not in "iu"
            or exits.dtype.kind not in "iu"
        ):
            raise TypeError("action IDs and timing coordinates must use integer dtypes")
        expected = np.arange(1, len(action_ids) + 1, dtype=np.int64)
        if not np.array_equal(action_ids.astype(np.int64, copy=False), expected):
            raise ValueError("action IDs must be contiguous and one-based")
        if bool(np.any(delays < 0)) or bool(np.any(exits <= delays)):
            raise ValueError("each action exit must occur after its non-negative entry delay")
        if self.maximum_lookahead_minutes < 1:
            raise ValueError("maximum lookahead must be positive")
        if int(np.max(exits)) != self.maximum_lookahead_minutes:
            raise ValueError("maximum lookahead must equal the largest action exit offset")
        object.__setattr__(self, "action_ids", _readonly_array(action_ids, np.dtype("int16")))
        object.__setattr__(
            self,
            "entry_delay_minutes",
            _readonly_array(delays, np.dtype("int16")),
        )
        object.__setattr__(
            self,
            "exit_offset_minutes",
            _readonly_array(exits, np.dtype("int16")),
        )

    @classmethod
    def from_vocabulary(cls, vocabulary: TimingActionVocabulary) -> ActionCoordinateTable:
        return cls(
            action_ids=np.asarray(
                [action.action_id for action in vocabulary.actions], dtype=np.int16
            ),
            entry_delay_minutes=np.asarray(
                [action.entry_delay_minutes for action in vocabulary.actions],
                dtype=np.int16,
            ),
            exit_offset_minutes=np.asarray(
                [action.actual_exit_offset_minutes for action in vocabulary.actions],
                dtype=np.int16,
            ),
            maximum_lookahead_minutes=vocabulary.maximum_lookahead_minutes,
        )

    @classmethod
    def from_action_points(
        cls,
        action_points: Sequence[tuple[int, int]],
        *,
        maximum_lookahead_minutes: int | None = None,
    ) -> ActionCoordinateTable:
        points = tuple((int(delay), int(exit_offset)) for delay, exit_offset in action_points)
        if not points:
            raise ValueError("action_points must be non-empty")
        maximum = (
            max(exit_offset for _, exit_offset in points)
            if maximum_lookahead_minutes is None
            else int(maximum_lookahead_minutes)
        )
        return cls(
            action_ids=np.arange(1, len(points) + 1, dtype=np.int16),
            entry_delay_minutes=np.asarray([point[0] for point in points], dtype=np.int16),
            exit_offset_minutes=np.asarray([point[1] for point in points], dtype=np.int16),
            maximum_lookahead_minutes=maximum,
        )

    @classmethod
    def from_manifest_actions(
        cls,
        actions: Sequence[Mapping[str, object]],
        *,
        maximum_lookahead_minutes: int,
    ) -> ActionCoordinateTable:
        points: list[tuple[int, int]] = []
        action_ids: list[int] = []
        for raw_action in actions:
            action_ids.append(int(cast(int, raw_action.get("action_id", -1))))
            points.append(
                (
                    int(cast(int, raw_action.get("entry_delay_minutes", -1))),
                    int(
                        cast(
                            int,
                            raw_action.get("actual_exit_offset_minutes", -1),
                        )
                    ),
                )
            )
        result = cls.from_action_points(
            points,
            maximum_lookahead_minutes=maximum_lookahead_minutes,
        )
        if action_ids != list(range(1, result.action_count + 1)):
            raise ValueError("manifest action IDs must be contiguous and one-based")
        return result

    @property
    def action_count(self) -> int:
        return len(self.action_ids)

    @property
    def holding_minutes(self) -> np.ndarray:
        values = self.exit_offset_minutes - self.entry_delay_minutes
        return _readonly_array(values, np.dtype("int16"))

    @property
    def reservation_minutes(self) -> np.ndarray:
        return self.exit_offset_minutes

    @property
    def normalized(self) -> np.ndarray:
        maximum_delay = max(1, int(np.max(self.entry_delay_minutes)))
        maximum_exit = self.maximum_lookahead_minutes
        values = np.stack(
            (
                self.entry_delay_minutes.astype(np.float32) / maximum_delay,
                self.exit_offset_minutes.astype(np.float32) / maximum_exit,
                self.holding_minutes.astype(np.float32) / maximum_exit,
                self.reservation_minutes.astype(np.float32) / maximum_exit,
            ),
            axis=-1,
        )
        if values.shape != (self.action_count, len(ACTION_COORDINATE_NAMES)) or not bool(
            np.isfinite(values).all()
        ):
            raise RuntimeError("normalized action coordinates are malformed")
        if bool(np.any((values < 0.0) | (values > 1.0))):
            raise RuntimeError("normalized action coordinates must remain in [0, 1]")
        return _readonly_array(values, np.dtype("float32"))


def validate_action_coordinates_against_store(
    store: OverWinerSetTargetStore,
    coordinates: ActionCoordinateTable,
) -> None:
    surface = store.manifest.get("surface_schema")
    vocabulary = store.manifest.get("vocabulary")
    if not isinstance(surface, Mapping) or not isinstance(vocabulary, Mapping):
        raise ValueError("set-target store lacks surface/vocabulary metadata")
    declared_cost = float(cast(float, surface.get("base_round_trip_cost_bps", -1.0)))
    if declared_cost != BASE_ROUND_TRIP_COST_BPS:
        raise ValueError("action-return store must declare exactly 21 bps round-trip cost")
    if int(cast(int, surface.get("maximum_lookahead_minutes", -1))) != (
        coordinates.maximum_lookahead_minutes
    ):
        raise ValueError("action coordinates do not match the store lookahead")
    raw_actions = vocabulary.get("actions")
    if not isinstance(raw_actions, Sequence) or isinstance(raw_actions, (str, bytes)):
        raise ValueError("set-target vocabulary actions must be a sequence")
    if len(raw_actions) != coordinates.action_count:
        raise ValueError("action coordinates do not match the store action count")
    for position, raw_action in enumerate(raw_actions):
        if not isinstance(raw_action, Mapping):
            raise ValueError("set-target vocabulary action must be an object")
        expected = (
            int(coordinates.action_ids[position]),
            int(coordinates.entry_delay_minutes[position]),
            int(coordinates.exit_offset_minutes[position]),
        )
        observed = (
            int(cast(int, raw_action.get("action_id", -1))),
            int(cast(int, raw_action.get("entry_delay_minutes", -1))),
            int(cast(int, raw_action.get("actual_exit_offset_minutes", -1))),
        )
        if observed != expected:
            raise ValueError("action coordinates do not match the persisted vocabulary")


def _normalize_action_positions(
    positions: np.ndarray | Sequence[int] | None,
    *,
    action_count: int,
) -> np.ndarray:
    if positions is None:
        result = np.arange(action_count, dtype=np.int64)
    else:
        raw = np.asarray(positions)
        if raw.ndim != 1 or len(raw) < 1 or raw.dtype.kind not in "iu":
            raise ValueError("action_positions must be a non-empty integer vector")
        result = np.asarray(raw, dtype=np.int64)
    if bool(np.any((result < 0) | (result >= action_count))):
        raise IndexError("action position is outside the coordinate table")
    if len(np.unique(result)) != len(result):
        raise ValueError("action positions must be unique")
    return _readonly_array(result, np.dtype("int64"))


@dataclass(frozen=True)
class ActionReturnChunk:
    decision_indices: np.ndarray
    action_positions: np.ndarray
    net_bps: np.ndarray
    valid: np.ndarray

    def __post_init__(self) -> None:
        decisions = np.asarray(self.decision_indices)
        positions = np.asarray(self.action_positions)
        net = np.asarray(self.net_bps)
        valid = np.asarray(self.valid)
        if decisions.ndim != 1 or decisions.dtype != np.dtype("int64") or len(decisions) < 1:
            raise ValueError("decision_indices must be a non-empty int64 vector")
        if len(decisions) > 1 and bool(np.any(np.diff(decisions) != 1)):
            raise ValueError("decision indices must be contiguous")
        if positions.ndim != 1 or positions.dtype != np.dtype("int64") or len(positions) < 1:
            raise ValueError("action_positions must be a non-empty int64 vector")
        expected_shape = (len(decisions), PAIR_COUNT, len(positions))
        if net.shape != expected_shape or net.dtype != np.dtype("float32"):
            raise ValueError("net_bps must have float32 shape [time, 10, actions]")
        if valid.shape != expected_shape or valid.dtype != np.dtype("bool"):
            raise ValueError("valid must have bool shape [time, 10, actions]")
        if bool(np.any(valid & ~np.isfinite(net))):
            raise ValueError("valid action returns must be finite")
        if bool(np.any(~valid & ~np.isnan(net))):
            raise ValueError("invalid action-return cells must be NaN")


def build_action_return_chunk(
    store: OverWinerSetTargetStore,
    coordinates: ActionCoordinateTable,
    *,
    start: int,
    stop: int,
    action_positions: np.ndarray | Sequence[int] | None = None,
    round_trip_cost_bps: float = BASE_ROUND_TRIP_COST_BPS,
) -> ActionReturnChunk:
    """Calculate exact future action returns only for one bounded decision chunk."""

    validate_action_coordinates_against_store(store, coordinates)
    return build_action_return_chunk_from_arrays(
        open_prices=store.open_prices,
        close_prices=store.close_prices,
        target_valid=store.target_valid,
        coordinates=coordinates,
        start=start,
        stop=stop,
        action_positions=action_positions,
        round_trip_cost_bps=round_trip_cost_bps,
    )


def build_action_return_chunk_from_arrays(
    *,
    open_prices: np.ndarray,
    close_prices: np.ndarray,
    target_valid: np.ndarray,
    coordinates: ActionCoordinateTable,
    start: int,
    stop: int,
    action_positions: np.ndarray | Sequence[int] | None = None,
    round_trip_cost_bps: float = BASE_ROUND_TRIP_COST_BPS,
) -> ActionReturnChunk:
    """Calculate one chunk from already-bounded array views.

    Passing prefix views lets a campaign impose a hard data-access ceiling. An
    accidental future index then fails against the shorter arrays before any
    mmap page outside that prefix can be read.
    """

    if round_trip_cost_bps != BASE_ROUND_TRIP_COST_BPS:
        raise ValueError("action targets must subtract exactly 21 bps once")
    opens = np.asarray(open_prices)
    closes = np.asarray(close_prices)
    validity = np.asarray(target_valid)
    if opens.ndim != 2 or opens.shape[1] != PAIR_COUNT:
        raise ValueError("open_prices must have shape [time, 10]")
    if closes.shape != opens.shape:
        raise ValueError("close_prices must match open_prices")
    if validity.shape != opens.shape or validity.dtype != np.dtype("bool"):
        raise ValueError("target_valid must have bool shape [time, 10]")
    if opens.dtype.kind not in "fiu" or closes.dtype.kind not in "fiu":
        raise TypeError("open_prices and close_prices must use numeric dtypes")
    row_count = len(opens)
    if not 0 <= start < stop <= row_count:
        raise IndexError("invalid action-return decision range")
    positions = _normalize_action_positions(
        action_positions,
        action_count=coordinates.action_count,
    )
    decisions = np.arange(start, stop, dtype=np.int64)
    delays = coordinates.entry_delay_minutes[positions].astype(np.int64, copy=False)
    exits = coordinates.exit_offset_minutes[positions].astype(np.int64, copy=False)
    entry_indices = decisions[:, None] + delays[None, :] + 1
    exit_indices = decisions[:, None] + exits[None, :]
    in_bounds = (entry_indices < row_count) & (exit_indices < row_count)
    safe_entries = np.minimum(entry_indices, row_count - 1)
    safe_exits = np.minimum(exit_indices, row_count - 1)

    entry_prices = np.asarray(opens[safe_entries], dtype=np.float64).transpose(0, 2, 1)
    exit_prices = np.asarray(closes[safe_exits], dtype=np.float64).transpose(0, 2, 1)
    pair_valid = np.asarray(validity[start:stop], dtype=bool)
    valid = pair_valid[..., None] & in_bounds[:, None, :]
    invalid_prices = valid & (
        ~np.isfinite(entry_prices)
        | ~np.isfinite(exit_prices)
        | (entry_prices <= 0.0)
        | (exit_prices <= 0.0)
    )
    if bool(np.any(invalid_prices)):
        raise ValueError("valid action targets require finite positive execution prices")
    with np.errstate(divide="ignore", invalid="ignore"):
        net = (exit_prices / entry_prices - 1.0) * 10_000.0 - round_trip_cost_bps
    net = np.where(valid, net, np.nan).astype(np.float32)
    return ActionReturnChunk(
        decision_indices=decisions,
        action_positions=positions,
        net_bps=net,
        valid=np.asarray(valid, dtype=bool),
    )


@dataclass(frozen=True)
class ActionUtilityHeadConfig:
    representation_size: int = 64
    pair_count: int = PAIR_COUNT
    factor_rank: int = 12
    coordinate_hidden_size: int = 32
    quantile_levels: tuple[float, ...] = ACTION_QUANTILE_LEVELS
    target_scale_bps: float = ACTION_TARGET_SCALE_BPS
    seed: int = 20260730

    def __post_init__(self) -> None:
        if self.pair_count != PAIR_COUNT:
            raise ValueError("action utility requires exactly ten pairs")
        if min(self.representation_size, self.factor_rank, self.coordinate_hidden_size) < 1:
            raise ValueError("action utility model dimensions must be positive")
        if not np.isfinite(self.target_scale_bps) or self.target_scale_bps <= 0.0:
            raise ValueError("target_scale_bps must be finite and positive")
        object.__setattr__(self, "quantile_levels", _validate_quantile_levels(self.quantile_levels))


def _torch_action_positions(
    positions: torch.Tensor | None,
    *,
    action_count: int,
    device: torch.device,
) -> torch.Tensor:
    if positions is None:
        return torch.arange(action_count, dtype=torch.int64, device=device)
    if positions.ndim != 1 or positions.numel() < 1:
        raise ValueError("action_positions must be a non-empty vector")
    if positions.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise TypeError("action_positions must use an integer dtype")
    normalized = positions.to(device=device, dtype=torch.int64)
    if bool(((normalized < 0) | (normalized >= action_count)).any()):
        raise IndexError("action position is outside the model vocabulary")
    if int(torch.unique(normalized).numel()) != int(normalized.numel()):
        raise ValueError("action positions must be unique")
    return normalized


def _monotone_quantiles(raw: torch.Tensor) -> torch.Tensor:
    base = raw[..., :1]
    if raw.shape[-1] == 1:
        return base
    increments = F.softplus(raw[..., 1:])
    return torch.cat((base, base + torch.cumsum(increments, dim=-1)), dim=-1)


class ActionCoordinateQuantileHead(nn.Module):
    """Low-rank coordinate/action head on a frozen causal pair representation."""

    action_coordinates: torch.Tensor

    def __init__(
        self,
        config: ActionUtilityHeadConfig,
        coordinates: ActionCoordinateTable,
    ) -> None:
        super().__init__()
        torch.manual_seed(config.seed)
        self.config = config
        self.action_count = coordinates.action_count
        self.register_buffer(
            "action_coordinates",
            torch.from_numpy(np.array(coordinates.normalized, copy=True)),
            persistent=True,
        )
        quantile_count = len(config.quantile_levels)
        factor_size = quantile_count * config.factor_rank
        self.context_projection = nn.Linear(config.representation_size, factor_size)
        self.coordinate_projection = nn.Sequential(
            nn.Linear(len(ACTION_COORDINATE_NAMES), config.coordinate_hidden_size),
            nn.GELU(),
            nn.Linear(config.coordinate_hidden_size, factor_size),
        )
        self.action_residual = nn.Parameter(
            torch.zeros(self.action_count, quantile_count, config.factor_rank)
        )
        self.coordinate_bias = nn.Linear(len(ACTION_COORDINATE_NAMES), quantile_count)
        self._initialize_parameters()

    def _initialize_parameters(self) -> None:
        nn.init.xavier_uniform_(self.context_projection.weight, gain=0.25)
        nn.init.zeros_(self.context_projection.bias)
        final_coordinate = cast(nn.Linear, self.coordinate_projection[-1])
        nn.init.xavier_uniform_(final_coordinate.weight, gain=0.25)
        nn.init.zeros_(final_coordinate.bias)
        nn.init.normal_(self.action_residual, mean=0.0, std=0.01)
        nn.init.zeros_(self.coordinate_bias.weight)
        with torch.no_grad():
            self.coordinate_bias.bias[0] = -0.5
            if len(self.config.quantile_levels) > 1:
                self.coordinate_bias.bias[1:] = -2.5

    def forward(
        self,
        representation: torch.Tensor,
        action_positions: torch.Tensor | None = None,
    ) -> ActionUtilityOutputs:
        if representation.ndim != 4:
            raise ValueError("representation must have shape [batch, time, 10, representation]")
        if representation.shape[2:] != (
            self.config.pair_count,
            self.config.representation_size,
        ):
            raise ValueError("representation does not match the action-head schema")
        if not torch.is_floating_point(representation):
            raise TypeError("representation must use a floating-point dtype")
        if not bool(torch.isfinite(representation).all()):
            raise ValueError("representation must contain only finite values")
        positions = _torch_action_positions(
            action_positions,
            action_count=self.action_count,
            device=representation.device,
        )
        coordinate_table = self.action_coordinates.to(
            device=representation.device,
            dtype=representation.dtype,
        )
        selected_coordinates = torch.index_select(coordinate_table, 0, positions)
        quantile_count = len(self.config.quantile_levels)
        context = self.context_projection(representation).reshape(
            *representation.shape[:-1],
            quantile_count,
            self.config.factor_rank,
        )
        coordinate_factors = self.coordinate_projection(selected_coordinates).reshape(
            len(positions),
            quantile_count,
            self.config.factor_rank,
        )
        residual = torch.index_select(self.action_residual, 0, positions).to(
            representation.dtype
        )
        action_factors = coordinate_factors + residual
        raw = torch.einsum("btpqr,aqr->btpaq", context, action_factors)
        raw = raw / math.sqrt(self.config.factor_rank)
        raw = raw + self.coordinate_bias(selected_coordinates)[None, None, None, :, :]
        return {"net_quantiles": _monotone_quantiles(raw)}

    def metadata(self) -> dict[str, Any]:
        return {
            "model_family": "overwiner_low_rank_action_coordinate_quantiles",
            "config": asdict(self.config),
            "action_count": self.action_count,
            "coordinate_names": list(ACTION_COORDINATE_NAMES),
            "output_units": "target_scale_bps",
        }


class ActionCoordinateExpectedNetHead(nn.Module):
    """Low-rank winsorized-mean head using the same action factorization."""

    action_coordinates: torch.Tensor

    def __init__(
        self,
        config: ActionUtilityHeadConfig,
        coordinates: ActionCoordinateTable,
    ) -> None:
        super().__init__()
        torch.manual_seed(config.seed)
        self.config = config
        self.action_count = coordinates.action_count
        self.register_buffer(
            "action_coordinates",
            torch.from_numpy(np.array(coordinates.normalized, copy=True)),
            persistent=True,
        )
        self.context_projection = nn.Linear(
            config.representation_size,
            config.factor_rank,
        )
        self.coordinate_projection = nn.Sequential(
            nn.Linear(len(ACTION_COORDINATE_NAMES), config.coordinate_hidden_size),
            nn.GELU(),
            nn.Linear(config.coordinate_hidden_size, config.factor_rank),
        )
        self.action_residual = nn.Parameter(
            torch.zeros(self.action_count, config.factor_rank)
        )
        self.coordinate_bias = nn.Linear(len(ACTION_COORDINATE_NAMES), 1)
        self._initialize_parameters()

    def _initialize_parameters(self) -> None:
        nn.init.xavier_uniform_(self.context_projection.weight, gain=0.25)
        nn.init.zeros_(self.context_projection.bias)
        final_coordinate = cast(nn.Linear, self.coordinate_projection[-1])
        nn.init.xavier_uniform_(final_coordinate.weight, gain=0.25)
        nn.init.zeros_(final_coordinate.bias)
        nn.init.normal_(self.action_residual, mean=0.0, std=0.01)
        nn.init.zeros_(self.coordinate_bias.weight)
        nn.init.constant_(
            self.coordinate_bias.bias,
            -BASE_ROUND_TRIP_COST_BPS / self.config.target_scale_bps,
        )

    def forward(
        self,
        representation: torch.Tensor,
        action_positions: torch.Tensor | None = None,
    ) -> ExpectedNetOutputs:
        if representation.ndim != 4:
            raise ValueError("representation must have shape [batch, time, 10, representation]")
        if representation.shape[2:] != (
            self.config.pair_count,
            self.config.representation_size,
        ):
            raise ValueError("representation does not match the expected-net schema")
        if not torch.is_floating_point(representation):
            raise TypeError("representation must use a floating-point dtype")
        if not bool(torch.isfinite(representation).all()):
            raise ValueError("representation must contain only finite values")
        positions = _torch_action_positions(
            action_positions,
            action_count=self.action_count,
            device=representation.device,
        )
        coordinate_table = self.action_coordinates.to(
            device=representation.device,
            dtype=representation.dtype,
        )
        selected_coordinates = torch.index_select(coordinate_table, 0, positions)
        context = self.context_projection(representation)
        coordinate_factors = self.coordinate_projection(selected_coordinates)
        residual = torch.index_select(self.action_residual, 0, positions).to(
            representation.dtype
        )
        action_factors = coordinate_factors + residual
        expected = torch.einsum("btpr,ar->btpa", context, action_factors)
        expected = expected / math.sqrt(self.config.factor_rank)
        expected = expected + self.coordinate_bias(selected_coordinates)[
            None, None, None, :, 0
        ]
        return {"expected_net": expected}

    def metadata(self) -> dict[str, Any]:
        return {
            "model_family": "overwiner_low_rank_action_coordinate_expected_net",
            "config": asdict(self.config),
            "action_count": self.action_count,
            "coordinate_names": list(ACTION_COORDINATE_NAMES),
            "target_definition": "conditional_mean_of_winsorized_net_bps",
            "output_units": "target_scale_bps",
        }


class PairActionConstantQuantileBaseline(nn.Module):
    """Train-only pair/action constants under the identical monotone quantile loss."""

    def __init__(
        self,
        action_count: int,
        *,
        quantile_levels: Sequence[float] = ACTION_QUANTILE_LEVELS,
        target_scale_bps: float = ACTION_TARGET_SCALE_BPS,
    ) -> None:
        super().__init__()
        if action_count < 1:
            raise ValueError("action_count must be positive")
        self.action_count = action_count
        self.quantile_levels = _validate_quantile_levels(quantile_levels)
        if not np.isfinite(target_scale_bps) or target_scale_bps <= 0.0:
            raise ValueError("target_scale_bps must be finite and positive")
        self.target_scale_bps = float(target_scale_bps)
        raw = torch.zeros(PAIR_COUNT, action_count, len(self.quantile_levels))
        raw[..., 0] = -0.5
        if len(self.quantile_levels) > 1:
            raw[..., 1:] = -2.5
        self.raw_quantiles = nn.Parameter(raw)

    def forward(
        self,
        reference: torch.Tensor,
        action_positions: torch.Tensor | None = None,
    ) -> ActionUtilityOutputs:
        if reference.ndim not in (3, 4) or reference.shape[2] != PAIR_COUNT:
            raise ValueError("reference must have shape [batch, time, 10, ...]")
        positions = _torch_action_positions(
            action_positions,
            action_count=self.action_count,
            device=reference.device,
        )
        selected = torch.index_select(self.raw_quantiles, 1, positions)
        selected = selected.to(device=reference.device, dtype=torch.float32)
        quantiles = _monotone_quantiles(selected)
        batch, time = reference.shape[:2]
        return {
            "net_quantiles": quantiles[None, None].expand(batch, time, -1, -1, -1)
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "model_family": "overwiner_pair_action_constant_quantiles",
            "action_count": self.action_count,
            "quantile_levels": list(self.quantile_levels),
            "target_scale_bps": self.target_scale_bps,
        }


class PairActionConstantMeanBaseline(nn.Module):
    """Train-only pair/action constants for the identical winsorized-mean loss."""

    def __init__(
        self,
        action_count: int,
        *,
        target_scale_bps: float = ACTION_TARGET_SCALE_BPS,
    ) -> None:
        super().__init__()
        if action_count < 1:
            raise ValueError("action_count must be positive")
        if not np.isfinite(target_scale_bps) or target_scale_bps <= 0.0:
            raise ValueError("target_scale_bps must be finite and positive")
        self.action_count = action_count
        self.target_scale_bps = float(target_scale_bps)
        initial = -BASE_ROUND_TRIP_COST_BPS / self.target_scale_bps
        self.expected_net = nn.Parameter(
            torch.full((PAIR_COUNT, action_count), initial, dtype=torch.float32)
        )

    def forward(
        self,
        reference: torch.Tensor,
        action_positions: torch.Tensor | None = None,
    ) -> ExpectedNetOutputs:
        if reference.ndim not in (3, 4) or reference.shape[2] != PAIR_COUNT:
            raise ValueError("reference must have shape [batch, time, 10, ...]")
        positions = _torch_action_positions(
            action_positions,
            action_count=self.action_count,
            device=reference.device,
        )
        selected = torch.index_select(self.expected_net, 1, positions)
        dtype = reference.dtype if torch.is_floating_point(reference) else torch.float32
        selected = selected.to(device=reference.device, dtype=dtype)
        batch, time = reference.shape[:2]
        return {"expected_net": selected[None, None].expand(batch, time, -1, -1)}

    def metadata(self) -> dict[str, Any]:
        return {
            "model_family": "overwiner_pair_action_constant_expected_net",
            "action_count": self.action_count,
            "target_scale_bps": self.target_scale_bps,
            "target_definition": "conditional_mean_of_winsorized_net_bps",
        }


@dataclass(frozen=True)
class ActionUtilityLossConfig:
    quantile_levels: tuple[float, ...] = ACTION_QUANTILE_LEVELS
    target_scale_bps: float = ACTION_TARGET_SCALE_BPS
    target_clip_bps: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "quantile_levels", _validate_quantile_levels(self.quantile_levels))
        if not np.isfinite(self.target_scale_bps) or self.target_scale_bps <= 0.0:
            raise ValueError("target_scale_bps must be finite and positive")
        if self.target_clip_bps is not None and (
            not np.isfinite(self.target_clip_bps) or self.target_clip_bps <= 0.0
        ):
            raise ValueError("target_clip_bps must be finite and positive when supplied")


@dataclass(frozen=True)
class ExpectedNetLossConfig:
    """MSE contract for the conditional mean of an explicitly winsorized target."""

    target_scale_bps: float = ACTION_TARGET_SCALE_BPS
    target_clip_bps: float = 500.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.target_scale_bps) or self.target_scale_bps <= 0.0:
            raise ValueError("target_scale_bps must be finite and positive")
        if not np.isfinite(self.target_clip_bps) or self.target_clip_bps <= 0.0:
            raise ValueError("target_clip_bps must be finite and positive")


@dataclass(frozen=True)
class SelectionAwareExpectedNetLossConfig:
    """Fixed blend of absolute mean accuracy and cross-pair relative accuracy."""

    target_scale_bps: float = ACTION_TARGET_SCALE_BPS
    target_clip_bps: float = 500.0
    absolute_weight: float = 0.25
    relative_weight: float = 0.75

    def __post_init__(self) -> None:
        if not np.isfinite(self.target_scale_bps) or self.target_scale_bps <= 0.0:
            raise ValueError("target_scale_bps must be finite and positive")
        if not np.isfinite(self.target_clip_bps) or self.target_clip_bps <= 0.0:
            raise ValueError("target_clip_bps must be finite and positive")
        if self.absolute_weight != 0.25 or self.relative_weight != 0.75:
            raise ValueError("selection-aware weights are frozen at 0.25 absolute / 0.75 relative")


def _validated_loss_inputs(
    outputs: Mapping[str, torch.Tensor],
    target_net_bps: torch.Tensor,
    valid: torch.Tensor,
    config: ActionUtilityLossConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if set(outputs) != {"net_quantiles"}:
        raise ValueError("action utility outputs must contain exactly net_quantiles")
    predicted = outputs["net_quantiles"]
    if predicted.ndim != 5 or predicted.shape[-1] != len(config.quantile_levels):
        raise ValueError("net_quantiles must have shape [batch, time, 10, actions, quantiles]")
    if predicted.shape[2] != PAIR_COUNT or target_net_bps.shape != predicted.shape[:-1]:
        raise ValueError("action targets do not match predicted quantiles")
    if valid.shape != target_net_bps.shape or valid.dtype != torch.bool:
        raise ValueError("valid must be bool and match action targets")
    if not torch.is_floating_point(predicted) or not torch.is_floating_point(target_net_bps):
        raise TypeError("predictions and targets must use floating-point dtypes")
    if predicted.device != target_net_bps.device or predicted.device != valid.device:
        raise ValueError("predictions, targets, and validity must share one device")
    if not bool(valid.any()):
        raise ValueError("action utility loss contains no valid target cells")
    if not bool(torch.isfinite(predicted).all()):
        raise ValueError("predicted action quantiles must be finite")
    if not bool(torch.isfinite(target_net_bps[valid]).all()):
        raise ValueError("valid action targets must be finite")
    safe_target = torch.where(valid, target_net_bps, torch.zeros_like(target_net_bps))
    if config.target_clip_bps is not None:
        safe_target = safe_target.clamp(-config.target_clip_bps, config.target_clip_bps)
    scaled_target = safe_target / config.target_scale_bps
    levels = torch.tensor(
        config.quantile_levels,
        dtype=predicted.dtype,
        device=predicted.device,
    )
    return predicted, scaled_target, levels


def action_quantile_loss(
    outputs: Mapping[str, torch.Tensor],
    target_net_bps: torch.Tensor,
    valid: torch.Tensor,
    *,
    config: ActionUtilityLossConfig | None = None,
    reduction: LossReduction = "mean",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Uniform proper pinball loss across every valid pair/action target cell."""

    active = config or ActionUtilityLossConfig()
    if reduction not in ("mean", "sum"):
        raise ValueError("action quantile loss reduction must be mean or sum")
    predicted, scaled_target, levels = _validated_loss_inputs(
        outputs,
        target_net_bps,
        valid,
        active,
    )
    error = scaled_target[..., None] - predicted
    raw = torch.maximum(levels * error, (levels - 1.0) * error)
    expanded = valid[..., None].expand_as(raw)
    selected = raw[expanded]
    loss = selected.mean() if reduction == "mean" else selected.sum()
    return loss, {
        "pinball": float(loss.detach()),
        "valid_action_cells": float(valid.sum().detach()),
        "valid_quantile_cells": float(expanded.sum().detach()),
    }


def _validated_expected_net_inputs(
    outputs: Mapping[str, torch.Tensor],
    target_net_bps: torch.Tensor,
    valid: torch.Tensor,
    *,
    target_scale_bps: float,
    target_clip_bps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if set(outputs) != {"expected_net"}:
        raise ValueError("expected-net outputs must contain exactly expected_net")
    predicted = outputs["expected_net"]
    if predicted.ndim != 4 or predicted.shape[2] != PAIR_COUNT:
        raise ValueError("expected_net must have shape [batch, time, 10, actions]")
    if target_net_bps.shape != predicted.shape:
        raise ValueError("expected-net targets do not match predictions")
    if valid.shape != predicted.shape or valid.dtype != torch.bool:
        raise ValueError("valid must be bool and match expected-net targets")
    if not torch.is_floating_point(predicted) or not torch.is_floating_point(target_net_bps):
        raise TypeError("expected-net predictions and targets must be floating point")
    if predicted.device != target_net_bps.device or predicted.device != valid.device:
        raise ValueError("expected-net predictions, targets, and validity must share a device")
    if not bool(valid.any()):
        raise ValueError("expected-net loss contains no valid target cells")
    if not bool(torch.isfinite(predicted).all()):
        raise ValueError("expected-net predictions must be finite")
    if not bool(torch.isfinite(target_net_bps[valid]).all()):
        raise ValueError("valid expected-net targets must be finite")
    safe_target = torch.where(valid, target_net_bps, torch.zeros_like(target_net_bps))
    winsorized = safe_target.clamp(-target_clip_bps, target_clip_bps)
    return predicted, winsorized / target_scale_bps


def expected_net_loss(
    outputs: Mapping[str, torch.Tensor],
    target_net_bps: torch.Tensor,
    valid: torch.Tensor,
    *,
    config: ExpectedNetLossConfig | None = None,
    reduction: LossReduction = "mean",
) -> tuple[torch.Tensor, dict[str, float]]:
    """MSE eliciting the mean of net bps winsorized to the declared clip."""

    active = config or ExpectedNetLossConfig()
    if reduction not in ("mean", "sum"):
        raise ValueError("expected-net loss reduction must be mean or sum")
    predicted, scaled_target = _validated_expected_net_inputs(
        outputs,
        target_net_bps,
        valid,
        target_scale_bps=active.target_scale_bps,
        target_clip_bps=active.target_clip_bps,
    )
    squared_error = (predicted - scaled_target).square()
    selected = squared_error[valid]
    loss = selected.mean() if reduction == "mean" else selected.sum()
    return loss, {
        "mse": float(loss.detach()),
        "valid_action_cells": float(valid.sum().detach()),
        "target_clip_bps": active.target_clip_bps,
        "target_scale_bps": active.target_scale_bps,
    }


def selection_aware_expected_net_loss(
    outputs: Mapping[str, torch.Tensor],
    target_net_bps: torch.Tensor,
    valid: torch.Tensor,
    *,
    config: SelectionAwareExpectedNetLossConfig | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Blend winsorized absolute MSE with cross-pair centered residual MSE.

    A time/action cell contributes only when every one of the ten pair targets
    is valid. This prevents relative selection supervision from silently using
    a smaller or hindsight-dependent candidate universe.
    """

    active = config or SelectionAwareExpectedNetLossConfig()
    predicted, scaled_target = _validated_expected_net_inputs(
        outputs,
        target_net_bps,
        valid,
        target_scale_bps=active.target_scale_bps,
        target_clip_bps=active.target_clip_bps,
    )
    complete = valid.all(dim=2)
    if not bool(complete.any()):
        raise ValueError(
            "selection-aware expected-net loss requires an all-pair valid time/action cell"
        )
    complete_pairs = complete[:, :, None, :].expand_as(predicted)
    residual = predicted - scaled_target
    absolute_mse = residual.square()[complete_pairs].mean()

    centered_prediction = predicted - predicted.mean(dim=2, keepdim=True)
    centered_target = scaled_target - scaled_target.mean(dim=2, keepdim=True)
    centered_residual = centered_prediction - centered_target
    relative_mse = centered_residual.square()[complete_pairs].mean()
    total = active.absolute_weight * absolute_mse + active.relative_weight * relative_mse
    incomplete = valid.any(dim=2) & ~complete
    return total, {
        "total": float(total.detach()),
        "absolute_mse": float(absolute_mse.detach()),
        "relative_centered_mse": float(relative_mse.detach()),
        "complete_time_action_cells": float(complete.sum().detach()),
        "complete_pair_action_cells": float(complete_pairs.sum().detach()),
        "dropped_incomplete_time_action_cells": float(incomplete.sum().detach()),
        "absolute_weight": active.absolute_weight,
        "relative_weight": active.relative_weight,
        "target_clip_bps": active.target_clip_bps,
        "target_scale_bps": active.target_scale_bps,
    }


def action_quantiles_to_bps(
    outputs: Mapping[str, torch.Tensor],
    *,
    target_scale_bps: float = ACTION_TARGET_SCALE_BPS,
) -> np.ndarray:
    if set(outputs) != {"net_quantiles"}:
        raise ValueError("action utility outputs must contain exactly net_quantiles")
    if not np.isfinite(target_scale_bps) or target_scale_bps <= 0.0:
        raise ValueError("target_scale_bps must be finite and positive")
    values = outputs["net_quantiles"]
    if values.ndim != 5 or not torch.is_floating_point(values):
        raise ValueError("net_quantiles must be a floating-point five-dimensional tensor")
    if not bool(torch.isfinite(values).all()):
        raise ValueError("net_quantiles must be finite")
    return (values.detach().cpu().numpy() * target_scale_bps).astype(np.float32)


def expected_net_to_bps(
    outputs: Mapping[str, torch.Tensor],
    *,
    target_scale_bps: float = ACTION_TARGET_SCALE_BPS,
) -> np.ndarray:
    if set(outputs) != {"expected_net"}:
        raise ValueError("expected-net outputs must contain exactly expected_net")
    if not np.isfinite(target_scale_bps) or target_scale_bps <= 0.0:
        raise ValueError("target_scale_bps must be finite and positive")
    values = outputs["expected_net"]
    if values.ndim != 4 or not torch.is_floating_point(values):
        raise ValueError("expected_net must be a floating-point four-dimensional tensor")
    if not bool(torch.isfinite(values).all()):
        raise ValueError("expected_net must be finite")
    return (values.detach().cpu().numpy() * target_scale_bps).astype(np.float32)


@dataclass(frozen=True)
class ActionQuantileMetrics:
    valid_action_cells: int
    mean_pinball_bps: float
    pinball_by_level_bps: tuple[float, ...]
    empirical_coverage: tuple[float, ...]
    mean_absolute_coverage_error: float
    maximum_absolute_coverage_error: float

    def to_dict(self, levels: Sequence[float] = ACTION_QUANTILE_LEVELS) -> dict[str, Any]:
        normalized = _validate_quantile_levels(levels)
        if len(normalized) != len(self.pinball_by_level_bps):
            raise ValueError("metric levels do not match stored quantile metrics")
        result: dict[str, Any] = {
            "valid_action_cells": self.valid_action_cells,
            "mean_pinball_bps": self.mean_pinball_bps,
            "mean_absolute_coverage_error": self.mean_absolute_coverage_error,
            "maximum_absolute_coverage_error": self.maximum_absolute_coverage_error,
        }
        for level, pinball, coverage in zip(
            normalized,
            self.pinball_by_level_bps,
            self.empirical_coverage,
            strict=True,
        ):
            suffix = f"q{int(round(level * 100)):02d}"
            result[f"pinball_{suffix}_bps"] = pinball
            result[f"coverage_{suffix}"] = coverage
        return result


def compute_action_quantile_metrics(
    predicted_quantiles_bps: np.ndarray,
    realized_net_bps: np.ndarray,
    valid: np.ndarray,
    *,
    quantile_levels: Sequence[float] = ACTION_QUANTILE_LEVELS,
) -> ActionQuantileMetrics:
    levels = _validate_quantile_levels(quantile_levels)
    predicted = np.asarray(predicted_quantiles_bps, dtype=np.float64)
    realized = np.asarray(realized_net_bps, dtype=np.float64)
    mask = np.asarray(valid)
    if predicted.shape != (*realized.shape, len(levels)):
        raise ValueError("predicted action quantiles do not match realized targets")
    if mask.shape != realized.shape or mask.dtype != np.dtype("bool"):
        raise ValueError("valid must have bool shape matching realized action targets")
    if not bool(mask.any()):
        raise ValueError("action quantile metrics require valid cells")
    expanded = np.broadcast_to(mask[..., None], predicted.shape)
    if not bool(np.isfinite(predicted[expanded]).all()) or not bool(
        np.isfinite(realized[mask]).all()
    ):
        raise ValueError("valid metric inputs must be finite")
    differences = np.diff(predicted, axis=-1)
    difference_mask = np.broadcast_to(mask[..., None], differences.shape)
    if bool(np.any(differences[difference_mask] < -1e-7)):
        raise ValueError("predicted action quantiles must be monotone")
    pinball: list[float] = []
    coverage: list[float] = []
    coverage_errors: list[float] = []
    target = realized[mask]
    for index, level in enumerate(levels):
        forecast = predicted[..., index][mask]
        error = target - forecast
        values = np.maximum(level * error, (level - 1.0) * error)
        pinball.append(float(np.mean(values)))
        observed = float(np.mean(target <= forecast))
        coverage.append(observed)
        coverage_errors.append(abs(observed - level))
    return ActionQuantileMetrics(
        valid_action_cells=int(mask.sum()),
        mean_pinball_bps=float(np.mean(pinball)),
        pinball_by_level_bps=tuple(pinball),
        empirical_coverage=tuple(coverage),
        mean_absolute_coverage_error=float(np.mean(coverage_errors)),
        maximum_absolute_coverage_error=float(np.max(coverage_errors)),
    )


def deterministic_complete_action_shards(
    *,
    action_count: int,
    shard_size: int,
    seed: int,
) -> tuple[np.ndarray, ...]:
    """Return a deterministic disjoint partition whose union is every action position."""

    if action_count < 1 or shard_size < 1:
        raise ValueError("action_count and shard_size must be positive")
    if seed < 0:
        raise ValueError("shard seed must be non-negative")
    permutation = np.random.default_rng(seed).permutation(action_count)
    shards: list[np.ndarray] = []
    for start in range(0, action_count, shard_size):
        shard = np.sort(permutation[start : start + shard_size]).astype(np.int64)
        shard.setflags(write=False)
        shards.append(shard)
    combined = np.concatenate(shards)
    if not np.array_equal(np.sort(combined), np.arange(action_count, dtype=np.int64)):
        raise RuntimeError("deterministic action shards are not a complete partition")
    return tuple(shards)


def deterministic_action_shards(
    *,
    action_count: int = 140,
    shard_count: int = 7,
    seed: int = 20260749,
) -> tuple[np.ndarray, ...]:
    """Partition every action once across a configurable number of shards."""

    if action_count < 1 or shard_count < 1 or shard_count > action_count:
        raise ValueError("shard_count must be in [1, action_count]")
    if seed < 0:
        raise ValueError("shard seed must be non-negative")
    permutation = np.random.default_rng(seed).permutation(action_count)
    shards: list[np.ndarray] = []
    for raw_shard in np.array_split(permutation, shard_count):
        shard = np.sort(raw_shard).astype(np.int64)
        shard.setflags(write=False)
        shards.append(shard)
    combined = np.concatenate(shards)
    if not np.array_equal(np.sort(combined), np.arange(action_count, dtype=np.int64)):
        raise RuntimeError("deterministic action shards are not a complete partition")
    return tuple(shards)


def deterministic_action_shard(
    epoch: int,
    *,
    action_count: int = 140,
    shard_count: int = 7,
    seed: int = 20260749,
) -> np.ndarray:
    """Return the one-based epoch's shard, cycling only after a complete partition."""

    if epoch < 1:
        raise ValueError("epoch must be one-based and positive")
    shards = deterministic_action_shards(
        action_count=action_count,
        shard_count=shard_count,
        seed=seed,
    )
    return shards[(epoch - 1) % len(shards)]


def action_shard_for_epoch(
    epoch: int,
    *,
    action_count: int,
    shard_size: int,
    seed: int,
) -> np.ndarray:
    if epoch < 1:
        raise ValueError("epoch must be one-based and positive")
    shards = deterministic_complete_action_shards(
        action_count=action_count,
        shard_size=shard_size,
        seed=seed,
    )
    return shards[(epoch - 1) % len(shards)]


__all__ = [
    "ACTION_COORDINATE_NAMES",
    "ACTION_QUANTILE_LEVELS",
    "ACTION_TARGET_SCALE_BPS",
    "ActionCoordinateExpectedNetHead",
    "ActionCoordinateQuantileHead",
    "ActionCoordinateTable",
    "ActionQuantileMetrics",
    "ActionReturnChunk",
    "ActionUtilityHeadConfig",
    "ActionUtilityLossConfig",
    "ExpectedNetLossConfig",
    "PairActionConstantMeanBaseline",
    "PairActionConstantQuantileBaseline",
    "SelectionAwareExpectedNetLossConfig",
    "action_quantile_loss",
    "action_quantiles_to_bps",
    "deterministic_action_shard",
    "deterministic_action_shards",
    "expected_net_loss",
    "expected_net_to_bps",
    "selection_aware_expected_net_loss",
    "action_shard_for_epoch",
    "build_action_return_chunk",
    "build_action_return_chunk_from_arrays",
    "compute_action_quantile_metrics",
    "deterministic_complete_action_shards",
    "validate_action_coordinates_against_store",
]
