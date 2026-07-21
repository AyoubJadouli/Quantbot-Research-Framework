from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Final, cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PAIR_COUNT: Final[int] = 10
INDICATOR_COUNT: Final[int] = 44
OHLCV_CHANNEL_COUNT: Final[int] = 5
MARKET_INPUT_COUNT: Final[int] = INDICATOR_COUNT + OHLCV_CHANNEL_COUNT
POSITION_FEATURE_COUNT: Final[int] = 7
MAXIMUM_TIMEOUT_MINUTES: Final[int] = 60
ONE_MINUTE_NS: Final[int] = 60_000_000_000
DEFAULT_TIMEOUTS: Final[tuple[int, ...]] = (5, 15, 30, 60)
OHLCV_CHANNEL_NAMES: Final[tuple[str, ...]] = (
    "open_from_previous_close_bps",
    "high_from_previous_close_bps",
    "low_from_previous_close_bps",
    "close_from_previous_close_bps",
    "log1p_base_volume",
)


@dataclass(frozen=True)
class ForcedEntryExitModelConfig:
    name: str = "compact_balanced"
    pair_hidden: int = 24
    pair_embedding: int = 6
    context_size: int = 32
    exit_hidden: int = 48
    dropout: float = 0.05
    learning_rate: float = 0.0008
    duration_penalty_bps_per_minute: float = 0.05
    seed: int = 20260705

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("model configuration name cannot be empty")
        if min(
            self.pair_hidden,
            self.pair_embedding,
            self.context_size,
            self.exit_hidden,
        ) < 1:
            raise ValueError("model dimensions must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.learning_rate <= 0.0:
            raise ValueError("learning rate must be positive")
        if self.duration_penalty_bps_per_minute < 0.0:
            raise ValueError("duration penalty cannot be negative")
        if self.seed < 0:
            raise ValueError("seed cannot be negative")


@dataclass(frozen=True)
class EntryTargets:
    realized_net_bps: np.ndarray
    ranking_utility_bps: np.ndarray
    best_action: np.ndarray
    timeouts: tuple[int, ...]

    def validate(self) -> None:
        net = np.asarray(self.realized_net_bps)
        utility = np.asarray(self.ranking_utility_bps)
        actions = np.asarray(self.best_action)
        expected_tail = (PAIR_COUNT, len(self.timeouts))
        _validate_timeouts(self.timeouts)
        if net.ndim != 3 or net.shape[1:] != expected_tail:
            raise ValueError("entry targets must have shape [rows, 10, timeouts]")
        if utility.shape != net.shape:
            raise ValueError("entry utility must align with realized returns")
        if actions.shape != (len(net),):
            raise ValueError("best entry action must have one value per row")
        if not bool(np.isfinite(net).all() and np.isfinite(utility).all()):
            raise ValueError("entry targets must be finite")
        if len(actions) and bool(
            (actions < 0).any()
            or (actions >= PAIR_COUNT * len(self.timeouts)).any()
        ):
            raise ValueError("entry action target is out of range")


@dataclass(frozen=True)
class ExitSamples:
    entry_decision_index: np.ndarray
    current_index: np.ndarray
    pair_id: np.ndarray
    timeout_minutes: np.ndarray
    elapsed_minutes: np.ndarray
    position_features: np.ndarray
    acceptable_remaining_mask: np.ndarray
    best_future_net_bps: np.ndarray

    def validate(self) -> None:
        rows = len(self.current_index)
        one_dimensional = (
            self.entry_decision_index,
            self.current_index,
            self.pair_id,
            self.timeout_minutes,
            self.elapsed_minutes,
            self.best_future_net_bps,
        )
        if any(np.asarray(value).shape != (rows,) for value in one_dimensional):
            raise ValueError("exit sample vectors must have one aligned value per row")
        if np.asarray(self.position_features).shape != (rows, POSITION_FEATURE_COUNT):
            raise ValueError("exit position features have an invalid shape")
        acceptable = np.asarray(self.acceptable_remaining_mask)
        if acceptable.shape != (
            rows,
            MAXIMUM_TIMEOUT_MINUTES,
        ):
            raise ValueError("exit acceptable-time mask has an invalid shape")
        if acceptable.dtype != np.dtype(bool):
            raise ValueError("exit acceptable-time mask must have boolean dtype")
        timeout = np.asarray(self.timeout_minutes)
        elapsed = np.asarray(self.elapsed_minutes)
        if rows and bool(
            (np.asarray(self.pair_id) < 0).any()
            or (np.asarray(self.pair_id) >= PAIR_COUNT).any()
            or (timeout < 1).any()
            or (timeout > MAXIMUM_TIMEOUT_MINUTES).any()
            or (elapsed < 1).any()
            or (elapsed > timeout).any()
            or (
                np.asarray(self.current_index)
                - np.asarray(self.entry_decision_index)
                != elapsed
            ).any()
        ):
            raise ValueError("exit sample pair or elapsed time is invalid")
        feasible = self.feasible_remaining_mask
        if rows and not bool(acceptable.any(axis=1).all()):
            raise ValueError("every exit sample needs an acceptable remaining time")
        if rows and bool((acceptable & ~feasible).any()):
            raise ValueError("exit target contains an impossible remaining time")
        if not bool(
            np.isfinite(np.asarray(self.position_features)).all()
            and np.isfinite(np.asarray(self.best_future_net_bps)).all()
        ):
            raise ValueError("exit samples must be finite")

    @property
    def sell_next_open(self) -> np.ndarray:
        return np.asarray(self.acceptable_remaining_mask[:, 0], dtype=bool)

    @property
    def feasible_remaining_mask(self) -> np.ndarray:
        maximum = (
            np.asarray(self.timeout_minutes, dtype=np.int64)
            - np.asarray(self.elapsed_minutes, dtype=np.int64)
        )
        bins = np.arange(MAXIMUM_TIMEOUT_MINUTES, dtype=np.int64)
        return bins[None, :] <= maximum[:, None]


@dataclass(frozen=True)
class ForcedTrade:
    trade_id: int
    pair_id: int
    entry_decision_index: int
    entry_open_index: int
    exit_decision_index: int
    exit_open_index: int
    timeout_minutes: int
    holding_minutes: int
    entry_price: float
    exit_price: float
    gross_bps: float
    net_bps: float
    sell_probability: float
    predicted_remaining_minutes: int
    exit_reason: str


@dataclass(frozen=True)
class ForcedReplayResult:
    trades: tuple[ForcedTrade, ...]
    start_open_index: int
    end_open_index: int
    valid_idle_minutes: int
    maximum_concurrent_positions: int
    round_trip_cost_bps: float

    def validate(self) -> None:
        if self.start_open_index >= self.end_open_index:
            raise ValueError("forced replay interval is empty")
        if self.valid_idle_minutes != 0:
            raise ValueError("forced replay must have zero valid idle minutes")
        if self.maximum_concurrent_positions != 1:
            raise ValueError("forced replay must use exactly one capital slot")
        if not self.trades:
            raise ValueError("forced replay produced no completed trades")
        if self.trades[0].entry_open_index != self.start_open_index:
            raise ValueError("forced replay did not enter at the first valid open")
        if self.trades[-1].exit_open_index != self.end_open_index:
            raise ValueError("forced replay did not liquidate at the terminal open")
        for trade in self.trades:
            if not (
                0 <= trade.pair_id < PAIR_COUNT
                and trade.entry_open_index < trade.exit_open_index
                and trade.holding_minutes
                == trade.exit_open_index - trade.entry_open_index
                and 1 <= trade.holding_minutes <= MAXIMUM_TIMEOUT_MINUTES
            ):
                raise ValueError("forced trade violates pair, time, or timeout limits")
            reconstructed = trade.gross_bps - trade.net_bps
            if not np.isclose(
                reconstructed,
                self.round_trip_cost_bps,
                atol=1e-6,
            ):
                raise ValueError("forced trade does not contain exactly one configured fee")
        for previous, current in zip(self.trades[:-1], self.trades[1:], strict=True):
            if current.entry_open_index != previous.exit_open_index:
                raise ValueError("forced trades must immediately re-enter without overlap")


def model_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def _validate_timeouts(timeouts: Sequence[int]) -> tuple[int, ...]:
    values = tuple(int(value) for value in timeouts)
    if (
        not values
        or tuple(sorted(set(values))) != values
        or values[0] < 1
        or values[-1] > MAXIMUM_TIMEOUT_MINUTES
    ):
        raise ValueError("timeouts must be sorted unique values within 1..60")
    return values


def _validate_minute_grid(
    timestamps_ns: np.ndarray | None,
    expected_rows: int,
) -> None:
    if timestamps_ns is None:
        return
    timestamps = np.asarray(timestamps_ns, dtype=np.int64)
    if timestamps.shape != (expected_rows,):
        raise ValueError("timestamp grid must have one value per market row")
    if len(timestamps) > 1 and not bool(np.all(np.diff(timestamps) == ONE_MINUTE_NS)):
        raise ValueError("timestamp grid must be continuous at one-minute cadence")


def scale_safe_ohlcv_channels(
    open_prices: np.ndarray,
    high_prices: np.ndarray,
    low_prices: np.ndarray,
    close_prices: np.ndarray,
    base_volume: np.ndarray,
    *,
    previous_close_seed: np.ndarray,
) -> np.ndarray:
    arrays = tuple(
        np.asarray(value, dtype=np.float64)
        for value in (open_prices, high_prices, low_prices, close_prices, base_volume)
    )
    shape = arrays[0].shape
    if len(shape) != 2 or shape[1] != PAIR_COUNT:
        raise ValueError("OHLCV arrays must have shape [time, 10]")
    if any(value.shape != shape for value in arrays[1:]):
        raise ValueError("OHLCV arrays must align")
    opens, highs, lows, closes, volume = arrays
    if not bool(
        np.isfinite(opens).all()
        and np.isfinite(highs).all()
        and np.isfinite(lows).all()
        and np.isfinite(closes).all()
        and np.isfinite(volume).all()
    ):
        raise ValueError("OHLCV arrays must be finite")
    if bool(
        (opens <= 0.0).any()
        or (highs <= 0.0).any()
        or (lows <= 0.0).any()
        or (closes <= 0.0).any()
        or (volume < 0.0).any()
        or (highs < np.maximum(opens, closes)).any()
        or (lows > np.minimum(opens, closes)).any()
    ):
        raise ValueError("OHLCV values violate positive-price or candle-envelope rules")
    seed = np.asarray(previous_close_seed, dtype=np.float64)
    if seed.shape != (PAIR_COUNT,) or not bool(
        np.isfinite(seed).all() and (seed > 0.0).all()
    ):
        raise ValueError("previous-close seed must contain ten positive finite prices")
    previous_close = np.empty_like(closes)
    previous_close[0] = seed
    previous_close[1:] = closes[:-1]
    result = np.empty((*shape, OHLCV_CHANNEL_COUNT), dtype=np.float32)
    for channel, values in enumerate((opens, highs, lows, closes)):
        result[..., channel] = ((values / previous_close - 1.0) * 10_000.0).astype(
            np.float32
        )
    result[..., 4] = np.log1p(volume).astype(np.float32)
    if not bool(np.isfinite(result).all()):
        raise ValueError("derived OHLCV channels must be finite")
    return result


def build_entry_targets(
    open_prices: np.ndarray,
    decision_indices: np.ndarray,
    *,
    timeouts: Sequence[int] = DEFAULT_TIMEOUTS,
    round_trip_cost_bps: float = 21.0,
    duration_penalty_bps_per_minute: float = 0.0,
    timestamps_ns: np.ndarray | None = None,
) -> EntryTargets:
    opens = np.asarray(open_prices, dtype=np.float64)
    indices = np.asarray(decision_indices, dtype=np.int64)
    timeout_values = _validate_timeouts(timeouts)
    if opens.ndim != 2 or opens.shape[1] != PAIR_COUNT:
        raise ValueError("open prices must have shape [time, 10]")
    if not bool(np.isfinite(opens).all() and (opens > 0.0).all()):
        raise ValueError("open prices must be positive and finite")
    if indices.ndim != 1 or len(indices) == 0:
        raise ValueError("entry target indices must be a non-empty vector")
    _validate_minute_grid(timestamps_ns, len(opens))
    if not np.isfinite(round_trip_cost_bps) or round_trip_cost_bps < 0.0:
        raise ValueError("round-trip cost must be finite and nonnegative")
    if duration_penalty_bps_per_minute < 0.0:
        raise ValueError("duration penalty cannot be negative")
    if int(indices.min()) < 0 or int(indices.max()) + 1 + timeout_values[-1] >= len(opens):
        raise IndexError("entry target needs future next-open prices inside the panel")
    entry = opens[indices + 1]
    if not bool(np.isfinite(entry).all() and (entry > 0.0).all()):
        raise ValueError("entry opens must be positive and finite")
    realized = np.empty((len(indices), PAIR_COUNT, len(timeout_values)), dtype=np.float32)
    utility = np.empty_like(realized)
    for timeout_index, timeout in enumerate(timeout_values):
        exit_open = opens[indices + 1 + timeout]
        net = (exit_open / entry - 1.0) * 10_000.0 - round_trip_cost_bps
        realized[..., timeout_index] = net.astype(np.float32)
        utility[..., timeout_index] = (
            net - duration_penalty_bps_per_minute * timeout
        ).astype(np.float32)
    best = utility.reshape(len(indices), -1).argmax(axis=1).astype(np.int64)
    result = EntryTargets(realized, utility, best, timeout_values)
    result.validate()
    return result


def decode_entry_actions(
    action_indices: np.ndarray,
    timeouts: Sequence[int] = DEFAULT_TIMEOUTS,
) -> tuple[np.ndarray, np.ndarray]:
    actions = np.asarray(action_indices, dtype=np.int64)
    timeout_values = np.asarray(_validate_timeouts(timeouts), dtype=np.int64)
    if actions.ndim != 1:
        raise ValueError("entry actions must be one-dimensional")
    if len(actions) and bool(
        (actions < 0).any()
        or (actions >= PAIR_COUNT * len(timeout_values)).any()
    ):
        raise ValueError("entry action is outside the pair/timeout grid")
    pair = actions // len(timeout_values)
    timeout = timeout_values[actions % len(timeout_values)]
    return pair.astype(np.int64), timeout.astype(np.int64)


def _position_vector(
    *,
    entry_price: float,
    reference_price: float,
    current_close: float,
    path_high: float,
    path_low: float,
    elapsed: int,
    timeout: int,
    round_trip_cost_bps: float,
) -> np.ndarray:
    return np.asarray(
        [
            np.log(entry_price / reference_price),
            ((current_close / entry_price - 1.0) * 10_000.0 - round_trip_cost_bps)
            / 100.0,
            elapsed / MAXIMUM_TIMEOUT_MINUTES,
            timeout / MAXIMUM_TIMEOUT_MINUTES,
            (timeout - elapsed) / MAXIMUM_TIMEOUT_MINUTES,
            ((path_high / entry_price - 1.0) * 10_000.0) / 100.0,
            ((path_low / entry_price - 1.0) * 10_000.0) / 100.0,
        ],
        dtype=np.float32,
    )


def build_exit_samples(
    open_prices: np.ndarray,
    high_prices: np.ndarray,
    low_prices: np.ndarray,
    close_prices: np.ndarray,
    decision_indices: np.ndarray,
    pair_reference_prices: np.ndarray,
    *,
    trajectory_actions: np.ndarray | None = None,
    timeouts: Sequence[int] = DEFAULT_TIMEOUTS,
    elapsed_grid: Sequence[int] = tuple(range(1, MAXIMUM_TIMEOUT_MINUTES + 1)),
    round_trip_cost_bps: float = 21.0,
    acceptable_tolerance_bps: float = 5.0,
    timestamps_ns: np.ndarray | None = None,
) -> ExitSamples:
    opens = np.asarray(open_prices, dtype=np.float64)
    highs = np.asarray(high_prices, dtype=np.float64)
    lows = np.asarray(low_prices, dtype=np.float64)
    closes = np.asarray(close_prices, dtype=np.float64)
    indices = np.asarray(decision_indices, dtype=np.int64)
    actions = (
        None
        if trajectory_actions is None
        else np.asarray(trajectory_actions, dtype=np.int64)
    )
    references = np.asarray(pair_reference_prices, dtype=np.float64)
    timeout_values = _validate_timeouts(timeouts)
    elapsed_values = tuple(sorted(set(int(value) for value in elapsed_grid)))
    if any(value.shape != opens.shape for value in (highs, lows, closes)):
        raise ValueError("exit OHLC arrays must align")
    if opens.ndim != 2 or opens.shape[1] != PAIR_COUNT:
        raise ValueError("exit OHLC arrays must have shape [time, 10]")
    if not bool(
        np.isfinite(opens).all()
        and np.isfinite(highs).all()
        and np.isfinite(lows).all()
        and np.isfinite(closes).all()
        and (opens > 0.0).all()
        and (highs > 0.0).all()
        and (lows > 0.0).all()
        and (closes > 0.0).all()
        and (highs >= np.maximum(opens, closes)).all()
        and (lows <= np.minimum(opens, closes)).all()
    ):
        raise ValueError("exit OHLC values are non-finite or violate candle rules")
    if indices.ndim != 1 or len(indices) == 0:
        raise ValueError("exit entry indices must be a non-empty vector")
    if actions is not None and actions.shape != indices.shape:
        raise ValueError("exit trajectory actions must align with entry indices")
    _validate_minute_grid(timestamps_ns, len(opens))
    if references.shape != (PAIR_COUNT,) or not bool(
        np.isfinite(references).all() and (references > 0.0).all()
    ):
        raise ValueError("pair reference prices must be positive finite values")
    if not elapsed_values or elapsed_values[0] < 1:
        raise ValueError("elapsed grid must contain positive minutes")
    if acceptable_tolerance_bps < 0.0:
        raise ValueError("acceptable exit tolerance cannot be negative")
    if int(indices.max()) + 1 + max(timeout_values) >= len(opens):
        raise IndexError("exit samples need future next opens inside the panel")
    entry_rows: list[int] = []
    current_rows: list[int] = []
    pair_rows: list[int] = []
    timeout_rows: list[int] = []
    elapsed_rows: list[int] = []
    positions: list[np.ndarray] = []
    acceptable_rows: list[np.ndarray] = []
    best_net_rows: list[float] = []
    if actions is None:
        trajectory_pairs = None
        trajectory_timeouts = None
    else:
        trajectory_pairs, trajectory_timeouts = decode_entry_actions(
            actions,
            timeout_values,
        )
    for ordinal, decision in enumerate(indices):
        if trajectory_pairs is None or trajectory_timeouts is None:
            action = ordinal % (PAIR_COUNT * len(timeout_values))
            pair = action // len(timeout_values)
            timeout = timeout_values[action % len(timeout_values)]
        else:
            pair = int(trajectory_pairs[ordinal])
            timeout = int(trajectory_timeouts[ordinal])
        entry_open_index = int(decision) + 1
        entry_price = float(opens[entry_open_index, pair])
        if not np.isfinite(entry_price) or entry_price <= 0.0:
            raise ValueError("exit sample entry price must be positive and finite")
        selected_elapsed = tuple(
            sorted({value for value in (*elapsed_values, timeout) if value <= timeout})
        )
        for elapsed in selected_elapsed:
            current_index = int(decision) + elapsed
            candidate_elapsed = np.arange(elapsed, timeout + 1, dtype=np.int64)
            exit_open = opens[int(decision) + 1 + candidate_elapsed, pair]
            candidate_net = (
                (exit_open / entry_price - 1.0) * 10_000.0
                - round_trip_cost_bps
            )
            best_net = float(np.max(candidate_net))
            acceptable = np.zeros(MAXIMUM_TIMEOUT_MINUTES, dtype=bool)
            remaining = candidate_elapsed - elapsed
            acceptable[remaining] = candidate_net >= (
                best_net - acceptable_tolerance_bps
            )
            path = slice(entry_open_index, current_index + 1)
            position = _position_vector(
                entry_price=entry_price,
                reference_price=float(references[pair]),
                current_close=float(closes[current_index, pair]),
                path_high=float(np.max(highs[path, pair])),
                path_low=float(np.min(lows[path, pair])),
                elapsed=elapsed,
                timeout=timeout,
                round_trip_cost_bps=round_trip_cost_bps,
            )
            entry_rows.append(int(decision))
            current_rows.append(current_index)
            pair_rows.append(pair)
            timeout_rows.append(timeout)
            elapsed_rows.append(elapsed)
            positions.append(position)
            acceptable_rows.append(acceptable)
            best_net_rows.append(best_net)
    result = ExitSamples(
        entry_decision_index=np.asarray(entry_rows, dtype=np.int64),
        current_index=np.asarray(current_rows, dtype=np.int64),
        pair_id=np.asarray(pair_rows, dtype=np.int64),
        timeout_minutes=np.asarray(timeout_rows, dtype=np.int16),
        elapsed_minutes=np.asarray(elapsed_rows, dtype=np.int16),
        position_features=np.asarray(positions, dtype=np.float32),
        acceptable_remaining_mask=np.asarray(acceptable_rows, dtype=bool),
        best_future_net_bps=np.asarray(best_net_rows, dtype=np.float32),
    )
    result.validate()
    return result


class PairSnapshotEncoder(nn.Module):
    def __init__(self, config: ForcedEntryExitModelConfig) -> None:
        super().__init__()
        self.config = config
        self.pair_projection = nn.Sequential(
            nn.Linear(MARKET_INPUT_COUNT, config.pair_hidden),
            nn.LayerNorm(config.pair_hidden),
            nn.GELU(),
        )
        self.pair_embedding = nn.Embedding(PAIR_COUNT, config.pair_embedding)
        combined_size = 4 * config.pair_hidden + config.pair_embedding
        self.context_projection = nn.Sequential(
            nn.Linear(combined_size, config.context_size),
            nn.LayerNorm(config.context_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )

    @staticmethod
    def _validate_market(market: torch.Tensor) -> None:
        if market.ndim != 3 or tuple(market.shape[1:]) != (
            PAIR_COUNT,
            MARKET_INPUT_COUNT,
        ):
            raise ValueError("market input must have shape [batch, 10, 49]")
        if market.dtype != torch.float32 or not bool(torch.isfinite(market).all()):
            raise ValueError("market input must be finite float32")

    def forward(self, market: torch.Tensor) -> torch.Tensor:
        self._validate_market(market)
        batch = market.shape[0]
        token = self.pair_projection(market)
        mean = token.mean(dim=1, keepdim=True).expand_as(token)
        maximum = token.max(dim=1, keepdim=True).values.expand_as(token)
        pair_ids = torch.arange(PAIR_COUNT, dtype=torch.int64, device=market.device)
        embedding = self.pair_embedding(pair_ids)[None].expand(batch, -1, -1)
        combined = torch.cat((token, mean, maximum, token - mean, embedding), dim=-1)
        return cast(torch.Tensor, self.context_projection(combined))


class ForcedEntryModel(nn.Module):
    def __init__(
        self,
        config: ForcedEntryExitModelConfig,
        timeouts: Sequence[int] = DEFAULT_TIMEOUTS,
    ) -> None:
        super().__init__()
        torch.manual_seed(config.seed)
        self.config = config
        self.timeouts = tuple(int(value) for value in timeouts)
        self.encoder = PairSnapshotEncoder(config)
        self.action_head = nn.Linear(config.context_size, len(self.timeouts))
        nn.init.xavier_uniform_(self.action_head.weight, gain=0.15)
        nn.init.constant_(self.action_head.bias, -0.21)

    def forward(self, market: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.action_head(self.encoder(market))) * 100.0

    def select(self, market: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.forward(market).reshape(market.shape[0], -1)
        actions = scores.argmax(dim=1)
        return actions, scores

    def metadata(self) -> dict[str, Any]:
        return {
            "family": "overwiner_forced_entry_snapshot",
            "config": asdict(self.config),
            "timeouts": list(self.timeouts),
            "market_shape": [PAIR_COUNT, MARKET_INPUT_COUNT],
            "action_count": PAIR_COUNT * len(self.timeouts),
            "cash_action_present": False,
            "parameters": model_parameter_count(self),
        }


class ForcedExitModel(nn.Module):
    def __init__(self, config: ForcedEntryExitModelConfig) -> None:
        super().__init__()
        torch.manual_seed(config.seed + 1)
        self.config = config
        self.encoder = PairSnapshotEncoder(config)
        position_size = max(12, config.context_size // 2)
        self.position_projection = nn.Sequential(
            nn.Linear(POSITION_FEATURE_COUNT, position_size),
            nn.GELU(),
        )
        self.exit_body = nn.Sequential(
            nn.Linear(2 * config.context_size + position_size, config.exit_hidden),
            nn.LayerNorm(config.exit_hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.sell_head = nn.Linear(config.exit_hidden, 1)
        self.remaining_head = nn.Linear(config.exit_hidden, MAXIMUM_TIMEOUT_MINUTES)
        self.best_net_head = nn.Linear(config.exit_hidden, 1)

    def encode(self, market: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.encoder(market))

    def head_from_context(
        self,
        current_context: torch.Tensor,
        entry_context: torch.Tensor,
        position_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        expected_context = (current_context.shape[0], self.config.context_size)
        if current_context.ndim != 2 or tuple(current_context.shape) != expected_context:
            raise ValueError("current exit context has an invalid shape")
        if entry_context.shape != current_context.shape:
            raise ValueError("entry exit context must align with current context")
        if position_features.shape != (
            current_context.shape[0],
            POSITION_FEATURE_COUNT,
        ):
            raise ValueError("position feature tensor has an invalid shape")
        if not bool(
            torch.isfinite(current_context).all()
            and torch.isfinite(entry_context).all()
            and torch.isfinite(position_features).all()
        ):
            raise ValueError("exit head inputs must be finite")
        position = self.position_projection(position_features)
        hidden = self.exit_body(
            torch.cat((current_context, entry_context, position), dim=-1)
        )
        return {
            "sell_logit": self.sell_head(hidden).squeeze(-1),
            "remaining_logits": self.remaining_head(hidden),
            "best_net_bps": self.best_net_head(hidden).squeeze(-1) * 100.0,
        }

    def forward(
        self,
        current_market: torch.Tensor,
        entry_market: torch.Tensor,
        pair_id: torch.Tensor,
        position_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if pair_id.ndim != 1 or pair_id.shape[0] != current_market.shape[0]:
            raise ValueError("exit pair IDs must have one value per batch row")
        if bool((pair_id < 0).any() or (pair_id >= PAIR_COUNT).any()):
            raise ValueError("exit pair ID is out of range")
        current = self.encode(current_market)
        entry = self.encode(entry_market)
        rows = torch.arange(len(pair_id), dtype=torch.int64, device=pair_id.device)
        return self.head_from_context(
            current[rows, pair_id],
            entry[rows, pair_id],
            position_features,
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "family": "overwiner_position_conditioned_dynamic_exit",
            "config": asdict(self.config),
            "market_shape": [PAIR_COUNT, MARKET_INPUT_COUNT],
            "position_feature_count": POSITION_FEATURE_COUNT,
            "remaining_time_bins": MAXIMUM_TIMEOUT_MINUTES,
            "execution": "sell_next_open",
            "parameters": model_parameter_count(self),
        }


def forced_entry_loss(
    predicted_scores_bps: torch.Tensor,
    ranking_utility_bps: torch.Tensor,
    best_action: torch.Tensor,
    *,
    rank_weight: float = 0.55,
    regression_weight: float = 0.45,
    target_clip_bps: float = 500.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    if predicted_scores_bps.shape != ranking_utility_bps.shape:
        raise ValueError("entry predictions and utility targets must align")
    batch = predicted_scores_bps.shape[0]
    if predicted_scores_bps.ndim != 3 or predicted_scores_bps.shape[1] != PAIR_COUNT:
        raise ValueError("entry scores must have shape [batch, 10, timeouts]")
    if best_action.shape != (batch,):
        raise ValueError("entry action target must have one value per batch row")
    if min(rank_weight, regression_weight) < 0.0 or rank_weight + regression_weight <= 0.0:
        raise ValueError("entry loss weights are invalid")
    clipped = ranking_utility_bps.clamp(-target_clip_bps, target_clip_bps)
    regression = F.smooth_l1_loss(
        predicted_scores_bps / 100.0,
        clipped / 100.0,
    )
    rank = F.cross_entropy(predicted_scores_bps.reshape(batch, -1) / 100.0, best_action)
    total = rank_weight * rank + regression_weight * regression
    return total, {
        "total": float(total.detach()),
        "rank_ce": float(rank.detach()),
        "regression": float(regression.detach()),
    }


def forced_exit_loss(
    outputs: dict[str, torch.Tensor],
    acceptable_remaining_mask: torch.Tensor,
    feasible_remaining_mask: torch.Tensor,
    best_future_net_bps: torch.Tensor,
    *,
    sell_weight: float = 0.25,
    set_time_weight: float = 0.50,
    net_weight: float = 0.25,
    target_clip_bps: float = 500.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    remaining = outputs["remaining_logits"]
    batch = remaining.shape[0]
    if remaining.shape != (batch, MAXIMUM_TIMEOUT_MINUTES):
        raise ValueError("exit remaining-time logits have an invalid shape")
    if acceptable_remaining_mask.shape != remaining.shape:
        raise ValueError("exit acceptable-time target must align with logits")
    if feasible_remaining_mask.shape != remaining.shape:
        raise ValueError("exit feasible-time mask must align with logits")
    if not bool(feasible_remaining_mask.any(dim=1).all()):
        raise ValueError("every exit row needs a feasible remaining time")
    if bool((acceptable_remaining_mask & ~feasible_remaining_mask).any()):
        raise ValueError("acceptable exit targets must be feasible")
    if best_future_net_bps.shape != (batch,):
        raise ValueError("exit best-net target must have one value per row")
    if not bool(acceptable_remaining_mask.any(dim=1).all()):
        raise ValueError("every exit row needs an acceptable time target")
    if min(sell_weight, set_time_weight, net_weight) < 0.0 or (
        sell_weight + set_time_weight + net_weight <= 0.0
    ):
        raise ValueError("exit loss weights are invalid")
    sell_target = acceptable_remaining_mask[:, 0].to(outputs["sell_logit"].dtype)
    sell = F.binary_cross_entropy_with_logits(outputs["sell_logit"], sell_target)
    feasible_logits = remaining.masked_fill(~feasible_remaining_mask, -torch.inf)
    log_probability = F.log_softmax(feasible_logits, dim=1)
    masked = log_probability.masked_fill(~acceptable_remaining_mask, -torch.inf)
    set_time = -torch.logsumexp(masked, dim=1).mean()
    clipped = best_future_net_bps.clamp(-target_clip_bps, target_clip_bps)
    net = F.smooth_l1_loss(outputs["best_net_bps"] / 100.0, clipped / 100.0)
    total = sell_weight * sell + set_time_weight * set_time + net_weight * net
    return total, {
        "total": float(total.detach()),
        "sell_bce": float(sell.detach()),
        "set_time_nll": float(set_time.detach()),
        "best_net": float(net.detach()),
    }


def select_forced_entry(
    scores_bps: np.ndarray,
    timeouts: Sequence[int] = DEFAULT_TIMEOUTS,
) -> tuple[int, int, float, float]:
    timeout_values = _validate_timeouts(timeouts)
    scores = np.asarray(scores_bps, dtype=np.float64)
    if scores.shape != (PAIR_COUNT, len(timeout_values)) or not bool(
        np.isfinite(scores).all()
    ):
        raise ValueError("forced entry scores must match the pair/timeout grid and be finite")
    flattened = scores.reshape(-1)
    action = int(np.argmax(flattened))
    pair = action // len(timeout_values)
    timeout = timeout_values[action % len(timeout_values)]
    ordered = np.partition(flattened, -2)
    margin = float(ordered[-1] - ordered[-2])
    return pair, timeout, float(flattened[action]), margin


def _exit_head_numpy(
    model: ForcedExitModel,
    current_context: np.ndarray,
    entry_context: np.ndarray,
    position: np.ndarray,
    maximum_remaining_minutes: int,
    device: torch.device,
) -> tuple[float, int]:
    if not 0 <= maximum_remaining_minutes < MAXIMUM_TIMEOUT_MINUTES:
        raise ValueError("maximum remaining minutes is outside the model horizon")
    with torch.no_grad():
        output = model.head_from_context(
            torch.from_numpy(np.asarray(current_context, dtype=np.float32)[None]).to(device),
            torch.from_numpy(np.asarray(entry_context, dtype=np.float32)[None]).to(device),
            torch.from_numpy(np.asarray(position, dtype=np.float32)[None]).to(device),
        )
    probability = float(torch.sigmoid(output["sell_logit"])[0].cpu())
    feasible_logits = output["remaining_logits"][0, : maximum_remaining_minutes + 1]
    remaining = int(feasible_logits.argmax().cpu())
    return probability, remaining


def replay_forced_policy(
    entry_scores_bps: np.ndarray,
    exit_context: np.ndarray,
    exit_model: ForcedExitModel,
    open_prices: np.ndarray,
    high_prices: np.ndarray,
    low_prices: np.ndarray,
    close_prices: np.ndarray,
    pair_reference_prices: np.ndarray,
    *,
    start_open_index: int,
    end_open_index: int,
    sell_probability_threshold: float,
    round_trip_cost_bps: float = 21.0,
    prediction_start_index: int = 0,
    timeouts: Sequence[int] = DEFAULT_TIMEOUTS,
    timestamps_ns: np.ndarray | None = None,
    device: torch.device | None = None,
) -> ForcedReplayResult:
    timeout_values = _validate_timeouts(timeouts)
    scores = np.asarray(entry_scores_bps)
    contexts = np.asarray(exit_context)
    opens = np.asarray(open_prices, dtype=np.float64)
    highs = np.asarray(high_prices, dtype=np.float64)
    lows = np.asarray(low_prices, dtype=np.float64)
    closes = np.asarray(close_prices, dtype=np.float64)
    references = np.asarray(pair_reference_prices, dtype=np.float64)
    prediction_rows = scores.shape[0]
    if scores.shape != (prediction_rows, PAIR_COUNT, len(timeout_values)):
        raise ValueError("entry score panel must match the pair/timeout grid")
    if contexts.shape != (
        prediction_rows,
        PAIR_COUNT,
        exit_model.config.context_size,
    ):
        raise ValueError("exit context panel does not align with entry scores/model")
    if any(value.shape != opens.shape for value in (highs, lows, closes)):
        raise ValueError("forced replay OHLC prices must align")
    if opens.ndim != 2 or opens.shape[1] != PAIR_COUNT:
        raise ValueError("forced replay prices must have shape [time, 10]")
    _validate_minute_grid(timestamps_ns, len(opens))
    if not bool(
        np.isfinite(opens).all()
        and np.isfinite(highs).all()
        and np.isfinite(lows).all()
        and np.isfinite(closes).all()
        and (opens > 0.0).all()
        and (highs > 0.0).all()
        and (lows > 0.0).all()
        and (closes > 0.0).all()
        and (highs >= np.maximum(opens, closes)).all()
        and (lows <= np.minimum(opens, closes)).all()
    ):
        raise ValueError("forced replay prices are non-finite or violate candle rules")
    if references.shape != (PAIR_COUNT,) or not bool(
        np.isfinite(references).all() and (references > 0.0).all()
    ):
        raise ValueError("forced replay pair references must be positive and finite")
    if not 1 <= start_open_index < end_open_index < len(opens):
        raise ValueError("forced replay open interval is invalid")
    if (
        prediction_start_index < 0
        or prediction_start_index > start_open_index - 1
        or prediction_start_index + prediction_rows < end_open_index
    ):
        raise ValueError("prediction slice does not cover the forced replay decisions")
    if not 0.0 <= sell_probability_threshold <= 1.0:
        raise ValueError("sell probability threshold must be in [0, 1]")
    if not np.isfinite(round_trip_cost_bps) or round_trip_cost_bps < 0.0:
        raise ValueError("round-trip cost must be finite and nonnegative")
    active_device = device or torch.device("cpu")
    exit_model.eval()

    entry_decision = start_open_index - 1
    pair, timeout, _, _ = select_forced_entry(
        scores[entry_decision - prediction_start_index],
        timeout_values,
    )
    entry_open = start_open_index
    entry_price = float(opens[entry_open, pair])
    running_high = float(highs[entry_open, pair])
    running_low = float(lows[entry_open, pair])
    trades: list[ForcedTrade] = []

    def close_trade(
        *,
        exit_decision: int,
        exit_open: int,
        probability: float,
        predicted_remaining: int,
        reason: str,
    ) -> None:
        nonlocal entry_decision, entry_open, entry_price, pair, timeout
        exit_price = float(opens[exit_open, pair])
        gross = (exit_price / entry_price - 1.0) * 10_000.0
        trades.append(
            ForcedTrade(
                trade_id=len(trades),
                pair_id=pair,
                entry_decision_index=entry_decision,
                entry_open_index=entry_open,
                exit_decision_index=exit_decision,
                exit_open_index=exit_open,
                timeout_minutes=timeout,
                holding_minutes=exit_open - entry_open,
                entry_price=entry_price,
                exit_price=exit_price,
                gross_bps=gross,
                net_bps=gross - round_trip_cost_bps,
                sell_probability=probability,
                predicted_remaining_minutes=predicted_remaining,
                exit_reason=reason,
            )
        )

    for current_index in range(start_open_index, end_open_index):
        running_high = max(running_high, float(highs[current_index, pair]))
        running_low = min(running_low, float(lows[current_index, pair]))
        elapsed = current_index - entry_open + 1
        position = _position_vector(
            entry_price=entry_price,
            reference_price=float(references[pair]),
            current_close=float(closes[current_index, pair]),
            path_high=running_high,
            path_low=running_low,
            elapsed=elapsed,
            timeout=timeout,
            round_trip_cost_bps=round_trip_cost_bps,
        )
        probability, predicted_remaining = _exit_head_numpy(
            exit_model,
            contexts[current_index - prediction_start_index, pair],
            contexts[entry_decision - prediction_start_index, pair],
            position,
            timeout - elapsed,
            active_device,
        )
        timed_out = elapsed >= min(timeout, MAXIMUM_TIMEOUT_MINUTES)
        should_sell = (
            probability >= sell_probability_threshold
            or predicted_remaining == 0
            or timed_out
        )
        if not should_sell:
            continue
        exit_open = current_index + 1
        reason = (
            "timeout"
            if timed_out
            else "remaining_zero"
            if predicted_remaining == 0
            else "sell_probability"
        )
        close_trade(
            exit_decision=current_index,
            exit_open=exit_open,
            probability=probability,
            predicted_remaining=predicted_remaining,
            reason=reason,
        )
        if exit_open >= end_open_index:
            break
        entry_decision = current_index
        pair, timeout, _, _ = select_forced_entry(
            scores[entry_decision - prediction_start_index],
            timeout_values,
        )
        entry_open = exit_open
        entry_price = float(opens[entry_open, pair])
        running_high = float(highs[entry_open, pair])
        running_low = float(lows[entry_open, pair])

    if not trades or trades[-1].exit_open_index < end_open_index:
        close_trade(
            exit_decision=end_open_index - 1,
            exit_open=end_open_index,
            probability=0.0,
            predicted_remaining=max(0, timeout - (end_open_index - entry_open)),
            reason="terminal_liquidation",
        )
    result = ForcedReplayResult(
        trades=tuple(trades),
        start_open_index=start_open_index,
        end_open_index=end_open_index,
        valid_idle_minutes=0,
        maximum_concurrent_positions=1,
        round_trip_cost_bps=round_trip_cost_bps,
    )
    result.validate()
    return result


__all__ = [
    "DEFAULT_TIMEOUTS",
    "EntryTargets",
    "ExitSamples",
    "ForcedEntryExitModelConfig",
    "ForcedEntryModel",
    "ForcedExitModel",
    "ForcedReplayResult",
    "ForcedTrade",
    "INDICATOR_COUNT",
    "MARKET_INPUT_COUNT",
    "MAXIMUM_TIMEOUT_MINUTES",
    "OHLCV_CHANNEL_NAMES",
    "PAIR_COUNT",
    "POSITION_FEATURE_COUNT",
    "build_entry_targets",
    "build_exit_samples",
    "decode_entry_actions",
    "forced_entry_loss",
    "forced_exit_loss",
    "model_parameter_count",
    "replay_forced_policy",
    "scale_safe_ohlcv_channels",
    "select_forced_entry",
]
