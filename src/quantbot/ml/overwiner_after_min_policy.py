"""Core targets and compact models for the research-only after-min policy.

This module deliberately contains no exchange, broker, or execution adapter.  The centered
minimum and all future prices are supervised targets only; model inputs remain causal snapshots.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Final, cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PAIR_COUNT: Final[int] = 10
MARKET_INPUT_COUNT: Final[int] = 49
EXIT_TIME_BINS: Final[int] = 60
DEFAULT_HOLD_MINUTES: Final[tuple[int, ...]] = (5, 10, 15, 30, 45, 60)
DEFAULT_STOP_BPS: Final[tuple[float | None, ...]] = (None, 30.0, 60.0, 90.0, 120.0)
SELL_ACTION_COUNT: Final[int] = len(DEFAULT_HOLD_MINUTES) * len(DEFAULT_STOP_BPS)


def _integer_vector(values: np.ndarray, name: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 1 or len(raw) == 0:
        raise ValueError(f"{name} must be a non-empty vector")
    if np.issubdtype(raw.dtype, np.integer):
        return raw.astype(np.int64, copy=False)
    try:
        numeric = raw.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain integers") from exc
    if not bool(np.isfinite(numeric).all() and (numeric == np.floor(numeric)).all()):
        raise ValueError(f"{name} must contain integers")
    return numeric.astype(np.int64)


def _numeric_price_panel(values: np.ndarray, name: str) -> np.ndarray:
    panel = np.asarray(values)
    if panel.ndim != 2 or panel.shape[1] != PAIR_COUNT:
        raise ValueError(f"{name} must have shape [time, {PAIR_COUNT}]")
    if not np.issubdtype(panel.dtype, np.number) or np.issubdtype(
        panel.dtype, np.complexfloating
    ):
        raise ValueError(f"{name} must be numeric")
    return panel


def _positive_price_panel(values: np.ndarray, name: str) -> np.ndarray:
    panel = _numeric_price_panel(values, name)
    if not bool(np.isfinite(panel).all() and (panel > 0.0).all()):
        raise ValueError(f"{name} must contain positive finite prices")
    return panel


@dataclass(frozen=True)
class AfterMinBuyTargets:
    labels: np.ndarray
    best_gross_bps: np.ndarray
    best_exit_minute: np.ndarray
    after_min: np.ndarray
    minutes_after_min: np.ndarray

    def validate(self) -> None:
        labels = np.asarray(self.labels)
        gross = np.asarray(self.best_gross_bps)
        minute = np.asarray(self.best_exit_minute)
        after = np.asarray(self.after_min)
        age = np.asarray(self.minutes_after_min)
        if labels.ndim != 2 or labels.shape[1] != PAIR_COUNT:
            raise ValueError("buy labels must have shape [rows, 10]")
        if any(value.shape != labels.shape for value in (gross, minute, after, age)):
            raise ValueError("after-min target arrays must align")
        if labels.dtype != np.dtype(bool) or after.dtype != np.dtype(bool):
            raise ValueError("buy labels and after-min flags must use boolean dtype")
        if gross.dtype != np.dtype(np.float32) or not bool(np.isfinite(gross).all()):
            raise ValueError("best gross targets must be finite float32")
        if not np.issubdtype(minute.dtype, np.integer) or not bool(
            ((minute >= 1) & (minute <= EXIT_TIME_BINS)).all()
        ):
            raise ValueError("best exit minute must be an integer in 1..60")
        if not np.issubdtype(age.dtype, np.signedinteger):
            raise ValueError("minutes-after-min targets must use signed integers")
        if bool((labels & ~after).any()):
            raise ValueError("a buy label cannot be true before its centered minimum")


@dataclass(frozen=True)
class DurationStopAction:
    hold_minutes: int
    stop_bps: float | None

    def __post_init__(self) -> None:
        if (
            isinstance(self.hold_minutes, bool)
            or not isinstance(self.hold_minutes, (int, np.integer))
            or self.hold_minutes < 1
        ):
            raise ValueError("hold minutes must be a positive integer")
        if self.stop_bps is not None:
            try:
                valid_stop = bool(
                    np.isfinite(self.stop_bps)
                    and 0.0 < self.stop_bps < 10_000.0
                )
            except TypeError as exc:
                raise ValueError(
                    "stop bps must be finite and strictly between 0 and 10000"
                ) from exc
            if not valid_stop:
                raise ValueError(
                    "stop bps must be finite and strictly between 0 and 10000"
                )


@dataclass(frozen=True)
class PolicyOutcome:
    exit_open_index: int
    exit_price: float
    gross_bps: float
    net_bps: float
    holding_minutes: int
    reason: str

    def __post_init__(self) -> None:
        if self.exit_open_index < 0 or self.holding_minutes < 1:
            raise ValueError("policy outcome indices and holding time must be positive")
        if not bool(
            np.isfinite(self.exit_price)
            and self.exit_price > 0.0
            and np.isfinite(self.gross_bps)
            and np.isfinite(self.net_bps)
        ):
            raise ValueError("policy outcome prices and returns must be finite")
        if self.reason not in {"stop", "timeout"}:
            raise ValueError("policy outcome reason must be stop or timeout")


def build_after_min_buy_targets(
    low: np.ndarray,
    open_prices: np.ndarray,
    decision_indices: np.ndarray,
    *,
    radius: int = 60,
    horizon: int = 60,
    min_gross_bps: float = 40.0,
) -> AfterMinBuyTargets:
    """Build centered-minimum and executable next-open buy targets.

    The centered low is intentionally future-aware supervision.  An entry at decision ``t`` uses
    ``open[t+1]`` and holding minute ``h`` exits at ``open[t+1+h]``.
    """

    lows = _positive_price_panel(low, "low prices")
    opens = _positive_price_panel(open_prices, "open prices")
    if lows.shape != opens.shape:
        raise ValueError("low and open price panels must align")
    indices = _integer_vector(decision_indices, "decision indices")
    if isinstance(radius, bool) or isinstance(horizon, bool) or radius < 1 or horizon < 1:
        raise ValueError("radius and horizon must be positive integers")
    if radius > np.iinfo(np.int16).max:
        raise ValueError("radius is too large for signed minute targets")
    if horizon > EXIT_TIME_BINS:
        raise ValueError("buy target horizon cannot exceed 60 minutes")
    if not np.isfinite(min_gross_bps):
        raise ValueError("minimum gross bps must be finite")
    lower = int(indices.min())
    upper = int(indices.max())
    if lower - radius < 0:
        raise IndexError("centered low window begins before the price panel")
    if upper + radius >= len(opens):
        raise IndexError("centered low window ends after the price panel")
    if upper + 1 + horizon >= len(opens):
        raise IndexError("next-open exit horizon ends after the price panel")

    rows = len(indices)
    after_min = np.empty((rows, PAIR_COUNT), dtype=bool)
    minutes_after_min = np.empty((rows, PAIR_COUNT), dtype=np.int16)
    best_gross = np.empty((rows, PAIR_COUNT), dtype=np.float32)
    best_minute = np.empty((rows, PAIR_COUNT), dtype=np.int16)
    holding = np.arange(1, horizon + 1, dtype=np.int64)
    for row, decision in enumerate(indices):
        decision_value = int(decision)
        centered = lows[decision_value - radius : decision_value + radius + 1]
        # NumPy argmin returns the first exact occurrence, which is the frozen tie rule.
        centered_offset = np.argmin(centered, axis=0).astype(np.int64)
        minimum_index = decision_value - radius + centered_offset
        age = decision_value - minimum_index
        minutes_after_min[row] = age.astype(np.int16)
        after_min[row] = age >= 0

        entry = opens[decision_value + 1]
        exits = opens[decision_value + 1 + holding]
        gross = (exits / entry[None, :] - 1.0) * 10_000.0
        winning_minute = np.argmax(gross, axis=0).astype(np.int64)
        pair_ids = np.arange(PAIR_COUNT, dtype=np.int64)
        best_gross[row] = gross[winning_minute, pair_ids].astype(np.float32)
        best_minute[row] = (winning_minute + 1).astype(np.int16)

    labels = after_min & (best_gross >= float(min_gross_bps))
    result = AfterMinBuyTargets(
        labels=labels.astype(bool, copy=False),
        best_gross_bps=best_gross,
        best_exit_minute=best_minute,
        after_min=after_min,
        minutes_after_min=minutes_after_min,
    )
    result.validate()
    return result


def default_duration_stop_actions() -> tuple[DurationStopAction, ...]:
    """Return the immutable hold-major 6-by-5 sell-action vocabulary."""

    return tuple(
        DurationStopAction(hold_minutes=hold, stop_bps=stop)
        for hold in DEFAULT_HOLD_MINUTES
        for stop in DEFAULT_STOP_BPS
    )


def simulate_duration_stop_action(
    open_prices: np.ndarray,
    low_prices: np.ndarray,
    pair_id: int,
    decision_index: int,
    action: DurationStopAction,
    cost_bps: float = 21.0,
) -> PolicyOutcome:
    """Simulate one entry-time sell plan with next-open stop and timeout fills."""

    opens = _numeric_price_panel(open_prices, "open prices")
    lows = _numeric_price_panel(low_prices, "low prices")
    if opens.shape != lows.shape:
        raise ValueError("open and low price panels must align")
    if (
        isinstance(pair_id, bool)
        or not isinstance(pair_id, (int, np.integer))
        or not 0 <= pair_id < PAIR_COUNT
    ):
        raise ValueError("pair id is outside the ten-pair universe")
    if (
        isinstance(decision_index, bool)
        or not isinstance(decision_index, (int, np.integer))
        or decision_index < 0
    ):
        raise ValueError("decision index must be nonnegative")
    if not isinstance(action, DurationStopAction):
        raise TypeError("action must be a DurationStopAction")
    if not np.isfinite(cost_bps) or cost_bps < 0.0:
        raise ValueError("round-trip cost must be finite and nonnegative")
    return _simulate_duration_stop_action_validated(
        opens,
        lows,
        pair_id=pair_id,
        decision_index=decision_index,
        action=action,
        cost_bps=float(cost_bps),
    )


def _simulate_duration_stop_action_validated(
    opens: np.ndarray,
    lows: np.ndarray,
    *,
    pair_id: int,
    decision_index: int,
    action: DurationStopAction,
    cost_bps: float,
) -> PolicyOutcome:
    entry_open_index = decision_index + 1
    timeout_open_index = entry_open_index + action.hold_minutes
    if timeout_open_index >= len(opens):
        raise IndexError("sell action ends after the price panel")
    bounded_opens = np.asarray(
        opens[entry_open_index : timeout_open_index + 1, pair_id],
        dtype=np.float64,
    )
    bounded_lows = np.asarray(
        lows[entry_open_index:timeout_open_index, pair_id],
        dtype=np.float64,
    )
    if not bool(
        np.isfinite(bounded_opens).all()
        and np.isfinite(bounded_lows).all()
        and (bounded_opens > 0.0).all()
        and (bounded_lows > 0.0).all()
    ):
        raise ValueError("sell action window must contain positive finite prices")
    entry_price = float(bounded_opens[0])
    exit_open_index = timeout_open_index
    reason = "timeout"
    if action.stop_bps is not None:
        stop_price = entry_price * (1.0 - action.stop_bps / 10_000.0)
        # The stop is active from the entry candle through the final candle before timeout.
        crossings = np.flatnonzero(bounded_lows <= stop_price)
        if len(crossings):
            crossing_candle_index = entry_open_index + int(crossings[0])
            exit_open_index = crossing_candle_index + 1
            reason = "stop"
    exit_price = float(opens[exit_open_index, pair_id])
    gross_bps = (exit_price / entry_price - 1.0) * 10_000.0
    return PolicyOutcome(
        exit_open_index=exit_open_index,
        exit_price=exit_price,
        gross_bps=float(gross_bps),
        net_bps=float(gross_bps - cost_bps),
        holding_minutes=exit_open_index - entry_open_index,
        reason=reason,
    )


def build_duration_stop_surface(
    open_prices: np.ndarray,
    low_prices: np.ndarray,
    pair_id: int,
    decision_index: int,
    actions: Sequence[DurationStopAction] | None = None,
    cost_bps: float = 21.0,
) -> np.ndarray:
    """Return the net-bps utility surface produced by the shared pure simulator."""

    vocabulary = default_duration_stop_actions() if actions is None else tuple(actions)
    if not vocabulary:
        raise ValueError("duration-stop surface requires at least one action")
    if any(not isinstance(action, DurationStopAction) for action in vocabulary):
        raise TypeError("surface actions must be DurationStopAction values")
    if len(set(vocabulary)) != len(vocabulary):
        raise ValueError("duration-stop actions must be unique")
    opens = _numeric_price_panel(open_prices, "open prices")
    lows = _numeric_price_panel(low_prices, "low prices")
    if opens.shape != lows.shape:
        raise ValueError("open and low price panels must align")
    if (
        isinstance(pair_id, bool)
        or not isinstance(pair_id, (int, np.integer))
        or not 0 <= pair_id < PAIR_COUNT
    ):
        raise ValueError("pair id is outside the ten-pair universe")
    if (
        isinstance(decision_index, bool)
        or not isinstance(decision_index, (int, np.integer))
        or decision_index < 0
    ):
        raise ValueError("decision index must be nonnegative")
    if not np.isfinite(cost_bps) or cost_bps < 0.0:
        raise ValueError("round-trip cost must be finite and nonnegative")
    outcomes = tuple(
        _simulate_duration_stop_action_validated(
            opens,
            lows,
            pair_id=pair_id,
            decision_index=decision_index,
            action=action,
            cost_bps=float(cost_bps),
        )
        for action in vocabulary
    )
    surface = np.asarray([outcome.net_bps for outcome in outcomes], dtype=np.float32)
    if not bool(np.isfinite(surface).all()):
        raise ValueError("duration-stop surface must be finite")
    return surface


@dataclass(frozen=True)
class AfterMinBuyModelConfig:
    pair_count: int = PAIR_COUNT
    market_input_count: int = MARKET_INPUT_COUNT
    exit_time_bins: int = EXIT_TIME_BINS
    pair_hidden: int = 32
    pair_embedding: int = 8
    context_hidden: int = 48
    dropout: float = 0.10
    seed: int = 20260760

    def __post_init__(self) -> None:
        if self.pair_count != PAIR_COUNT:
            raise ValueError("after-min buy model requires exactly ten pairs")
        if self.market_input_count != MARKET_INPUT_COUNT:
            raise ValueError("after-min buy model requires exactly 49 market features")
        if self.exit_time_bins != EXIT_TIME_BINS:
            raise ValueError("after-min buy model requires exactly 60 exit-time bins")
        if min(self.pair_hidden, self.pair_embedding, self.context_hidden) < 1:
            raise ValueError("after-min buy model dimensions must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("after-min buy model dropout must be in [0, 1)")
        if self.seed < 0:
            raise ValueError("after-min buy model seed cannot be negative")


class AfterMinBuySnapshotModel(nn.Module):
    """Compact shared-pair model over one causal ten-pair market snapshot."""

    def __init__(self, config: AfterMinBuyModelConfig | None = None) -> None:
        super().__init__()
        self.config = AfterMinBuyModelConfig() if config is None else config
        torch.manual_seed(self.config.seed)
        self.pair_projection = nn.Sequential(
            nn.Linear(MARKET_INPUT_COUNT, self.config.pair_hidden),
            nn.LayerNorm(self.config.pair_hidden),
            nn.GELU(),
        )
        self.pair_embedding = nn.Embedding(PAIR_COUNT, self.config.pair_embedding)
        combined = 4 * self.config.pair_hidden + self.config.pair_embedding
        self.context = nn.Sequential(
            nn.Linear(combined, self.config.context_hidden),
            nn.LayerNorm(self.config.context_hidden),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
        )
        self.buy_head = nn.Linear(self.config.context_hidden, 1)
        self.best_gross_mean_head = nn.Linear(self.config.context_hidden, 1)
        self.best_gross_q10_head = nn.Linear(self.config.context_hidden, 1)
        self.exit_time_head = nn.Linear(self.config.context_hidden, EXIT_TIME_BINS)
        nn.init.xavier_uniform_(self.buy_head.weight, gain=0.25)
        nn.init.constant_(self.buy_head.bias, 0.0)

    @staticmethod
    def _validate_market(market: torch.Tensor) -> None:
        if market.ndim != 3 or tuple(market.shape[1:]) != (
            PAIR_COUNT,
            MARKET_INPUT_COUNT,
        ):
            raise ValueError("after-min buy input must have shape [batch, 10, 49]")
        if market.dtype != torch.float32 or not bool(torch.isfinite(market).all()):
            raise ValueError("after-min buy input must be finite float32")

    def forward(self, market: torch.Tensor) -> dict[str, torch.Tensor]:
        self._validate_market(market)
        batch = market.shape[0]
        local = self.pair_projection(market)
        mean = local.mean(dim=1, keepdim=True).expand_as(local)
        maximum = local.max(dim=1, keepdim=True).values.expand_as(local)
        pair_ids = torch.arange(PAIR_COUNT, dtype=torch.int64, device=market.device)
        embedding = self.pair_embedding(pair_ids)[None].expand(batch, -1, -1)
        hidden = self.context(
            torch.cat((local, mean, maximum, local - mean, embedding), dim=-1)
        )
        return {
            "buy_logits": self.buy_head(hidden).squeeze(-1),
            "best_gross_mean_bps": self.best_gross_mean_head(hidden).squeeze(-1)
            * 100.0,
            "best_gross_q10_bps": self.best_gross_q10_head(hidden).squeeze(-1)
            * 100.0,
            "exit_time_logits": self.exit_time_head(hidden),
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "family": "overwiner_after_min_snapshot_buy",
            "config": asdict(self.config),
            "market_shape": [PAIR_COUNT, MARKET_INPUT_COUNT],
            "output_shapes": {
                "buy_logits": [PAIR_COUNT],
                "best_gross_mean_bps": [PAIR_COUNT],
                "best_gross_q10_bps": [PAIR_COUNT],
                "exit_time_logits": [PAIR_COUNT, EXIT_TIME_BINS],
            },
            "parameters": sum(
                parameter.numel()
                for parameter in self.parameters()
                if parameter.requires_grad
            ),
            "cash_abstention_present": True,
        }


@dataclass(frozen=True)
class SellSurfaceModelConfig:
    input_size: int
    hidden_sizes: tuple[int, ...] = (64, 32)
    dropout: float = 0.0
    action_count: int = SELL_ACTION_COUNT
    seed: int = 20260760

    def __post_init__(self) -> None:
        if self.input_size < 1:
            raise ValueError("sell surface input size must be positive")
        if self.action_count != SELL_ACTION_COUNT:
            raise ValueError("sell surface model requires exactly 30 actions")
        if any(value < 1 for value in self.hidden_sizes):
            raise ValueError("sell surface hidden sizes must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("sell surface dropout must be in [0, 1)")
        if self.seed < 0:
            raise ValueError("sell surface seed cannot be negative")


class SellSurfaceModel(nn.Module):
    """A compact ridge-or-MLP estimator of the immutable 30-action net surface."""

    def __init__(self, config: SellSurfaceModelConfig) -> None:
        super().__init__()
        self.config = config
        torch.manual_seed(config.seed)
        layers: list[nn.Module] = []
        input_width = config.input_size
        for hidden in config.hidden_sizes:
            layers.extend(
                (
                    nn.Linear(input_width, hidden),
                    nn.LayerNorm(hidden),
                    nn.GELU(),
                    nn.Dropout(config.dropout),
                )
            )
            input_width = hidden
        layers.append(nn.Linear(input_width, SELL_ACTION_COUNT))
        self.network = nn.Sequential(*layers)
        output = cast(nn.Linear, self.network[-1])
        nn.init.xavier_uniform_(output.weight, gain=0.15)
        nn.init.constant_(output.bias, -0.21)

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        if context.ndim != 2 or context.shape[1] != self.config.input_size:
            raise ValueError("sell surface input must have shape [batch, input_size]")
        if context.dtype != torch.float32 or not bool(torch.isfinite(context).all()):
            raise ValueError("sell surface input must be finite float32")
        return cast(torch.Tensor, self.network(context)) * 100.0

    def metadata(self) -> dict[str, Any]:
        return {
            "family": "overwiner_after_min_duration_stop_surface",
            "config": asdict(self.config),
            "actions": [asdict(action) for action in default_duration_stop_actions()],
            "output_count": SELL_ACTION_COUNT,
            "parameters": sum(
                parameter.numel()
                for parameter in self.parameters()
                if parameter.requires_grad
            ),
        }


def _binary_numpy(values: np.ndarray, name: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.size == 0:
        raise ValueError(f"{name} cannot be empty")
    if raw.dtype == np.dtype(bool):
        return raw
    try:
        numeric = raw.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be binary") from exc
    if not bool(np.isfinite(numeric).all() and np.isin(numeric, (0.0, 1.0)).all()):
        raise ValueError(f"{name} must be binary")
    return numeric.astype(bool)


def initial_class_balanced_weights(labels: np.ndarray) -> np.ndarray:
    """Give the positive and negative classes equal total initial mass."""

    binary = _binary_numpy(labels, "buy labels")
    positives = int(binary.sum())
    negatives = int(binary.size - positives)
    if positives == 0 or negatives == 0:
        raise ValueError("class balancing requires both buy outcome classes")
    return np.where(
        binary,
        binary.size / (2.0 * positives),
        binary.size / (2.0 * negatives),
    ).astype(np.float32)


def update_hard_negative_weights(
    probabilities: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    *,
    threshold: float = 0.50,
    factor: float = 2.0,
    maximum: float = 16.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Increase only false-positive weights, with a deterministic absolute cap."""

    probability = np.asarray(probabilities, dtype=np.float64)
    binary = _binary_numpy(labels, "buy labels")
    current = np.asarray(weights, dtype=np.float32)
    if probability.shape != binary.shape or current.shape != binary.shape:
        raise ValueError("hard-negative probability, label, and weight arrays must align")
    if not bool(
        np.isfinite(probability).all()
        and (probability >= 0.0).all()
        and (probability <= 1.0).all()
        and np.isfinite(current).all()
        and (current > 0.0).all()
    ):
        raise ValueError("hard-negative inputs must be finite probabilities and positive weights")
    if not 0.0 <= threshold <= 1.0 or factor < 1.0 or maximum < 1.0:
        raise ValueError("hard-negative update parameters are invalid")
    hard = (~binary) & (probability >= threshold)
    updated = current.copy()
    updated[hard] = np.minimum(updated[hard] * factor, maximum)
    return updated, hard


def weighted_buy_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    sample_weights: torch.Tensor,
) -> torch.Tensor:
    """Return normalized sample-weighted binary cross entropy for buy logits."""

    if logits.shape != labels.shape or logits.shape != sample_weights.shape:
        raise ValueError("buy loss logits, labels, and weights must align")
    if logits.numel() == 0 or not torch.is_floating_point(logits):
        raise ValueError("buy logits must be a non-empty floating tensor")
    if not bool(
        torch.isfinite(logits).all()
        and torch.isfinite(sample_weights).all()
        and (sample_weights > 0.0).all()
    ):
        raise ValueError("buy loss inputs must be finite with positive weights")
    binary = labels.to(dtype=logits.dtype)
    if not bool(((binary == 0.0) | (binary == 1.0)).all()):
        raise ValueError("buy loss labels must be binary")
    component = F.binary_cross_entropy_with_logits(logits, binary, reduction="none")
    return (component * sample_weights).sum() / sample_weights.sum()


def buy_multitask_loss(
    outputs: Mapping[str, torch.Tensor],
    labels: torch.Tensor,
    best_gross_bps: torch.Tensor,
    best_exit_minute: torch.Tensor,
    sample_weights: torch.Tensor,
    *,
    classification_weight: float = 0.55,
    mean_weight: float = 0.20,
    q10_weight: float = 0.10,
    time_weight: float = 0.15,
    target_clip_bps: float = 500.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Train every buy head while isolating mining weights to classification.

    The expected-gross and q10 heads use all pair outcomes, avoiding positive-only target
    selection.  Exit time is the earliest exact maximizing next-open minute supplied by the
    target builder.  Hard-negative sample weights affect only the BCE term.
    """

    required = (
        "buy_logits",
        "best_gross_mean_bps",
        "best_gross_q10_bps",
        "exit_time_logits",
    )
    if any(name not in outputs for name in required):
        raise ValueError("buy multitask outputs are incomplete")
    logits = outputs["buy_logits"]
    mean_prediction = outputs["best_gross_mean_bps"]
    q10_prediction = outputs["best_gross_q10_bps"]
    time_logits = outputs["exit_time_logits"]
    expected_shape = logits.shape
    if logits.ndim != 2 or logits.shape[1] != PAIR_COUNT:
        raise ValueError("buy multitask pair outputs must have shape [batch, 10]")
    if any(
        value.shape != expected_shape
        for value in (labels, best_gross_bps, best_exit_minute, sample_weights)
    ):
        raise ValueError("buy multitask targets and sample weights must align")
    if mean_prediction.shape != expected_shape or q10_prediction.shape != expected_shape:
        raise ValueError("buy gross-return heads must align with buy logits")
    if time_logits.shape != (*expected_shape, EXIT_TIME_BINS):
        raise ValueError("buy exit-time logits must have shape [batch, 10, 60]")
    if min(classification_weight, mean_weight, q10_weight, time_weight) < 0.0 or (
        classification_weight + mean_weight + q10_weight + time_weight <= 0.0
    ):
        raise ValueError("buy multitask loss weights are invalid")
    if not np.isfinite(target_clip_bps) or target_clip_bps <= 0.0:
        raise ValueError("buy gross target clip must be positive and finite")
    if not bool(
        torch.isfinite(mean_prediction).all()
        and torch.isfinite(q10_prediction).all()
        and torch.isfinite(time_logits).all()
        and torch.isfinite(best_gross_bps).all()
    ):
        raise ValueError("buy multitask predictions and gross targets must be finite")

    classification = weighted_buy_loss(logits, labels, sample_weights)
    target = best_gross_bps.to(dtype=mean_prediction.dtype).clamp(
        -target_clip_bps, target_clip_bps
    )
    target_scaled = target / 100.0
    mean_regression = F.smooth_l1_loss(
        mean_prediction / 100.0,
        target_scaled,
    )
    q10_error = target_scaled - q10_prediction / 100.0
    q10_pinball = torch.maximum(0.10 * q10_error, -0.90 * q10_error).mean()
    minute = best_exit_minute.to(dtype=torch.int64)
    if not bool(((minute >= 1) & (minute <= EXIT_TIME_BINS)).all()):
        raise ValueError("buy best-exit minute targets must be in 1..60")
    time_cross_entropy = F.cross_entropy(
        time_logits.reshape(-1, EXIT_TIME_BINS),
        (minute - 1).reshape(-1),
    )
    total = (
        classification_weight * classification
        + mean_weight * mean_regression
        + q10_weight * q10_pinball
        + time_weight * time_cross_entropy
    )
    return total, {
        "total": float(total.detach()),
        "classification_bce": float(classification.detach()),
        "mean_gross_huber": float(mean_regression.detach()),
        "q10_gross_pinball": float(q10_pinball.detach()),
        "exit_time_cross_entropy": float(time_cross_entropy.detach()),
    }


def surface_loss(
    predicted_surface: torch.Tensor,
    target_surface: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return complete-surface Huber loss, optionally weighted by episode."""

    if predicted_surface.shape != target_surface.shape:
        raise ValueError("predicted and target sell surfaces must align")
    if predicted_surface.ndim != 2 or predicted_surface.shape[1] != SELL_ACTION_COUNT:
        raise ValueError("sell surfaces must have shape [batch, 30]")
    if predicted_surface.numel() == 0 or not bool(
        torch.isfinite(predicted_surface).all()
        and torch.isfinite(target_surface).all()
    ):
        raise ValueError("sell surfaces must be non-empty and finite")
    component = F.smooth_l1_loss(
        predicted_surface,
        target_surface.to(dtype=predicted_surface.dtype),
        reduction="none",
    ).mean(dim=1)
    if sample_weights is None:
        return component.mean()
    if sample_weights.shape != component.shape or not bool(
        torch.isfinite(sample_weights).all() and (sample_weights > 0.0).all()
    ):
        raise ValueError("surface sample weights must align and be positive finite values")
    return (component * sample_weights).sum() / sample_weights.sum()


# Narrow compatibility aliases for runners/tests that use the shorter class terminology.
AfterMinBuyModel = AfterMinBuySnapshotModel
update_hard_negative_multipliers = update_hard_negative_weights


__all__ = [
    "DEFAULT_HOLD_MINUTES",
    "DEFAULT_STOP_BPS",
    "EXIT_TIME_BINS",
    "MARKET_INPUT_COUNT",
    "PAIR_COUNT",
    "SELL_ACTION_COUNT",
    "AfterMinBuyModel",
    "AfterMinBuyModelConfig",
    "AfterMinBuySnapshotModel",
    "AfterMinBuyTargets",
    "DurationStopAction",
    "PolicyOutcome",
    "SellSurfaceModel",
    "SellSurfaceModelConfig",
    "build_after_min_buy_targets",
    "build_duration_stop_surface",
    "buy_multitask_loss",
    "default_duration_stop_actions",
    "initial_class_balanced_weights",
    "simulate_duration_stop_action",
    "surface_loss",
    "update_hard_negative_multipliers",
    "update_hard_negative_weights",
    "weighted_buy_loss",
]
