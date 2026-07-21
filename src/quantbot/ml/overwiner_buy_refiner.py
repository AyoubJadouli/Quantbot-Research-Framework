from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Final, cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from quantbot.ml.overwiner_forced_entry_exit import (
    DEFAULT_TIMEOUTS,
    MARKET_INPUT_COUNT,
    PAIR_COUNT,
)

BASE_SCORE_COUNT: Final[int] = PAIR_COUNT * len(DEFAULT_TIMEOUTS)
PAIR_ONE_HOT_COUNT: Final[int] = PAIR_COUNT
TIMEOUT_ONE_HOT_COUNT: Final[int] = len(DEFAULT_TIMEOUTS)
SCORE_SUMMARY_COUNT: Final[int] = 4
BUY_REFINER_INPUT_COUNT: Final[int] = (
    3 * MARKET_INPUT_COUNT
    + BASE_SCORE_COUNT
    + PAIR_ONE_HOT_COUNT
    + TIMEOUT_ONE_HOT_COUNT
    + SCORE_SUMMARY_COUNT
)
ONE_DAY_NS: Final[int] = 86_400_000_000_000


@dataclass(frozen=True)
class BuyRefinerConfig:
    input_size: int = BUY_REFINER_INPUT_COUNT
    hidden_size: int = 64
    bottleneck_size: int = 32
    dropout: float = 0.10
    learning_rate: float = 0.0005
    seed: int = 20260759

    def __post_init__(self) -> None:
        if self.input_size != BUY_REFINER_INPUT_COUNT:
            raise ValueError("buy refiner input schema is frozen at 205 features")
        if min(self.hidden_size, self.bottleneck_size) < 1:
            raise ValueError("buy refiner hidden sizes must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("buy refiner dropout must be in [0, 1)")
        if self.learning_rate <= 0.0:
            raise ValueError("buy refiner learning rate must be positive")
        if self.seed < 0:
            raise ValueError("buy refiner seed cannot be negative")


@dataclass(frozen=True)
class BuyRefinerDataset:
    features: np.ndarray
    profitable: np.ndarray
    net_bps: np.ndarray
    entry_time_ns: np.ndarray

    def validate(self) -> None:
        rows = len(self.features)
        if np.asarray(self.features).shape != (rows, BUY_REFINER_INPUT_COUNT):
            raise ValueError("buy refiner features must have shape [rows, 205]")
        if np.asarray(self.features).dtype != np.dtype(np.float32):
            raise ValueError("buy refiner features must use float32")
        if np.asarray(self.profitable).shape != (rows,):
            raise ValueError("buy refiner labels must have one value per row")
        if np.asarray(self.profitable).dtype != np.dtype(bool):
            raise ValueError("buy refiner labels must use boolean dtype")
        if np.asarray(self.net_bps).shape != (rows,):
            raise ValueError("buy refiner returns must have one value per row")
        if np.asarray(self.net_bps).dtype != np.dtype(np.float32):
            raise ValueError("buy refiner returns must use float32")
        if np.asarray(self.entry_time_ns).shape != (rows,):
            raise ValueError("buy refiner timestamps must have one value per row")
        if np.asarray(self.entry_time_ns).dtype != np.dtype(np.int64):
            raise ValueError("buy refiner timestamps must use int64 nanoseconds")
        if rows == 0:
            raise ValueError("buy refiner dataset cannot be empty")
        if not bool(
            np.isfinite(np.asarray(self.features)).all()
            and np.isfinite(np.asarray(self.net_bps)).all()
        ):
            raise ValueError("buy refiner dataset must be finite")
        if len(np.unique(np.asarray(self.profitable))) != 2:
            raise ValueError("buy refiner dataset requires both outcome classes")
        if rows > 1 and bool(np.any(np.diff(np.asarray(self.entry_time_ns)) < 0)):
            raise ValueError("buy refiner rows must be chronological")


@dataclass(frozen=True)
class PrecisionFrontierRow:
    threshold: float
    trades: int
    active_days: int
    wins: int
    precision: float
    recall: float
    precision_wilson_lower_95: float
    mean_net_bps: float
    median_net_bps: float
    total_log_return: float
    eligible_count_days: bool
    profitable: bool


class BuyPrecisionRefiner(nn.Module):
    def __init__(self, config: BuyRefinerConfig) -> None:
        super().__init__()
        torch.manual_seed(config.seed)
        self.config = config
        self.network = nn.Sequential(
            nn.Linear(config.input_size, config.hidden_size),
            nn.LayerNorm(config.hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size, config.bottleneck_size),
            nn.LayerNorm(config.bottleneck_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.bottleneck_size, 1),
        )
        nn.init.xavier_uniform_(cast(nn.Linear, self.network[-1]).weight, gain=0.25)
        nn.init.constant_(cast(nn.Linear, self.network[-1]).bias, 0.0)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.config.input_size:
            raise ValueError("buy refiner tensor must have shape [batch, 205]")
        if features.dtype != torch.float32 or not bool(torch.isfinite(features).all()):
            raise ValueError("buy refiner tensor must be finite float32")
        return cast(torch.Tensor, self.network(features)).squeeze(-1)

    def metadata(self) -> dict[str, Any]:
        return {
            "family": "overwiner_iterative_false_positive_buy_refiner",
            "config": asdict(self.config),
            "input_schema": {
                "selected_pair_market": MARKET_INPUT_COUNT,
                "cross_pair_mean": MARKET_INPUT_COUNT,
                "cross_pair_std": MARKET_INPUT_COUNT,
                "base_action_scores": BASE_SCORE_COUNT,
                "selected_pair_one_hot": PAIR_ONE_HOT_COUNT,
                "selected_timeout_one_hot": TIMEOUT_ONE_HOT_COUNT,
                "score_summary": SCORE_SUMMARY_COUNT,
            },
            "parameters": sum(
                parameter.numel()
                for parameter in self.parameters()
                if parameter.requires_grad
            ),
            "cash_abstention_present": True,
        }


def build_buy_refiner_features(
    market: np.ndarray,
    entry_scores_bps: np.ndarray,
    selected_pair: np.ndarray,
    selected_timeout: np.ndarray,
    *,
    timeouts: Sequence[int] = DEFAULT_TIMEOUTS,
) -> np.ndarray:
    market_values = np.asarray(market, dtype=np.float32)
    scores = np.asarray(entry_scores_bps, dtype=np.float32)
    pair = np.asarray(selected_pair, dtype=np.int64)
    timeout = np.asarray(selected_timeout, dtype=np.int64)
    timeout_values = tuple(int(value) for value in timeouts)
    rows = len(market_values)
    if market_values.shape != (rows, PAIR_COUNT, MARKET_INPUT_COUNT):
        raise ValueError("refiner market must have shape [rows, 10, 49]")
    if scores.shape != (rows, PAIR_COUNT, len(timeout_values)):
        raise ValueError("refiner scores must align with the pair/timeout grid")
    if pair.shape != (rows,) or timeout.shape != (rows,):
        raise ValueError("selected refiner action must have one value per row")
    if rows == 0:
        raise ValueError("cannot build empty buy refiner features")
    if bool((pair < 0).any() or (pair >= PAIR_COUNT).any()):
        raise ValueError("selected refiner pair is out of range")
    timeout_lookup = {value: index for index, value in enumerate(timeout_values)}
    if any(int(value) not in timeout_lookup for value in timeout):
        raise ValueError("selected refiner timeout is outside the frozen grid")
    if not bool(np.isfinite(market_values).all() and np.isfinite(scores).all()):
        raise ValueError("refiner inputs must be finite")

    row = np.arange(rows, dtype=np.int64)
    selected_market = market_values[row, pair]
    market_mean = market_values.mean(axis=1, dtype=np.float32)
    market_std = market_values.std(axis=1, dtype=np.float32)
    flat_scores = scores.reshape(rows, -1)
    score_order = np.sort(flat_scores, axis=1)
    timeout_index = np.asarray(
        [timeout_lookup[int(value)] for value in timeout],
        dtype=np.int64,
    )
    action = pair * len(timeout_values) + timeout_index
    selected_score = flat_scores[row, action]
    score_summary = np.stack(
        (
            selected_score,
            score_order[:, -1] - score_order[:, -2],
            flat_scores.mean(axis=1),
            flat_scores.std(axis=1),
        ),
        axis=1,
    ).astype(np.float32)
    pair_one_hot = np.eye(PAIR_COUNT, dtype=np.float32)[pair]
    timeout_one_hot = np.eye(len(timeout_values), dtype=np.float32)[timeout_index]
    result = np.concatenate(
        (
            selected_market,
            market_mean,
            market_std,
            flat_scores / 100.0,
            pair_one_hot,
            timeout_one_hot,
            score_summary / 100.0,
        ),
        axis=1,
    ).astype(np.float32)
    if result.shape != (rows, BUY_REFINER_INPUT_COUNT):
        raise RuntimeError("buy refiner feature assembly violated the frozen schema")
    if not bool(np.isfinite(result).all()):
        raise ValueError("derived buy refiner features must be finite")
    return result


def initial_class_balanced_weights(profitable: np.ndarray) -> np.ndarray:
    labels = np.asarray(profitable, dtype=bool)
    if labels.ndim != 1 or len(labels) == 0 or len(np.unique(labels)) != 2:
        raise ValueError("class balancing requires a non-empty binary label vector")
    positives = int(labels.sum())
    negatives = len(labels) - positives
    weights = np.where(
        labels,
        len(labels) / (2.0 * positives),
        len(labels) / (2.0 * negatives),
    ).astype(np.float32)
    return weights


def update_hard_negative_multipliers(
    probabilities: np.ndarray,
    profitable: np.ndarray,
    multipliers: np.ndarray,
    *,
    threshold: float = 0.50,
    factor: float = 2.0,
    maximum: float = 16.0,
) -> tuple[np.ndarray, np.ndarray]:
    probability = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(profitable, dtype=bool)
    current = np.asarray(multipliers, dtype=np.float32)
    if (
        labels.ndim != 1
        or probability.shape != labels.shape
        or current.shape != labels.shape
    ):
        raise ValueError("hard-negative vectors must align")
    if not bool(np.isfinite(probability).all()) or bool(
        (probability < 0.0).any() or (probability > 1.0).any()
    ):
        raise ValueError("hard-negative probabilities must be finite in [0, 1]")
    if not bool(np.isfinite(current).all() and (current > 0.0).all()):
        raise ValueError("hard-negative multipliers must be finite and positive")
    if (
        not np.isfinite(threshold)
        or not np.isfinite(factor)
        or not np.isfinite(maximum)
        or not 0.0 <= threshold <= 1.0
        or factor < 1.0
        or maximum < 1.0
        or bool((current > maximum).any())
    ):
        raise ValueError("hard-negative mining parameters are invalid")
    hard = (~labels) & (probability >= threshold)
    updated = current.copy()
    updated[hard] = np.minimum(updated[hard] * factor, maximum)
    return updated, hard


def weighted_refiner_loss(
    logits: torch.Tensor,
    profitable: torch.Tensor,
    sample_weights: torch.Tensor,
) -> torch.Tensor:
    if logits.ndim != 1 or profitable.shape != logits.shape:
        raise ValueError("refiner logits and labels must be aligned vectors")
    if sample_weights.shape != logits.shape:
        raise ValueError("refiner sample weights must align with logits")
    if not bool(
        torch.isfinite(logits).all()
        and torch.isfinite(sample_weights).all()
        and (sample_weights > 0.0).all()
    ):
        raise ValueError("refiner loss inputs must be finite with positive weights")
    losses = F.binary_cross_entropy_with_logits(
        logits,
        profitable.to(logits.dtype),
        reduction="none",
    )
    return (losses * sample_weights).sum() / sample_weights.sum()


def wilson_lower_bound(successes: int, trials: int, z: float = 1.959963984540054) -> float:
    if trials < 0 or successes < 0 or successes > trials or z <= 0.0:
        raise ValueError("Wilson interval arguments are invalid")
    if trials == 0:
        return 0.0
    proportion = successes / trials
    denominator = 1.0 + z * z / trials
    centre = proportion + z * z / (2.0 * trials)
    adjustment = z * np.sqrt(
        proportion * (1.0 - proportion) / trials + z * z / (4.0 * trials * trials)
    )
    return float((centre - adjustment) / denominator)


def build_precision_frontier(
    probabilities: np.ndarray,
    dataset: BuyRefinerDataset,
    thresholds: Sequence[float],
    *,
    minimum_trades: int,
    minimum_active_days: int,
) -> tuple[PrecisionFrontierRow, ...]:
    dataset.validate()
    probability = np.asarray(probabilities, dtype=np.float64)
    if probability.shape != (len(dataset.features),) or not bool(
        np.isfinite(probability).all()
    ):
        raise ValueError("refiner probabilities must align with the dataset")
    if bool((probability < 0.0).any() or (probability > 1.0).any()):
        raise ValueError("refiner probabilities must be in [0, 1]")
    threshold_values = tuple(float(value) for value in thresholds)
    if (
        not threshold_values
        or tuple(sorted(set(threshold_values))) != threshold_values
        or threshold_values[0] < 0.0
        or threshold_values[-1] > 1.0
        or min(minimum_trades, minimum_active_days) < 1
    ):
        raise ValueError("precision frontier contract is invalid")
    total_positives = int(np.asarray(dataset.profitable).sum())
    rows: list[PrecisionFrontierRow] = []
    for threshold in threshold_values:
        accepted = probability >= threshold
        trades = int(accepted.sum())
        wins = int(np.asarray(dataset.profitable)[accepted].sum())
        net = np.asarray(dataset.net_bps, dtype=np.float64)[accepted]
        active_days = int(
            len(np.unique(np.asarray(dataset.entry_time_ns)[accepted] // ONE_DAY_NS))
        )
        precision = wins / trades if trades else 0.0
        recall = wins / total_positives if total_positives else 0.0
        if trades:
            factors = 1.0 + net / 10_000.0
            if not bool(np.isfinite(factors).all() and (factors > 0.0).all()):
                raise ValueError("accepted refiner returns contain an invalid equity factor")
            mean_net = float(net.mean())
            median_net = float(np.median(net))
            total_log = float(np.log(factors).sum())
        else:
            mean_net = 0.0
            median_net = 0.0
            total_log = 0.0
        eligible = trades >= minimum_trades and active_days >= minimum_active_days
        rows.append(
            PrecisionFrontierRow(
                threshold=threshold,
                trades=trades,
                active_days=active_days,
                wins=wins,
                precision=precision,
                recall=recall,
                precision_wilson_lower_95=wilson_lower_bound(wins, trades),
                mean_net_bps=mean_net,
                median_net_bps=median_net,
                total_log_return=total_log,
                eligible_count_days=eligible,
                profitable=eligible and mean_net > 0.0 and total_log > 0.0,
            )
        )
    return tuple(rows)


def select_precision_frontier_row(
    frontier: Sequence[PrecisionFrontierRow],
) -> tuple[PrecisionFrontierRow, bool]:
    rows = tuple(frontier)
    if not rows:
        raise ValueError("cannot select an empty precision frontier")
    eligible = tuple(row for row in rows if row.eligible_count_days)
    if not eligible:
        raise ValueError("no precision frontier row meets the minimum support contract")
    profitable = tuple(row for row in eligible if row.profitable)
    if profitable:
        selected = max(
            profitable,
            key=lambda row: (
                row.precision_wilson_lower_95,
                row.total_log_return,
                row.trades,
                -row.threshold,
            ),
        )
        return selected, True
    selected = max(
        eligible,
        key=lambda row: (
            row.total_log_return,
            row.precision_wilson_lower_95,
            row.trades,
            -row.threshold,
        ),
    )
    return selected, False


__all__ = [
    "BASE_SCORE_COUNT",
    "BUY_REFINER_INPUT_COUNT",
    "BuyPrecisionRefiner",
    "BuyRefinerConfig",
    "BuyRefinerDataset",
    "PrecisionFrontierRow",
    "build_buy_refiner_features",
    "build_precision_frontier",
    "initial_class_balanced_weights",
    "select_precision_frontier_row",
    "update_hard_negative_multipliers",
    "weighted_refiner_loss",
    "wilson_lower_bound",
]
