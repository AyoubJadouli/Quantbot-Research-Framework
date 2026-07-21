from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

UTC_DAY_NS = 86_400_000_000_000

FROZEN_FOLD_COUNT = 3
FROZEN_BOOTSTRAP_RESAMPLES = 10_000
FROZEN_BOOTSTRAP_SEED = 20_260_762
FROZEN_ONE_SIDED_CONFIDENCE = 0.9833333333333333
FROZEN_MAXIMUM_POOLED_LOSS_RATIO = 0.995
FROZEN_MINIMUM_FAVORABLE_LOSS_FOLDS = 2
FROZEN_MAXIMUM_SINGLE_FOLD_LOSS_RATIO = 1.02
FROZEN_MINIMUM_FAVORABLE_REGRET_FOLDS = 2


def _readonly(values: np.ndarray, dtype: np.dtype[np.generic]) -> np.ndarray:
    result = np.array(values, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class ArchitectureFoldStatistics:
    """One fold's complete-surface losses and aligned cash-aware regrets.

    Losses are means over the same complete ten-pair/all-action surfaces. The
    number of validation decisions therefore supplies the exact common weight
    for pooling them. Regret vectors contain one value per validation decision.
    """

    fold_id: str
    candidate_total_loss: float
    baseline_total_loss: float
    candidate_pair_centered_mse: float
    baseline_pair_centered_mse: float
    candidate_action_centered_mse: float
    baseline_action_centered_mse: float
    timestamps_ns: NDArray[np.int64]
    candidate_cash_aware_regret_bps: NDArray[np.float64]
    baseline_cash_aware_regret_bps: NDArray[np.float64]

    def __post_init__(self) -> None:
        if not self.fold_id or self.fold_id.strip() != self.fold_id:
            raise ValueError("fold_id must be a non-empty, trimmed string")

        losses = (
            self.candidate_total_loss,
            self.baseline_total_loss,
            self.candidate_pair_centered_mse,
            self.baseline_pair_centered_mse,
            self.candidate_action_centered_mse,
            self.baseline_action_centered_mse,
        )
        if any(not np.isfinite(value) or value < 0.0 for value in losses):
            raise ValueError("architecture losses must be finite and non-negative")
        if self.baseline_total_loss <= 0.0:
            raise ValueError("baseline total loss must be positive")

        raw_timestamps = np.asarray(self.timestamps_ns)
        if raw_timestamps.ndim != 1 or raw_timestamps.dtype.kind not in "iu":
            raise ValueError("timestamps_ns must be a one-dimensional integer array")
        timestamps = _readonly(raw_timestamps, np.dtype("int64"))
        candidate = _readonly(
            np.asarray(self.candidate_cash_aware_regret_bps), np.dtype("float64")
        )
        baseline = _readonly(
            np.asarray(self.baseline_cash_aware_regret_bps), np.dtype("float64")
        )
        if len(timestamps) < 2 or candidate.shape != timestamps.shape or baseline.shape != (
            len(timestamps),
        ):
            raise ValueError("timestamps and regret vectors must be aligned and non-empty")
        if bool(np.any(np.diff(timestamps) <= 0)):
            raise ValueError("fold timestamps must be strictly increasing")
        if not bool(np.isfinite(candidate).all() and np.isfinite(baseline).all()):
            raise ValueError("cash-aware regrets must be finite")
        if bool(np.any(candidate < 0.0) or np.any(baseline < 0.0)):
            raise ValueError("cash-aware regrets must be non-negative")
        if len(np.unique(timestamps // UTC_DAY_NS)) < 2:
            raise ValueError("each fold requires at least two UTC-day clusters")

        object.__setattr__(self, "timestamps_ns", timestamps)
        object.__setattr__(self, "candidate_cash_aware_regret_bps", candidate)
        object.__setattr__(self, "baseline_cash_aware_regret_bps", baseline)


@dataclass(frozen=True)
class FoldFutilityStatistics:
    fold_id: str
    validation_decisions: int
    utc_days: int
    candidate_total_loss: float
    baseline_total_loss: float
    total_loss_ratio: float
    candidate_pair_centered_mse: float
    baseline_pair_centered_mse: float
    candidate_action_centered_mse: float
    baseline_action_centered_mse: float
    regret_delta_mean_bps: float
    favorable_total_loss: bool
    favorable_regret: bool


@dataclass(frozen=True)
class DayClusterBootstrapBound:
    utc_days: int
    observed_mean_delta_bps: float
    upper_mean_delta_bps: float
    bootstrap_standard_error_bps: float
    confidence_level: float = FROZEN_ONE_SIDED_CONFIDENCE
    resamples: int = FROZEN_BOOTSTRAP_RESAMPLES
    seed: int = FROZEN_BOOTSTRAP_SEED
    weighting: str = "equal_weight_per_utc_day"


@dataclass(frozen=True)
class ArchitectureFutilityDecision:
    passed: bool
    reasons: tuple[str, ...]
    pooled_candidate_total_loss: float
    pooled_baseline_total_loss: float
    pooled_total_loss_ratio: float
    pooled_candidate_pair_centered_mse: float
    pooled_baseline_pair_centered_mse: float
    pooled_candidate_action_centered_mse: float
    pooled_baseline_action_centered_mse: float
    favorable_total_loss_folds: int
    maximum_fold_total_loss_ratio: float
    favorable_regret_folds: int
    regret_bootstrap: DayClusterBootstrapBound
    folds: tuple[FoldFutilityStatistics, ...]


def _daily_regret_delta(fold: ArchitectureFoldStatistics) -> tuple[np.ndarray, np.ndarray]:
    timestamps = np.asarray(fold.timestamps_ns, dtype=np.int64)
    day_ids = timestamps // UTC_DAY_NS
    unique_days, starts, counts = np.unique(
        day_ids, return_index=True, return_counts=True
    )
    delta = (
        np.asarray(fold.candidate_cash_aware_regret_bps, dtype=np.float64)
        - np.asarray(fold.baseline_cash_aware_regret_bps, dtype=np.float64)
    )
    daily = np.add.reduceat(delta, starts) / counts
    return unique_days, np.asarray(daily, dtype=np.float64)


def _weighted_mean(values: Sequence[float], weights: NDArray[np.float64]) -> float:
    return float(np.average(np.asarray(values, dtype=np.float64), weights=weights))


def _day_cluster_upper_bound(daily_delta: NDArray[np.float64]) -> DayClusterBootstrapBound:
    generator = np.random.default_rng(FROZEN_BOOTSTRAP_SEED)
    indices = generator.integers(
        0,
        len(daily_delta),
        size=(FROZEN_BOOTSTRAP_RESAMPLES, len(daily_delta)),
        endpoint=False,
    )
    bootstrap_means = np.asarray(daily_delta[indices].mean(axis=1), dtype=np.float64)
    return DayClusterBootstrapBound(
        utc_days=int(len(daily_delta)),
        observed_mean_delta_bps=float(daily_delta.mean()),
        upper_mean_delta_bps=float(
            np.quantile(
                bootstrap_means,
                FROZEN_ONE_SIDED_CONFIDENCE,
                method="higher",
            )
        ),
        bootstrap_standard_error_bps=float(bootstrap_means.std(ddof=1)),
    )


def evaluate_architecture_futility(
    folds: Sequence[ArchitectureFoldStatistics],
) -> ArchitectureFutilityDecision:
    """Apply the frozen Plan-0050 three-fold architecture futility gate.

    Candidate-minus-baseline regret is first averaged inside each UTC day.
    Those day clusters are then concatenated across folds and receive equal
    weight in the pooled ordinary cluster bootstrap.
    """

    normalized = tuple(folds)
    if len(normalized) != FROZEN_FOLD_COUNT:
        raise ValueError("architecture futility evaluation requires exactly three folds")
    fold_ids = tuple(fold.fold_id for fold in normalized)
    if len(set(fold_ids)) != FROZEN_FOLD_COUNT:
        raise ValueError("architecture futility fold IDs must be unique")

    weights = np.asarray(
        [len(fold.timestamps_ns) for fold in normalized], dtype=np.float64
    )
    daily_parts: list[np.ndarray] = []
    all_day_ids: list[np.ndarray] = []
    fold_results: list[FoldFutilityStatistics] = []
    for fold in normalized:
        days, daily_delta = _daily_regret_delta(fold)
        all_day_ids.append(days)
        daily_parts.append(daily_delta)
        ratio = fold.candidate_total_loss / fold.baseline_total_loss
        regret_delta = float(daily_delta.mean())
        fold_results.append(
            FoldFutilityStatistics(
                fold_id=fold.fold_id,
                validation_decisions=len(fold.timestamps_ns),
                utc_days=len(days),
                candidate_total_loss=float(fold.candidate_total_loss),
                baseline_total_loss=float(fold.baseline_total_loss),
                total_loss_ratio=float(ratio),
                candidate_pair_centered_mse=float(
                    fold.candidate_pair_centered_mse
                ),
                baseline_pair_centered_mse=float(fold.baseline_pair_centered_mse),
                candidate_action_centered_mse=float(
                    fold.candidate_action_centered_mse
                ),
                baseline_action_centered_mse=float(
                    fold.baseline_action_centered_mse
                ),
                regret_delta_mean_bps=regret_delta,
                favorable_total_loss=fold.candidate_total_loss
                < fold.baseline_total_loss,
                favorable_regret=regret_delta < 0.0,
            )
        )

    concatenated_days = np.concatenate(all_day_ids)
    if len(np.unique(concatenated_days)) != len(concatenated_days):
        raise ValueError("a UTC-day cluster cannot appear in more than one fold")
    pooled_daily_delta = np.concatenate(daily_parts).astype(np.float64, copy=False)
    regret_bound = _day_cluster_upper_bound(pooled_daily_delta)

    pooled_candidate_total = _weighted_mean(
        [fold.candidate_total_loss for fold in normalized], weights
    )
    pooled_baseline_total = _weighted_mean(
        [fold.baseline_total_loss for fold in normalized], weights
    )
    pooled_candidate_pair = _weighted_mean(
        [fold.candidate_pair_centered_mse for fold in normalized], weights
    )
    pooled_baseline_pair = _weighted_mean(
        [fold.baseline_pair_centered_mse for fold in normalized], weights
    )
    pooled_candidate_action = _weighted_mean(
        [fold.candidate_action_centered_mse for fold in normalized], weights
    )
    pooled_baseline_action = _weighted_mean(
        [fold.baseline_action_centered_mse for fold in normalized], weights
    )
    pooled_ratio = pooled_candidate_total / pooled_baseline_total
    favorable_loss_folds = sum(row.favorable_total_loss for row in fold_results)
    maximum_fold_ratio = max(row.total_loss_ratio for row in fold_results)
    favorable_regret_folds = sum(row.favorable_regret for row in fold_results)

    reasons: list[str] = []
    if pooled_ratio > FROZEN_MAXIMUM_POOLED_LOSS_RATIO:
        reasons.append("pooled_total_loss_ratio_exceeds_0p995")
    if pooled_candidate_pair >= pooled_baseline_pair:
        reasons.append("pooled_pair_centered_mse_not_improved")
    if pooled_candidate_action >= pooled_baseline_action:
        reasons.append("pooled_action_centered_mse_not_improved")
    if favorable_loss_folds < FROZEN_MINIMUM_FAVORABLE_LOSS_FOLDS:
        reasons.append("insufficient_favorable_total_loss_folds")
    if maximum_fold_ratio > FROZEN_MAXIMUM_SINGLE_FOLD_LOSS_RATIO:
        reasons.append("single_fold_total_loss_ratio_exceeds_1p02")
    if favorable_regret_folds < FROZEN_MINIMUM_FAVORABLE_REGRET_FOLDS:
        reasons.append("insufficient_favorable_regret_folds")
    if regret_bound.upper_mean_delta_bps >= 0.0:
        reasons.append("regret_bootstrap_upper_bound_not_below_zero")

    return ArchitectureFutilityDecision(
        passed=not reasons,
        reasons=tuple(reasons),
        pooled_candidate_total_loss=pooled_candidate_total,
        pooled_baseline_total_loss=pooled_baseline_total,
        pooled_total_loss_ratio=float(pooled_ratio),
        pooled_candidate_pair_centered_mse=pooled_candidate_pair,
        pooled_baseline_pair_centered_mse=pooled_baseline_pair,
        pooled_candidate_action_centered_mse=pooled_candidate_action,
        pooled_baseline_action_centered_mse=pooled_baseline_action,
        favorable_total_loss_folds=favorable_loss_folds,
        maximum_fold_total_loss_ratio=float(maximum_fold_ratio),
        favorable_regret_folds=favorable_regret_folds,
        regret_bootstrap=regret_bound,
        folds=tuple(fold_results),
    )


__all__ = [
    "ArchitectureFoldStatistics",
    "ArchitectureFutilityDecision",
    "DayClusterBootstrapBound",
    "FROZEN_BOOTSTRAP_RESAMPLES",
    "FROZEN_BOOTSTRAP_SEED",
    "FROZEN_FOLD_COUNT",
    "FROZEN_MAXIMUM_POOLED_LOSS_RATIO",
    "FROZEN_MAXIMUM_SINGLE_FOLD_LOSS_RATIO",
    "FROZEN_MINIMUM_FAVORABLE_LOSS_FOLDS",
    "FROZEN_MINIMUM_FAVORABLE_REGRET_FOLDS",
    "FROZEN_ONE_SIDED_CONFIDENCE",
    "FoldFutilityStatistics",
    "evaluate_architecture_futility",
]
