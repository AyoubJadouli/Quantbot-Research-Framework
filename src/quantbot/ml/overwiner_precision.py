from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from quantbot.ml.overwiner_model import QUANTILE_LEVELS


@dataclass(frozen=True)
class ForecastQuality:
    outcomes: int
    mean_absolute_error_bps: float
    root_mean_squared_error_bps: float
    mean_pinball_loss_bps: float
    positive_brier: float
    positive_log_loss: float
    net_ge_30_brier: float
    net_ge_30_log_loss: float
    quantile_mean_absolute_coverage_error: float
    quantile_maximum_absolute_coverage_error: float


@dataclass(frozen=True)
class RankingQuality:
    horizon_minutes: int
    ranking_field: str
    mean_selected_net_bps: float
    mean_cash_aware_regret_bps: float
    regret_q90_bps: float
    exact_best_fraction: float
    within_20_bps_of_best_fraction: float
    positive_selected_fraction: float


def _prediction_arrays(
    outputs: dict[str, np.ndarray],
    targets: np.ndarray,
    label_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    realized = np.asarray(targets, dtype=np.float64)
    mean = np.asarray(outputs["mean_net_bps"], dtype=np.float64)
    quantiles = np.asarray(outputs["net_quantiles_bps"], dtype=np.float64)
    positive = np.asarray(outputs["p_positive"], dtype=np.float64)
    goal = np.asarray(outputs["p_net_ge_30"], dtype=np.float64)
    pair_mask = np.asarray(label_mask)
    if realized.ndim != 3 or mean.shape != realized.shape:
        raise ValueError("targets and mean predictions must have shape [time, pair, horizon]")
    if quantiles.shape != (*realized.shape, len(QUANTILE_LEVELS)):
        raise ValueError("quantile predictions do not match targets")
    if positive.shape != realized.shape or goal.shape != realized.shape:
        raise ValueError("probability predictions do not match targets")
    if pair_mask.shape != realized.shape[:2] or pair_mask.dtype != np.dtype("bool"):
        raise ValueError("label_mask must be bool with shape [time, pair]")
    valid = np.broadcast_to(pair_mask[..., None], realized.shape) & np.isfinite(realized)
    finite = (
        np.isfinite(mean)
        & np.isfinite(positive)
        & np.isfinite(goal)
        & np.isfinite(quantiles).all(axis=-1)
    )
    if not bool(valid.any()) or bool(np.any(valid & ~finite)):
        raise ValueError("valid predictions and targets must be finite and non-empty")
    if bool(np.any(valid & ((positive < 0.0) | (positive > 1.0)))):
        raise ValueError("positive probabilities must be in [0, 1]")
    if bool(np.any(valid & ((goal < 0.0) | (goal > positive + 1e-6)))):
        raise ValueError("30-bps probabilities must be in [0, p_positive]")
    if bool(np.any(np.diff(quantiles, axis=-1)[valid] < -1e-5)):
        raise ValueError("quantile predictions must be monotone")
    return realized, mean, quantiles, positive, goal, valid


def per_timestamp_losses(
    outputs: dict[str, np.ndarray],
    targets: np.ndarray,
    label_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return aligned loss series for paired chronological comparisons."""

    realized, mean, quantiles, positive, goal, valid = _prediction_arrays(
        outputs, targets, label_mask
    )
    count = valid.sum(axis=(1, 2)).astype(np.float64)
    usable_time = count > 0
    levels = np.asarray(QUANTILE_LEVELS, dtype=np.float64)
    error = realized[..., None] - quantiles
    pinball = np.maximum(levels * error, (levels - 1.0) * error)
    positive_truth = realized > 0.0
    goal_truth = realized >= 30.0

    def average_time(values: np.ndarray) -> np.ndarray:
        masked = np.where(valid, values, 0.0)
        result = np.full(len(realized), np.nan, dtype=np.float64)
        result[usable_time] = masked.sum(axis=(1, 2))[usable_time] / count[usable_time]
        return result

    pinball_mask = np.broadcast_to(valid[..., None], pinball.shape)
    pinball_count = pinball_mask.sum(axis=(1, 2, 3)).astype(np.float64)
    pinball_time = np.full(len(realized), np.nan, dtype=np.float64)
    pinball_time[usable_time] = (
        np.where(pinball_mask, pinball, 0.0).sum(axis=(1, 2, 3))[usable_time]
        / pinball_count[usable_time]
    )
    return {
        "absolute_error_bps": average_time(np.abs(mean - realized)),
        "squared_error_bps2": average_time(np.square(mean - realized)),
        "pinball_loss_bps": pinball_time,
        "positive_brier": average_time(np.square(positive - positive_truth)),
        "net_ge_30_brier": average_time(np.square(goal - goal_truth)),
    }


def forecast_quality(
    outputs: dict[str, np.ndarray],
    targets: np.ndarray,
    label_mask: np.ndarray,
) -> ForecastQuality:
    realized, mean, quantiles, positive, goal, valid = _prediction_arrays(
        outputs, targets, label_mask
    )
    errors = mean[valid] - realized[valid]
    levels = np.asarray(QUANTILE_LEVELS, dtype=np.float64)
    quantile_errors = realized[..., None] - quantiles
    pinball = np.maximum(
        levels * quantile_errors,
        (levels - 1.0) * quantile_errors,
    )
    expanded = np.broadcast_to(valid[..., None], pinball.shape)
    positive_truth = (realized[valid] > 0.0).astype(np.float64)
    goal_truth = (realized[valid] >= 30.0).astype(np.float64)
    positive_values = positive[valid]
    goal_values = goal[valid]
    eps = 1e-12

    coverages = np.asarray(
        [
            np.mean(realized[valid] <= quantiles[..., index][valid])
            for index in range(len(QUANTILE_LEVELS))
        ],
        dtype=np.float64,
    )
    coverage_error = np.abs(coverages - levels)
    return ForecastQuality(
        outcomes=int(valid.sum()),
        mean_absolute_error_bps=float(np.mean(np.abs(errors))),
        root_mean_squared_error_bps=float(np.sqrt(np.mean(np.square(errors)))),
        mean_pinball_loss_bps=float(np.mean(pinball[expanded])),
        positive_brier=float(np.mean(np.square(positive_values - positive_truth))),
        positive_log_loss=float(
            -np.mean(
                positive_truth * np.log(np.clip(positive_values, eps, 1.0 - eps))
                + (1.0 - positive_truth)
                * np.log1p(-np.clip(positive_values, eps, 1.0 - eps))
            )
        ),
        net_ge_30_brier=float(np.mean(np.square(goal_values - goal_truth))),
        net_ge_30_log_loss=float(
            -np.mean(
                goal_truth * np.log(np.clip(goal_values, eps, 1.0 - eps))
                + (1.0 - goal_truth)
                * np.log1p(-np.clip(goal_values, eps, 1.0 - eps))
            )
        ),
        quantile_mean_absolute_coverage_error=float(np.mean(coverage_error)),
        quantile_maximum_absolute_coverage_error=float(np.max(coverage_error)),
    )


def ranking_quality(
    outputs: dict[str, np.ndarray],
    targets: np.ndarray,
    *,
    horizons_minutes: tuple[int, ...] = (5, 15, 30, 60),
) -> tuple[RankingQuality, ...]:
    realized = np.asarray(targets, dtype=np.float64)
    if realized.ndim != 3 or realized.shape[2] != len(horizons_minutes):
        raise ValueError("ranking targets do not match the declared horizons")
    fields = {
        "mean_net_bps": np.asarray(outputs["mean_net_bps"], dtype=np.float64),
        "q10_net_bps": np.asarray(outputs["net_quantiles_bps"], dtype=np.float64)[
            ..., QUANTILE_LEVELS.index(0.10)
        ],
    }
    rows = np.arange(len(realized))
    result: list[RankingQuality] = []
    for name, values in fields.items():
        if values.shape != realized.shape or not bool(np.isfinite(values).all()):
            raise ValueError("ranking values must be finite and match targets")
        for horizon_index, horizon in enumerate(horizons_minutes):
            selected = np.argmax(values[..., horizon_index], axis=1)
            selected_net = realized[rows, selected, horizon_index]
            best_pair = np.argmax(realized[..., horizon_index], axis=1)
            raw_best = np.max(realized[..., horizon_index], axis=1)
            cash_aware_best = np.maximum(raw_best, 0.0)
            regret = cash_aware_best - selected_net
            result.append(
                RankingQuality(
                    horizon_minutes=horizon,
                    ranking_field=name,
                    mean_selected_net_bps=float(np.mean(selected_net)),
                    mean_cash_aware_regret_bps=float(np.mean(regret)),
                    regret_q90_bps=float(np.quantile(regret, 0.90)),
                    exact_best_fraction=float(np.mean(selected == best_pair)),
                    within_20_bps_of_best_fraction=float(
                        np.mean(raw_best - selected_net <= 20.0)
                    ),
                    positive_selected_fraction=float(np.mean(selected_net > 0.0)),
                )
            )
    return tuple(result)


def paired_day_bootstrap(
    timestamps_ns: np.ndarray,
    baseline_loss: np.ndarray,
    candidate_loss: np.ndarray,
    *,
    samples: int = 20_000,
    seed: int = 20260702,
) -> dict[str, float | int]:
    timestamps = np.asarray(timestamps_ns)
    baseline = np.asarray(baseline_loss, dtype=np.float64)
    candidate = np.asarray(candidate_loss, dtype=np.float64)
    if timestamps.ndim != 1 or timestamps.dtype != np.dtype("int64"):
        raise ValueError("timestamps_ns must be one-dimensional int64")
    if baseline.shape != timestamps.shape or candidate.shape != timestamps.shape:
        raise ValueError("paired losses must align with timestamps")
    if samples < 100:
        raise ValueError("bootstrap samples must be at least 100")
    usable = np.isfinite(baseline) & np.isfinite(candidate)
    if not bool(usable.any()):
        raise ValueError("paired comparison contains no finite losses")
    days = timestamps.astype("datetime64[ns]").astype("datetime64[D]")
    unique_days = np.unique(days[usable])
    if len(unique_days) < 2:
        raise ValueError("paired day bootstrap requires at least two days")
    difference = candidate - baseline
    day_means = np.asarray(
        [np.mean(difference[usable & (days == day)]) for day in unique_days],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(day_means), size=(samples, len(day_means)))
    bootstrapped = day_means[draws].mean(axis=1)
    return {
        "days": len(day_means),
        "candidate_minus_baseline": float(np.mean(difference[usable])),
        "day_weighted_difference": float(np.mean(day_means)),
        "ci95_low": float(np.quantile(bootstrapped, 0.025)),
        "ci95_high": float(np.quantile(bootstrapped, 0.975)),
        "probability_candidate_lower": float(np.mean(bootstrapped < 0.0)),
    }


def compare_forecasts(
    *,
    timestamps_ns: np.ndarray,
    baseline: dict[str, np.ndarray],
    candidate: dict[str, np.ndarray],
    targets: np.ndarray,
    label_mask: np.ndarray,
    bootstrap_samples: int = 20_000,
) -> dict[str, Any]:
    baseline_quality = forecast_quality(baseline, targets, label_mask)
    candidate_quality = forecast_quality(candidate, targets, label_mask)
    baseline_losses = per_timestamp_losses(baseline, targets, label_mask)
    candidate_losses = per_timestamp_losses(candidate, targets, label_mask)
    paired = {
        name: paired_day_bootstrap(
            timestamps_ns,
            baseline_losses[name],
            candidate_losses[name],
            samples=bootstrap_samples,
        )
        for name in baseline_losses
    }
    return {
        "baseline_quality": asdict(baseline_quality),
        "candidate_quality": asdict(candidate_quality),
        "candidate_minus_baseline": {
            name: float(getattr(candidate_quality, name) - getattr(baseline_quality, name))
            for name in asdict(baseline_quality)
            if name != "outcomes"
        },
        "paired_day_bootstrap": paired,
        "baseline_ranking": [asdict(item) for item in ranking_quality(baseline, targets)],
        "candidate_ranking": [asdict(item) for item in ranking_quality(candidate, targets)],
    }


__all__ = [
    "ForecastQuality",
    "RankingQuality",
    "compare_forecasts",
    "forecast_quality",
    "paired_day_bootstrap",
    "per_timestamp_losses",
    "ranking_quality",
]

