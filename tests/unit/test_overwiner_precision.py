from __future__ import annotations

import numpy as np

from quantbot.ml.overwiner import ONE_MINUTE_NS
from quantbot.ml.overwiner_precision import (
    compare_forecasts,
    forecast_quality,
    paired_day_bootstrap,
    ranking_quality,
)


def _outputs(mean: np.ndarray, probability: float) -> dict[str, np.ndarray]:
    levels = np.asarray([-50.0, -30.0, -10.0, 0.0, 10.0, 30.0, 50.0])
    quantiles = np.broadcast_to(levels, (*mean.shape, 7)).copy()
    return {
        "mean_net_bps": mean.astype(np.float32),
        "net_quantiles_bps": quantiles.astype(np.float32),
        "p_positive": np.full(mean.shape, probability, dtype=np.float32),
        "p_net_ge_30": np.full(mean.shape, probability / 2.0, dtype=np.float32),
    }


def test_forecast_quality_rewards_better_mean_and_probabilities() -> None:
    targets = np.full((4, 10, 4), 40.0, dtype=np.float32)
    mask = np.ones((4, 10), dtype=bool)
    baseline = _outputs(np.zeros_like(targets), 0.2)
    candidate = _outputs(np.full_like(targets, 40.0), 0.8)

    base_quality = forecast_quality(baseline, targets, mask)
    candidate_quality = forecast_quality(candidate, targets, mask)

    assert candidate_quality.mean_absolute_error_bps < base_quality.mean_absolute_error_bps
    assert candidate_quality.positive_brier < base_quality.positive_brier
    assert candidate_quality.net_ge_30_brier < base_quality.net_ge_30_brier


def test_ranking_quality_includes_cash_aware_regret() -> None:
    targets = np.full((2, 10, 4), -20.0, dtype=np.float32)
    targets[:, 3, :] = 40.0
    predictions = _outputs(np.zeros_like(targets), 0.2)
    predictions["mean_net_bps"][:, 3, :] = 10.0
    predictions["net_quantiles_bps"][:, 3, :, 1] = -25.0

    metrics = ranking_quality(predictions, targets)
    mean_five = next(
        item
        for item in metrics
        if item.ranking_field == "mean_net_bps" and item.horizon_minutes == 5
    )

    assert mean_five.exact_best_fraction == 1.0
    assert mean_five.mean_cash_aware_regret_bps == 0.0


def test_paired_day_bootstrap_is_deterministic_and_directional() -> None:
    rows = 3 * 24 * 60
    timestamps = np.arange(rows, dtype=np.int64) * ONE_MINUTE_NS
    baseline = np.ones(rows, dtype=np.float64)
    candidate = np.full(rows, 0.5, dtype=np.float64)

    first = paired_day_bootstrap(timestamps, baseline, candidate, samples=500)
    second = paired_day_bootstrap(timestamps, baseline, candidate, samples=500)

    assert first == second
    assert first["ci95_high"] < 0.0
    assert first["probability_candidate_lower"] == 1.0


def test_comparison_returns_paired_losses_and_rankings() -> None:
    rows = 3 * 24 * 60
    timestamps = np.arange(rows, dtype=np.int64) * ONE_MINUTE_NS
    targets = np.full((rows, 10, 4), 40.0, dtype=np.float32)
    mask = np.ones((rows, 10), dtype=bool)
    baseline = _outputs(np.zeros_like(targets), 0.2)
    candidate = _outputs(np.full_like(targets, 40.0), 0.8)

    result = compare_forecasts(
        timestamps_ns=timestamps,
        baseline=baseline,
        candidate=candidate,
        targets=targets,
        label_mask=mask,
        bootstrap_samples=500,
    )

    assert result["candidate_minus_baseline"]["mean_absolute_error_bps"] < 0.0
    assert result["paired_day_bootstrap"]["positive_brier"]["ci95_high"] < 0.0
    assert len(result["candidate_ranking"]) == 8
