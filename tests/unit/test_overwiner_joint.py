from __future__ import annotations

import numpy as np
import pytest
from scipy.special import ndtr

from quantbot.ml.overwiner_joint import (
    ONE_MINUTE_NS,
    JointEvaluationConfig,
    antithetic_latent_scenarios,
    evaluate_joint_scenarios,
    fit_gaussian_copula,
    gaussian_copula_pit_scenarios,
    independent_latin_pit_scenarios,
    inverse_quantile_cdf,
    nonoverlapping_hourly_indices,
    outcome_probability_integral_transform,
)


def _quantiles(rows: int, *, location: float = -21.0) -> np.ndarray:
    offsets = np.array([-60.0, -40.0, -20.0, 0.0, 20.0, 40.0, 60.0])
    pair_shift = np.linspace(-3.0, 3.0, 10)
    values = location + pair_shift[None, :, None] + offsets[None, None, :]
    return np.broadcast_to(values, (rows, 10, 7)).copy()


def test_piecewise_quantile_cdf_round_trip() -> None:
    quantiles = _quantiles(1, location=0.0)
    outcomes = np.array([[-50.0, -30.0, -15.0, -2.0, 7.0, 18.0, 31.0, 45.0, 55.0, 70.0]])

    probability = outcome_probability_integral_transform(outcomes, quantiles)
    reconstructed = inverse_quantile_cdf(quantiles, probability)

    assert probability.shape == (1, 10)
    assert reconstructed.shape == (1, 1, 10)
    np.testing.assert_allclose(reconstructed[0, 0], outcomes[0], atol=1e-10)


def test_gaussian_copula_draws_are_deterministic_and_antithetic() -> None:
    rng = np.random.default_rng(17)
    quantiles = _quantiles(200)
    common = rng.normal(0.0, 30.0, size=(200, 1))
    outcomes = -21.0 + common + rng.normal(0.0, 2.0, size=(200, 10))
    model = fit_gaussian_copula(quantiles, outcomes)

    first = antithetic_latent_scenarios(model, scenario_count=64, seed=99)
    second = antithetic_latent_scenarios(model, scenario_count=64, seed=99)
    pit = gaussian_copula_pit_scenarios(model, scenario_count=64, seed=99)

    np.testing.assert_array_equal(first, second)
    expected_pair_sum = np.broadcast_to(2.0 * model.location, (32, 10))
    np.testing.assert_allclose(first[:32] + first[32:], expected_pair_sum, atol=1e-12)
    assert pit.shape == (64, 10)
    assert np.all((pit > 0.0) & (pit < 1.0))
    np.testing.assert_allclose(pit, np.clip(ndtr(first), 0.001, 0.999), atol=0.0)


def test_fitted_copula_retains_strong_cross_pair_dependence() -> None:
    rng = np.random.default_rng(7)
    quantiles = _quantiles(500)
    common = rng.normal(0.0, 35.0, size=(500, 1))
    outcomes = -21.0 + common + rng.normal(0.0, 1.0, size=(500, 10))

    model = fit_gaussian_copula(quantiles, outcomes)
    scale = np.sqrt(np.diag(model.covariance))
    correlation = model.covariance / (scale[:, None] * scale[None, :])
    average = (correlation.sum() - 10.0) / 90.0

    assert average > 0.9


def test_joint_scores_include_cash_and_regret_coverage() -> None:
    config = JointEvaluationConfig(scenario_count=64, evaluation_batch_size=2)
    quantiles = _quantiles(4, location=-50.0)
    outcomes = np.full((4, 10), -40.0)
    scenarios = independent_latin_pit_scenarios(scenario_count=config.scenario_count, seed=123)

    scores = evaluate_joint_scenarios(quantiles, outcomes, scenarios, config=config)

    assert scores.rows == 4
    assert scores.scenario_count == 64
    assert scores.best_action_log_loss >= 0.0
    assert scores.cash_aware_regret_crps_bps >= 0.0
    assert 0.0 <= scores.regret_quantile_coverage <= 1.0
    assert scores.mean_regret_quantile_bps >= 0.0
    for value in scores.__dict__.values():
        if isinstance(value, float):
            assert np.isfinite(value)


def test_hourly_indices_require_complete_minute_timeline() -> None:
    timestamps = np.arange(181, dtype=np.int64) * ONE_MINUTE_NS

    selected = nonoverlapping_hourly_indices(timestamps)

    np.testing.assert_array_equal(selected, np.array([30, 90, 150]))
    broken = timestamps.copy()
    broken[100:] += ONE_MINUTE_NS
    with pytest.raises(ValueError, match="complete one-minute timeline"):
        nonoverlapping_hourly_indices(broken)


def test_contract_rejects_crossing_quantiles_and_wrong_scenario_count() -> None:
    quantiles = _quantiles(3)
    outcomes = np.zeros((3, 10))
    quantiles[0, 0, 3] = quantiles[0, 0, 2] - 1.0

    with pytest.raises(ValueError, match="monotone"):
        fit_gaussian_copula(quantiles, outcomes)

    valid = _quantiles(3)
    with pytest.raises(ValueError, match="ensemble shape"):
        evaluate_joint_scenarios(
            valid,
            outcomes,
            np.full((32, 10), 0.5),
            config=JointEvaluationConfig(scenario_count=64),
        )
