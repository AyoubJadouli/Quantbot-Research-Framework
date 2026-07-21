"""Development-only joint cross-pair scenarios for saved OverWiner forecasts.

This module has no strategy, broker, or order authority.  It turns the existing
seven marginal quantiles into a coupled ten-pair scenario ensemble by fitting a
shrinkage Gaussian copula to strictly earlier residual probability integral
transforms (PITs).  Cash is added as an explicit zero-return action only while
scoring the research distribution.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtr, ndtri
from sklearn.covariance import LedoitWolf

from quantbot.ml.overwiner_model import PAIR_COUNT, QUANTILE_LEVELS

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

ONE_MINUTE_NS = 60_000_000_000
DEFAULT_SCENARIO_COUNT = 64
DEFAULT_SEED = 20260702
DEFAULT_TARGET_CLIP_BPS = 500.0
DEFAULT_PIT_EPSILON = 0.001
DEFAULT_NONOVERLAP_MINUTES = 60
DEFAULT_NONOVERLAP_OFFSET_MINUTES = 30
DEFAULT_WITHIN_BEST_BPS = 20.0
DEFAULT_REGRET_COVERAGE = 0.90
QUANTILE_LEVEL_ARRAY = np.asarray(QUANTILE_LEVELS, dtype=np.float64)


@dataclass(frozen=True)
class JointEvaluationConfig:
    """Frozen numerical choices for the development-only comparison."""

    scenario_count: int = DEFAULT_SCENARIO_COUNT
    seed: int = DEFAULT_SEED
    target_clip_bps: float = DEFAULT_TARGET_CLIP_BPS
    pit_epsilon: float = DEFAULT_PIT_EPSILON
    nonoverlap_minutes: int = DEFAULT_NONOVERLAP_MINUTES
    nonoverlap_offset_minutes: int = DEFAULT_NONOVERLAP_OFFSET_MINUTES
    within_best_bps: float = DEFAULT_WITHIN_BEST_BPS
    regret_coverage: float = DEFAULT_REGRET_COVERAGE
    variogram_power: float = 0.5
    evaluation_batch_size: int = 24

    def __post_init__(self) -> None:
        if self.scenario_count < 2 or self.scenario_count % 2:
            raise ValueError("scenario_count must be an even integer of at least two")
        if not np.isfinite(self.target_clip_bps) or self.target_clip_bps <= 0.0:
            raise ValueError("target_clip_bps must be finite and positive")
        if not 0.0 < self.pit_epsilon < 0.05:
            raise ValueError("pit_epsilon must be in (0, 0.05)")
        if self.nonoverlap_minutes < 1:
            raise ValueError("nonoverlap_minutes must be positive")
        if not 0 <= self.nonoverlap_offset_minutes < self.nonoverlap_minutes:
            raise ValueError("nonoverlap offset must be inside one spacing interval")
        if not np.isfinite(self.within_best_bps) or self.within_best_bps < 0.0:
            raise ValueError("within_best_bps must be finite and non-negative")
        if not 0.0 < self.regret_coverage < 1.0:
            raise ValueError("regret_coverage must be in (0, 1)")
        if not 0.0 < self.variogram_power <= 2.0:
            raise ValueError("variogram_power must be in (0, 2]")
        if self.evaluation_batch_size < 1:
            raise ValueError("evaluation_batch_size must be positive")


@dataclass(frozen=True)
class GaussianCopulaModel:
    """Ten-dimensional latent Gaussian fitted to calibration PIT residuals."""

    location: FloatArray
    covariance: FloatArray
    calibration_rows: int
    pair_count: int

    def __post_init__(self) -> None:
        location = np.asarray(self.location, dtype=np.float64)
        covariance = np.asarray(self.covariance, dtype=np.float64)
        if self.pair_count != PAIR_COUNT:
            raise ValueError(f"joint OverWiner model requires {PAIR_COUNT} pairs")
        if location.shape != (self.pair_count,):
            raise ValueError("copula location has the wrong shape")
        if covariance.shape != (self.pair_count, self.pair_count):
            raise ValueError("copula covariance has the wrong shape")
        if not np.isfinite(location).all() or not np.isfinite(covariance).all():
            raise ValueError("copula parameters must be finite")
        if self.calibration_rows < 2:
            raise ValueError("copula requires at least two calibration rows")


@dataclass(frozen=True)
class JointProperScores:
    """Primary proper scores and tail diagnostics for one fixed horizon."""

    rows: int
    scenario_count: int
    energy_score_bps: float
    variogram_score: float
    best_action_brier: float
    best_action_log_loss: float
    selected_is_best_brier: float
    selected_within_best_brier: float
    selected_positive_brier: float
    cash_aware_regret_crps_bps: float
    selected_return_crps_bps: float
    expected_regret_mae_bps: float
    regret_quantile_coverage: float
    mean_regret_quantile_bps: float


SCORE_FIELD_NAMES = (
    "energy_score_bps",
    "variogram_score",
    "best_action_brier",
    "best_action_log_loss",
    "selected_is_best_brier",
    "selected_within_best_brier",
    "selected_positive_brier",
    "cash_aware_regret_crps_bps",
    "selected_return_crps_bps",
    "expected_regret_mae_bps",
    "regret_quantile_coverage",
    "mean_regret_quantile_bps",
)


def _validated_quantiles(values: NDArray[np.floating]) -> FloatArray:
    quantiles = np.asarray(values, dtype=np.float64)
    if quantiles.ndim != 3 or quantiles.shape[1:] != (
        PAIR_COUNT,
        len(QUANTILE_LEVEL_ARRAY),
    ):
        raise ValueError("quantiles must have shape [time, 10, 7]")
    if not np.isfinite(quantiles).all():
        raise ValueError("quantiles must be finite")
    if bool(np.any(np.diff(quantiles, axis=-1) < 0.0)):
        raise ValueError("quantiles must be monotone non-decreasing")
    return quantiles


def _validated_outcomes(
    values: NDArray[np.floating], *, rows: int, target_clip_bps: float
) -> FloatArray:
    outcomes = np.asarray(values, dtype=np.float64)
    if outcomes.shape != (rows, PAIR_COUNT):
        raise ValueError("outcomes must have shape [time, 10]")
    if not np.isfinite(outcomes).all():
        raise ValueError("outcomes must be finite")
    return np.clip(outcomes, -target_clip_bps, target_clip_bps)


def outcome_probability_integral_transform(
    outcomes_bps: NDArray[np.floating],
    quantiles_bps: NDArray[np.floating],
    *,
    target_clip_bps: float = DEFAULT_TARGET_CLIP_BPS,
    epsilon: float = DEFAULT_PIT_EPSILON,
) -> FloatArray:
    """Map observed winsorized outcomes through their row-specific quantile CDFs.

    The seven learned quantiles define a piecewise-linear CDF.  The first and last
    segment slopes are continued into the tails and the resulting PIT is clipped
    away from zero and one before a normal-score transform.
    """

    if not 0.0 < epsilon < float(QUANTILE_LEVEL_ARRAY[0]):
        raise ValueError("epsilon must be below the first quantile level")
    quantiles = _validated_quantiles(quantiles_bps)
    outcomes = _validated_outcomes(
        outcomes_bps, rows=len(quantiles), target_clip_bps=target_clip_bps
    )
    result = np.empty_like(outcomes, dtype=np.float64)
    last_index = len(QUANTILE_LEVEL_ARRAY) - 1

    for pair_index in range(PAIR_COUNT):
        pair_outcome = outcomes[:, pair_index]
        pair_quantiles = quantiles[:, pair_index]
        segment = np.asarray(
            np.sum(pair_outcome[:, None] >= pair_quantiles, axis=1, dtype=np.int64) - 1,
            dtype=np.int64,
        )
        probability = np.empty(len(outcomes), dtype=np.float64)
        below = segment < 0
        above = segment >= last_index
        middle = ~(below | above)

        lower_width = np.maximum(pair_quantiles[:, 1] - pair_quantiles[:, 0], 1e-12)
        probability[below] = QUANTILE_LEVEL_ARRAY[0] + (
            (pair_outcome[below] - pair_quantiles[below, 0])
            / lower_width[below]
            * (QUANTILE_LEVEL_ARRAY[1] - QUANTILE_LEVEL_ARRAY[0])
        )
        upper_width = np.maximum(pair_quantiles[:, -1] - pair_quantiles[:, -2], 1e-12)
        probability[above] = QUANTILE_LEVEL_ARRAY[-1] + (
            (pair_outcome[above] - pair_quantiles[above, -1])
            / upper_width[above]
            * (QUANTILE_LEVEL_ARRAY[-1] - QUANTILE_LEVEL_ARRAY[-2])
        )
        if bool(middle.any()):
            row_index = np.flatnonzero(middle)
            lower_index = segment[middle]
            lower = pair_quantiles[row_index, lower_index]
            upper = pair_quantiles[row_index, lower_index + 1]
            fraction = (pair_outcome[middle] - lower) / np.maximum(upper - lower, 1e-12)
            lower_level = QUANTILE_LEVEL_ARRAY[lower_index]
            upper_level = QUANTILE_LEVEL_ARRAY[lower_index + 1]
            probability[middle] = lower_level + fraction * (upper_level - lower_level)
        result[:, pair_index] = np.clip(probability, epsilon, 1.0 - epsilon)
    return result


def inverse_quantile_cdf(
    quantiles_bps: NDArray[np.floating],
    pit_scenarios: NDArray[np.floating],
    *,
    target_clip_bps: float = DEFAULT_TARGET_CLIP_BPS,
) -> FloatArray:
    """Invert scenario PITs through every row's seven-quantile forecast."""

    quantiles = _validated_quantiles(quantiles_bps)
    probabilities = np.asarray(pit_scenarios, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] != PAIR_COUNT:
        raise ValueError("PIT scenarios must have shape [scenario, 10]")
    if not np.isfinite(probabilities).all() or bool(
        np.any((probabilities <= 0.0) | (probabilities >= 1.0))
    ):
        raise ValueError("PIT scenarios must be finite and strictly inside (0, 1)")

    rows = len(quantiles)
    scenario_count = len(probabilities)
    result = np.empty((rows, scenario_count, PAIR_COUNT), dtype=np.float64)
    last_index = len(QUANTILE_LEVEL_ARRAY) - 1
    for pair_index in range(PAIR_COUNT):
        probability = probabilities[:, pair_index]
        segment = np.searchsorted(QUANTILE_LEVEL_ARRAY, probability, side="right") - 1
        values = np.empty((rows, scenario_count), dtype=np.float64)
        below = segment < 0
        above = segment >= last_index
        if bool(below.any()):
            slope = (quantiles[:, pair_index, 1] - quantiles[:, pair_index, 0]) / (
                QUANTILE_LEVEL_ARRAY[1] - QUANTILE_LEVEL_ARRAY[0]
            )
            values[:, below] = quantiles[:, pair_index, 0, None] + slope[:, None] * (
                probability[below] - QUANTILE_LEVEL_ARRAY[0]
            )
        if bool(above.any()):
            slope = (quantiles[:, pair_index, -1] - quantiles[:, pair_index, -2]) / (
                QUANTILE_LEVEL_ARRAY[-1] - QUANTILE_LEVEL_ARRAY[-2]
            )
            values[:, above] = quantiles[:, pair_index, -1, None] + slope[:, None] * (
                probability[above] - QUANTILE_LEVEL_ARRAY[-1]
            )
        for lower_index in range(last_index):
            mask = segment == lower_index
            if not bool(mask.any()):
                continue
            lower_level = QUANTILE_LEVEL_ARRAY[lower_index]
            upper_level = QUANTILE_LEVEL_ARRAY[lower_index + 1]
            fraction = (probability[mask] - lower_level) / (upper_level - lower_level)
            lower = quantiles[:, pair_index, lower_index, None]
            width = (
                quantiles[:, pair_index, lower_index + 1] - quantiles[:, pair_index, lower_index]
            )[:, None]
            values[:, mask] = lower + width * fraction
        result[:, :, pair_index] = np.clip(values, -target_clip_bps, target_clip_bps)
    return result


def fit_gaussian_copula(
    quantiles_bps: NDArray[np.floating],
    outcomes_bps: NDArray[np.floating],
    *,
    config: JointEvaluationConfig | None = None,
) -> GaussianCopulaModel:
    """Fit a Ledoit-Wolf latent Gaussian to calibration PIT residuals."""

    settings = config or JointEvaluationConfig()
    quantiles = _validated_quantiles(quantiles_bps)
    if len(quantiles) < 2:
        raise ValueError("copula requires at least two calibration rows")
    pit = outcome_probability_integral_transform(
        outcomes_bps,
        quantiles,
        target_clip_bps=settings.target_clip_bps,
        epsilon=settings.pit_epsilon,
    )
    latent = np.asarray(ndtri(pit), dtype=np.float64)
    estimator = LedoitWolf(assume_centered=False).fit(latent)
    return GaussianCopulaModel(
        location=np.asarray(estimator.location_, dtype=np.float64),
        covariance=np.asarray(estimator.covariance_, dtype=np.float64),
        calibration_rows=len(quantiles),
        pair_count=PAIR_COUNT,
    )


def antithetic_latent_scenarios(
    model: GaussianCopulaModel,
    *,
    scenario_count: int = DEFAULT_SCENARIO_COUNT,
    seed: int = DEFAULT_SEED,
) -> FloatArray:
    """Draw deterministic paired latent scenarios around the fitted location."""

    if scenario_count < 2 or scenario_count % 2:
        raise ValueError("scenario_count must be an even integer of at least two")
    generator = np.random.default_rng(seed)
    first_half = generator.multivariate_normal(
        model.location,
        model.covariance,
        size=scenario_count // 2,
        check_valid="raise",
    )
    return np.concatenate((first_half, 2.0 * model.location[None, :] - first_half), axis=0)


def gaussian_copula_pit_scenarios(
    model: GaussianCopulaModel,
    *,
    scenario_count: int = DEFAULT_SCENARIO_COUNT,
    seed: int = DEFAULT_SEED,
    epsilon: float = DEFAULT_PIT_EPSILON,
) -> FloatArray:
    """Return deterministic antithetic copula scenarios in probability space."""

    latent = antithetic_latent_scenarios(model, scenario_count=scenario_count, seed=seed)
    return np.clip(np.asarray(ndtr(latent), dtype=np.float64), epsilon, 1.0 - epsilon)


def independent_latin_pit_scenarios(
    *,
    scenario_count: int = DEFAULT_SCENARIO_COUNT,
    pair_count: int = PAIR_COUNT,
    seed: int = DEFAULT_SEED,
    epsilon: float = DEFAULT_PIT_EPSILON,
) -> FloatArray:
    """Deterministic Latin-hypercube marginal baseline with independent pairs."""

    if pair_count != PAIR_COUNT:
        raise ValueError(f"joint OverWiner baseline requires {PAIR_COUNT} pairs")
    if scenario_count < 2:
        raise ValueError("scenario_count must be at least two")
    generator = np.random.default_rng(seed)
    base = (np.arange(scenario_count, dtype=np.float64) + 0.5) / scenario_count
    result = np.empty((scenario_count, pair_count), dtype=np.float64)
    for pair_index in range(pair_count):
        result[:, pair_index] = base[generator.permutation(scenario_count)]
    return np.clip(result, epsilon, 1.0 - epsilon)


def nonoverlapping_hourly_indices(
    timestamps_ns: NDArray[np.integer],
    *,
    spacing_minutes: int = DEFAULT_NONOVERLAP_MINUTES,
    offset_minutes: int = DEFAULT_NONOVERLAP_OFFSET_MINUTES,
) -> IntArray:
    """Choose a fixed hourly phase after verifying a complete one-minute timeline."""

    timestamps = np.asarray(timestamps_ns)
    if timestamps.ndim != 1 or timestamps.dtype != np.dtype("int64"):
        raise ValueError("timestamps must be one-dimensional int64 nanoseconds")
    if spacing_minutes < 1 or not 0 <= offset_minutes < spacing_minutes:
        raise ValueError("invalid non-overlap spacing or offset")
    if len(timestamps) > 1 and bool(np.any(np.diff(timestamps) != ONE_MINUTE_NS)):
        raise ValueError("hourly evaluation requires a complete one-minute timeline")
    return np.arange(offset_minutes, len(timestamps), spacing_minutes, dtype=np.int64)


def _fair_ensemble_crps(scenarios: FloatArray, outcome: FloatArray) -> FloatArray:
    scenario_count = scenarios.shape[1]
    first = np.mean(np.abs(scenarios - outcome[:, None]), axis=1)
    ordered = np.sort(scenarios, axis=1)
    coefficients = 2.0 * np.arange(scenario_count, dtype=np.float64) - scenario_count + 1.0
    pair_term = np.sum(ordered * coefficients[None, :], axis=1) / (
        scenario_count * (scenario_count - 1)
    )
    return np.asarray(first - pair_term, dtype=np.float64)


def evaluate_joint_scenarios(
    quantiles_bps: NDArray[np.floating],
    outcomes_bps: NDArray[np.floating],
    pit_scenarios: NDArray[np.floating],
    *,
    config: JointEvaluationConfig | None = None,
) -> JointProperScores:
    """Score one fixed horizon with cash and a q10-selected diagnostic pair.

    Lower is better for every proper score.  ``regret_quantile_coverage`` is a
    diagnostic and should be compared with ``config.regret_coverage``; it does
    not grant strategy or execution authority.
    """

    settings = config or JointEvaluationConfig()
    quantiles = _validated_quantiles(quantiles_bps)
    outcomes = _validated_outcomes(
        outcomes_bps,
        rows=len(quantiles),
        target_clip_bps=settings.target_clip_bps,
    )
    probabilities = np.asarray(pit_scenarios, dtype=np.float64)
    if probabilities.shape != (settings.scenario_count, PAIR_COUNT):
        raise ValueError("PIT scenarios do not match the configured ensemble shape")
    if len(quantiles) < 1:
        raise ValueError("evaluation requires at least one row")

    pair_left, pair_right = np.triu_indices(PAIR_COUNT, k=1)
    totals = {name: 0.0 for name in SCORE_FIELD_NAMES}
    q10_index = int(np.flatnonzero(np.isclose(QUANTILE_LEVEL_ARRAY, 0.10))[0])
    scenario_count = settings.scenario_count

    for start in range(0, len(quantiles), settings.evaluation_batch_size):
        stop = min(start + settings.evaluation_batch_size, len(quantiles))
        batch_quantiles = quantiles[start:stop]
        batch_outcomes = outcomes[start:stop]
        batch_rows = len(batch_quantiles)
        scenarios = inverse_quantile_cdf(
            batch_quantiles,
            probabilities,
            target_clip_bps=settings.target_clip_bps,
        )

        first_energy = np.mean(
            np.linalg.norm(scenarios - batch_outcomes[:, None, :], axis=2), axis=1
        )
        pairwise = scenarios[:, :, None, :] - scenarios[:, None, :, :]
        second_energy = np.sum(np.linalg.norm(pairwise, axis=3), axis=(1, 2)) / (
            scenario_count * (scenario_count - 1)
        )
        totals["energy_score_bps"] += float(np.sum(first_energy - 0.5 * second_energy))

        observed_variogram = (
            np.abs(batch_outcomes[:, pair_left] - batch_outcomes[:, pair_right])
            ** settings.variogram_power
        )
        predicted_variogram = np.mean(
            np.abs(scenarios[:, :, pair_left] - scenarios[:, :, pair_right])
            ** settings.variogram_power,
            axis=1,
        )
        totals["variogram_score"] += float(
            np.sum(np.mean((observed_variogram - predicted_variogram) ** 2, axis=1))
        )

        action_scenarios = np.concatenate(
            (np.zeros((batch_rows, scenario_count, 1)), scenarios), axis=2
        )
        action_outcomes = np.concatenate((np.zeros((batch_rows, 1)), batch_outcomes), axis=1)
        scenario_best = np.argmax(action_scenarios, axis=2)
        observed_best = np.argmax(action_outcomes, axis=1)
        counts = np.stack(
            [
                np.sum(scenario_best == action_index, axis=1)
                for action_index in range(PAIR_COUNT + 1)
            ],
            axis=1,
        )
        # Jeffreys smoothing prevents a finite 64-atom ensemble from reporting
        # impossible zero-probability actions in the logarithmic score.
        best_probability = (counts + 0.5) / (scenario_count + 0.5 * (PAIR_COUNT + 1))
        observed_one_hot = np.eye(PAIR_COUNT + 1)[observed_best]
        totals["best_action_brier"] += float(
            np.sum(np.sum((best_probability - observed_one_hot) ** 2, axis=1))
        )
        totals["best_action_log_loss"] += float(
            np.sum(-np.log(best_probability[np.arange(batch_rows), observed_best]))
        )

        selected_pair = np.argmax(batch_quantiles[:, :, q10_index], axis=1)
        row_index = np.arange(batch_rows)
        selected_scenarios = scenarios[row_index, :, selected_pair]
        selected_outcomes = batch_outcomes[row_index, selected_pair]
        scenario_best_value = np.maximum(0.0, np.max(scenarios, axis=2))
        observed_best_value = np.maximum(0.0, np.max(batch_outcomes, axis=1))
        scenario_regret = scenario_best_value - selected_scenarios
        observed_regret = observed_best_value - selected_outcomes

        selected_best_probability = np.mean((scenario_best - 1) == selected_pair[:, None], axis=1)
        selected_is_best = ((observed_best - 1) == selected_pair).astype(np.float64)
        totals["selected_is_best_brier"] += float(
            np.sum((selected_best_probability - selected_is_best) ** 2)
        )

        selected_within_probability = np.mean(
            selected_scenarios >= scenario_best_value - settings.within_best_bps,
            axis=1,
        )
        selected_within = (
            selected_outcomes >= observed_best_value - settings.within_best_bps
        ).astype(np.float64)
        totals["selected_within_best_brier"] += float(
            np.sum((selected_within_probability - selected_within) ** 2)
        )

        selected_positive_probability = np.mean(selected_scenarios > 0.0, axis=1)
        selected_positive = (selected_outcomes > 0.0).astype(np.float64)
        totals["selected_positive_brier"] += float(
            np.sum((selected_positive_probability - selected_positive) ** 2)
        )
        totals["cash_aware_regret_crps_bps"] += float(
            np.sum(_fair_ensemble_crps(scenario_regret, observed_regret))
        )
        totals["selected_return_crps_bps"] += float(
            np.sum(_fair_ensemble_crps(selected_scenarios, selected_outcomes))
        )
        totals["expected_regret_mae_bps"] += float(
            np.sum(np.abs(np.mean(scenario_regret, axis=1) - observed_regret))
        )
        regret_quantile = np.quantile(scenario_regret, settings.regret_coverage, axis=1)
        totals["regret_quantile_coverage"] += float(np.sum(observed_regret <= regret_quantile))
        totals["mean_regret_quantile_bps"] += float(np.sum(regret_quantile))

    row_count = len(quantiles)
    return JointProperScores(
        rows=row_count,
        scenario_count=scenario_count,
        **{name: totals[name] / row_count for name in SCORE_FIELD_NAMES},
    )


def copula_average_correlation(model: GaussianCopulaModel) -> float:
    """Return the mean off-diagonal latent correlation for reporting."""

    scale = np.sqrt(np.diag(model.covariance))
    correlation = model.covariance / np.maximum(scale[:, None] * scale[None, :], 1e-12)
    return float(
        (np.sum(correlation) - model.pair_count) / (model.pair_count * (model.pair_count - 1))
    )


__all__ = [
    "DEFAULT_NONOVERLAP_MINUTES",
    "DEFAULT_NONOVERLAP_OFFSET_MINUTES",
    "DEFAULT_PIT_EPSILON",
    "DEFAULT_REGRET_COVERAGE",
    "DEFAULT_SCENARIO_COUNT",
    "DEFAULT_SEED",
    "DEFAULT_TARGET_CLIP_BPS",
    "GaussianCopulaModel",
    "JointEvaluationConfig",
    "JointProperScores",
    "SCORE_FIELD_NAMES",
    "antithetic_latent_scenarios",
    "copula_average_correlation",
    "evaluate_joint_scenarios",
    "fit_gaussian_copula",
    "gaussian_copula_pit_scenarios",
    "independent_latin_pit_scenarios",
    "inverse_quantile_cdf",
    "nonoverlapping_hourly_indices",
    "outcome_probability_integral_transform",
]
