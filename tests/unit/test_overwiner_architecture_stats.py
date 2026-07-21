from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from quantbot.ml.overwiner_architecture_stats import (
    FROZEN_BOOTSTRAP_RESAMPLES,
    FROZEN_BOOTSTRAP_SEED,
    FROZEN_ONE_SIDED_CONFIDENCE,
    UTC_DAY_NS,
    ArchitectureFoldStatistics,
    evaluate_architecture_futility,
)

ONE_MINUTE_NS = 60_000_000_000


def _fold(
    fold_id: str,
    start_day: int,
    *,
    total_loss_ratio: float,
    regret_delta_bps: float,
    days: int = 10,
    decisions_per_day: int = 2,
    candidate_pair_centered_mse: float = 39.0,
    candidate_action_centered_mse: float = 29.0,
) -> ArchitectureFoldStatistics:
    timestamps = np.asarray(
        [
            (start_day + day) * UTC_DAY_NS + decision * ONE_MINUTE_NS
            for day in range(days)
            for decision in range(decisions_per_day)
        ],
        dtype=np.int64,
    )
    baseline_regret = np.full(len(timestamps), 20.0, dtype=np.float64)
    candidate_regret = baseline_regret + regret_delta_bps
    return ArchitectureFoldStatistics(
        fold_id=fold_id,
        candidate_total_loss=100.0 * total_loss_ratio,
        baseline_total_loss=100.0,
        candidate_pair_centered_mse=candidate_pair_centered_mse,
        baseline_pair_centered_mse=40.0,
        candidate_action_centered_mse=candidate_action_centered_mse,
        baseline_action_centered_mse=30.0,
        timestamps_ns=timestamps,
        candidate_cash_aware_regret_bps=candidate_regret,
        baseline_cash_aware_regret_bps=baseline_regret,
    )


def _passing_folds() -> tuple[ArchitectureFoldStatistics, ...]:
    return (
        _fold("july", 0, total_loss_ratio=0.98, regret_delta_bps=-6.0),
        _fold("september", 40, total_loss_ratio=0.99, regret_delta_bps=-5.0),
        _fold("november", 80, total_loss_ratio=1.01, regret_delta_bps=0.5),
    )


def test_frozen_futility_gate_can_pass_two_of_three_fold_recipe() -> None:
    result = evaluate_architecture_futility(_passing_folds())

    assert result.passed is True
    assert result.reasons == ()
    assert result.pooled_total_loss_ratio == pytest.approx((0.98 + 0.99 + 1.01) / 3)
    assert result.favorable_total_loss_folds == 2
    assert result.maximum_fold_total_loss_ratio == pytest.approx(1.01)
    assert result.favorable_regret_folds == 2
    assert result.regret_bootstrap.observed_mean_delta_bps == pytest.approx(-3.5)
    assert result.regret_bootstrap.upper_mean_delta_bps < 0.0
    assert result.regret_bootstrap.confidence_level == FROZEN_ONE_SIDED_CONFIDENCE
    assert result.regret_bootstrap.resamples == FROZEN_BOOTSTRAP_RESAMPLES
    assert result.regret_bootstrap.seed == FROZEN_BOOTSTRAP_SEED


def test_bootstrap_is_deterministic_and_uses_equal_weight_utc_day_clusters() -> None:
    fold_one = _fold(
        "july",
        0,
        total_loss_ratio=0.98,
        regret_delta_bps=-10.0,
        days=2,
        decisions_per_day=50,
    )
    fold_two = _fold(
        "september",
        40,
        total_loss_ratio=0.99,
        regret_delta_bps=2.0,
        days=2,
        decisions_per_day=1,
    )
    fold_three = _fold(
        "november",
        80,
        total_loss_ratio=1.01,
        regret_delta_bps=2.0,
        days=2,
        decisions_per_day=1,
    )

    first = evaluate_architecture_futility((fold_one, fold_two, fold_three))
    second = evaluate_architecture_futility((fold_one, fold_two, fold_three))

    assert first == second
    # Six day means are pooled equally: (-10, -10, 2, 2, 2, 2).
    assert first.regret_bootstrap.observed_mean_delta_bps == pytest.approx(-2.0)
    assert first.regret_bootstrap.utc_days == 6
    # Surface losses instead use validation-decision weights: 100, 2, and 2.
    expected_ratio = (98.0 * 100 + 99.0 * 2 + 101.0 * 2) / (100.0 * 104)
    assert first.pooled_total_loss_ratio == pytest.approx(expected_ratio)


@pytest.mark.parametrize(
    ("folds", "reason"),
    [
        (
            (
                _fold("july", 0, total_loss_ratio=0.996, regret_delta_bps=-6.0),
                _fold("september", 40, total_loss_ratio=0.996, regret_delta_bps=-5.0),
                _fold("november", 80, total_loss_ratio=0.996, regret_delta_bps=-4.0),
            ),
            "pooled_total_loss_ratio_exceeds_0p995",
        ),
        (
            (
                _fold(
                    "july",
                    0,
                    total_loss_ratio=0.98,
                    regret_delta_bps=-6.0,
                    candidate_pair_centered_mse=40.0,
                ),
                _fold(
                    "september",
                    40,
                    total_loss_ratio=0.99,
                    regret_delta_bps=-5.0,
                    candidate_pair_centered_mse=40.0,
                ),
                _fold(
                    "november",
                    80,
                    total_loss_ratio=1.01,
                    regret_delta_bps=0.5,
                    candidate_pair_centered_mse=40.0,
                ),
            ),
            "pooled_pair_centered_mse_not_improved",
        ),
        (
            (
                _fold("july", 0, total_loss_ratio=1.001, regret_delta_bps=-6.0),
                _fold("september", 40, total_loss_ratio=1.001, regret_delta_bps=-5.0),
                _fold("november", 80, total_loss_ratio=0.98, regret_delta_bps=0.5),
            ),
            "insufficient_favorable_total_loss_folds",
        ),
        (
            (
                _fold("july", 0, total_loss_ratio=0.96, regret_delta_bps=-6.0),
                _fold("september", 40, total_loss_ratio=0.98, regret_delta_bps=-5.0),
                _fold("november", 80, total_loss_ratio=1.03, regret_delta_bps=0.5),
            ),
            "single_fold_total_loss_ratio_exceeds_1p02",
        ),
        (
            (
                _fold("july", 0, total_loss_ratio=0.98, regret_delta_bps=-1.0),
                _fold("september", 40, total_loss_ratio=0.99, regret_delta_bps=-1.0),
                _fold("november", 80, total_loss_ratio=1.01, regret_delta_bps=8.0),
            ),
            "regret_bootstrap_upper_bound_not_below_zero",
        ),
    ],
)
def test_frozen_futility_gate_reports_each_failed_condition(
    folds: tuple[ArchitectureFoldStatistics, ...], reason: str
) -> None:
    result = evaluate_architecture_futility(folds)

    assert result.passed is False
    assert reason in result.reasons


def test_regret_fold_rule_requires_two_favorable_point_means() -> None:
    folds = (
        _fold("july", 0, total_loss_ratio=0.98, regret_delta_bps=-20.0),
        _fold("september", 40, total_loss_ratio=0.99, regret_delta_bps=1.0),
        _fold("november", 80, total_loss_ratio=1.01, regret_delta_bps=1.0),
    )

    result = evaluate_architecture_futility(folds)

    assert result.regret_bootstrap.upper_mean_delta_bps < 0.0
    assert result.favorable_regret_folds == 1
    assert "insufficient_favorable_regret_folds" in result.reasons


def test_action_centered_pool_must_strictly_improve() -> None:
    folds = tuple(
        replace(fold, candidate_action_centered_mse=30.0)
        for fold in _passing_folds()
    )

    result = evaluate_architecture_futility(folds)

    assert "pooled_action_centered_mse_not_improved" in result.reasons


def test_inputs_fail_closed_on_bad_shape_fold_count_and_day_overlap() -> None:
    passing = _passing_folds()
    with pytest.raises(ValueError, match="exactly three folds"):
        evaluate_architecture_futility(passing[:2])

    with pytest.raises(ValueError, match="aligned"):
        replace(
            passing[0],
            candidate_cash_aware_regret_bps=np.ones(3, dtype=np.float64),
        )

    with pytest.raises(ValueError, match="non-negative"):
        replace(
            passing[0],
            candidate_cash_aware_regret_bps=np.full(
                len(passing[0].timestamps_ns), -1.0, dtype=np.float64
            ),
        )

    overlapping = replace(
        passing[1],
        timestamps_ns=np.array(passing[0].timestamps_ns, copy=True),
    )
    with pytest.raises(ValueError, match="cannot appear in more than one fold"):
        evaluate_architecture_futility((passing[0], overlapping, passing[2]))
