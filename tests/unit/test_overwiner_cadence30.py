from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from quantbot.ml.overwiner_cadence30 import (
    ADDITIONAL_STRESS_BPS,
    BOOTSTRAP_CONFIDENCE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    DECISION_CADENCE_NS,
    EXPECTED_FOLD_BOUNDS_NS,
    EXPECTED_FOLD_SLOTS,
    INCLUDED_BASE_ROUND_TRIP_COST_BPS,
    ONE_MINUTE_NS,
    POLICY_NAMES,
    Cadence30ActionSpace,
    Cadence30FoldArrays,
    compounded_return_bps,
    daily_cluster_bootstrap_lower_bound,
    evaluate_all_policies,
    evaluate_fold,
    evaluate_policy,
    interpretation_oracle_summary,
    maximum_drawdown_bps,
    select_policy,
    terminal_status,
    validate_30minute_lattice,
)


def _action_space(*, eligible_indices: tuple[int, ...] = (0, 2, 5)) -> Cadence30ActionSpace:
    exits = np.full(140, 68, dtype=np.int64)
    for position, action_index in enumerate(eligible_indices):
        exits[action_index] = (2, 15, 29)[position % 3]
    return Cadence30ActionSpace.from_exit_offsets(exits)


def _timestamps(start_ns: int = 0, *, days: int = 1) -> np.ndarray:
    return start_ns + np.arange(days * 48, dtype=np.int64) * DECISION_CADENCE_NS


def _fold(
    *,
    fold_id: str = "synthetic",
    timestamps: np.ndarray | None = None,
    actions: Cadence30ActionSpace | None = None,
    realized: float = 21.0,
) -> Cadence30FoldArrays:
    active_actions = actions or _action_space()
    active_timestamps = _timestamps() if timestamps is None else timestamps
    slots = len(active_timestamps)
    eligible = active_actions.eligible_count
    scores = np.zeros((slots, 10, eligible), dtype=np.float64)
    constant = np.zeros((10, eligible), dtype=np.float64)
    return15 = np.zeros((slots, 10), dtype=np.float64)
    return60 = np.zeros((slots, 10), dtype=np.float64)
    outcomes = np.full((slots, 10, eligible), realized, dtype=np.float64)
    return Cadence30FoldArrays(
        fold_id=fold_id,
        timestamps_ns=active_timestamps,
        small_gru_expected_net_bps=scores,
        fit_constant_net_bps=constant,
        return15=return15,
        return60=return60,
        realized_net_bps=outcomes,
    )


def test_lattice_requires_every_aligned_slot_of_complete_utc_days() -> None:
    valid = _timestamps(days=2)

    assert len(validate_30minute_lattice(valid)) == 2
    with pytest.raises(ValueError, match="exact 30-minute lattice"):
        validate_30minute_lattice(np.delete(valid, 10))
    with pytest.raises(ValueError, match="align to UTC"):
        validate_30minute_lattice(valid + ONE_MINUTE_NS)
    with pytest.raises(ValueError, match="exactly 48 slots"):
        validate_30minute_lattice(valid[:-1])


def test_action_space_derives_only_exit_offsets_at_most_29() -> None:
    actions = _action_space()

    assert actions.eligible_action_indices.tolist() == [0, 2, 5]
    assert actions.eligible_action_ids.tolist() == [1, 3, 6]
    assert actions.eligible_exit_offset_minutes.tolist() == [2, 15, 29]
    with pytest.raises(ValueError, match="exactly those"):
        Cadence30ActionSpace(
            exit_offset_minutes=actions.exit_offset_minutes,
            eligible_action_indices=np.asarray([0, 2], dtype=np.int64),
        )


def test_fold_accepts_eligible_only_surfaces_and_rejects_full_target_cube() -> None:
    actions = _action_space()
    fold = _fold(actions=actions)

    assert fold.realized_net_bps.shape == (48, 10, 3)
    with pytest.raises(ValueError, match="match the eligible-only"):
        replace(
            fold,
            realized_net_bps=np.zeros((48, 10, 140), dtype=np.float64),
        )
    with pytest.raises(ValueError, match="exactly the action-space"):
        evaluate_fold(
            replace(
                fold,
                small_gru_expected_net_bps=np.zeros((48, 10, 2), dtype=np.float64),
                realized_net_bps=np.zeros((48, 10, 2), dtype=np.float64),
                fit_constant_net_bps=np.zeros((10, 2), dtype=np.float64),
            ),
            actions,
            "small_gru_argmax",
        )


def test_six_frozen_policies_select_with_lowest_index_ties() -> None:
    actions = _action_space()
    base = _fold(actions=actions)
    scores = np.array(base.small_gru_expected_net_bps, copy=True)
    scores[:, 2, 1] = 9.0
    constant = np.zeros((10, 3), dtype=np.float64)
    constant[:, 2] = 1.0
    constant[3, 2] = 10.0
    return15 = np.tile(np.arange(10, dtype=np.float64), (48, 1))
    return60 = np.tile(
        np.asarray([4, -9, 3, 2, 1, 0, 5, 6, 8, 7], dtype=np.float64),
        (48, 1),
    )
    fold = replace(
        base,
        small_gru_expected_net_bps=scores,
        fit_constant_net_bps=constant,
        return15=return15,
        return60=return60,
    )

    expected = {
        "small_gru_argmax": (2, 1),
        "fit_constant_argmax": (3, 2),
        "return15_momentum": (9, 2),
        "return15_reversal": (0, 2),
        "return60_momentum": (8, 2),
        "return60_reversal": (1, 2),
    }
    assert tuple(expected) == POLICY_NAMES
    for policy_name, (pair, action_position) in expected.items():
        selected = select_policy(fold, actions, policy_name)
        assert np.all(selected.pair_indices == pair)
        assert np.all(selected.eligible_action_positions == action_position)

    tied = select_policy(base, actions, "small_gru_argmax")
    assert np.all(tied.pair_indices == 0)
    assert np.all(tied.action_indices == 0)


def test_target_is_already_net_21_and_only_additional_10bps_is_subtracted() -> None:
    actions = _action_space()
    fold = _fold(actions=actions, realized=17.0)

    result = evaluate_fold(fold, actions, "small_gru_argmax")

    assert len(result.trades) == 48
    assert result.base_performance.mean_net_bps == pytest.approx(17.0)
    assert result.stressed_performance.mean_net_bps == pytest.approx(17.0 - ADDITIONAL_STRESS_BPS)
    assert all(
        trade.base_round_trip_cost_bps_already_included == INCLUDED_BASE_ROUND_TRIP_COST_BPS
        for trade in result.trades
    )
    assert all(
        trade.exit_time_ns < next_trade.decision_time_ns
        for trade, next_trade in zip(result.trades[:-1], result.trades[1:], strict=True)
    )


def test_compounding_drawdown_and_symbol_concentration_are_full_slot_metrics() -> None:
    assert compounded_return_bps(np.asarray([100.0, -100.0])) == pytest.approx(-1.0)
    assert maximum_drawdown_bps(np.asarray([100.0, -100.0])) == pytest.approx(100.0)

    actions = _action_space()
    result = evaluate_fold(_fold(actions=actions), actions, "fit_constant_argmax")
    assert result.base_performance.compounded_return_bps > 0.0
    assert result.base_performance.maximum_drawdown_bps == 0.0
    assert result.base_performance.maximum_symbol_trade_share == 1.0
    assert result.base_performance.symbol_trade_counts[0] == 48


def test_daily_cluster_bootstrap_is_frozen_and_deterministic() -> None:
    timestamps = _timestamps(days=2)
    values = np.concatenate((np.ones(48, dtype=np.float64), np.full(48, 3.0, dtype=np.float64)))

    first = daily_cluster_bootstrap_lower_bound(timestamps, values)
    second = daily_cluster_bootstrap_lower_bound(timestamps, values)

    assert first == second
    assert first.observed_mean_bps == 2.0
    assert first.lower_mean_bps == 1.0
    assert first.confidence_level == BOOTSTRAP_CONFIDENCE
    assert first.resamples == BOOTSTRAP_RESAMPLES
    assert first.seed == BOOTSTRAP_SEED


def _frozen_positive_folds(actions: Cadence30ActionSpace) -> tuple[Cadence30FoldArrays, ...]:
    folds = []
    for fold_id, slots in EXPECTED_FOLD_SLOTS.items():
        start, stop = EXPECTED_FOLD_BOUNDS_NS[fold_id]
        timestamps = np.arange(start, stop, DECISION_CADENCE_NS, dtype=np.int64)
        assert len(timestamps) == slots
        fold = _fold(
            fold_id=fold_id,
            timestamps=timestamps,
            actions=actions,
            realized=11.0,
        )
        scores = np.zeros_like(fold.small_gru_expected_net_bps)
        rows = np.arange(slots)
        scores[rows, rows % 10, 0] = 1.0
        folds.append(replace(fold, small_gru_expected_net_bps=scores))
    return tuple(folds)


def test_exact_frozen_gate_can_pass_but_remains_research_only_no_trade() -> None:
    actions = _action_space(eligible_indices=(0,))
    folds = _frozen_positive_folds(actions)

    result = evaluate_policy(folds, actions, "small_gru_argmax")

    assert result.gate.passed
    assert result.gate.reasons == ()
    assert result.pooled_base_performance.trades == 4_368
    assert result.pooled_base_performance.utc_days == 91
    assert result.pooled_stressed_performance.mean_net_bps == pytest.approx(1.0)
    assert result.stressed_daily_bootstrap.lower_mean_bps == pytest.approx(1.0)
    assert result.pooled_base_performance.maximum_symbol_trade_share < 0.11
    assert result.research_only
    assert not result.trade_authorized
    assert result.operational_action == "NO_TRADE"


def test_all_policy_terminal_status_and_concentration_fail_closed() -> None:
    actions = _action_space(eligible_indices=(0,))
    folds = _frozen_positive_folds(actions)

    results = evaluate_all_policies(folds, actions)

    assert tuple(result.policy_name for result in results) == POLICY_NAMES
    assert results[0].gate.passed
    constant = results[1]
    assert not constant.gate.passed
    assert "maximum_symbol_trade_share_exceeds_0p35" in constant.gate.reasons
    assert terminal_status(results) == (
        "EXPLORATORY_30MIN_SIGNAL_REQUIRES_PROSPECTIVE_CONFIRMATION"
    )


def test_interpretation_oracle_is_separate_and_cannot_be_a_candidate() -> None:
    actions = _action_space()
    fold = _fold(actions=actions, realized=-1.0)
    realized = np.array(fold.realized_net_bps, copy=True)
    realized[::2, 4, 2] = 5.0
    fold = replace(fold, realized_net_bps=realized)

    oracle = interpretation_oracle_summary(fold, actions)

    assert oracle.positive_net21_slots == 24
    assert oracle.fraction_any_positive_net21 == 0.5
    assert oracle.best_pair_indices[0] == 4
    assert oracle.best_action_indices[0] == 5
    assert not hasattr(oracle, "gate")
    assert not hasattr(oracle, "policy_name")


def test_nonfinite_or_invalid_evidence_fails_before_a_gate_can_run() -> None:
    actions = _action_space()
    fold = _fold(actions=actions)
    bad_scores = np.array(fold.small_gru_expected_net_bps, copy=True)
    bad_scores[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        replace(fold, small_gru_expected_net_bps=bad_scores)
    bad_returns = np.array(fold.realized_net_bps, copy=True)
    bad_returns[0, 0, 0] = -10_000.0
    with pytest.raises(ValueError, match="non-positive equity"):
        replace(fold, realized_net_bps=bad_returns)
