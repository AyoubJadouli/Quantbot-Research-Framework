from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from quantbot.ml.four_hour_extrema_campaign import (
    APPENDED_FEATURE_NAMES,
    DenseExtremaSupervision,
    DenseReducerMetadata,
    PolicyEvaluation,
    PolicySelectionCriteria,
    PolicyThresholds,
    build_48_feature_panel,
    compute_predictive_metrics,
    dense_supervision_from_targets,
    enumerate_policy_thresholds,
    order_policy_evaluations,
    policy_is_eligible,
    select_complete_event_groups,
    select_policy_evaluation,
)
from quantbot.ml.four_hour_extrema_lstm import (
    FEATURE_COUNT,
    PAIR_COUNT,
    FourHourExtremaPredictions,
)
from quantbot.research.four_hour_extrema import (
    CausalExtremaFeatures,
    ExtremaEvent,
    ExtremaTargets,
)


def _causal_features(rows: int) -> CausalExtremaFeatures:
    panel = (rows, PAIR_COUNT)
    valid = np.ones(panel, dtype=bool)
    valid[0] = False
    trailing_high = np.full(panel, 110.0)
    trailing_low = np.full(panel, 90.0)
    median_close = np.full(panel, 100.0)
    range4_bps = np.full(panel, 2_000.0)
    close_location = np.full(panel, 0.25)
    low_age_fraction = np.full(panel, 0.5)
    high_age_fraction = np.full(panel, 0.75)
    for values in (
        trailing_high,
        trailing_low,
        median_close,
        range4_bps,
        close_location,
        low_age_fraction,
        high_age_fraction,
    ):
        values[0] = np.nan
    indices = np.tile(np.arange(rows, dtype="int64")[:, None], (1, PAIR_COUNT))
    indices[0] = -1
    low_ages = np.full(panel, 119, dtype="int64")
    high_ages = np.full(panel, 239, dtype="int64")
    low_ages[0] = -1
    high_ages[0] = -1
    return CausalExtremaFeatures(
        valid=valid,
        trailing_high=trailing_high,
        trailing_low=trailing_low,
        median_close=median_close,
        range4_bps=range4_bps,
        close_location=close_location,
        latest_low_index=indices,
        latest_high_index=indices,
        minutes_since_low=low_ages,
        minutes_since_high=high_ages,
        low_age_fraction=low_age_fraction,
        high_age_fraction=high_age_fraction,
        range_gate=valid.copy(),
        low_event=valid.copy(),
    )


def _targets(
    *,
    rows: int,
    specifications: list[
        tuple[int, int, int, tuple[bool, bool, bool], np.ndarray]
    ],
) -> ExtremaTargets:
    panel = (rows, PAIR_COUNT)
    points = (rows, PAIR_COUNT, 3)
    matrix_shape = (rows, PAIR_COUNT, 3, 3)
    event_mask = np.zeros(panel, dtype=bool)
    event_valid = np.zeros(panel, dtype=bool)
    no_opportunity = np.zeros(panel, dtype=bool)
    entry_indices = np.full(points, -1, dtype="int64")
    entry_available = np.zeros(points, dtype=bool)
    peak_indices = np.full(panel, -1, dtype="int64")
    exit_indices = np.full(points, -1, dtype="int64")
    net21_bps = np.full(matrix_shape, np.nan)
    joint_acceptable = np.zeros(matrix_shape, dtype=bool)
    entry_acceptable = np.zeros(points, dtype=bool)
    exit_acceptable = np.zeros(points, dtype=bool)
    best_entry = np.full(points, np.nan)
    events: list[ExtremaEvent] = []

    for anchor, pair, peak, available_tuple, raw_matrix in specifications:
        matrix = np.asarray(raw_matrix, dtype="float64")
        assert matrix.shape == (3, 3)
        available = np.asarray(available_tuple, dtype=bool)
        entries = np.arange(anchor + 1, anchor + 4, dtype="int64")
        exits = np.arange(peak + 1, peak + 4, dtype="int64")
        acceptable = (matrix > 0.0) & available[:, None]
        entry_ok = np.any(acceptable, axis=1)
        exit_ok = np.any(acceptable, axis=0)
        best = np.max(matrix, axis=1)
        best[~available] = np.nan

        event_mask[anchor, pair] = True
        event_valid[anchor, pair] = True
        no_opportunity[anchor, pair] = not bool(np.any(acceptable))
        entry_indices[anchor, pair] = entries
        entry_available[anchor, pair] = available
        peak_indices[anchor, pair] = peak
        exit_indices[anchor, pair] = exits
        net21_bps[anchor, pair] = matrix
        joint_acceptable[anchor, pair] = acceptable
        entry_acceptable[anchor, pair] = entry_ok
        exit_acceptable[anchor, pair] = exit_ok
        best_entry[anchor, pair] = best
        entry_index_tuple = (int(entries[0]), int(entries[1]), int(entries[2]))
        exit_index_tuple = (int(exits[0]), int(exits[1]), int(exits[2]))
        net_tuple = (
            (float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[0, 2])),
            (float(matrix[1, 0]), float(matrix[1, 1]), float(matrix[1, 2])),
            (float(matrix[2, 0]), float(matrix[2, 1]), float(matrix[2, 2])),
        )
        acceptable_tuple = (
            (bool(acceptable[0, 0]), bool(acceptable[0, 1]), bool(acceptable[0, 2])),
            (bool(acceptable[1, 0]), bool(acceptable[1, 1]), bool(acceptable[1, 2])),
            (bool(acceptable[2, 0]), bool(acceptable[2, 1]), bool(acceptable[2, 2])),
        )
        events.append(
            ExtremaEvent(
                anchor_index=anchor,
                anchor_time_ns=1_700_000_000_000_000_000 + anchor * 60_000_000_000,
                pair_index=pair,
                symbol=f"PAIR{pair}",
                range4_bps=100.0,
                entry_indices=entry_index_tuple,
                entry_decision_indices=(anchor, anchor + 1, anchor + 2),
                entry_available=available_tuple,
                peak_index=peak,
                peak_time_ns=1_700_000_000_000_000_000 + peak * 60_000_000_000,
                exit_indices=exit_index_tuple,
                exit_decision_indices=(peak, peak + 1, peak + 2),
                net21_bps=net_tuple,
                joint_acceptable=acceptable_tuple,
                entry_acceptable=(bool(entry_ok[0]), bool(entry_ok[1]), bool(entry_ok[2])),
                exit_acceptable=(bool(exit_ok[0]), bool(exit_ok[1]), bool(exit_ok[2])),
                best_entry_net21_bps=(float(best[0]), float(best[1]), float(best[2])),
                no_opportunity=not bool(np.any(acceptable)),
            )
        )
    return ExtremaTargets(
        event_mask=event_mask,
        event_valid=event_valid,
        no_opportunity=no_opportunity,
        entry_indices=entry_indices,
        entry_available=entry_available,
        peak_indices=peak_indices,
        exit_indices=exit_indices,
        net21_bps=net21_bps,
        joint_acceptable=joint_acceptable,
        entry_acceptable=entry_acceptable,
        exit_acceptable=exit_acceptable,
        best_entry_net21_bps=best_entry,
        events=tuple(events),
    )


def _metadata() -> DenseReducerMetadata:
    return DenseReducerMetadata(
        entry_reducer="logical_or",
        exit_reducer="logical_or",
        net_reducer="maximum_best_net_bps",
        entry_overlap_writes=0,
        exit_overlap_writes=0,
        entry_conflicting_cells=0,
        exit_conflicting_cells=0,
        net_conflicting_cells=0,
        limitation="test",
    )


def test_build_feature_panel_appends_only_frozen_causal_fields() -> None:
    rows = 4
    base = np.zeros((rows, PAIR_COUNT, 44), dtype="float32")
    base[..., -1] = 7.0
    panel = build_48_feature_panel(base, _causal_features(rows))
    assert panel.features.shape == (rows, PAIR_COUNT, FEATURE_COUNT)
    assert panel.features.dtype == np.dtype("float32")
    assert not np.any(panel.availability[0])
    assert np.all(panel.availability[1:])
    np.testing.assert_allclose(
        panel.features[1, 0, -4:],
        np.array([2_000.0, 0.25, 0.5, 0.75]),
    )
    assert panel.feature_names[-4:] == APPENDED_FEATURE_NAMES
    np.testing.assert_array_equal(panel.features[..., :44], base)


def test_dense_alignment_uses_preceding_decision_rows_and_keeps_negative_targets() -> None:
    matrix = np.array(
        [
            [-1.0, 30.0, 5.0],
            [40.0, 20.0, 10.0],
            [-10.0, -5.0, -2.0],
        ]
    )
    targets = _targets(
        rows=20,
        specifications=[(2, 1, 6, (True, False, True), matrix)],
    )
    dense = dense_supervision_from_targets(targets)
    assert dense.entry_mask[2, 1]
    assert not dense.entry_mask[3, 1]
    assert dense.entry_mask[4, 1]
    assert dense.entry_targets[2, 1] == 1.0
    assert dense.entry_targets[4, 1] == 0.0
    assert dense.net_targets_bps[2, 1] == 30.0
    assert dense.net_targets_bps[4, 1] == -2.0
    assert dense.quantile_mask[4, 1]
    np.testing.assert_array_equal(dense.exit_mask[6:9, 1], np.ones(3, dtype=bool))
    np.testing.assert_array_equal(
        dense.exit_targets[6:9, 1], np.array([0.0, 1.0, 1.0])
    )
    np.testing.assert_array_equal(dense.end_indices, np.array([2, 4, 6, 7, 8]))


def test_dense_duplicate_reducers_are_explicit_and_count_conflicts() -> None:
    first_matrix = np.array(
        [[10.0, -1.0, -1.0], [-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]
    )
    second_matrix = np.array(
        [[-1.0, 10.0, -1.0], [-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]
    )
    targets = _targets(
        rows=40,
        specifications=[
            (2, 0, 20, (True, True, True), first_matrix),
            (10, 0, 20, (True, True, True), second_matrix),
        ],
    )
    dense = dense_supervision_from_targets(targets)
    np.testing.assert_array_equal(
        dense.exit_targets[20:23, 0], np.array([1.0, 1.0, 0.0])
    )
    assert dense.reducer_metadata.exit_reducer == "logical_or"
    assert dense.reducer_metadata.exit_overlap_writes == 3
    assert dense.reducer_metadata.exit_conflicting_cells == 2
    assert "31 bps" in dense.reducer_metadata.limitation


def test_dense_duplicate_entries_use_or_and_maximum_net() -> None:
    first_matrix = np.full((3, 3), -5.0)
    second_matrix = np.full((3, 3), -10.0)
    second_matrix[0, 1] = 20.0
    targets = _targets(
        rows=50,
        specifications=[
            (2, 2, 20, (True, True, True), first_matrix),
            (3, 2, 30, (True, True, True), second_matrix),
        ],
    )
    dense = dense_supervision_from_targets(targets)
    assert dense.entry_targets[3, 2] == 1.0
    assert dense.net_targets_bps[3, 2] == 20.0
    assert dense.reducer_metadata.entry_overlap_writes == 2
    assert dense.reducer_metadata.entry_conflicting_cells == 1
    assert dense.reducer_metadata.net_conflicting_cells == 2


def test_group_cap_is_seeded_complete_prefix_and_order_invariant() -> None:
    losing = -np.arange(1.0, 10.0).reshape(3, 3)
    targets = _targets(
        rows=80,
        specifications=[
            (2, 0, 7, (True, True, True), losing),
            (17, 1, 22, (True, True, True), losing),
            (32, 2, 37, (True, True, True), losing),
            (47, 3, 52, (True, True, True), losing),
        ],
    )
    selected = select_complete_event_groups(targets, maximum_rows=7, seed=20260704)
    shuffled = replace(targets, events=tuple(reversed(targets.events)))
    repeated = select_complete_event_groups(shuffled, maximum_rows=7, seed=20260704)
    assert selected.selected_group_count == 1
    assert selected.selected_supervision_rows == 6
    assert selected.selected_groups == repeated.selected_groups
    np.testing.assert_array_equal(selected.event_mask, repeated.event_mask)
    np.testing.assert_array_equal(selected.end_indices, repeated.end_indices)
    anchor, pair = selected.selected_groups[0]
    expected = np.concatenate(
        (
            targets.entry_indices[anchor, pair] - 1,
            targets.exit_indices[anchor, pair] - 1,
        )
    )
    assert set(expected) <= set(selected.end_indices)

    all_groups = select_complete_event_groups(targets, maximum_rows=24, seed=1)
    assert all_groups.selected_group_count == 4
    assert all_groups.selected_supervision_rows == 24


def test_group_cap_counts_unique_model_rows_across_overlapping_events() -> None:
    losing = -np.arange(1.0, 10.0).reshape(3, 3)
    targets = _targets(
        rows=40,
        specifications=[
            (2, 0, 7, (True, True, True), losing),
            (3, 1, 7, (True, True, True), losing),
        ],
    )

    selected = select_complete_event_groups(targets, maximum_rows=8, seed=20260704)

    assert selected.selected_groups == ((2, 0), (3, 1))
    assert selected.selected_supervision_rows == 7
    assert len(selected.end_indices) == 7


def test_predictive_metrics_match_known_brier_ece_pinball_and_coverage() -> None:
    entry = np.zeros((1, PAIR_COUNT), dtype="float32")
    exit_target = np.zeros_like(entry)
    net = np.zeros_like(entry)
    mask = np.zeros((1, PAIR_COUNT), dtype=bool)
    mask[0, :4] = True
    labels = np.array([0.0, 1.0, 0.0, 1.0], dtype="float32")
    entry[0, :4] = labels
    exit_target[0, :4] = labels
    supervision = DenseExtremaSupervision(
        entry_targets=entry,
        exit_targets=exit_target,
        net_targets_bps=net,
        entry_mask=mask,
        exit_mask=mask,
        quantile_mask=mask,
        event_mask=np.zeros((1, PAIR_COUNT), dtype=bool),
        end_indices=np.array([0], dtype="int64"),
        reducer_metadata=_metadata(),
    )
    probabilities = np.full((1, PAIR_COUNT), np.nan, dtype="float32")
    probabilities[0, :4] = np.array([0.0, 0.25, 0.75, 1.0])
    quantiles = np.full((1, PAIR_COUNT, 3), np.nan, dtype="float32")
    quantiles[0, :4] = np.array([-10.0, 0.0, 10.0])
    predictions = FourHourExtremaPredictions(
        end_indices=np.array([0], dtype="int64"),
        entry_probability=probabilities,
        exit_probability=probabilities.copy(),
        net_quantiles_bps=quantiles,
    )
    metrics = compute_predictive_metrics(predictions, supervision, calibration_bins=2)
    assert metrics.entry_count == 4
    assert metrics.exit_count == 4
    assert metrics.quantile_count == 4
    assert metrics.entry_brier == pytest.approx(0.28125)
    assert metrics.entry_ece == pytest.approx(0.375)
    assert metrics.exit_brier == pytest.approx(0.28125)
    assert metrics.quantile_pinball_bps == pytest.approx((1.0, 0.0, 1.0))
    assert metrics.mean_quantile_pinball_bps == pytest.approx(2.0 / 3.0)
    assert metrics.quantile_coverage == pytest.approx((0.0, 1.0, 1.0))

    crossing = quantiles.copy()
    crossing[0, 0] = np.array([10.0, 0.0, -10.0])
    with pytest.raises(ValueError, match="monotone"):
        compute_predictive_metrics(
            replace(predictions, net_quantiles_bps=crossing),
            supervision,
            calibration_bins=2,
        )


def _evaluation(
    thresholds: PolicyThresholds,
    *,
    compounded: float,
    sum_net: float,
    drawdown: float = 100.0,
    trades: int = 10,
    share: float = 0.50,
    cost: float = 31.0,
) -> PolicyEvaluation:
    return PolicyEvaluation(
        thresholds=thresholds,
        round_trip_cost_bps=cost,
        trade_count=trades,
        compounded_return_bps=compounded,
        sum_net_bps=sum_net,
        maximum_drawdown_bps=drawdown,
        maximum_pair_trade_share=share,
    )


def test_policy_grid_eligibility_and_frozen_order_are_deterministic() -> None:
    grid = enumerate_policy_thresholds([0.8, 0.5, 0.5], [0.7], [20.0, 10.0])
    assert len(grid) == 4
    assert grid[0] == PolicyThresholds(0.5, 0.7, 10.0)
    assert grid[-1] == PolicyThresholds(0.8, 0.7, 20.0)

    criteria = PolicySelectionCriteria()
    boundary = _evaluation(grid[0], compounded=0.0001, sum_net=1.0, drawdown=500.0)
    assert policy_is_eligible(boundary, criteria)
    assert not policy_is_eligible(replace(boundary, trade_count=9), criteria)
    assert not policy_is_eligible(replace(boundary, compounded_return_bps=0.0), criteria)
    assert not policy_is_eligible(replace(boundary, maximum_drawdown_bps=500.0001), criteria)
    assert not policy_is_eligible(replace(boundary, maximum_pair_trade_share=0.5001), criteria)

    lower_sum = _evaluation(grid[0], compounded=100.0, sum_net=40.0)
    selected = _evaluation(grid[-1], compounded=100.0, sum_net=50.0)
    ineligible_best = _evaluation(
        grid[1], compounded=200.0, sum_net=200.0, share=0.75
    )
    wrong_cost = _evaluation(
        grid[2], compounded=1_000.0, sum_net=1_000.0, cost=21.0
    )
    ordered = order_policy_evaluations([lower_sum, selected])
    assert ordered == (selected, lower_sum)
    choice = select_policy_evaluation(
        [wrong_cost, lower_sum, ineligible_best, selected], criteria
    )
    assert choice.selected == selected
    assert choice.best_active_diagnostic == ineligible_best
    assert not choice.no_trade

    rejected = select_policy_evaluation([ineligible_best], criteria)
    assert rejected.no_trade
    assert rejected.best_active_diagnostic == ineligible_best
