from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from quantbot.ml.overwiner_action_policy import (
    BASE_ROUND_TRIP_COST_BPS,
    DECEMBER_START_NS,
    FEBRUARY_START_NS,
    JANUARY_START_NS,
    ONE_MINUTE_NS,
    ActionExecutionData,
    ActionUtilityCountData,
    CompactActionPredictions,
    calibrate_action_utility_cadences,
    calibrate_selection_correction,
    evaluate_action_utility_gate,
    prepare_action_utility_count_data,
    replay_action_utility,
    replay_action_utility_count,
)
from quantbot.ml.overwiner_cadence import TimingAction, TimingActionVocabulary


def _vocabulary() -> TimingActionVocabulary:
    actions = [TimingAction(1, 0, 1), TimingAction(2, 0, 3)]
    actions.extend(TimingAction(action_id, 0, 2) for action_id in range(3, 140))
    actions.append(TimingAction(140, 5, 68))
    return TimingActionVocabulary(tuple(actions), maximum_lookahead_minutes=68)


def _predictions(
    rows: int,
    *,
    start_ns: int = DECEMBER_START_NS,
    raw_lower_bps: float | np.ndarray = 20.0,
    pair_indices: int | np.ndarray = 0,
    action_ids: int | np.ndarray = 1,
) -> CompactActionPredictions:
    def expanded(value: int | float | np.ndarray, dtype: str) -> np.ndarray:
        array = np.asarray(value)
        if array.ndim == 0:
            return np.full(rows, value, dtype=dtype)
        return np.asarray(array, dtype=dtype)

    return CompactActionPredictions(
        timestamps=start_ns + np.arange(rows, dtype=np.int64) * ONE_MINUTE_NS,
        pair_indices=expanded(pair_indices, "int16"),
        action_ids=expanded(action_ids, "uint8"),
        raw_lower_quantile_bps=expanded(raw_lower_bps, "float32"),
    )


def _execution(
    predictions: CompactActionPredictions,
    *,
    close_price: float = 100.5,
    candidate_valid: np.ndarray | None = None,
) -> ActionExecutionData:
    rows = len(predictions.timestamps)
    price_rows = rows + 69
    opens = np.full((price_rows, 10), 100.0, dtype=np.float32)
    closes = np.full((price_rows, 10), close_price, dtype=np.float32)
    return ActionExecutionData(
        store_row_indices=np.arange(rows, dtype=np.int64),
        candidate_valid=(
            np.ones(rows, dtype=bool)
            if candidate_valid is None
            else np.asarray(candidate_valid, dtype=bool)
        ),
        open_prices=opens,
        close_prices=closes,
        symbols=tuple(f"PAIR{index}" for index in range(10)),
        vocabulary=_vocabulary(),
    )


def test_selection_correction_uses_december_selected_net_after_exact_fee() -> None:
    predictions = _predictions(
        3,
        raw_lower_bps=np.asarray([40.0, 30.0, 20.0], dtype=np.float32),
    )

    correction = calibrate_selection_correction(predictions, _execution(predictions), q=0.90)

    realized_net = 50.0 - BASE_ROUND_TRIP_COST_BPS
    assert correction.correction_bps == pytest.approx(40.0 - realized_net)
    assert correction.selected_candidate_count == 3
    assert correction.raw_lower_bound_coverage == pytest.approx(1 / 3)
    assert correction.corrected_lower_bound_coverage == pytest.approx(1.0)


def test_count_calibration_uses_bounded_grid_for_heterogeneous_durations() -> None:
    rows = 60
    data = ActionUtilityCountData(
        timestamps=DECEMBER_START_NS + np.arange(rows, dtype=np.int64) * ONE_MINUTE_NS,
        safe_lcb_bps=np.linspace(1.0, 60.0, rows, dtype=np.float64),
        reservation_minutes=np.where(np.arange(rows) % 2 == 0, 1, 3).astype(np.int16),
    )

    first = calibrate_action_utility_cadences(
        data,
        maximum_thresholds=5,
        cooldown_minutes=0,
    )
    second = calibrate_action_utility_cadences(
        data,
        maximum_thresholds=5,
        cooldown_minutes=0,
    )

    assert first == second
    assert [row.target_trades_per_utc_day for row in first] == [0.75, 1.5, 3.0]
    assert all(row.candidate_threshold_count <= 5 for row in first)
    assert all(row.search_mode == "bounded_deterministic_heterogeneous_grid" for row in first)


def test_cash_gate_one_slot_cooldown_and_daily_cap_are_count_only() -> None:
    raw = np.full(100, 20.0, dtype=np.float32)
    raw[0] = 9.0
    predictions = _predictions(100, start_ns=JANUARY_START_NS, raw_lower_bps=raw)
    count_data = prepare_action_utility_count_data(
        predictions,
        _vocabulary(),
        correction=0.0,
    )

    result = replay_action_utility_count(count_data, threshold=0.0)

    assert result.selected_indices == (1, 7, 13, 19)
    assert result.trades == 4
    assert count_data.safe_lcb_bps[0] < 0.0


def test_replay_applies_fee_and_each_stress_once_and_reports_coverage() -> None:
    predictions = _predictions(100, start_ns=JANUARY_START_NS, raw_lower_bps=20.0)

    result = replay_action_utility(
        predictions,
        _execution(predictions),
        correction=0.0,
        threshold=0.0,
        target_trades_per_utc_day=3.0,
    )

    expected_net = 50.0 - BASE_ROUND_TRIP_COST_BPS
    assert [trade.signal_index for trade in result.trades] == [0, 6, 12, 18]
    assert all(trade.realized_net_bps == pytest.approx(expected_net) for trade in result.trades)
    assert result.sum_net_bps == pytest.approx(4 * expected_net)
    assert result.selected_lower_bound_coverage == pytest.approx(1.0)
    assert result.occupied_exposure_fraction == pytest.approx(4 / 1_440)
    for previous, current in zip(result.trades[:-1], result.trades[1:], strict=True):
        assert (
            current.signal_time_ns + ONE_MINUTE_NS
            == previous.exit_close_time_ns + 5 * ONE_MINUTE_NS
        )
    stress5 = next(item for item in result.stresses if item.extra_round_trip_bps == 5.0)
    stress10 = next(item for item in result.stresses if item.extra_round_trip_bps == 10.0)
    stress20 = next(item for item in result.stresses if item.extra_round_trip_bps == 20.0)
    assert stress5.sum_net_bps == pytest.approx(4 * (expected_net - 5.0))
    assert stress10.sum_net_bps == pytest.approx(4 * (expected_net - 10.0))
    assert stress20.sum_net_bps == pytest.approx(4 * (expected_net - 20.0))


def test_gate_checks_pinball_coverage_concentration_and_action_diversity() -> None:
    predictions = _predictions(100, start_ns=JANUARY_START_NS, raw_lower_bps=40.0)
    result = replay_action_utility(
        predictions,
        _execution(predictions),
        correction=0.0,
        threshold=0.0,
        target_trades_per_utc_day=3.0,
    )

    decision = evaluate_action_utility_gate(
        result,
        candidate_pinball_improved=False,
        minimum_trades=1,
    )

    assert not decision.passed
    assert "action_surface_pinball_not_improved" in decision.reasons
    assert "insufficient_contributing_symbols" in decision.reasons
    assert "insufficient_action_diversity" in decision.reasons
    assert "maximum_symbol_share_exceeded" in decision.reasons
    assert "maximum_action_share_exceeded" in decision.reasons
    assert "selected_lower_bound_undercoverage" in decision.reasons


def test_invalid_candidate_abstains_without_reserving_or_falling_back() -> None:
    predictions = _predictions(20, start_ns=JANUARY_START_NS, raw_lower_bps=20.0)
    valid = np.ones(20, dtype=bool)
    valid[0] = False

    result = replay_action_utility(
        predictions,
        _execution(predictions, candidate_valid=valid),
        correction=0.0,
        threshold=0.0,
    )

    assert result.invalid_execution_abstentions == 1
    assert result.trades[0].signal_index == 1


def test_february_rows_and_lookahead_are_rejected() -> None:
    with pytest.raises(ValueError, match="February-June"):
        _predictions(1, start_ns=FEBRUARY_START_NS)

    late_january = _predictions(
        1,
        start_ns=FEBRUARY_START_NS - 60 * ONE_MINUTE_NS,
        action_ids=140,
    )
    with pytest.raises(ValueError, match="beyond the permitted period"):
        prepare_action_utility_count_data(late_january, _vocabulary(), correction=0.0)


def test_correction_and_count_fit_refuse_non_december_windows() -> None:
    january = _predictions(3, start_ns=JANUARY_START_NS)
    with pytest.raises(ValueError, match="December"):
        calibrate_selection_correction(january, _execution(january))

    count_data = prepare_action_utility_count_data(january, _vocabulary(), correction=0.0)
    with pytest.raises(ValueError, match="December"):
        calibrate_action_utility_cadences(count_data)


def test_gate_can_accept_a_structurally_supported_replay() -> None:
    predictions = _predictions(100, start_ns=JANUARY_START_NS, raw_lower_bps=20.0)
    result = replay_action_utility(
        predictions,
        _execution(predictions),
        correction=0.0,
        threshold=0.0,
        target_trades_per_utc_day=3.0,
    )
    supported = replace(
        result,
        contributing_symbol_count=4,
        distinct_action_count=3,
        maximum_symbol_trade_share=0.25,
        maximum_action_trade_share=0.34,
    )

    decision = evaluate_action_utility_gate(
        supported,
        candidate_pinball_improved=True,
        minimum_trades=1,
    )

    assert decision.passed
