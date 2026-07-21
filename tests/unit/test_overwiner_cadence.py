from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from quantbot.ml.overwiner import ONE_MINUTE_NS, PAIR_COUNT
from quantbot.ml.overwiner_cadence import (
    BASE_ROUND_TRIP_COST_BPS,
    CadenceCountData,
    CadenceReplayData,
    TimingAction,
    TimingActionVocabulary,
    TimingPredictionFrame,
    calibrate_cadence_thresholds,
    evaluate_cadence_gate,
    prepare_cadence_signals,
    replay_cadence,
)


def _vocabulary(*, first_exit: int = 2) -> TimingActionVocabulary:
    actions = [TimingAction(1, 0, first_exit)]
    actions.extend(TimingAction(index, 0, 2) for index in range(2, 140))
    actions.append(TimingAction(140, 5, 68))
    return TimingActionVocabulary(tuple(actions), maximum_lookahead_minutes=68)


def _frame(
    top_probability: np.ndarray,
    *,
    opportunity: np.ndarray | None = None,
    action_id: int = 1,
) -> TimingPredictionFrame:
    values = np.asarray(top_probability, dtype=np.float32)
    rows = len(values)
    p_opportunity = (
        np.full((rows, PAIR_COUNT), 0.8, dtype=np.float32)
        if opportunity is None
        else np.asarray(opportunity, dtype=np.float32)
    )
    conditional = np.zeros((rows, PAIR_COUNT, 3), dtype=np.float32)
    conditional[..., 0] = values[:, None]
    ids = np.empty((rows, PAIR_COUNT, 3), dtype=np.uint8)
    ids[..., 0] = action_id
    ids[..., 1] = 2 if action_id != 2 else 3
    ids[..., 2] = 3 if action_id not in (2, 3) else 4
    map_action = np.where(p_opportunity > 0.5, ids[..., 0], 0).astype(np.uint8)
    return TimingPredictionFrame(
        timestamps=np.arange(rows, dtype=np.int64) * ONE_MINUTE_NS,
        p_opportunity=p_opportunity,
        top3_action_ids=ids,
        top3_conditional_probability=conditional,
        map_action_id=map_action,
        source_path="synthetic.npz",
        source_sha256="0" * 64,
    )


def _replay_data(
    frame: TimingPredictionFrame,
    *,
    vocabulary: TimingActionVocabulary | None = None,
    target_valid: np.ndarray | None = None,
) -> CadenceReplayData:
    active_vocabulary = vocabulary or _vocabulary()
    rows = len(frame.timestamps)
    valid = (
        np.ones((rows, PAIR_COUNT), dtype=bool)
        if target_valid is None
        else np.asarray(target_valid, dtype=bool)
    )
    price_rows = rows + 69
    opens = np.full((price_rows, PAIR_COUNT), 100.0, dtype=np.float32)
    closes = np.full((price_rows, PAIR_COUNT), 100.5, dtype=np.float32)
    return CadenceReplayData(
        count_data=CadenceCountData(
            predictions=frame,
            store_row_indices=np.arange(rows, dtype=np.int64),
            target_valid=valid,
            vocabulary=active_vocabulary,
            calendar_days=1,
        ),
        open_prices=opens,
        close_prices=closes,
        symbols=tuple(f"PAIR{index}" for index in range(PAIR_COUNT)),
    )


def test_fixed_hurdle_pair_tie_and_invalid_winner_never_fall_back() -> None:
    opportunity = np.full((1, PAIR_COUNT), 0.4, dtype=np.float32)
    opportunity[0, :2] = 0.8
    frame = _frame(np.asarray([0.5]), opportunity=opportunity)
    valid = np.ones((1, PAIR_COUNT), dtype=bool)
    valid[0, 0] = False
    data = _replay_data(frame, target_valid=valid)

    prepared = prepare_cadence_signals(data.count_data)
    result = replay_cadence(data, threshold=0.1)

    assert prepared.best_pair[0] == 0
    assert result.trade_count == 0
    assert result.invalid_execution_abstentions == 1


def test_global_joint_winner_failing_hurdle_never_falls_back() -> None:
    opportunity = np.full((1, PAIR_COUNT), 0.1, dtype=np.float32)
    opportunity[0, 0] = 0.5
    opportunity[0, 1] = 0.8
    frame = _frame(np.asarray([0.9]), opportunity=opportunity)
    frame.top3_conditional_probability[0, 1, 0] = 0.5
    data = _replay_data(frame)

    prepared = prepare_cadence_signals(data.count_data)
    result = replay_cadence(data, threshold=0.1)

    assert prepared.best_pair[0] == 0
    assert not prepared.has_eligible_pair[0]
    assert result.trade_count == 0


def test_one_slot_replay_is_non_overlapping_and_cost_stress_is_applied_once() -> None:
    frame = _frame(np.full(7, 0.5, dtype=np.float32))
    data = _replay_data(frame, vocabulary=_vocabulary(first_exit=2))

    result = replay_cadence(data, threshold=0.1)

    assert [trade.signal_index for trade in result.trades] == [0, 2, 4, 6]
    assert all(
        current.signal_time_ns == previous.exit_time_ns
        and current.entry_time_ns > previous.exit_time_ns
        for previous, current in zip(result.trades[:-1], result.trades[1:], strict=True)
    )
    expected_net = 50.0 - BASE_ROUND_TRIP_COST_BPS
    assert result.mean_trade_net_bps == pytest.approx(expected_net)
    stress10 = next(item for item in result.stresses if item.extra_round_trip_bps == 10.0)
    assert stress10.sum_net_bps == pytest.approx(4 * (expected_net - 10.0))
    assert result.occupied_exposure_fraction == pytest.approx(8 / 1_440)


def test_count_only_cadence_tie_prefers_higher_threshold_then_fewer_trades() -> None:
    # Joint scores are 0.4, 0.3, 0.2, 0.1 and every action reserves one minute.
    frame = _frame(np.asarray([0.5, 0.375, 0.25, 0.125], dtype=np.float32))
    count_data = _replay_data(frame, vocabulary=_vocabulary(first_exit=1)).count_data

    calibration = calibrate_cadence_thresholds(
        count_data,
        target_trades_per_utc_day=(1.5,),
        maximum_exact_thresholds=100,
    )[0]

    assert calibration.december_trades == 1
    assert calibration.threshold == pytest.approx(0.4)
    assert calibration.absolute_cadence_error == pytest.approx(0.5)


def test_cadence_calibration_contract_has_no_realized_return_input() -> None:
    frame = _frame(np.asarray([0.5, 0.4, 0.3], dtype=np.float32))
    first = _replay_data(frame, vocabulary=_vocabulary(first_exit=1))
    second = replace(
        first,
        close_prices=np.full_like(first.close_prices, 1.0),
    )

    first_fit = calibrate_cadence_thresholds(first.count_data, (2.0,))
    second_fit = calibrate_cadence_thresholds(second.count_data, (2.0,))

    assert first_fit == second_fit


def test_january_gate_requires_every_economic_constraint() -> None:
    frame = _frame(np.full(7, 0.5, dtype=np.float32))
    result = replay_cadence(_replay_data(frame), threshold=0.1)

    concentration_rejection = evaluate_cadence_gate(
        result,
        minimum_trades=1,
        maximum_symbol_trade_share=0.5,
    )
    default_rejection = evaluate_cadence_gate(result)
    relaxed = evaluate_cadence_gate(
        replace(result, maximum_symbol_trade_share=0.5),
        minimum_trades=1,
        maximum_symbol_trade_share=0.5,
    )

    assert not concentration_rejection.passed
    assert "maximum_symbol_share_exceeded" in concentration_rejection.reasons
    assert not default_rejection.passed
    assert "insufficient_trades" in default_rejection.reasons
    assert relaxed.passed
