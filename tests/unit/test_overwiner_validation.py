from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from quantbot.ml.overwiner import ONE_MINUTE_NS, PAIR_COUNT
from quantbot.ml.overwiner_validation import (
    DEFAULT_HORIZONS_MINUTES,
    FrozenPolicy,
    PolicyCandidate,
    PredictionFrame,
    SelectionConstraints,
    backtest_fixed_horizon,
    binary_calibration_metrics,
    make_purged_time_split,
    policy_candidate_grid,
    select_policy_on_validation,
)


def _predictions(
    *,
    split: str,
    rows: int = 61,
    start_ns: int = 0,
    model_id: str = "model-a",
) -> PredictionFrame:
    horizons = DEFAULT_HORIZONS_MINUTES
    shape = (rows, PAIR_COUNT, len(horizons))
    mean = np.zeros(shape, dtype=np.float32)
    q10 = np.full(shape, -10.0, dtype=np.float32)
    p_positive = np.full(shape, 0.4, dtype=np.float32)
    p_thirty = np.full(shape, 0.1, dtype=np.float32)
    # Five-minute policy ranks pair zero.
    mean[:, 0, 0] = 10.0
    q10[:, 0, 0] = 1.0
    p_positive[:, 0, 0] = 0.70
    p_thirty[:, 0, 0] = 0.20
    # Fifteen-minute policy ranks pair one and should win validation on net return.
    mean[:, 1, 1] = 50.0
    q10[:, 1, 1] = 2.0
    p_positive[:, 1, 1] = 0.80
    p_thirty[:, 1, 1] = 0.60
    return PredictionFrame(
        timestamps=start_ns + np.arange(rows, dtype=np.int64) * ONE_MINUTE_NS,
        symbols=tuple(f"PAIR{index}USDT" for index in range(PAIR_COUNT)),
        horizons_minutes=horizons,
        mean_net_bps=mean,
        q10_net_bps=q10,
        p_positive=p_positive,
        p_net_ge_30=p_thirty,
        data_valid=np.ones((rows, PAIR_COUNT), dtype=bool),
        split=split,  # type: ignore[arg-type]
        model_id=model_id,
    )


def _realized(rows: int) -> np.ndarray:
    values = np.full(
        (rows, PAIR_COUNT, len(DEFAULT_HORIZONS_MINUTES)), -21.0, dtype=np.float32
    )
    values[:, 0, 0] = 10.0
    values[:, 1, 1] = 50.0
    return values


def _candidate(horizon: int) -> PolicyCandidate:
    return PolicyCandidate(
        horizon_minutes=horizon,
        minimum_mean_net_bps=1.0,
        minimum_q10_net_bps=0.0,
        minimum_p_positive=0.5,
        minimum_p_net_ge_30=0.0,
    )


def test_timestamp_split_purges_full_future_label_horizon() -> None:
    timestamps = np.arange(301, dtype=np.int64) * ONE_MINUTE_NS
    split = make_purged_time_split(
        timestamps,
        calibration_start=120 * ONE_MINUTE_NS,
        test_start=240 * ONE_MINUTE_NS,
        test_end=301 * ONE_MINUTE_NS,
    )

    np.testing.assert_array_equal(split.train_idx, np.arange(60))
    np.testing.assert_array_equal(split.calibration_idx, np.arange(120, 180))
    np.testing.assert_array_equal(split.test_idx, np.arange(240, 301))
    np.testing.assert_array_equal(
        split.purged_idx, np.concatenate((np.arange(60, 120), np.arange(180, 240)))
    )
    assert split.purge_minutes == split.label_horizon_minutes == 60

    with pytest.raises(ValueError, match="cover the full label horizon"):
        make_purged_time_split(
            timestamps,
            calibration_start=120 * ONE_MINUTE_NS,
            test_start=240 * ONE_MINUTE_NS,
            purge_minutes=59,
        )


def test_prediction_contract_rejects_bad_probability_and_accepts_masked_nan() -> None:
    frame = _predictions(split="validation")
    frame.validate()

    p_thirty = frame.p_net_ge_30.copy()
    p_thirty[0, 0, 0] = 0.9
    with pytest.raises(ValueError, match="cannot exceed"):
        replace(frame, p_net_ge_30=p_thirty).validate()

    validity = frame.data_valid.copy()
    validity[0, 0] = False
    mean = frame.mean_net_bps.copy()
    q10 = frame.q10_net_bps.copy()
    p_positive = frame.p_positive.copy()
    p_thirty = frame.p_net_ge_30.copy()
    mean[0, 0] = np.nan
    q10[0, 0] = np.nan
    p_positive[0, 0] = np.nan
    p_thirty[0, 0] = np.nan
    replace(
        frame,
        mean_net_bps=mean,
        q10_net_bps=q10,
        p_positive=p_positive,
        p_net_ge_30=p_thirty,
        data_valid=validity,
    ).validate()


def test_calibration_metrics_include_probability_one_in_last_bin() -> None:
    metrics = binary_calibration_metrics([True, False], [1.0, 0.0], bins=2)

    assert metrics.count == 2
    assert metrics.brier_score == pytest.approx(0.0)
    assert metrics.expected_calibration_error == pytest.approx(0.0)
    assert metrics.maximum_calibration_error == pytest.approx(0.0)
    assert metrics.log_loss == pytest.approx(0.0, abs=1e-9)


def test_policy_grid_covers_q10_mean_and_both_probability_thresholds() -> None:
    candidates = policy_candidate_grid(
        horizons_minutes=[5, 15],
        mean_net_thresholds_bps=[0.0, 10.0],
        q10_net_thresholds_bps=[-5.0],
        p_positive_thresholds=[0.5, 0.7],
        p_net_ge_30_thresholds=[0.1],
    )

    assert len(candidates) == 8
    assert {candidate.horizon_minutes for candidate in candidates} == {5, 15}


def test_horizon_and_threshold_selection_uses_validation_frame_only() -> None:
    validation = _predictions(split="validation")
    selection = select_policy_on_validation(
        validation,
        _realized(len(validation.timestamps)),
        [_candidate(5), _candidate(15)],
        constraints=SelectionConstraints(minimum_trades=2),
    )

    assert selection.policy.enabled
    assert selection.policy.candidate == _candidate(15)
    assert selection.policy.validation_end_ns == int(validation.timestamps[-1])
    assert all(evaluation.accepted for evaluation in selection.evaluations)

    with pytest.raises(ValueError, match="only on a validation"):
        select_policy_on_validation(
            replace(validation, split="test"),
            _realized(len(validation.timestamps)),
            [_candidate(5)],
            constraints=SelectionConstraints(minimum_trades=1),
        )


def test_selection_fails_closed_when_every_candidate_is_net_negative() -> None:
    validation = _predictions(split="validation")
    losses = np.full_like(_realized(len(validation.timestamps)), -21.0)
    selection = select_policy_on_validation(
        validation,
        losses,
        [_candidate(5), _candidate(15)],
        constraints=SelectionConstraints(minimum_trades=1),
    )

    assert not selection.policy.enabled
    assert selection.policy.candidate is None
    assert selection.policy.reason.startswith("NO_TRADE")
    assert all(
        "non_positive_or_insufficient_return" in row.rejection_reasons
        for row in selection.evaluations
    )


def test_backtest_uses_stored_net_once_and_never_overlaps_positions() -> None:
    validation = _predictions(split="validation", rows=10)
    policy = FrozenPolicy(
        enabled=True,
        candidate=_candidate(5),
        selected_on_model_id="model-a",
        validation_start_ns=int(validation.timestamps[0]),
        validation_end_ns=int(validation.timestamps[-1]),
        candidate_count=1,
        reason="test fixture",
    )
    test_start = int(validation.timestamps[-1] + 61 * ONE_MINUTE_NS)
    test = _predictions(split="test", rows=21, start_ns=test_start)
    realized = _realized(len(test.timestamps))
    realized[:, 0, 0] = 29.0  # This value is already net of the full 21 bps cost.
    realized[:, 1:, 0] = 5_000.0  # Must not trigger hindsight pair switching.

    result = backtest_fixed_horizon(test, realized, policy)

    assert result.status == "ACTIVE"
    assert [trade.signal_index for trade in result.trades] == [0, 5, 10, 15]
    assert {trade.symbol_id for trade in result.trades} == {0}
    assert {trade.realized_net_bps for trade in result.trades} == {29.0}
    assert result.sum_net_bps == pytest.approx(4 * 29.0)
    assert result.total_return_bps == pytest.approx(((1.0 + 29 / 10_000) ** 4 - 1) * 10_000)
    assert result.positive_calibration.count == 4
    assert all(
        current.entry_time_ns > previous.exit_time_ns
        for previous, current in zip(result.trades[:-1], result.trades[1:], strict=True)
    )


def test_missing_selected_label_does_not_fall_back_to_hindsight_pair() -> None:
    validation_end = -61 * ONE_MINUTE_NS
    frame = _predictions(split="test", rows=6)
    realized = _realized(len(frame.timestamps))
    realized[0, 0, 0] = np.nan
    policy = FrozenPolicy(
        enabled=True,
        candidate=_candidate(5),
        selected_on_model_id=frame.model_id,
        validation_start_ns=-62 * ONE_MINUTE_NS,
        validation_end_ns=validation_end,
        candidate_count=1,
        reason="test fixture",
    )

    result = backtest_fixed_horizon(frame, realized, policy)

    assert result.status == "NO_TRADE"
    assert not result.trades


def test_incomplete_panel_model_mismatch_and_wrong_cost_fail_closed() -> None:
    frame = _predictions(split="test", rows=6)
    validity = frame.data_valid.copy()
    validity[:, 9] = False
    frame = replace(frame, data_valid=validity)
    policy = FrozenPolicy(
        enabled=True,
        candidate=_candidate(5),
        selected_on_model_id=frame.model_id,
        validation_start_ns=-62 * ONE_MINUTE_NS,
        validation_end_ns=-61 * ONE_MINUTE_NS,
        candidate_count=1,
        reason="test fixture",
    )
    result = backtest_fixed_horizon(frame, _realized(6), policy)
    assert result.status == "NO_TRADE"

    mismatch = replace(policy, selected_on_model_id="another-model")
    assert backtest_fixed_horizon(frame, _realized(6), mismatch).status == "NO_TRADE"

    complete = replace(frame, data_valid=np.ones_like(frame.data_valid))
    with pytest.raises(ValueError, match="exactly 21 bps"):
        backtest_fixed_horizon(
            complete,
            _realized(6),
            policy,
            cost_bps_already_included=42.0,
        )


def test_monthly_and_symbol_concentration_are_reported() -> None:
    # Three five-minute trades: first exits in January, two exit in February.
    start = int(np.datetime64("2026-01-31T23:54:00", "ns").astype(np.int64))
    frame = _predictions(split="test", rows=16, start_ns=start)
    q10 = frame.q10_net_bps.copy()
    q10[5, 0, 0] = 0.5
    q10[5, 1, 0] = 3.0
    q10[10, 0, 0] = 0.5
    q10[10, 1, 0] = 3.0
    mean = frame.mean_net_bps.copy()
    p_positive = frame.p_positive.copy()
    p_thirty = frame.p_net_ge_30.copy()
    for row in (5, 10):
        mean[row, 1, 0] = 20.0
        p_positive[row, 1, 0] = 0.8
        p_thirty[row, 1, 0] = 0.2
    frame = replace(
        frame,
        q10_net_bps=q10,
        mean_net_bps=mean,
        p_positive=p_positive,
        p_net_ge_30=p_thirty,
    )
    policy = FrozenPolicy(
        enabled=True,
        candidate=_candidate(5),
        selected_on_model_id=frame.model_id,
        validation_start_ns=start - 62 * ONE_MINUTE_NS,
        validation_end_ns=start - 61 * ONE_MINUTE_NS,
        candidate_count=1,
        reason="test fixture",
    )

    result = backtest_fixed_horizon(frame, _realized(16), policy)

    assert [row.key for row in result.monthly] == ["2026-01", "2026-02"]
    assert result.maximum_month_trade_share == pytest.approx(2 / 3)
    assert result.maximum_symbol_trade_share == pytest.approx(2 / 3)
    assert {row.key for row in result.by_symbol} == {"PAIR0USDT", "PAIR1USDT"}
