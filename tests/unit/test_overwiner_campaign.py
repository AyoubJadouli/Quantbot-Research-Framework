from __future__ import annotations

from dataclasses import replace

import numpy as np

from quantbot.ml.overwiner import ONE_MINUTE_NS
from quantbot.ml.overwiner_campaign import (
    average_prediction_sets,
    fee_stress_metrics,
    freeze_stress_robust_policy,
    make_campaign_splits,
)
from quantbot.ml.overwiner_validation import (
    BacktestResult,
    BacktestTrade,
    CandidateEvaluation,
    FrozenPolicy,
    PolicyCandidate,
    ValidationSelection,
    binary_calibration_metrics,
)


def test_campaign_splits_purge_every_selection_boundary() -> None:
    start = np.datetime64("2025-04-01T00:00:00", "ns").astype(np.int64)
    end = np.datetime64("2026-07-01T00:00:00", "ns").astype(np.int64)
    timestamps = np.arange(start, end, ONE_MINUTE_NS, dtype=np.int64)
    mask = np.ones((len(timestamps), 10), dtype=bool)
    mask[-60:] = False

    splits = make_campaign_splits(timestamps, mask)

    assert splits.inner_train.rows > 0
    assert timestamps[splits.inner_train.stop - 1] == np.datetime64(
        "2025-11-30T22:59:00", "ns"
    ).astype(np.int64)
    assert timestamps[splits.inner_validation.stop - 1] == np.datetime64(
        "2025-12-31T22:59:00", "ns"
    ).astype(np.int64)
    assert timestamps[splits.policy_validation.stop - 1] == np.datetime64(
        "2026-01-31T22:59:00", "ns"
    ).astype(np.int64)
    assert timestamps[splits.locked_test.stop - 1] == np.datetime64(
        "2026-06-30T22:59:00", "ns"
    ).astype(np.int64)


def test_prediction_ensemble_preserves_order_and_probability_coherence() -> None:
    base = {
        "mean_net_bps": np.zeros((2, 10, 4), dtype=np.float32),
        "net_quantiles_bps": np.broadcast_to(
            np.arange(7, dtype=np.float32), (2, 10, 4, 7)
        ).copy(),
        "p_positive": np.full((2, 10, 4), 0.6, dtype=np.float32),
        "p_net_ge_30": np.full((2, 10, 4), 0.2, dtype=np.float32),
    }
    other = {name: values + 0.1 for name, values in base.items()}
    other["p_net_ge_30"] = np.full((2, 10, 4), 0.25, dtype=np.float32)

    averaged = average_prediction_sets([base, other])

    assert averaged["mean_net_bps"].shape == (2, 10, 4)
    assert np.all(np.diff(averaged["net_quantiles_bps"], axis=-1) >= 0.0)
    assert np.all(averaged["p_net_ge_30"] <= averaged["p_positive"])


def _result(net_bps: float) -> BacktestResult:
    trade = BacktestTrade(
        signal_index=0,
        signal_time_ns=0,
        entry_time_ns=ONE_MINUTE_NS,
        exit_time_ns=5 * ONE_MINUTE_NS,
        symbol_id=0,
        symbol="BTCUSDT",
        horizon_minutes=5,
        predicted_mean_net_bps=10.0,
        predicted_q10_net_bps=0.0,
        predicted_p_positive=0.7,
        predicted_p_net_ge_30=0.2,
        realized_net_bps=net_bps,
    )
    calibration = binary_calibration_metrics([net_bps > 0.0], [0.7])
    return BacktestResult(
        status="ACTIVE",
        reason="test",
        trades=(trade,),
        total_return_bps=net_bps,
        total_log_return=float(np.log1p(net_bps / 10_000.0)),
        sum_net_bps=net_bps,
        win_rate=float(net_bps > 0.0),
        maximum_drawdown_bps=max(0.0, -net_bps),
        exposure_fraction=0.1,
        positive_calibration=calibration,
        net_ge_30_calibration=calibration,
        monthly=(),
        by_symbol=(),
        maximum_month_trade_share=1.0,
        maximum_symbol_trade_share=1.0,
        considered_rows=1,
        invalid_or_abstained_rows=0,
    )


def test_fee_stress_can_force_frozen_policy_to_no_trade() -> None:
    candidate = PolicyCandidate(5, 0.0, 0.0, 0.5, 0.1)
    policy = FrozenPolicy(True, candidate, "model", 0, 10, 1, "selected")
    result = _result(4.0)
    selection = ValidationSelection(
        policy=policy,
        evaluations=(CandidateEvaluation(candidate, True, (), result),),
    )

    frozen = freeze_stress_robust_policy(selection, extra_round_trip_bps=5.0)

    assert not frozen.enabled
    assert fee_stress_metrics(result, 5.0)["sum_net_bps"] == -1.0
    assert replace(frozen, reason="same").candidate is None


def test_failed_validation_constraints_are_not_misreported_as_fee_stress() -> None:
    candidate = PolicyCandidate(5, 0.0, 0.0, 0.5, 0.1)
    policy = FrozenPolicy(False, None, "model", 0, 10, 1, "base rejection")
    selection = ValidationSelection(
        policy=policy,
        evaluations=(
            CandidateEvaluation(candidate, False, ("insufficient_trades",), _result(20.0)),
        ),
    )

    frozen = freeze_stress_robust_policy(selection, extra_round_trip_bps=5.0)

    assert not frozen.enabled
    assert frozen.reason == "NO_TRADE: no validation candidate passed all constraints"
