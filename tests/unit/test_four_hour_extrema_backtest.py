from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from quantbot.research.four_hour_extrema import (
    PAIR_COUNT,
    SYMBOLS,
    CausalExtremaFeatures,
    MinuteBars,
    build_causal_features,
    build_extrema_targets,
)
from quantbot.research.four_hour_extrema_backtest import (
    BacktestThresholds,
    PaperPredictions,
    run_one_slot_backtest,
)


def _market() -> tuple[MinuteBars, CausalExtremaFeatures]:
    rows = 600
    timestamps = np.arange(rows, dtype=np.int64) * 60_000_000_000
    opens = np.full((rows, PAIR_COUNT), 100.0, dtype=np.float64)
    closes = np.full_like(opens, 100.0)
    highs = np.full_like(opens, 100.4)
    lows = np.full_like(opens, 99.6)
    anchor = 239
    lows[anchor, 0] = 97.0
    opens[anchor, 0] = 97.5
    closes[anchor, 0] = 97.6
    highs[anchor, 0] = 98.0
    opens[240, 0] = 97.6
    lows[240, 0] = 97.1
    closes[240, 0] = 97.7
    highs[240, 0] = 97.8
    highs[300, 0] = 103.0
    closes[300, 0] = 102.5
    opens[301, 0] = 102.0
    highs[301, 0] = 102.5
    closes[301, 0] = 102.0
    bars = MinuteBars(timestamps, SYMBOLS, opens, highs, lows, closes)
    return bars, build_causal_features(bars)


def _predictions(rows: int) -> PaperPredictions:
    entry = np.zeros((rows, PAIR_COUNT), dtype=np.float64)
    exit_probability = np.zeros_like(entry)
    q10 = np.full_like(entry, -100.0)
    entry[239, 0] = 0.9
    q10[239, 0] = 50.0
    exit_probability[300, 0] = 0.9
    return PaperPredictions(entry, exit_probability, q10)


def test_one_slot_backtest_executes_next_open_and_reconciles_costs() -> None:
    bars, features = _market()
    result = run_one_slot_backtest(
        bars,
        features,
        _predictions(len(bars.timestamps_ns)),
        BacktestThresholds(0.8, 0.8, 30.0),
        decision_start_index=239,
        entry_anchor_stop_index=360,
        decision_stop_index=600,
    )

    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.signal_index == 239
    assert trade.entry_index == 240
    assert trade.exit_signal_index == 300
    assert trade.exit_index == 301
    assert trade.exit_reason == "model_post_high"
    expected_21 = (trade.exit_price / trade.entry_price) * (1.0 - 0.00105) ** 2 - 1.0
    assert result.scenarios[21.0].trade_net_bps[0] == pytest.approx(expected_21 * 10_000.0)
    targets = build_extrema_targets(bars, features)
    assert targets.net21_bps[trade.anchor_index, trade.pair_index, 0, 0] == pytest.approx(
        result.scenarios[21.0].trade_net_bps[0]
    )
    assert result.scenarios[31.0].summary.ending_equity < (
        result.scenarios[21.0].summary.ending_equity
    )
    assert result.scenarios[51.0].summary.ending_equity < (
        result.scenarios[31.0].summary.ending_equity
    )
    replay31 = result.scenarios[31.0]
    one_way31 = 15.5 / 10_000.0
    units31 = 100.0 * (1.0 - one_way31) / trade.entry_price
    expected_liquidation_mark = (
        units31 * bars.closes[trade.entry_index, trade.pair_index] * (1.0 - one_way31)
    )
    assert replay31.equity[trade.entry_index - result.decision_start_index] == pytest.approx(
        expected_liquidation_mark
    )


def test_entry_selection_prefers_q10_then_stable_pair_order() -> None:
    bars, features = _market()
    lows = bars.lows.copy()
    opens = bars.opens.copy()
    closes = bars.closes.copy()
    highs = bars.highs.copy()
    for pair in (1, 2):
        lows[239, pair] = 97.0
        opens[239, pair] = 97.5
        closes[239, pair] = 97.6
        highs[239, pair] = 98.0
        opens[240, pair] = 97.6
        lows[240, pair] = 97.1
        closes[240, pair] = 97.7
        highs[240, pair] = 97.8
    changed = replace(bars, opens=opens, highs=highs, lows=lows, closes=closes)
    changed_features = build_causal_features(changed)
    predictions = _predictions(len(changed.timestamps_ns))
    entry = predictions.entry_probability.copy()
    q10 = predictions.q10_net_bps.copy()
    entry[239, 0] = 0.8
    entry[239, 1] = 0.8
    entry[239, 2] = 0.99
    q10[239, 0] = 40.0
    q10[239, 1:3] = 60.0
    selected = PaperPredictions(entry, predictions.exit_probability, q10)

    result = run_one_slot_backtest(
        changed,
        changed_features,
        selected,
        BacktestThresholds(0.8, 1.0, 30.0),
        decision_start_index=239,
        entry_anchor_stop_index=360,
        decision_stop_index=600,
    )

    assert result.trades[0].pair_index == 1


def test_model_exit_does_not_require_a_second_range_gate() -> None:
    bars, features = _market()
    range_gate = np.array(features.range_gate, copy=True)
    range_gate[300, 0] = False
    changed_features = replace(features, range_gate=range_gate)
    result = run_one_slot_backtest(
        bars,
        changed_features,
        _predictions(len(bars.timestamps_ns)),
        BacktestThresholds(0.8, 0.8, 30.0),
        decision_start_index=239,
        entry_anchor_stop_index=360,
        decision_stop_index=600,
    )
    assert result.trades[0].exit_reason == "model_post_high"
    assert result.trades[0].exit_signal_index == 300


def test_completed_close_stop_and_event_timeout_use_next_open() -> None:
    bars, _ = _market()
    stop_closes = np.array(bars.closes, copy=True)
    stop_lows = np.array(bars.lows, copy=True)
    stop_opens = np.array(bars.opens, copy=True)
    stop_closes[240, 0] = 96.0
    stop_lows[240, 0] = 95.8
    stop_opens[241, 0] = 95.9
    stop_lows[241, 0] = 95.8
    stopped_bars = replace(bars, opens=stop_opens, lows=stop_lows, closes=stop_closes)
    stopped = run_one_slot_backtest(
        stopped_bars,
        build_causal_features(stopped_bars),
        _predictions(len(stopped_bars.timestamps_ns)),
        BacktestThresholds(0.8, 0.8, 30.0),
        decision_start_index=239,
        entry_anchor_stop_index=360,
        decision_stop_index=600,
    )
    assert stopped.trades[0].exit_reason == "completed_close_stop"
    assert stopped.trades[0].exit_signal_index == 240
    assert stopped.trades[0].exit_index == 241

    flat_opens = np.array(bars.opens, copy=True)
    flat_highs = np.array(bars.highs, copy=True)
    flat_lows = np.array(bars.lows, copy=True)
    flat_closes = np.array(bars.closes, copy=True)
    flat_opens[240:, 0] = 97.6
    flat_highs[240:, 0] = 97.7
    flat_lows[240:, 0] = 97.5
    flat_closes[240:, 0] = 97.6
    flat_bars = replace(
        bars,
        opens=flat_opens,
        highs=flat_highs,
        lows=flat_lows,
        closes=flat_closes,
    )
    no_exit = _predictions(len(flat_bars.timestamps_ns))
    no_exit_probability = np.zeros_like(no_exit.exit_probability)
    timed_out = run_one_slot_backtest(
        flat_bars,
        build_causal_features(flat_bars),
        replace(no_exit, exit_probability=no_exit_probability),
        BacktestThresholds(0.8, 0.8, 30.0),
        decision_start_index=239,
        entry_anchor_stop_index=360,
        decision_stop_index=600,
    )
    assert timed_out.trades[0].exit_reason == "event_timeout"
    assert timed_out.trades[0].exit_index == 479
    assert timed_out.trades[0].event_age_minutes == 240


def test_entry_embargo_rejects_a_boundary_that_cannot_finish_event() -> None:
    bars, features = _market()
    with pytest.raises(ValueError, match="240-minute event horizon"):
        run_one_slot_backtest(
            bars,
            features,
            _predictions(len(bars.timestamps_ns)),
            BacktestThresholds(0.8, 0.8, 30.0),
            decision_start_index=239,
            entry_anchor_stop_index=400,
            decision_stop_index=599,
        )


@pytest.mark.parametrize("cost", [float("nan"), float("inf"), -1.0, 20_000.0])
def test_cost_scenarios_fail_closed_on_invalid_values(cost: float) -> None:
    bars, features = _market()
    with pytest.raises(ValueError, match="cost scenarios"):
        run_one_slot_backtest(
            bars,
            features,
            _predictions(len(bars.timestamps_ns)),
            BacktestThresholds(0.8, 0.8, 30.0),
            decision_start_index=239,
            entry_anchor_stop_index=360,
            decision_stop_index=600,
            cost_scenarios_bps=(cost,),
        )
