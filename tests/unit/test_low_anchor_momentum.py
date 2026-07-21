from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from quantbot.research.low_anchor_momentum import (
    ADDITIONAL_STRESS_BPS,
    BASE_ROUND_TRIP_COST_BPS,
    BOOTSTRAP_CONFIDENCE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    COMMON_LATEST_RESOLUTION_OFFSET,
    FROZEN_PROFILES,
    ONE_MINUTE_NS,
    PROFILE_NAMES,
    CausalSignalInputs,
    LowAnchorConfig,
    MarketBars,
    daily_log_growth_bootstrap,
    prepare_causal_inputs,
    profile_by_name,
    run_all_profiles,
    run_profile,
    terminal_status,
)


def _raw(rows: int = 700, *, first_timestamp_ns: int = 0) -> dict[str, np.ndarray]:
    values = {
        "timestamps": first_timestamp_ns + np.arange(rows, dtype=np.int64) * ONE_MINUTE_NS,
        "opens": np.full((rows, 10), 100.0, dtype=np.float64),
        "highs": np.full((rows, 10), 100.0, dtype=np.float64),
        "lows": np.full((rows, 10), 100.0, dtype=np.float64),
        "closes": np.full((rows, 10), 100.0, dtype=np.float64),
    }
    return values


def _signal(raw: dict[str, np.ndarray], index: int, pair: int = 0) -> None:
    raw["closes"][index, pair] = 101.0
    raw["highs"][index, pair] = max(raw["highs"][index, pair], 101.0)


def _market(
    raw: dict[str, np.ndarray],
    *,
    decision_start_index: int = 119,
    decision_stop_index: int | None = None,
) -> MarketBars:
    stop = len(raw["timestamps"]) if decision_stop_index is None else decision_stop_index
    stop_ns = (
        int(raw["timestamps"][stop])
        if stop < len(raw["timestamps"])
        else int(raw["timestamps"][-1]) + ONE_MINUTE_NS
    )
    return MarketBars(
        timestamps_ns=raw["timestamps"],
        opens=raw["opens"],
        highs=raw["highs"],
        lows=raw["lows"],
        closes=raw["closes"],
        symbols=tuple(f"PAIR{index}" for index in range(10)),
        decision_start_ns=int(raw["timestamps"][decision_start_index]),
        decision_stop_ns=stop_ns,
    )


def test_frozen_config_and_exact_five_profile_definitions() -> None:
    assert tuple(profile.name for profile in FROZEN_PROFILES) == PROFILE_NAMES
    assert profile_by_name("above_low_fixed_3m").maximum_hold_minutes == 3
    assert profile_by_name("below_low_fixed_3h").entry_offset_bps == -20.0
    assert profile_by_name("above_low_trade_through_3h").entry_trade_through_bps == 1.0
    assert BOOTSTRAP_CONFIDENCE == 0.998
    assert BOOTSTRAP_RESAMPLES == 10_000
    assert BOOTSTRAP_SEED == 20_260_782
    with pytest.raises(ValueError, match="configuration is frozen"):
        LowAnchorConfig(signal_threshold_bps=49.0)
    with pytest.raises(ValueError, match="frozen definition"):
        replace(FROZEN_PROFILES[0], maximum_hold_minutes=179)


def test_market_fails_closed_on_timestamp_and_ohlc_corruption() -> None:
    raw = _raw()
    broken_time = {key: np.array(value, copy=True) for key, value in raw.items()}
    broken_time["timestamps"][300] += ONE_MINUTE_NS
    with pytest.raises(ValueError, match="contiguous one-minute"):
        _market(broken_time)

    broken_ohlc = {key: np.array(value, copy=True) for key, value in raw.items()}
    broken_ohlc["highs"][200, 0] = 99.0
    with pytest.raises(ValueError, match="OHLC high/low"):
        _market(broken_ohlc)

    nonfinite = {key: np.array(value, copy=True) for key, value in raw.items()}
    nonfinite["closes"][200, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        _market(nonfinite)


def test_causal_return_low_and_lowest_pair_tie_use_only_completed_history() -> None:
    raw = _raw()
    signal_index = 200
    raw["lows"][signal_index - 20, :2] = 97.0
    _signal(raw, signal_index, 0)
    _signal(raw, signal_index, 1)
    market = _market(raw)

    causal = prepare_causal_inputs(market)
    assert causal.trailing_2h_return_bps[signal_index, 0] == pytest.approx(100.0)
    assert causal.trailing_2h_return_bps[signal_index, 1] == pytest.approx(100.0)
    assert causal.trailing_1h_low[signal_index, 0] == 97.0
    result = run_profile(market, "primary_above_low_fixed_3h", causal_inputs=causal)
    assert result.attempts[0].pair_index == 0

    changed = {key: np.array(value, copy=True) for key, value in raw.items()}
    changed["closes"][signal_index + 1 :, :] *= 1.5
    changed["highs"][signal_index + 1 :, :] = np.maximum(
        changed["highs"][signal_index + 1 :, :],
        changed["closes"][signal_index + 1 :, :],
    )
    future_causal = prepare_causal_inputs(_market(changed))
    assert np.array_equal(
        future_causal.trailing_2h_return_bps[: signal_index + 1],
        causal.trailing_2h_return_bps[: signal_index + 1],
    )
    assert np.array_equal(
        future_causal.trailing_1h_low[: signal_index + 1],
        causal.trailing_1h_low[: signal_index + 1],
    )


def test_primary_touch_entry_fixed_open_target_and_fee_once() -> None:
    raw = _raw()
    t = 200
    _signal(raw, t)
    raw["lows"][t - 10, 0] = 99.0
    fill = t + 1
    raw["lows"][fill, 0] = 99.1
    exit_index = fill + 1
    raw["opens"][exit_index, 0] = 101.0
    raw["highs"][exit_index, 0] = 101.0
    raw["lows"][exit_index, 0] = 100.0
    market = _market(raw)

    result = run_profile(market, "primary_above_low_fixed_3h")
    attempt = result.attempts[0]
    trade = result.trades[0]

    assert attempt.fill_kind == "limit_touch"
    assert attempt.fill_index == fill
    assert trade.exit_index == exit_index
    assert trade.exit_reason == "fixed_target_open"
    assert trade.exit_price == pytest.approx(trade.target_price)
    assert trade.exit_price < raw["opens"][exit_index, 0]
    assert trade.exit_effective_time_ns == trade.exit_bar_open_time_ns
    assert trade.gross_return_bps == pytest.approx(40.0)
    assert trade.net_return_bps == pytest.approx(40.0 - BASE_ROUND_TRIP_COST_BPS)
    assert trade.stressed_net_return_bps == pytest.approx(
        40.0 - BASE_ROUND_TRIP_COST_BPS - ADDITIONAL_STRESS_BPS
    )
    assert trade.exit_index > trade.entry_index


def test_entry_open_cross_uses_open_and_pending_window_includes_bar_thirty() -> None:
    raw = _raw(rows=800)
    t = 200
    _signal(raw, t)
    raw["lows"][t - 10, 0] = 90.0
    thirtieth = t + 30
    raw["opens"][thirtieth, 0] = 89.0
    raw["highs"][thirtieth, 0] = 100.0
    raw["lows"][thirtieth, 0] = 89.0
    raw["closes"][thirtieth, 0] = 100.0

    result = run_profile(_market(raw), "primary_above_low_fixed_3h")

    assert result.attempts[0].fill_index == thirtieth
    assert result.attempts[0].fill_kind == "open_cross"
    assert result.attempts[0].fill_price == 89.0

    after_expiry = _raw(rows=800)
    _signal(after_expiry, t)
    after_expiry["lows"][t - 10, 0] = 90.0
    after_expiry["opens"][t + 31, 0] = 89.0
    after_expiry["highs"][t + 31, 0] = 100.0
    after_expiry["lows"][t + 31, 0] = 89.0
    after_expiry["closes"][t + 31, 0] = 100.0

    expired = run_profile(_market(after_expiry), "primary_above_low_fixed_3h")
    assert expired.attempts[0].status == "expired"
    assert expired.attempts[0].fill_index is None


def test_intrabar_target_touch_uses_close_of_bar_event_timestamp() -> None:
    raw = _raw()
    t = 200
    _signal(raw, t)
    fill = t + 1
    exit_index = fill + 1
    target = 100.0 * 1.004
    raw["highs"][exit_index, 0] = target
    market = _market(raw)

    trade = run_profile(market, "primary_above_low_fixed_3h").trades[0]

    assert trade.entry_price == 100.0
    assert trade.exit_reason == "fixed_target_touch"
    assert trade.exit_price == pytest.approx(target)
    assert trade.exit_effective_time_ns == trade.exit_bar_open_time_ns + ONE_MINUTE_NS


def test_trade_through_requires_one_basis_point_beyond_touch() -> None:
    raw = _raw()
    t = 200
    _signal(raw, t)
    raw["lows"][t - 10, 0] = 99.0
    limit = 99.0 * 1.002
    raw["lows"][t + 1, 0] = limit
    market = _market(raw)

    primary = run_profile(market, "primary_above_low_fixed_3h")
    conservative = run_profile(market, "above_low_trade_through_3h")

    assert primary.attempts[0].status == "filled"
    assert primary.attempts[0].fill_kind == "limit_touch"
    assert conservative.attempts[0].status == "expired"
    assert conservative.attempts[0].active_start_index == t + 1
    assert conservative.attempts[0].expiry_index == t + 30
    assert conservative.attempts[0].expiry_index - t == 30
    assert conservative.base_performance.trades == 0
    assert conservative.base_performance.sum_return_bps == 0.0


def test_exit_trade_through_requires_high_beyond_target_touch() -> None:
    raw = _raw(rows=800)
    t = 200
    _signal(raw, t)
    fill = t + 1
    target = 100.0 * 1.004
    raw["highs"][fill + 1, 0] = target
    market = _market(raw)

    primary = run_profile(market, "primary_above_low_fixed_3h").trades[0]
    conservative = run_profile(market, "above_low_trade_through_3h").trades[0]

    assert primary.exit_index == fill + 1
    assert primary.exit_reason == "fixed_target_touch"
    assert conservative.exit_index == fill + 179
    assert conservative.exit_reason == "timeout_180m"


def test_expiry_and_exit_bars_may_signal_again_on_same_completed_close() -> None:
    raw = _raw(rows=800)
    t = 200
    _signal(raw, t, 0)
    raw["lows"][t - 20, 0] = 90.0
    expiry = t + 30
    _signal(raw, expiry, 1)
    expired_result = run_profile(_market(raw), "primary_above_low_fixed_3h")
    assert [attempt.signal_index for attempt in expired_result.attempts[:2]] == [t, expiry]
    assert expired_result.attempts[0].status == "expired"

    exit_raw = _raw(rows=800)
    _signal(exit_raw, t, 0)
    fill = t + 1
    exit_index = fill + 1
    exit_raw["opens"][exit_index, 0] = 101.0
    exit_raw["highs"][exit_index, 0] = 101.0
    _signal(exit_raw, exit_index, 1)
    exit_result = run_profile(_market(exit_raw), "primary_above_low_fixed_3h")
    assert exit_result.trades[0].exit_index == exit_index
    assert exit_result.attempts[1].signal_index == exit_index


def test_timeout_rows_are_fill_plus_179_and_fill_plus_2() -> None:
    raw = _raw(rows=800)
    t = 200
    _signal(raw, t)
    market = _market(raw)

    three_hour = run_profile(market, "primary_above_low_fixed_3h").trades[0]
    three_minute = run_profile(market, "above_low_fixed_3m").trades[0]

    assert three_hour.exit_index == three_hour.entry_index + 179
    assert three_hour.holding_bars == 180
    assert three_hour.exit_reason == "timeout_180m"
    assert three_minute.exit_index == three_minute.entry_index + 2
    assert three_minute.holding_bars == 3
    assert three_minute.exit_reason == "timeout_3m"
    assert three_hour.exit_effective_time_ns == three_hour.exit_bar_open_time_ns + ONE_MINUTE_NS
    assert three_minute.exit_effective_time_ns == three_minute.exit_bar_open_time_ns + ONE_MINUTE_NS


def test_target_touch_on_timeout_bar_precedes_timeout_close() -> None:
    raw = _raw(rows=500)
    t = 200
    _signal(raw, t)
    fill = t + 1
    timeout = fill + 2
    raw["highs"][timeout, 0] = 100.4

    trade = run_profile(_market(raw), "above_low_fixed_3m").trades[0]

    assert trade.exit_index == timeout
    assert trade.exit_reason == "fixed_target_touch"
    assert trade.gross_return_bps == pytest.approx(40.0)


def test_fill_bar_close_arms_dynamic_stop_for_immediately_following_bar() -> None:
    raw = _raw(rows=500)
    t = 200
    _signal(raw, t)
    fill = t + 1
    raw["closes"][fill, 0] = 100.5
    raw["highs"][fill, 0] = 100.5
    following = fill + 1
    raw["opens"][following, 0] = 100.6
    raw["highs"][following, 0] = 100.7
    raw["lows"][following, 0] = 100.3
    raw["closes"][following, 0] = 100.6

    trade = run_profile(_market(raw), "above_low_dynamic_trail_3h").trades[0]

    assert trade.exit_index == following
    assert trade.exit_reason == "dynamic_trail_touch"
    assert trade.exit_price == pytest.approx(100.4)


def test_dynamic_trail_arms_on_fill_close_updates_for_next_bar_and_honors_gap() -> None:
    raw = _raw()
    t = 200
    _signal(raw, t)
    fill = t + 1
    raw["closes"][fill, 0] = 100.5
    raw["highs"][fill, 0] = 100.5
    first_after = fill + 1
    raw["opens"][first_after, 0] = 100.6
    raw["highs"][first_after, 0] = 101.0
    raw["lows"][first_after, 0] = 100.5
    raw["closes"][first_after, 0] = 101.0
    gap = fill + 2
    raw["opens"][gap, 0] = 100.5
    raw["highs"][gap, 0] = 100.6
    raw["lows"][gap, 0] = 100.4
    raw["closes"][gap, 0] = 100.5
    market = _market(raw)

    trade = run_profile(market, "above_low_dynamic_trail_3h").trades[0]

    assert trade.entry_index == fill
    assert trade.exit_index == gap
    assert trade.exit_reason == "dynamic_trail_gap"
    assert trade.final_trailing_stop == pytest.approx(101.0 * 0.998)
    assert trade.exit_price == raw["opens"][gap, 0]
    assert trade.exit_effective_time_ns == trade.exit_bar_open_time_ns


def test_common_end_cutoff_is_t_plus_209_strictly_before_stop() -> None:
    raw = _raw(rows=500)
    stop = 500
    last_allowed = stop - COMMON_LATEST_RESOLUTION_OFFSET - 1
    _signal(raw, last_allowed)
    allowed = run_profile(_market(raw), "above_low_fixed_3m")
    assert allowed.attempts[0].signal_index == last_allowed

    blocked_raw = _raw(rows=500)
    first_blocked = stop - COMMON_LATEST_RESOLUTION_OFFSET
    _signal(blocked_raw, first_blocked)
    blocked = run_profile(_market(blocked_raw), "above_low_fixed_3m")
    assert blocked.attempt_count == 0
    assert blocked.tail_cutoff_index == first_blocked


def test_exit_month_attribution_and_daily_log_bootstrap_include_zero_exit_day() -> None:
    signal_time = int(np.datetime64("2025-01-31T23:59:00", "ns").astype(np.int64))
    first = signal_time - 119 * ONE_MINUTE_NS
    raw = _raw(rows=500, first_timestamp_ns=first)
    t = 119
    _signal(raw, t)
    fill = t + 1
    exit_index = fill + 1
    raw["opens"][exit_index, 0] = 101.0
    raw["highs"][exit_index, 0] = 101.0
    market = _market(raw, decision_start_index=t)

    result = run_profile(market, "primary_above_low_fixed_3h")
    trade = result.trades[0]
    months = {row.period_id: row for row in result.monthly_performance}

    assert str(np.datetime64(trade.exit_bar_open_time_ns, "ns"))[:10] == "2025-02-01"
    assert months["2025-01"].trades == 0
    assert months["2025-02"].trades == 1
    evidence = daily_log_growth_bootstrap(market, (trade,))
    repeated = daily_log_growth_bootstrap(market, (trade,))
    expected_log = np.log1p(trade.stressed_net_return_bps / 10_000.0)
    assert evidence.calendar_days == 2
    assert evidence.active_exit_days == 1
    assert evidence.observed_mean_daily_log_growth == pytest.approx(expected_log / 2.0)
    assert repeated == evidence


def test_all_profiles_keep_no_trade_authority_and_terminal_fails_closed() -> None:
    raw = _raw(rows=500)
    _signal(raw, 200)
    results = run_all_profiles(_market(raw))

    assert tuple(result.profile.name for result in results) == PROFILE_NAMES
    assert all(result.research_only for result in results)
    assert all(not result.trade_authorized for result in results)
    assert all(result.operational_action == "NO_TRADE" for result in results)
    assert terminal_status(results) == "NO_SUPPORTED_LOW_ANCHOR_MOMENTUM_PROFILE"


def test_strict_threshold_and_supplied_causal_shape_fail_closed() -> None:
    raw = _raw(rows=500)
    market = _market(raw)
    causal = prepare_causal_inputs(market)
    returns = np.array(causal.trailing_2h_return_bps, copy=True)
    returns[200, 0] = 50.0
    strict = CausalSignalInputs(returns, causal.trailing_1h_low)
    result = run_profile(market, "above_low_fixed_3m", causal_inputs=strict)
    assert result.attempt_count == 0

    with pytest.raises(ValueError, match="do not align"):
        run_profile(
            market,
            "above_low_fixed_3m",
            causal_inputs=CausalSignalInputs(
                np.zeros((499, 10), dtype=np.float64),
                np.ones((499, 10), dtype=np.float64),
            ),
        )
