from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from quantbot.research.low_anchor_inverse import (
    ACTUAL_RETURN_THRESHOLD_BPS,
    INVERSE_RANKING_THRESHOLD_BPS,
    PROFILE_NAMES,
    InverseCausalInputs,
    InverseWeaknessConfig,
    prepare_inverse_causal_inputs,
    run_all_inverse_profiles,
    run_inverse_profile,
    terminal_status,
)
from quantbot.research.low_anchor_momentum import (
    ONE_MINUTE_NS,
    CausalSignalInputs,
    LowAnchorGateDecision,
    MarketBars,
    prepare_causal_inputs,
    run_profile,
)

PLAN0053_HASHES = {
    "src/quantbot/research/low_anchor_momentum.py": (
        "871d1e71dd7f4d3616a38467b41fe44af37ae6faa9938b58fcd83a68c6a5460a"
    ),
    "tests/unit/test_low_anchor_momentum.py": (
        "b97880b4f8c93ac88648534efcf40263cf868a50c10a098a3ad2ed1eeb30b70b"
    ),
    "scripts/backtest_low_anchor_momentum.py": (
        "5fd10f01b83fc4ab308fbb8ba7b19f2d7b15ee895239d6b6e471d3f49315a94c"
    ),
    "config/low-anchor-momentum.research.yaml": (
        "2a52dec2184720926a4e89803342c246a8768f1730eee657d67f6e03ad6826f0"
    ),
}


def _market(rows: int = 700, *, weakness_index: int = 200) -> MarketBars:
    timestamps = np.arange(rows, dtype=np.int64) * ONE_MINUTE_NS
    opens = np.full((rows, 10), 100.0, dtype=np.float64)
    highs = np.full_like(opens, 100.0)
    lows = np.full_like(opens, 100.0)
    closes = np.full_like(opens, 100.0)
    closes[weakness_index, :2] = 99.0
    lows[weakness_index, :2] = 99.0
    # The next bar trades through the selected pair's above-low limit.
    lows[weakness_index + 1, 0] = 99.1
    return MarketBars(
        timestamps_ns=timestamps,
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
        symbols=tuple(f"PAIR{index}" for index in range(10)),
        decision_start_ns=int(timestamps[119]),
        decision_stop_ns=int(timestamps[-1]) + ONE_MINUTE_NS,
    )


def _sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_plan0053_files_remain_byte_for_byte_frozen() -> None:
    assert {path: _sha256(path) for path in PLAN0053_HASHES} == PLAN0053_HASHES


def test_inverse_configuration_is_strict_long_only_and_no_trade() -> None:
    config = InverseWeaknessConfig()

    assert config.actual_return_threshold_bps == -50.0
    assert config.inverse_ranking_threshold_bps == 50.0
    assert config.long_only
    assert config.fully_funded_spot_only
    assert not config.borrowing_allowed
    assert not config.short_selling_allowed
    assert not config.derivatives_allowed
    assert not config.trade_authorized
    assert config.operational_action == "NO_TRADE"
    with pytest.raises(ValueError, match="frozen and spot-safe"):
        InverseWeaknessConfig(short_selling_allowed=True)


def test_prepared_inverse_scores_are_exact_negations_of_actual_returns() -> None:
    market = _market()
    actual = prepare_causal_inputs(market)

    inverse = prepare_inverse_causal_inputs(market)

    assert np.array_equal(
        inverse.actual_trailing_2h_return_bps,
        actual.trailing_2h_return_bps,
    )
    assert np.array_equal(
        inverse.inverse_ranking_bps,
        -actual.trailing_2h_return_bps,
    )
    assert np.array_equal(inverse.trailing_1h_low, actual.trailing_1h_low)
    assert not inverse.actual_trailing_2h_return_bps.flags.writeable
    assert not inverse.inverse_ranking_bps.flags.writeable


def test_strict_actual_below_minus_50_selects_minimum_and_lowest_pair_tie() -> None:
    market = _market()
    result = run_inverse_profile(market, "primary_above_low_fixed_3h")

    first = result.attempts[0]
    assert first.signal_index == 200
    assert first.pair_index == 0
    assert first.trailing_2h_return_bps == pytest.approx(-100.0)
    assert first.trailing_2h_return_bps < ACTUAL_RETURN_THRESHOLD_BPS

    prepared = prepare_inverse_causal_inputs(market)
    actual = np.zeros_like(prepared.actual_trailing_2h_return_bps)
    actual[200, 0] = ACTUAL_RETURN_THRESHOLD_BPS
    exact_threshold = InverseCausalInputs(
        actual_trailing_2h_return_bps=actual,
        inverse_ranking_bps=-actual,
        trailing_1h_low=prepared.trailing_1h_low,
    )
    blocked = run_inverse_profile(
        market,
        "above_low_fixed_3m",
        inverse_inputs=exact_threshold,
    )
    assert blocked.attempt_count == 0
    assert INVERSE_RANKING_THRESHOLD_BPS == 50.0


def test_wrapper_is_base_engine_equivalent_under_negated_scores() -> None:
    market = _market()
    inverse_inputs = prepare_inverse_causal_inputs(market)
    ranking_inputs = CausalSignalInputs(
        trailing_2h_return_bps=inverse_inputs.inverse_ranking_bps,
        trailing_1h_low=inverse_inputs.trailing_1h_low,
    )

    base = run_profile(
        market,
        "above_low_dynamic_trail_3h",
        causal_inputs=ranking_inputs,
    )
    inverse = run_inverse_profile(
        market,
        "above_low_dynamic_trail_3h",
        inverse_inputs=inverse_inputs,
    )

    assert inverse.trades == base.trades
    assert inverse.base_performance == base.base_performance
    assert inverse.stressed_performance == base.stressed_performance
    assert inverse.monthly_performance == base.monthly_performance
    assert inverse.block_performance == base.block_performance
    assert inverse.stressed_daily_bootstrap == base.stressed_daily_bootstrap
    assert inverse.gate == base.gate
    restored_ranking_attempts = tuple(
        replace(
            attempt,
            trailing_2h_return_bps=-attempt.trailing_2h_return_bps,
        )
        for attempt in inverse.attempts
    )
    assert replace(inverse, attempts=restored_ranking_attempts) == base


def test_inverse_inputs_fail_closed_on_shape_nonfinite_or_non_negated_ranking() -> None:
    market = _market()
    prepared = prepare_inverse_causal_inputs(market)
    changed = np.array(prepared.inverse_ranking_bps, copy=True)
    changed[200, 0] += 1.0
    with pytest.raises(ValueError, match="exact negation"):
        InverseCausalInputs(
            prepared.actual_trailing_2h_return_bps,
            changed,
            prepared.trailing_1h_low,
        )

    actual = np.array(prepared.actual_trailing_2h_return_bps, copy=True)
    actual[200, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        InverseCausalInputs(actual, -actual, prepared.trailing_1h_low)

    short = InverseCausalInputs(
        prepared.actual_trailing_2h_return_bps[:-1],
        prepared.inverse_ranking_bps[:-1],
        prepared.trailing_1h_low[:-1],
    )
    with pytest.raises(ValueError, match="do not align"):
        run_inverse_profile(market, "above_low_fixed_3m", inverse_inputs=short)


def test_all_inverse_profiles_preserve_order_actual_negative_attempts_and_safety() -> None:
    results = run_all_inverse_profiles(_market())

    assert tuple(result.profile.name for result in results) == PROFILE_NAMES
    assert all(
        attempt.trailing_2h_return_bps < ACTUAL_RETURN_THRESHOLD_BPS
        for result in results
        for attempt in result.attempts
    )
    assert all(result.research_only for result in results)
    assert all(not result.trade_authorized for result in results)
    assert all(result.operational_action == "NO_TRADE" for result in results)
    assert terminal_status(results) == "NO_SUPPORTED_INVERSE_WEAKNESS_PROFILE"


def test_inverse_terminal_status_is_distinct_and_still_no_trade() -> None:
    results = list(run_all_inverse_profiles(_market()))
    results[0] = replace(
        results[0],
        gate=LowAnchorGateDecision(passed=True, reasons=()),
    )

    assert terminal_status(results) == (
        "EXPLORATORY_INVERSE_WEAKNESS_SIGNAL_REQUIRES_PROSPECTIVE_CONFIRMATION"
    )
    assert all(not result.trade_authorized for result in results)
