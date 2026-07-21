from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantbot.ml.local_minima_campaign import (
    PolicySpec,
    WindowSpec,
    build_causal_features,
    build_targets,
    make_symbol_samples,
    split_refs,
)


def _candles(rows: int = 120) -> pd.DataFrame:
    timestamp = pd.date_range("2026-01-01", periods=rows, freq="5min", tz="UTC")
    close = 100.0 + np.sin(np.arange(rows) / 7.0) + np.arange(rows) * 0.001
    open_ = close - 0.02
    high = np.maximum(open_, close) + 0.10
    low = np.minimum(open_, close) - 0.10
    return pd.DataFrame(
        {
            "timestamp": timestamp,
            "symbol": "BTCUSDT",
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": 1000.0 + np.arange(rows),
            "quote_volume": (1000.0 + np.arange(rows)) * close,
            "trade_count": 100 + np.arange(rows) % 20,
            "taker_base": (1000.0 + np.arange(rows)) * 0.52,
            "taker_quote": (1000.0 + np.arange(rows)) * close * 0.52,
        }
    )


def test_maximum_features_are_causal_and_have_directional_candidate() -> None:
    rising = _candles()
    rising.loc[:, "close"] = np.linspace(100.0, 120.0, len(rising))
    rising.loc[:, "open"] = rising["close"] - 0.02
    rising.loc[:, "high"] = rising["close"] + 0.10
    rising.loc[:, "low"] = rising["open"] - 0.10
    changed = rising.copy()
    changed.loc[80:, ["open", "high", "low", "close"]] *= 5.0
    first, first_tabular, first_candidate = build_causal_features(
        rising, extremum="maximum"
    )
    second, second_tabular, _ = build_causal_features(changed, extremum="maximum")
    np.testing.assert_allclose(first[:80], second[:80], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(first_tabular[:80], second_tabular[:80], rtol=0.0, atol=0.0)
    assert bool(first_candidate[-1])


def test_centered_maximum_label_and_adverse_reentry_is_stop_first() -> None:
    frame = _candles(30)
    frame.loc[:, ["open", "high", "low", "close"]] = 100.0
    frame.loc[10, "high"] = 110.0
    frame.loc[11, "open"] = 100.0
    frame.loc[11, "low"] = 98.0
    frame.loc[11, "high"] = 102.0
    labels, gross, net, exit_rows, reasons = build_targets(
        frame,
        WindowSpec(bars=2, rebound_bps=40.0),
        PolicySpec(take_profit_bps=60.0, stop_loss_bps=50.0, round_trip_cost_bps=31.0),
        extremum="maximum",
    )
    expected_gross = (100.0 / 100.5 - 1.0) * 10_000.0
    assert bool(labels[10])
    assert gross[10] == pytest.approx(expected_gross)
    assert net[10] == pytest.approx(expected_gross - 31.0)
    assert exit_rows[10] == 11
    assert reasons[10] == "stop"


def test_maximum_target_reentry_advantage_uses_spot_cash_cycle_not_short_pnl() -> None:
    frame = _candles(30)
    frame.loc[:, ["open", "high", "low", "close"]] = 100.0
    frame.loc[10, "high"] = 110.0
    frame.loc[11, "open"] = 100.0
    frame.loc[11, "high"] = 100.1
    frame.loc[11, "low"] = 99.0
    _, gross, net, exit_rows, reasons = build_targets(
        frame,
        WindowSpec(bars=2, rebound_bps=40.0),
        PolicySpec(take_profit_bps=60.0, stop_loss_bps=50.0, round_trip_cost_bps=31.0),
        extremum="maximum",
    )
    reentry = 100.0 * (1.0 - 60.0 / 10_000.0)
    expected_gross = (100.0 / reentry - 1.0) * 10_000.0
    assert gross[10] == pytest.approx(expected_gross)
    assert net[10] == pytest.approx(expected_gross - 31.0)
    assert exit_rows[10] == 11
    assert reasons[10] == "target"


def test_maximum_split_purges_cash_cycle_crossing_boundary() -> None:
    frame = _candles(100)
    samples = [
        make_symbol_samples(
            "BTCUSDT",
            frame,
            WindowSpec(bars=6, rebound_bps=0.0),
            PolicySpec(),
            extremum="maximum",
        )
    ]
    end = frame.loc[80, "timestamp"]
    refs = split_refs(
        samples,
        start=frame.loc[50, "timestamp"],
        end=end,
        lookback=12,
    )
    assert len(refs) > 0
    assert all(
        samples[0].timestamps[samples[0].exit_rows[row]] < end.to_datetime64()
        for row in refs.rows
    )
