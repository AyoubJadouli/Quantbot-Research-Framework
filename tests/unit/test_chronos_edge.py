from __future__ import annotations

import pandas as pd
import pytest

from quantbot.research.chronos_edge import (
    ChronosEdgeConfig,
    add_interval_oracle_labels,
    backtest_predictions,
    select_validation_threshold,
)


def _candles(highs: list[float], lows: list[float], closes: list[float]) -> pd.DataFrame:
    timestamps = pd.date_range("2026-01-01", periods=len(highs), freq="5min", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "symbol": "BTCUSDT",
            "open": [100.0] * len(highs),
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": [1.0] * len(highs),
            "quote_volume": [100.0] * len(highs),
        }
    )


def test_interval_oracle_finds_shortest_fee_aware_target() -> None:
    frame = _candles(
        [100.0, 100.1, 100.2, 100.41] + [100.41] * 49,
        [99.9] * 53,
        [100.0, 100.1, 100.2, 100.4] + [100.4] * 49,
    )
    labeled = add_interval_oracle_labels(frame, ChronosEdgeConfig())
    first = labeled.iloc[0]
    assert first["oracle_viable"] == 1
    assert first["oracle_horizon_minutes"] == 15
    assert first["oracle_tp_bps"] == 40
    assert first["oracle_net_bps"] == pytest.approx(20.0)


def test_interval_oracle_resolves_same_bar_collision_as_stop() -> None:
    frame = _candles(
        [100.0, 100.5] + [100.0] * 50,
        [100.0, 99.1] + [100.0] * 50,
        [100.0] * 52,
    )
    labeled = add_interval_oracle_labels(frame, ChronosEdgeConfig())
    assert labeled.iloc[0]["oracle_outcome"] == 2
    assert labeled.iloc[0]["oracle_viable"] == 0


def test_backtest_enters_next_open_and_applies_dynamic_target() -> None:
    frame = _candles(
        [100.0, 101.0, 101.5, 101.5, 101.5],
        [100.0, 100.8, 100.9, 100.9, 100.9],
        [100.0, 101.0, 101.2, 101.2, 101.2],
    )
    frame.loc[1, "open"] = 101.0
    predictions = pd.DataFrame(
        {
            "timestamp": [frame.iloc[0]["timestamp"]],
            "symbol": ["BTCUSDT"],
            "next_open": [101.0],
            "oracle_viable": [1],
            "oracle_net_bps": [20.0],
            "viability_probability": [0.9],
            "predicted_horizon_bars": [3],
            "predicted_horizon_minutes": [15],
            "predicted_tp_bps": [40],
            "predicted_sl_bps": [20],
            "predicted_future_max_bps": [50.0],
            "predicted_oracle_net_bps": [20.0],
        }
    )
    summary, trades = backtest_predictions(
        predictions,
        {"BTCUSDT": frame},
        threshold=0.8,
        config=ChronosEdgeConfig(),
    )
    assert summary["trades"] == 1
    assert trades.iloc[0]["entry_price"] == pytest.approx(101.0)
    assert trades.iloc[0]["reason"] == "dynamic_take_profit"
    assert trades.iloc[0]["net_bps"] == pytest.approx(20.0)


def test_validation_selection_fails_closed_when_every_active_policy_loses() -> None:
    frontier = pd.DataFrame(
        {
            "threshold": [0.6, 0.7, 1.0],
            "trades": [100, 20, 0],
            "total_return_bps": [-500.0, -50.0, 0.0],
            "average_net_bps": [-5.0, -2.5, 0.0],
            "max_drawdown_bps": [600.0, 70.0, 0.0],
        }
    )
    selected, diagnostic = select_validation_threshold(frontier)
    assert selected == 1.0
    assert diagnostic == 0.7


def test_backtest_ignores_predictions_below_threshold_before_grouping() -> None:
    frame = _candles(
        [100.0, 100.5, 100.5, 100.5],
        [100.0, 100.0, 100.0, 100.0],
        [100.0, 100.4, 100.4, 100.4],
    )
    predictions = pd.DataFrame(
        {
            "timestamp": [frame.iloc[0]["timestamp"]],
            "symbol": ["BTCUSDT"],
            "next_open": [100.0],
            "oracle_viable": [1],
            "oracle_net_bps": [20.0],
            "viability_probability": [0.49],
            "predicted_horizon_bars": [3],
            "predicted_horizon_minutes": [15],
            "predicted_tp_bps": [40],
            "predicted_sl_bps": [20],
            "predicted_future_max_bps": [50.0],
            "predicted_oracle_net_bps": [20.0],
        }
    )
    summary, trades = backtest_predictions(
        predictions, {"BTCUSDT": frame}, 0.5, ChronosEdgeConfig()
    )
    assert summary["trades"] == 0
    assert trades.empty
