from __future__ import annotations

import pandas as pd

from quantbot.domain.signals import SignalSide
from quantbot.strategy.chronos_edge import ChronosEdgeStrategy, ChronosEdgeStrategyConfig


def _row(**overrides: object) -> pd.Series:
    payload: dict[str, object] = {
        "timestamp": "2026-04-01T00:00:00+00:00",
        "symbol": "BTCUSDT",
        "open": 100.0,
        "high": 100.2,
        "low": 99.9,
        "close": 100.0,
        "_chronos_model_ready": True,
        "_chronos_viability_probability": 0.82,
        "_chronos_horizon_minutes": 30,
        "_chronos_tp_bps": 50,
        "_chronos_sl_bps": 30,
        "_chronos_future_max_bps": 65,
        "_chronos_expected_net_bps": 25,
        "stale_flag": False,
        "gap_flag": False,
    }
    payload.update(overrides)
    return pd.Series(payload)


def test_chronos_edge_fails_closed_without_ready_model() -> None:
    strategy = ChronosEdgeStrategy(ChronosEdgeStrategyConfig(), "BTCUSDT")
    signal = strategy.propose(_row(_chronos_model_ready=False), has_position=False)
    assert signal.side == SignalSide.HOLD
    assert signal.abstain
    assert "model_not_ready" in signal.abstention_reasons


def test_chronos_edge_uses_dynamic_barriers_and_stop_first() -> None:
    strategy = ChronosEdgeStrategy(ChronosEdgeStrategyConfig(), "BTCUSDT")
    entry = strategy.propose(_row(), has_position=False)
    assert entry.side == SignalSide.BUY
    assert entry.metadata["dynamic_horizon_minutes"] == 30

    exit_signal = strategy.propose(
        _row(
            timestamp="2026-04-01T00:05:00+00:00",
            position_entry_price=100.0,
            high=101.0,
            low=99.0,
        ),
        has_position=True,
    )
    assert exit_signal.side == SignalSide.SELL
    assert "dynamic_stop" in exit_signal.reason


def test_chronos_edge_exits_at_dynamic_time_limit() -> None:
    strategy = ChronosEdgeStrategy(ChronosEdgeStrategyConfig(), "BTCUSDT")
    assert strategy.propose(_row(), has_position=False).side == SignalSide.BUY
    exit_signal = strategy.propose(
        _row(
            timestamp="2026-04-01T00:30:00+00:00",
            position_entry_price=100.0,
            high=100.2,
            low=99.8,
        ),
        has_position=True,
    )
    assert exit_signal.side == SignalSide.SELL
    assert "dynamic_horizon_minutes=30" in exit_signal.reason
