from __future__ import annotations

from decimal import Decimal

import pandas as pd

from quantbot.domain.signals import SignalSide
from quantbot.strategy.orderbook_stability import OrderBookStabilityConfig, OrderBookStabilityStrategy


def _row(**overrides: object) -> pd.Series:
    payload: dict[str, object] = {
        "timestamp": "2026-06-30T00:00:00+00:00",
        "symbol": "SOLUSDT",
        "bid_price": "99.95",
        "ask_price": "100.05",
        "bid_qty": "100",
        "ask_qty": "100",
        "top_bid_qty": "100",
        "top_ask_qty": "100",
        "relative_spread_bps": "10",
        "depth_imbalance": "0.0",
        "microprice": "100",
        "order_flow_imbalance": "0.0",
        "_lob_model_ready": True,
        "_lob_stability_probability": "0.72",
        "_lob_exit_probability": "0.68",
        "_lob_pair_score": "0.70",
        "_lob_expected_range_bps": "55",
        "_lob_stable_price": "100",
        "stale_flag": False,
        "gap_flag": False,
    }
    payload.update(overrides)
    return pd.Series(payload)


def test_orderbook_stability_strategy_fails_closed_without_ready_model() -> None:
    strategy = OrderBookStabilityStrategy(OrderBookStabilityConfig(), "SOLUSDT")
    signal = strategy.propose(_row(_lob_model_ready=False), has_position=False)
    assert signal.side == SignalSide.HOLD
    assert signal.abstain
    assert "model_not_ready" in signal.abstention_reasons


def test_orderbook_stability_strategy_proposes_entry_then_target_exit() -> None:
    strategy = OrderBookStabilityStrategy(OrderBookStabilityConfig(), "SOLUSDT")
    entry = strategy.propose(_row(), has_position=False)
    assert entry.side == SignalSide.BUY
    assert "limit_buy_offset_bps=20" in entry.reason
    assert "limit_buy_price=99.800" in entry.reason

    waiting = strategy.propose(
        _row(timestamp="2026-06-30T01:00:00+00:00", bid_price="100.00", ask_price="100.10"),
        has_position=True,
    )
    assert waiting.side == SignalSide.HOLD
    assert not waiting.abstain

    exit_signal = strategy.propose(
        _row(timestamp="2026-06-30T02:00:00+00:00", bid_price="100.20", ask_price="100.22"),
        has_position=True,
    )
    assert exit_signal.side == SignalSide.SELL
    assert exit_signal.strength_bps == Decimal("40")
    assert "take_profit_bps=40" in exit_signal.reason


def test_orderbook_stability_selects_best_eligible_pair_from_top_ten() -> None:
    strategy = OrderBookStabilityStrategy(OrderBookStabilityConfig(), "SOLUSDT")
    rows = []
    for idx in range(10):
        rows.append(
            _row(
                symbol=f"PAIR{idx}USDT",
                _lob_stability_probability=str(Decimal("0.66") + Decimal(idx) / Decimal("100")),
                _lob_exit_probability="0.70",
                _lob_pair_score=str(Decimal("0.56") + Decimal(idx) / Decimal("100")),
                _lob_expected_range_bps=str(50 + idx),
            ).to_dict()
        )
    rows[9]["relative_spread_bps"] = "999"
    selected = strategy.select_pair(pd.DataFrame(rows))
    assert selected is not None
    assert selected.symbol == "PAIR8USDT"
    assert selected.eligible
