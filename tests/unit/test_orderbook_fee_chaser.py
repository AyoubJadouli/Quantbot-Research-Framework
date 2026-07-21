from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from scripts.simulate_orderbook_fee_chaser_live import (
    FeeChaserState,
    PendingPaperBuy,
    _buy_limit_price,
    _fill_pending_buy,
    _load_chaser_config,
    _minimum_sell_price,
    _net_bps,
    _net_liquidation_value,
    _update_pending_buy,
    _update_position,
)
from scripts.simulate_orderbook_stability_live import BookSnapshot

CONFIG_PATH = Path("config/orderbook-fee-chaser-sim.example.yaml")


def _snapshot(
    *,
    timestamp: datetime,
    bid: str,
    ask: str,
    symbol: str = "BTCUSDT",
) -> BookSnapshot:
    return BookSnapshot(
        symbol=symbol,
        timestamp=timestamp,
        bid_price=Decimal(bid),
        bid_qty=Decimal("2"),
        ask_price=Decimal(ask),
        ask_qty=Decimal("2"),
        bid_depth_qty=Decimal("10"),
        ask_depth_qty=Decimal("10"),
        bid_depth_notional=Decimal("10000"),
        ask_depth_notional=Decimal("10000"),
        update_id=1,
    )


def _eligible_frame(timestamp: datetime) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "timestamp": timestamp.isoformat(),
                "symbol": "BTCUSDT",
                "bid_price": "99.9",
                "ask_price": "100.0",
                "bid_qty": "2",
                "ask_qty": "2",
                "top_bid_qty": "2",
                "top_ask_qty": "2",
                "relative_spread_bps": "10",
                "depth_imbalance": "0",
                "microprice": "99.95",
                "order_flow_imbalance": "0",
                "stale_flag": False,
                "gap_flag": False,
                "_lob_model_ready": True,
                "_lob_stability_probability": "0.90",
                "_lob_exit_probability": "0.90",
                "_lob_pair_score": "0.90",
                "_lob_expected_range_bps": "60",
                "_lob_stable_price": "99.95",
            }
        ]
    )


def test_buy_limit_uses_total_fees_plus_ten_bps() -> None:
    config = _load_chaser_config(CONFIG_PATH).chaser

    limit = _buy_limit_price(Decimal("100"), Decimal("99.9"), config)

    assert config.total_fee_bps == Decimal("20")
    assert config.buy_discount_bps == Decimal("30")
    assert limit == Decimal("99.700")


def test_minimum_sell_price_leaves_ten_net_bps_after_both_fees() -> None:
    config = _load_chaser_config(CONFIG_PATH).chaser
    cash = Decimal("100")
    entry_fee = cash * Decimal("0.001")
    qty = (cash - entry_fee) / Decimal("100")

    target = _minimum_sell_price(cash, qty, config)
    exit_cash = qty * target * Decimal("0.999")

    assert _net_bps(cash, exit_cash) == pytest.approx(Decimal("10"))


def test_standing_buy_fills_before_dynamic_cancel_replace() -> None:
    config = _load_chaser_config(CONFIG_PATH)
    now = datetime(2026, 7, 2, tzinfo=UTC)
    state = FeeChaserState(Decimal("100"), Decimal("100"))
    state.pending_buy = PendingPaperBuy(
        symbol="BTCUSDT",
        created_at=now - timedelta(seconds=30),
        last_repriced_at=now - timedelta(seconds=30),
        expires_at=now + timedelta(minutes=30),
        reference_price=Decimal("100.3"),
        limit_price=Decimal("100"),
        candidate_score=Decimal("0.7"),
    )
    snapshot = _snapshot(timestamp=now, bid="99.9", ask="100")

    _update_pending_buy(
        state,
        _eligible_frame(now),
        {"BTCUSDT": snapshot},
        config,
    )

    assert state.pending_buy is None
    assert state.position is not None
    assert state.cancelled_buys == 0
    assert state.position.entry_fee_usdt == Decimal("0.100")


def test_trailing_sell_arms_then_exits_after_peak_giveback() -> None:
    config = _load_chaser_config(CONFIG_PATH)
    now = datetime(2026, 7, 2, tzinfo=UTC)
    state = FeeChaserState(Decimal("100"), Decimal("100"))
    state.pending_buy = PendingPaperBuy(
        symbol="BTCUSDT",
        created_at=now,
        last_repriced_at=now,
        expires_at=now + timedelta(minutes=30),
        reference_price=Decimal("100"),
        limit_price=Decimal("100"),
        candidate_score=Decimal("0.7"),
    )
    assert _fill_pending_buy(
        state,
        _snapshot(timestamp=now, bid="99.9", ask="100"),
        config,
    )
    assert state.position is not None
    high = Decimal("101")
    _update_position(
        state,
        {"BTCUSDT": _snapshot(timestamp=now + timedelta(seconds=10), bid=str(high), ask="101.01")},
        config,
    )
    assert state.position is not None
    assert state.position.trail_armed

    retreat = high * (Decimal("1") - Decimal("6") / Decimal("10000"))
    _update_position(
        state,
        {
            "BTCUSDT": _snapshot(
                timestamp=now + timedelta(seconds=20),
                bid=str(retreat),
                ask=str(retreat + Decimal("0.01")),
            )
        },
        config,
    )

    assert state.position is None
    assert state.closed_trades[-1]["reason"] == "trailing_peak_exit_at_bid"
    assert Decimal(state.closed_trades[-1]["net_bps"]) > Decimal("10")


def test_mark_to_market_includes_sell_fee() -> None:
    config = _load_chaser_config(CONFIG_PATH)
    now = datetime(2026, 7, 2, tzinfo=UTC)
    state = FeeChaserState(Decimal("100"), Decimal("100"))
    state.pending_buy = PendingPaperBuy(
        "BTCUSDT",
        now,
        now,
        now + timedelta(minutes=30),
        Decimal("100"),
        Decimal("100"),
        Decimal("0.7"),
    )
    _fill_pending_buy(
        state,
        _snapshot(timestamp=now, bid="99.9", ask="100"),
        config,
    )
    assert state.position is not None

    liquidation = _net_liquidation_value(state.position, Decimal("100"), config.chaser)

    assert liquidation == Decimal("99.800100")
    assert _net_bps(Decimal("100"), liquidation) == Decimal("-19.990000")
