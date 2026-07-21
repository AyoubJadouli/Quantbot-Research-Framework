from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal

import pandas as pd

from quantbot.application.services.approval import signal_to_intent
from quantbot.config.loader import load_config
from quantbot.domain.account import AccountState, AssetBalance
from quantbot.domain.orders import OrderSide
from quantbot.domain.signals import SignalProposal, SignalSide
from quantbot.execution.cost_model import ConservativeCostModel
from quantbot.risk.limits import RuntimeRiskState
from quantbot.risk.manager import RiskManager
from quantbot.strategy.aegis_flow import AegisFlowConfig, AegisFlowStrategy


def _row(**updates: object) -> pd.Series:
    values: dict[str, object] = {
        "timestamp": "2026-07-01T00:00:00+00:00",
        "symbol": "BTCUSDT",
        "bid_price": "100.00",
        "ask_price": "100.10",
        "tick_size": "0.01",
        "microprice": "100.05",
        "relative_spread_bps": "9.995",
        "depth_imbalance": "0.10",
        "stale_flag": False,
        "gap_flag": False,
        "_aegis_model_ready": True,
        "_aegis_p_entry_fill": "0.80",
        "_aegis_p_take_profit_first": "0.80",
        "_aegis_p_stop_first": "0.10",
        "_aegis_p_timeout": "0.10",
        "_aegis_expected_timeout_bps": "-10",
        "_aegis_mfe_q50_bps": "40",
        "_aegis_mae_q95_bps": "35",
        "_aegis_uncertainty": "0.02",
        "_aegis_take_profit_bps": "40",
        "_aegis_stop_loss_bps": "35",
    }
    values.update(updates)
    return pd.Series(values)


def test_aegis_entry_uses_valid_tick_priority_and_signal_metadata() -> None:
    strategy = AegisFlowStrategy(AegisFlowConfig(), "BTCUSDT")

    signal = strategy.propose(_row(), has_position=False)

    assert signal.side == SignalSide.BUY
    assert signal.metadata["order_style"] == "post_only"
    price = Decimal(str(signal.metadata["requested_limit_price"]))
    assert price % Decimal("0.01") == 0
    assert price < Decimal("100.10")
    assert int(signal.metadata["priority_ticks"]) >= 1
    assert strategy.last_decision is not None
    assert strategy.last_decision.expected_utility_bps > 0


def test_aegis_invalid_probability_distribution_fails_closed() -> None:
    strategy = AegisFlowStrategy(AegisFlowConfig(), "BTCUSDT")

    signal = strategy.propose(_row(_aegis_p_timeout="0.40"), has_position=False)

    assert signal.side == SignalSide.HOLD
    assert signal.abstain
    assert "outcome_probabilities_do_not_sum_to_one" in signal.abstention_reasons


def test_aegis_adaptive_stop_never_widens() -> None:
    strategy = AegisFlowStrategy(AegisFlowConfig(), "BTCUSDT")
    first = strategy.propose(
        _row(_aegis_entry_price="100", _aegis_stop_loss_bps="35"),
        has_position=True,
    )
    first_stop = strategy.last_decision.adaptive_stop_price if strategy.last_decision else None

    second = strategy.propose(
        _row(
            timestamp="2026-07-01T00:01:00+00:00",
            _aegis_entry_price="100",
            _aegis_stop_loss_bps="60",
        ),
        has_position=True,
    )
    second_stop = strategy.last_decision.adaptive_stop_price if strategy.last_decision else None

    assert first.side == SignalSide.HOLD
    assert second.side == SignalSide.HOLD
    assert first_stop == Decimal("99.6500")
    assert second_stop == first_stop


def test_aegis_emits_risk_reducing_sell_when_dynamic_stop_is_crossed() -> None:
    strategy = AegisFlowStrategy(AegisFlowConfig(), "BTCUSDT")
    strategy.propose(_row(_aegis_entry_price="100"), has_position=True)

    signal = strategy.propose(
        _row(
            timestamp="2026-07-01T00:01:00+00:00",
            bid_price="99.60",
            ask_price="99.61",
            microprice="99.605",
            relative_spread_bps="1.01",
            _aegis_entry_price="100",
        ),
        has_position=True,
    )

    assert signal.side == SignalSide.SELL
    assert signal.metadata["risk_reducing"] is True
    assert signal.metadata["exit_reason"] == "adaptive_stop"


def test_paper_approval_honors_requested_price_and_allows_protective_sell_edge() -> None:
    config = load_config("config/research.example.yaml")
    signal = SignalProposal(
        symbol=config.symbol,
        side=SignalSide.BUY,
        timestamp=datetime.now(UTC),
        strength_bps=Decimal("100"),
        confidence=Decimal("0.8"),
        reason="test",
        strategy_id="aegis-test",
        metadata={"requested_limit_price": "123.45", "order_style": "post_only"},
    )
    costs = ConservativeCostModel(config.cost).estimate(None, Decimal("1"))
    intent = signal_to_intent(signal, pd.Series({"close": "999"}), config, costs)
    assert intent is not None
    assert intent.limit_price == Decimal("123.45")
    assert intent.metadata["order_style"] == "post_only"

    malformed = replace(signal, metadata={"requested_limit_price": "not-a-price"})
    assert signal_to_intent(malformed, pd.Series({"close": "999"}), config, costs) is None

    account = AccountState(quote_asset="USDT")
    account.balances["USDT"] = AssetBalance("USDT", Decimal("1000"), Decimal("1000"))
    account.balances[config.base_asset] = AssetBalance(
        config.base_asset,
        Decimal("1"),
        Decimal("1"),
    )
    protective = intent.__class__(
        symbol=intent.symbol,
        side=OrderSide.SELL,
        order_type=intent.order_type,
        quantity=Decimal("0.1"),
        limit_price=intent.limit_price,
        quote_notional=Decimal("12.345"),
        client_order_id="protective-exit",
        expected_gross_edge_bps=Decimal("-30"),
        expected_net_edge_bps=Decimal("-50"),
        created_at=intent.created_at,
        signal_id=intent.signal_id,
        metadata={"spot_only": True, "risk_reducing": True},
    )
    decision = RiskManager(config.risk).evaluate(
        protective,
        account,
        config.base_asset,
        net_edge_bps=Decimal("-50"),
        spread_bps=Decimal("1"),
        realized_vol_bps=Decimal("1"),
        stale=False,
        runtime=RuntimeRiskState(),
    )
    assert decision.approved
    assert decision.details["risk_reducing_exit"] is True
