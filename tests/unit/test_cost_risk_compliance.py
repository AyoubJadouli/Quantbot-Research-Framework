from __future__ import annotations
from datetime import datetime, timezone, date
from decimal import Decimal
from pathlib import Path

from quantbot.config.loader import load_config
from quantbot.config.schema import RiskConfig, ShariaConfig
from quantbot.domain.account import AccountState, AssetBalance
from quantbot.domain.orders import OrderIntent, OrderSide, OrderType
from quantbot.execution.cost_model import ConservativeCostModel
from quantbot.risk.limits import RuntimeRiskState
from quantbot.risk.manager import RiskManager
from quantbot.compliance.policy import ShariaPolicyEngine


def _intent(side: OrderSide = OrderSide.BUY, notional: Decimal = Decimal("25"), qty: Decimal = Decimal("0.001"), meta: dict[str, object] | None = None) -> OrderIntent:
    return OrderIntent(
        symbol="BTCUSDT",
        side=side,
        order_type=OrderType.LIMIT_MAKER,
        quantity=qty,
        limit_price=Decimal("50000"),
        quote_notional=notional,
        client_order_id="cid-1",
        expected_gross_edge_bps=Decimal("80"),
        expected_net_edge_bps=Decimal("20"),
        created_at=datetime.now(timezone.utc),
        signal_id="sig",
        metadata=meta or {"spot_only": True},
    )


def _account() -> AccountState:
    acc = AccountState(quote_asset="USDT")
    acc.balances["USDT"] = AssetBalance("USDT", Decimal("1000"), Decimal("1000"))
    acc.balances["BTC"] = AssetBalance("BTC", Decimal("0.0005"), Decimal("0.0005"))
    return acc


def test_cost_model_enforces_two_sided_fee_floor_despite_discount() -> None:
    cfg = load_config("config/research.example.yaml").cost.model_copy(update={"maker_fee_bps": Decimal("0"), "taker_fee_bps": Decimal("0"), "fee_floor_bps": Decimal("10"), "use_discount": True})
    costs = ConservativeCostModel(cfg).estimate(_intent(), Decimal("5"))
    assert costs.maker_fee_bps == Decimal("10")
    assert costs.taker_fee_bps == Decimal("10")
    assert costs.total_bps >= Decimal("20")


def test_risk_default_deny_and_inventory_gate() -> None:
    manager = RiskManager(RiskConfig(min_expected_net_edge_bps=Decimal("1")))
    acc = _account()
    deny = manager.evaluate(None, acc, "BTC", net_edge_bps=Decimal("0"), spread_bps=Decimal("1"), realized_vol_bps=Decimal("1"), stale=False, runtime=RuntimeRiskState())
    assert not deny.approved
    sell_too_much = manager.evaluate(_intent(side=OrderSide.SELL, qty=Decimal("1")), acc, "BTC", net_edge_bps=Decimal("50"), spread_bps=Decimal("1"), realized_vol_bps=Decimal("1"), stale=False, runtime=RuntimeRiskState())
    assert not sell_too_much.approved
    assert "sell_exceeds_reconciled_available_inventory" in sell_too_much.reason


def test_risk_blocks_stale_banned_and_unknown_state() -> None:
    manager = RiskManager(RiskConfig(min_expected_net_edge_bps=Decimal("1")))
    acc = _account()
    acc.unknown_order_count = 1
    decision = manager.evaluate(_intent(meta={"behavior": "martingale"}), acc, "BTC", net_edge_bps=Decimal("50"), spread_bps=Decimal("1"), realized_vol_bps=Decimal("1"), stale=True, runtime=RuntimeRiskState())
    assert not decision.approved
    assert "banned_behavior:martingale" in decision.reason
    assert "stale_market_data" in decision.reason
    assert "unknown_or_unreconciled_execution_state" in decision.reason


def test_sharia_strict_and_research_modes_fail_closed() -> None:
    acc = _account()
    strict = ShariaPolicyEngine(ShariaConfig(policy_mode="strict_block_all_crypto", screening_file=Path("config/asset-screening.example.yaml")), today=date(2026, 1, 1))
    research = ShariaPolicyEngine(ShariaConfig(policy_mode="research_only_no_orders", screening_file=Path("config/asset-screening.example.yaml")), today=date(2026, 1, 1))
    assert not strict.evaluate(_intent(), acc, "BTC").approved
    assert not research.evaluate(_intent(), acc, "BTC").approved


def test_sharia_conditional_expired_and_missing_screening_fail_closed(tmp_path: Path) -> None:
    screening = tmp_path / "screen.yaml"
    screening.write_text(
        "version: 1\nsource_authority: test\nscreening_date: '2025-01-01'\nreview_expiry: '2025-01-31'\nassets:\n  BTC:\n    status: allowed_research\n    stablecoin_status: not_stablecoin\n    authority: test\n    reason: example\n    evidence_reference: none\n    prohibited_activity_flags: []\n",
        encoding="utf-8",
    )
    acc = _account()
    engine = ShariaPolicyEngine(ShariaConfig(policy_mode="conditional_allowlist", screening_file=screening), today=date(2026, 1, 1))
    decision = engine.evaluate(_intent(), acc, "BTC")
    assert not decision.approved
    assert "screening_expired" in decision.reason
    assert "missing_screening:USDT" in decision.reason
