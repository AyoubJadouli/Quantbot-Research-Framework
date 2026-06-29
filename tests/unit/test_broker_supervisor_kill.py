from __future__ import annotations
from datetime import datetime, timezone
from decimal import Decimal

from quantbot.domain.account import AccountState, AssetBalance
from quantbot.domain.orders import ApprovedPaperOrder, OrderIntent, OrderSide, OrderStatus, OrderType
from quantbot.execution.paper_broker import PaperBroker
from quantbot.risk.kill_switch import KillSwitch
from quantbot.supervisor.runner import SupervisorRunner
from quantbot.supervisor.summaries import sanitized_summary
import json


def _account() -> AccountState:
    acc = AccountState(quote_asset="USDT")
    acc.balances["USDT"] = AssetBalance("USDT", Decimal("1000"), Decimal("1000"))
    acc.balances["BTC"] = AssetBalance("BTC", Decimal("0"), Decimal("0"))
    return acc


def _approved(cid: str = "cid-broker") -> ApprovedPaperOrder:
    intent = OrderIntent("BTCUSDT", OrderSide.BUY, OrderType.LIMIT_MAKER, Decimal("0.001"), Decimal("50000"), Decimal("50"), cid, Decimal("100"), Decimal("40"), datetime.now(timezone.utc), "sig", {})
    return ApprovedPaperOrder(intent, datetime.now(timezone.utc), "risk", "comp", "kill", "exec", "trace")


def test_paper_broker_idempotency_and_unknown_reconciliation() -> None:
    acc = _account()
    broker = PaperBroker(acc, "BTC", fault_mode="unknown")
    order = _approved()
    assert broker.submit_paper_order(order) == OrderStatus.UNKNOWN
    assert broker.submit_paper_order(order) == OrderStatus.UNKNOWN
    assert acc.unknown_order_count == 1
    broker.reconcile()
    assert acc.unknown_order_count == 0


def test_kill_switch_blocks_without_duplicate_exit() -> None:
    acc = _account()
    acc.unknown_order_count = 1
    kill = KillSwitch()
    kill.trigger("operator_panic")
    decision = kill.evaluate(acc)
    assert not decision.approved
    assert decision.details["action"] == "MANUAL_REVIEW_REQUIRED"
    assert decision.details["blocks_new_entries"] is True


def test_supervisor_sanitizes_and_falls_back_on_disabled_provider() -> None:
    summary_text = sanitized_summary({"state": "READY", "secret": "abc", "api_key": "def", "nested": {"token": "ghi", "ok": 1}})
    summary = json.loads(summary_text)
    assert summary["secret"] == "REDACTED"
    assert summary["api_key"] == "REDACTED"
    assert summary["nested"]["token"] == "REDACTED"
    decision = SupervisorRunner("disabled").review(summary)
    assert decision.action == "NO_CHANGE"
