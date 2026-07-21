from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from uuid import uuid4

from quantbot.compliance.policy import ShariaPolicyEngine
from quantbot.config.schema import AppConfig
from quantbot.domain.account import AccountState
from quantbot.domain.decisions import ExecutionPolicyDecision
from quantbot.domain.money import quantize_down
from quantbot.domain.orders import ApprovedPaperOrder, OrderIntent, OrderSide, OrderType
from quantbot.domain.signals import SignalProposal, SignalSide
from quantbot.execution.cost_model import ConservativeCostModel, CostBreakdown
from quantbot.risk.kill_switch import KillSwitch
from quantbot.risk.limits import RuntimeRiskState
from quantbot.risk.manager import RiskManager


@dataclass(frozen=True)
class ApprovalResult:
    intent: OrderIntent | None
    costs: CostBreakdown
    approved_order: ApprovedPaperOrder | None
    decisions: list[object]


def signal_to_intent(signal: SignalProposal, row, config: AppConfig, costs: CostBreakdown) -> OrderIntent | None:
    if signal.abstain or signal.side == SignalSide.HOLD:
        return None
    requested_price = signal.metadata.get("requested_limit_price")
    try:
        price = Decimal(str(requested_price if requested_price is not None else row.get("close", 0)))
    except (InvalidOperation, TypeError, ValueError):
        return None
    if not price.is_finite() or price <= 0:
        return None
    if signal.side == SignalSide.BUY:
        notional = min(config.strategy.order_notional, config.risk.max_order_notional)
        qty = quantize_down(notional / price, Decimal("0.000001"))
        side = OrderSide.BUY
    else:
        qty = Decimal(str(row.get("position_qty", "0")))
        notional = quantize_down(qty * price, Decimal("0.01"))
        side = OrderSide.SELL
    if qty <= 0 or notional <= 0:
        return None
    gross = signal.strength_bps
    net = gross - costs.total_bps
    order_type = OrderType.LIMIT_MAKER if signal.side == SignalSide.BUY else OrderType.MARKETABLE_LIMIT
    return OrderIntent(
        symbol=signal.symbol,
        side=side,
        order_type=order_type,
        quantity=qty,
        limit_price=price,
        quote_notional=notional,
        client_order_id=f"qb-{uuid4().hex[:24]}",
        expected_gross_edge_bps=gross,
        expected_net_edge_bps=net,
        created_at=signal.timestamp,
        signal_id=signal.features_hash,
        metadata={**signal.metadata, "strategy_id": signal.strategy_id, "spot_only": True},
    )


class ApprovalService:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.cost_model = ConservativeCostModel(config.cost)
        self.risk = RiskManager(config.risk)
        self.compliance = ShariaPolicyEngine(config.sharia)
        self.kill_switch = KillSwitch()

    def approve(self, signal: SignalProposal, row, account: AccountState, runtime: RuntimeRiskState) -> ApprovalResult:
        spread = Decimal(str(row.get("relative_spread_bps", 9999)))
        pre_costs = self.cost_model.estimate(None, spread)
        intent = signal_to_intent(signal, row, self.config, pre_costs)
        costs = self.cost_model.estimate(intent, spread)
        # Rebuild intent with accurate net edge.
        if intent is not None:
            intent = OrderIntent(
                symbol=intent.symbol,
                side=intent.side,
                order_type=intent.order_type,
                quantity=intent.quantity,
                limit_price=intent.limit_price,
                quote_notional=intent.quote_notional,
                client_order_id=intent.client_order_id,
                expected_gross_edge_bps=intent.expected_gross_edge_bps,
                expected_net_edge_bps=intent.expected_gross_edge_bps - costs.total_bps,
                created_at=intent.created_at,
                signal_id=intent.signal_id,
                metadata=intent.metadata,
            )
        if intent is None:
            risk_decision = self.risk.evaluate(None, account, self.config.base_asset, net_edge_bps=Decimal("-9999"), spread_bps=spread, realized_vol_bps=Decimal(str(row.get("realized_vol_bps", 0))), stale=bool(row.get("stale_flag", False)), runtime=runtime)
            return ApprovalResult(None, costs, None, [risk_decision])
        risk_decision = self.risk.evaluate(
            intent,
            account,
            self.config.base_asset,
            net_edge_bps=intent.expected_net_edge_bps,
            spread_bps=spread,
            realized_vol_bps=Decimal(str(row.get("realized_vol_bps", 0))),
            stale=bool(row.get("stale_flag", False)),
            runtime=runtime,
        )
        compliance_decision = self.compliance.evaluate(intent, account, self.config.base_asset) if risk_decision.approved else None
        kill_decision = self.kill_switch.evaluate(account) if compliance_decision and compliance_decision.approved else None
        execution_decision = ExecutionPolicyDecision("execution_policy", bool(kill_decision and kill_decision.approved), "approved" if kill_decision and kill_decision.approved else "blocked_by_prior_gate", datetime.now(timezone.utc), {"paper_only": True})
        decisions = [d for d in [risk_decision, compliance_decision, kill_decision, execution_decision] if d is not None]
        if all(getattr(d, "approved", False) for d in decisions):
            approved = ApprovedPaperOrder(intent, datetime.now(timezone.utc), risk_decision.decision_id, compliance_decision.decision_id, kill_decision.decision_id, execution_decision.decision_id, str(uuid4()))
            return ApprovalResult(intent, costs, approved, decisions)
        return ApprovalResult(intent, costs, None, decisions)
