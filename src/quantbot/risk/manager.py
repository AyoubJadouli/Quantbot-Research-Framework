from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

from quantbot.config.schema import RiskConfig
from quantbot.domain.account import AccountState
from quantbot.domain.decisions import RiskDecision
from quantbot.domain.money import ZERO
from quantbot.domain.orders import OrderIntent, OrderSide
from quantbot.risk.limits import RuntimeRiskState

BANNED_BEHAVIORS = {"martingale", "blind_grid", "averaging_down", "revenge_trading", "stop_widening", "doubling_after_loss", "chasing_missed_entry"}


class RiskManager:
    def __init__(self, config: RiskConfig) -> None:
        self.config = config

    def evaluate(
        self,
        intent: OrderIntent | None,
        account: AccountState,
        base_asset: str,
        *,
        net_edge_bps: Decimal,
        spread_bps: Decimal,
        realized_vol_bps: Decimal,
        stale: bool,
        runtime: RuntimeRiskState,
    ) -> RiskDecision:
        reasons: list[str] = []
        if intent is None:
            return RiskDecision("risk", False, "NO_TRADE default deny: no intent", datetime.now(timezone.utc), {})
        behavior = str(intent.metadata.get("behavior", ""))
        if behavior in BANNED_BEHAVIORS:
            reasons.append(f"banned_behavior:{behavior}")
        if stale:
            reasons.append("stale_market_data")
        if account.unreconciled or account.unknown_order_count > 0:
            reasons.append("unknown_or_unreconciled_execution_state")
        if not runtime.model_version_ok:
            reasons.append("model_version_mismatch")
        if runtime.drift_breached:
            reasons.append("drift_breach")
        if runtime.cooldown_remaining > 0:
            reasons.append("cooldown_after_loss")
        if runtime.orders_used >= self.config.experiment_order_budget:
            reasons.append("experiment_budget_exhausted")
        risk_reducing_exit = (
            intent.side == OrderSide.SELL and intent.metadata.get("risk_reducing", False) is True
        )
        if net_edge_bps < self.config.min_expected_net_edge_bps and not risk_reducing_exit:
            reasons.append("insufficient_expected_net_edge")
        if spread_bps > self.config.spread_blowout_bps:
            reasons.append("spread_blowout")
        if realized_vol_bps > self.config.volatility_shock_bps:
            reasons.append("volatility_shock")
        if intent.quote_notional > self.config.max_order_notional:
            reasons.append("max_order_notional")
        if account.session_realized_pnl < -self.config.max_session_loss:
            reasons.append("max_session_loss")
        if runtime.daily_realized_loss < -self.config.max_daily_realized_loss:
            reasons.append("max_daily_realized_loss")
        if account.consecutive_losses > self.config.max_consecutive_losses:
            reasons.append("max_consecutive_losses")
        if account.turnover_quote + intent.quote_notional > self.config.max_turnover_quote:
            reasons.append("max_turnover")
        quote = account.ensure(account.quote_asset)
        base = account.ensure(base_asset)
        if intent.side == OrderSide.BUY and quote.defensible_available() < intent.quote_notional:
            reasons.append("insufficient_funded_quote_inventory")
        if intent.side == OrderSide.SELL and base.defensible_available() < intent.quantity:
            reasons.append("sell_exceeds_reconciled_available_inventory")
        approved = not reasons
        return RiskDecision("risk", approved, "approved" if approved else ";".join(reasons), datetime.now(timezone.utc), {
            "net_edge_bps": str(net_edge_bps), "spread_bps": str(spread_bps), "realized_vol_bps": str(realized_vol_bps), "quote_available": str(quote.defensible_available()), "base_available": str(base.defensible_available()), "risk_reducing_exit": risk_reducing_exit
        })
