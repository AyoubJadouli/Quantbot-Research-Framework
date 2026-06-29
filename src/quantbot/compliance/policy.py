from __future__ import annotations

from datetime import date, datetime, timezone

from quantbot.config.schema import ShariaConfig
from quantbot.compliance.manipulation import detect_prohibited_intent
from quantbot.compliance.screening import load_screening
from quantbot.domain.account import AccountState
from quantbot.domain.decisions import ShariaComplianceDecision
from quantbot.domain.orders import OrderIntent, OrderSide


class ShariaPolicyEngine:
    def __init__(self, config: ShariaConfig, today: date | None = None) -> None:
        self.config = config
        self.today = today or date.today()
        self.screening = load_screening(config.screening_file)

    def evaluate(self, intent: OrderIntent | None, account: AccountState, base_asset: str) -> ShariaComplianceDecision:
        if intent is None:
            return ShariaComplianceDecision("sharia", False, "NO_TRADE default deny: no intent", datetime.now(timezone.utc), {})
        if self.config.policy_mode == "strict_block_all_crypto":
            return ShariaComplianceDecision("sharia", False, "strict_block_all_crypto", datetime.now(timezone.utc), {})
        if self.config.policy_mode == "research_only_no_orders":
            return ShariaComplianceDecision("sharia", False, "research_only_no_orders", datetime.now(timezone.utc), {})
        reasons: list[str] = []
        if self.config.policy_mode != "conditional_allowlist":
            reasons.append("unknown_policy_mode")
        if self.screening.review_expiry < self.today:
            reasons.append("screening_expired")
        for asset in {base_asset, account.quote_asset}:
            screen = self.screening.assets.get(asset)
            if screen is None:
                reasons.append(f"missing_screening:{asset}")
            elif not screen.status.startswith("allowed"):
                reasons.append(f"asset_not_allowed:{asset}:{screen.status}")
            elif screen.prohibited_activity_flags:
                reasons.append(f"prohibited_activity_flags:{asset}")
        if intent.metadata.get("borrowed") or intent.metadata.get("interest"):
            reasons.append("borrowing_or_interest")
        if intent.metadata.get("derivative") or intent.metadata.get("margin") or intent.metadata.get("short"):
            reasons.append("derivative_margin_or_short")
        if intent.metadata.get("yield_product") or intent.metadata.get("staking") or intent.metadata.get("lending"):
            reasons.append("prohibited_yield_product")
        reasons.extend(detect_prohibited_intent(intent))
        if intent.side == OrderSide.SELL and account.ensure(base_asset).defensible_available() < intent.quantity:
            reasons.append("selling_what_is_not_owned")
        approved = not reasons
        return ShariaComplianceDecision("sharia", approved, "approved" if approved else ";".join(reasons), datetime.now(timezone.utc), {"policy_mode": self.config.policy_mode, "screening_version": self.screening.version})
