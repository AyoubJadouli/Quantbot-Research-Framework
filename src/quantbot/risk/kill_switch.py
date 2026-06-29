from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from quantbot.domain.account import AccountState
from quantbot.domain.decisions import KillSwitchDecision

class KillSwitchAction(str, Enum):
    HOLD_AND_HALT = "HOLD_AND_HALT"
    BOUNDED_EXIT = "BOUNDED_EXIT"
    MANUAL_REVIEW_REQUIRED = "MANUAL_REVIEW_REQUIRED"

@dataclass(slots=True)
class KillSwitch:
    triggered: bool = False
    reason: str = ""

    def trigger(self, reason: str) -> KillSwitchDecision:
        self.triggered = True
        self.reason = reason
        return KillSwitchDecision("kill_switch", False, f"triggered:{reason}", datetime.now(timezone.utc), {"action": KillSwitchAction.HOLD_AND_HALT.value})

    def evaluate(self, account: AccountState) -> KillSwitchDecision:
        if self.triggered:
            action = KillSwitchAction.MANUAL_REVIEW_REQUIRED if account.unknown_order_count else KillSwitchAction.HOLD_AND_HALT
            return KillSwitchDecision("kill_switch", False, self.reason, datetime.now(timezone.utc), {"action": action.value, "blocks_new_entries": True})
        return KillSwitchDecision("kill_switch", True, "not_triggered", datetime.now(timezone.utc), {"blocks_new_entries": False})
