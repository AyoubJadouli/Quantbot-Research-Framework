from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
from quantbot.domain.account import AccountState

@dataclass(frozen=True)
class ReconciliationReport:
    reconciled_at: datetime
    unknown_order_count: int
    unreconciled: bool


def reconcile_account(account: AccountState) -> ReconciliationReport:
    account.unreconciled = account.unknown_order_count > 0
    return ReconciliationReport(datetime.now(timezone.utc), account.unknown_order_count, account.unreconciled)
