from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal

@dataclass(frozen=True)
class RuntimeRiskState:
    open_positions: int = 0
    orders_used: int = 0
    state: str = "READY"
    model_version_ok: bool = True
    drift_breached: bool = False
    cooldown_remaining: int = 0
    daily_realized_loss: Decimal = Decimal("0")
