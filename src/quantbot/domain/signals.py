from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import Enum


class SignalSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass(frozen=True, slots=True)
class SignalProposal:
    symbol: str
    side: SignalSide
    timestamp: datetime
    strength_bps: Decimal
    confidence: Decimal
    reason: str
    strategy_id: str
    abstain: bool = False
    abstention_reasons: tuple[str, ...] = field(default_factory=tuple)
    features_hash: str = ""
    metadata: dict[str, object] = field(default_factory=dict)
