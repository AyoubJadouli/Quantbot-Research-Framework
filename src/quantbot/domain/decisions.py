from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import uuid4


@dataclass(frozen=True, slots=True)
class GateDecision:
    gate: str
    approved: bool
    reason: str
    decided_at: datetime
    details: dict[str, Any] = field(default_factory=dict)
    decision_id: str = field(default_factory=lambda: str(uuid4()))


RiskDecision = GateDecision
ShariaComplianceDecision = GateDecision
KillSwitchDecision = GateDecision
ExecutionPolicyDecision = GateDecision
