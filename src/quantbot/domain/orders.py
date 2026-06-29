from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    MARKETABLE_LIMIT = "MARKETABLE_LIMIT"
    LIMIT_MAKER = "LIMIT_MAKER"


class OrderStatus(str, Enum):
    NEW = "NEW"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    MISSED = "MISSED"
    REJECTED = "REJECTED"
    CANCELED = "CANCELED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class OrderIntent:
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: Decimal
    limit_price: Decimal
    quote_notional: Decimal
    client_order_id: str
    expected_gross_edge_bps: Decimal
    expected_net_edge_bps: Decimal
    created_at: datetime
    signal_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ApprovedPaperOrder:
    intent: OrderIntent
    approved_at: datetime
    risk_decision_id: str
    compliance_decision_id: str
    kill_switch_decision_id: str
    execution_policy_decision_id: str
    approval_trace_id: str


@dataclass(frozen=True, slots=True)
class Fill:
    symbol: str
    side: OrderSide
    quantity: Decimal
    price: Decimal
    commission: Decimal
    commission_asset: str
    client_order_id: str
    fill_id: str
    filled_at: datetime
    liquidity: str
