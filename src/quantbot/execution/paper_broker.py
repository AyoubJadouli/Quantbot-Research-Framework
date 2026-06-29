from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
from uuid import uuid4

from quantbot.domain.account import AccountState
from quantbot.domain.money import bps_fraction
from quantbot.domain.orders import ApprovedPaperOrder, Fill, OrderSide, OrderStatus, OrderType


class PaperBroker:
    def __init__(self, account: AccountState, base_asset: str, commission_asset: str = "USDT", fault_mode: str = "none") -> None:
        self.account = account
        self.base_asset = base_asset
        self.commission_asset = commission_asset
        self.fault_mode = fault_mode
        self._statuses: dict[str, OrderStatus] = {}
        self._fills: dict[str, list[Fill]] = {}

    def submit_paper_order(self, order: ApprovedPaperOrder) -> OrderStatus:
        cid = order.intent.client_order_id
        if cid in self._statuses:
            return self._statuses[cid]
        h = int(sha256(cid.encode()).hexdigest()[:8], 16)
        if self.fault_mode == "unknown" or (self.fault_mode == "mixed" and h % 29 == 0):
            self.account.unknown_order_count += 1
            self._statuses[cid] = OrderStatus.UNKNOWN
            return OrderStatus.UNKNOWN
        if self.fault_mode == "reject" or (self.fault_mode == "mixed" and h % 31 == 0):
            self._statuses[cid] = OrderStatus.REJECTED
            return OrderStatus.REJECTED
        if order.intent.order_type == OrderType.LIMIT_MAKER and self.fault_mode == "missed":
            self._statuses[cid] = OrderStatus.MISSED
            return OrderStatus.MISSED
        ratio = Decimal("0.5") if (self.fault_mode == "partial" or (self.fault_mode == "mixed" and h % 17 == 0)) else Decimal("1")
        qty = order.intent.quantity * ratio
        status = OrderStatus.PARTIALLY_FILLED if ratio < 1 else OrderStatus.FILLED
        commission = order.intent.quote_notional * bps_fraction(Decimal("10")) * ratio
        fill = Fill(
            symbol=order.intent.symbol,
            side=order.intent.side,
            quantity=qty,
            price=order.intent.limit_price,
            commission=commission,
            commission_asset=self.commission_asset,
            client_order_id=cid,
            fill_id=str(uuid4()),
            filled_at=datetime.now(timezone.utc),
            liquidity="MAKER" if order.intent.order_type == OrderType.LIMIT_MAKER else "TAKER",
        )
        self._fills[cid] = [fill]
        self.account.apply_fill(fill, self.base_asset)
        self._statuses[cid] = status
        return status

    def fills_for(self, client_order_id: str) -> list[Fill]:
        return list(self._fills.get(client_order_id, []))

    def reconcile(self) -> AccountState:
        if self.account.unknown_order_count > 0 and self.fault_mode != "unknown_persistent":
            self.account.unknown_order_count = 0
            self.account.unreconciled = False
        return self.account
