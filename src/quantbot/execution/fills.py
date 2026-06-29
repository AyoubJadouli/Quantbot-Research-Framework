from __future__ import annotations
from decimal import Decimal


def fill_ratio_from_fault(client_order_id: str, partial: bool = False, missed: bool = False) -> Decimal:
    if missed:
        return Decimal("0")
    if partial:
        return Decimal("0.5")
    return Decimal("1")
