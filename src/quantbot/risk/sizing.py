from __future__ import annotations
from decimal import Decimal
from quantbot.domain.money import quantize_down


def quantity_from_notional(notional: Decimal, price: Decimal, step_size: Decimal) -> Decimal:
    if price <= 0:
        return Decimal("0")
    return quantize_down(notional / price, step_size)
