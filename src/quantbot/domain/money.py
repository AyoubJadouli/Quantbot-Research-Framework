from __future__ import annotations

from decimal import Decimal, ROUND_DOWN, getcontext

getcontext().prec = 34
ZERO = Decimal("0")
ONE = Decimal("1")
BPS = Decimal("10000")


def dec(value: Decimal | int | float | str) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if isinstance(value, float):
        return Decimal(str(value))
    return Decimal(value)


def quantize_down(value: Decimal, step: Decimal) -> Decimal:
    if step <= ZERO:
        return value
    units = (value / step).to_integral_value(rounding=ROUND_DOWN)
    return units * step


def bps_fraction(bps: Decimal) -> Decimal:
    return bps / BPS


def pct_to_bps(pct: Decimal) -> Decimal:
    return pct * Decimal("100")
