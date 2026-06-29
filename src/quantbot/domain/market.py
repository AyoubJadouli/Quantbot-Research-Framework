from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any


@dataclass(frozen=True, slots=True)
class FeatureSnapshot:
    symbol: str
    timestamp: datetime
    features: dict[str, float]
    flags: dict[str, bool] = field(default_factory=dict)

    def get_decimal(self, key: str, default: Decimal = Decimal("0")) -> Decimal:
        value = self.features.get(key)
        if value is None:
            return default
        return Decimal(str(value))


@dataclass(frozen=True, slots=True)
class SymbolFilters:
    min_price: Decimal = Decimal("0.01")
    tick_size: Decimal = Decimal("0.01")
    min_qty: Decimal = Decimal("0.000001")
    step_size: Decimal = Decimal("0.000001")
    min_notional: Decimal = Decimal("5")
