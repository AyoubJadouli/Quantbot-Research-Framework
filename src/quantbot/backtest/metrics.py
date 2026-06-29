from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable

@dataclass(frozen=True)
class PerformanceMetrics:
    total_return_bps: float
    max_drawdown_bps: float
    turnover: float
    fills: int
    rejects: int
    abstentions: int


def max_drawdown(equity: Iterable[float]) -> float:
    peak = None; mdd = 0.0
    for value in equity:
        peak = value if peak is None else max(peak, value)
        if peak and peak > 0:
            mdd = min(mdd, (value / peak - 1.0) * 10000.0)
    return abs(mdd)
