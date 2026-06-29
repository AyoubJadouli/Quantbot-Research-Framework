from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class FaultProfile:
    name: str = 'mixed'
    partial_fills: bool = True
    missed_fills: bool = True
    rejected_orders: bool = True
    latency_spikes: bool = True
    unknown_status: bool = True
