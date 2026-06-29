from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal


@dataclass(slots=True)
class LocalOrderBook:
    bids: dict[Decimal, Decimal] = field(default_factory=dict)
    asks: dict[Decimal, Decimal] = field(default_factory=dict)
    update_id: int | None = None
    valid: bool = False
    gap_count: int = 0

    def apply_snapshot(self, last_update_id: int, bids: list[tuple[Decimal, Decimal]], asks: list[tuple[Decimal, Decimal]]) -> None:
        self.bids = {p: q for p, q in bids if q > 0}
        self.asks = {p: q for p, q in asks if q > 0}
        self.update_id = last_update_id
        self.valid = True

    def apply_diff(self, first_update_id: int, final_update_id: int, bids: list[tuple[Decimal, Decimal]], asks: list[tuple[Decimal, Decimal]]) -> bool:
        if not self.valid or self.update_id is None:
            self.gap_count += 1
            self.valid = False
            return False
        if final_update_id < self.update_id:
            return True
        if first_update_id > self.update_id + 1:
            self.gap_count += 1
            self.valid = False
            return False
        for p, q in bids:
            if q == 0:
                self.bids.pop(p, None)
            else:
                self.bids[p] = q
        for p, q in asks:
            if q == 0:
                self.asks.pop(p, None)
            else:
                self.asks[p] = q
        self.update_id = final_update_id
        return True

    def best_bid_ask(self) -> tuple[Decimal | None, Decimal | None]:
        bid = max(self.bids) if self.bids else None
        ask = min(self.asks) if self.asks else None
        return bid, ask

    def depth(self, levels: int = 5) -> tuple[Decimal, Decimal]:
        bid_qty = sum(q for _, q in sorted(self.bids.items(), reverse=True)[:levels])
        ask_qty = sum(q for _, q in sorted(self.asks.items())[:levels])
        return bid_qty, ask_qty
