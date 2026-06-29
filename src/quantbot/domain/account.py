from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Mapping

from quantbot.domain.money import ZERO
from quantbot.domain.orders import Fill, OrderSide


@dataclass(slots=True)
class AssetBalance:
    asset: str
    settled_total: Decimal = ZERO
    available: Decimal = ZERO
    locked_exchange: Decimal = ZERO
    reserved_local: Decimal = ZERO
    pending_reconciliation: Decimal = ZERO
    dust: Decimal = ZERO
    cost_basis: Decimal = ZERO
    realized_pnl: Decimal = ZERO
    unrealized_pnl: Decimal = ZERO

    def defensible_available(self) -> Decimal:
        value = self.available - self.reserved_local - self.pending_reconciliation
        return value if value > ZERO else ZERO


@dataclass(slots=True)
class AccountState:
    quote_asset: str
    balances: dict[str, AssetBalance] = field(default_factory=dict)
    high_water_equity: Decimal = ZERO
    consecutive_losses: int = 0
    session_realized_pnl: Decimal = ZERO
    turnover_quote: Decimal = ZERO
    unknown_order_count: int = 0
    unreconciled: bool = False

    def ensure(self, asset: str) -> AssetBalance:
        if asset not in self.balances:
            self.balances[asset] = AssetBalance(asset=asset)
        return self.balances[asset]

    def reserve_quote(self, amount: Decimal) -> None:
        bal = self.ensure(self.quote_asset)
        if bal.defensible_available() < amount:
            raise ValueError("insufficient quote balance")
        bal.reserved_local += amount

    def reserve_base(self, asset: str, amount: Decimal) -> None:
        bal = self.ensure(asset)
        if bal.defensible_available() < amount:
            raise ValueError("insufficient base balance")
        bal.reserved_local += amount

    def release(self, asset: str, amount: Decimal) -> None:
        bal = self.ensure(asset)
        bal.reserved_local = max(ZERO, bal.reserved_local - amount)

    def apply_fill(self, fill: Fill, base_asset: str) -> None:
        quote = self.ensure(self.quote_asset)
        base = self.ensure(base_asset)
        notional = fill.quantity * fill.price
        if fill.side == OrderSide.BUY:
            quote.reserved_local = max(ZERO, quote.reserved_local - notional)
            quote_commission = fill.commission if fill.commission_asset == self.quote_asset else ZERO
            quote.available -= notional + quote_commission
            quote.settled_total -= notional + quote_commission
            base.available += fill.quantity
            base.settled_total += fill.quantity
            base.cost_basis += notional + (fill.commission if fill.commission_asset == self.quote_asset else ZERO)
        else:
            base.reserved_local = max(ZERO, base.reserved_local - fill.quantity)
            base.available -= fill.quantity
            base.settled_total -= fill.quantity
            proceeds = notional - (fill.commission if fill.commission_asset == self.quote_asset else ZERO)
            quote.available += proceeds
            quote.settled_total += proceeds
            pnl = proceeds - min(base.cost_basis, notional)
            base.realized_pnl += pnl
            self.session_realized_pnl += pnl
            self.consecutive_losses = self.consecutive_losses + 1 if pnl < ZERO else 0
            base.cost_basis = max(ZERO, base.cost_basis - notional)
        self.turnover_quote += notional

    def equity(self, marks: Mapping[str, Decimal]) -> Decimal:
        total = ZERO
        for asset, bal in self.balances.items():
            if asset == self.quote_asset:
                total += bal.settled_total
            else:
                total += bal.settled_total * marks.get(asset, ZERO)
        if total > self.high_water_equity:
            self.high_water_equity = total
        return total
