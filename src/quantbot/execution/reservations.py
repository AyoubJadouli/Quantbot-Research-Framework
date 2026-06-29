from __future__ import annotations
from quantbot.domain.account import AccountState
from quantbot.domain.orders import OrderIntent, OrderSide


def reserve_for_intent(account: AccountState, base_asset: str, intent: OrderIntent) -> None:
    if intent.side == OrderSide.BUY:
        account.reserve_quote(intent.quote_notional)
    else:
        account.reserve_base(base_asset, intent.quantity)
