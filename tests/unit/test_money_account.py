from __future__ import annotations
from decimal import Decimal
from datetime import datetime, timezone

from quantbot.domain.account import AccountState, AssetBalance
from quantbot.domain.money import quantize_down, bps_fraction
from quantbot.domain.orders import Fill, OrderSide


def test_decimal_quantize_down_exact() -> None:
    assert quantize_down(Decimal("1.23456789"), Decimal("0.000001")) == Decimal("1.234567")
    assert bps_fraction(Decimal("10")) == Decimal("0.001")


def test_account_fill_and_commission_exact() -> None:
    account = AccountState(quote_asset="USDT")
    account.balances["USDT"] = AssetBalance("USDT", Decimal("1000"), Decimal("1000"))
    account.balances["BTC"] = AssetBalance("BTC", Decimal("0"), Decimal("0"))
    fill = Fill("BTCUSDT", OrderSide.BUY, Decimal("0.001"), Decimal("50000"), Decimal("0.05"), "USDT", "cid", "fid", datetime.now(timezone.utc), "MAKER")
    account.apply_fill(fill, "BTC")
    assert account.ensure("BTC").settled_total == Decimal("0.001")
    assert account.ensure("USDT").settled_total == Decimal("949.95")
    assert account.turnover_quote == Decimal("50.000")
