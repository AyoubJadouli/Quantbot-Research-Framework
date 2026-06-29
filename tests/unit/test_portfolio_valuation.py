from __future__ import annotations

from decimal import Decimal

from quantbot.portfolio.valuation import (
    BinancePublicPricingClient,
    PublicFxClient,
    load_portfolio_config,
    value_portfolio,
)


class FakePricing(BinancePublicPricingClient):
    def __init__(self) -> None:
        pass

    def price_usdt(self, asset: str) -> Decimal | None:
        return {"BTC": Decimal("64000"), "USDT": Decimal("1")}.get(asset)


class FakeFx(PublicFxClient):
    def __init__(self) -> None:
        pass

    def usd_to(self, currency: str) -> tuple[Decimal | None, str]:
        assert currency == "MAD"
        return Decimal("10"), "fake_fx"


def test_portfolio_values_holdings_in_usdt_usd_and_local_currency(tmp_path) -> None:
    path = tmp_path / "portfolio.yaml"
    path.write_text(
        """
local_currency: MAD
usd_to_local_fallback_rate: "9.95"
holdings:
  - asset: BTC
    quantity: "0.01"
  - asset: USDT
    quantity: "25"
  - asset: UNKNOWN
    quantity: "3"
""",
        encoding="utf-8",
    )

    cfg = load_portfolio_config(path)
    valuation = value_portfolio(cfg, pricing_client=FakePricing(), fx_client=FakeFx())

    assert valuation.total_usdt == "665"
    assert valuation.total_usd == "665"
    assert valuation.total_local == "6650"
    assert valuation.local_currency == "MAD"
    assert valuation.fx_source == "fake_fx"
    assert [row.price_status for row in valuation.holdings] == [
        "public_price",
        "public_price",
        "missing_public_price",
    ]


def test_portfolio_rejects_negative_quantity(tmp_path) -> None:
    path = tmp_path / "portfolio.yaml"
    path.write_text(
        """
local_currency: MAD
holdings:
  - asset: BTC
    quantity: "-1"
""",
        encoding="utf-8",
    )

    try:
        load_portfolio_config(path)
    except ValueError as exc:
        assert "non-negative" in str(exc)
    else:
        raise AssertionError("negative holdings should fail")
