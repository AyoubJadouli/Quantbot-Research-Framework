from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import requests
import yaml


PUBLIC_REST_BASE = "https://data-api.binance.vision"
PUBLIC_FX_BASE = "https://open.er-api.com/v6/latest/USD"
DEFAULT_PORTFOLIO_PATH = Path("config/portfolio.local.yaml")
FALLBACK_PORTFOLIO_PATH = Path("config/portfolio.example.yaml")
STABLE_USD_ASSETS = {"USDT", "USD", "USDC", "FDUSD", "TUSD", "DAI", "USD1", "RLUSD"}


@dataclass(frozen=True)
class Holding:
    asset: str
    quantity: Decimal


@dataclass(frozen=True)
class PortfolioConfig:
    local_currency: str
    usd_to_local_fallback_rate: Decimal
    holdings: list[Holding]
    path: Path


@dataclass(frozen=True)
class AssetValuation:
    asset: str
    quantity: str
    price_usdt: str | None
    value_usdt: str
    value_usd: str
    value_local: str
    price_status: str


@dataclass(frozen=True)
class PortfolioValuation:
    generated_at: str
    source: str
    fx_source: str
    local_currency: str
    usd_to_local_rate: str
    total_usdt: str
    total_usd: str
    total_local: str
    holdings: list[AssetValuation]
    note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BinancePublicPricingClient:
    def __init__(self, rest_base: str = PUBLIC_REST_BASE, timeout_seconds: float = 6.0) -> None:
        self.rest_base = rest_base.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def price_usdt(self, asset: str) -> Decimal | None:
        base = asset.upper()
        if base in STABLE_USD_ASSETS:
            return Decimal("1")
        response = requests.get(
            f"{self.rest_base}/api/v3/ticker/price",
            params={"symbol": f"{base}USDT"},
            timeout=self.timeout_seconds,
        )
        if response.status_code == 400:
            return None
        response.raise_for_status()
        payload = response.json()
        try:
            return Decimal(str(payload["price"]))
        except (KeyError, InvalidOperation):
            return None


class PublicFxClient:
    def __init__(self, fx_base: str = PUBLIC_FX_BASE, timeout_seconds: float = 6.0) -> None:
        self.fx_base = fx_base
        self.timeout_seconds = timeout_seconds

    def usd_to(self, currency: str) -> tuple[Decimal | None, str]:
        target = currency.upper()
        if target in {"USD", "USDT"}:
            return Decimal("1"), "usd_identity"
        response = requests.get(self.fx_base, timeout=self.timeout_seconds)
        response.raise_for_status()
        payload = response.json()
        rate = (payload.get("rates") or {}).get(target)
        if rate is None:
            return None, "fx_rate_missing"
        try:
            return Decimal(str(rate)), "open.er-api.com"
        except InvalidOperation:
            return None, "fx_rate_invalid"


def _decimal(value: object, field_name: str) -> Decimal:
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{field_name} must be a decimal") from exc


def default_portfolio_path() -> Path:
    return DEFAULT_PORTFOLIO_PATH if DEFAULT_PORTFOLIO_PATH.exists() else FALLBACK_PORTFOLIO_PATH


def load_portfolio_config(path: str | Path | None = None) -> PortfolioConfig:
    target = Path(path) if path else default_portfolio_path()
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("portfolio config root must be a mapping")
    holdings_raw = raw.get("holdings") or []
    if not isinstance(holdings_raw, list):
        raise ValueError("portfolio holdings must be a list")
    holdings: list[Holding] = []
    for idx, item in enumerate(holdings_raw):
        if not isinstance(item, dict):
            raise ValueError(f"holding {idx} must be a mapping")
        asset = str(item.get("asset", "")).upper().strip()
        if not asset or not asset.isascii() or not asset.isalnum():
            raise ValueError(f"holding {idx} has unsupported asset code")
        quantity = _decimal(item.get("quantity", "0"), f"holding {asset} quantity")
        if quantity < 0:
            raise ValueError(f"holding {asset} quantity must be non-negative")
        holdings.append(Holding(asset=asset, quantity=quantity))
    return PortfolioConfig(
        local_currency=str(raw.get("local_currency", "MAD")).upper().strip(),
        usd_to_local_fallback_rate=_decimal(
            raw.get("usd_to_local_fallback_rate", "1"),
            "usd_to_local_fallback_rate",
        ),
        holdings=holdings,
        path=target,
    )


def _money(value: Decimal) -> str:
    text = format(value.quantize(Decimal("0.00000001")), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def value_portfolio(
    config: PortfolioConfig,
    pricing_client: BinancePublicPricingClient | None = None,
    fx_client: PublicFxClient | None = None,
    use_live_fx: bool = True,
) -> PortfolioValuation:
    pricing = pricing_client or BinancePublicPricingClient()
    fx = fx_client or PublicFxClient()
    has_positive_holding = any(holding.quantity > 0 for holding in config.holdings)
    fx_rate: Decimal | None = None
    fx_source = "fallback_config"
    if use_live_fx and has_positive_holding:
        try:
            fx_rate, fx_source = fx.usd_to(config.local_currency)
        except requests.RequestException:
            fx_rate = None
            fx_source = "fallback_config_after_fx_error"
    if fx_rate is None:
        fx_rate = config.usd_to_local_fallback_rate
        if fx_source not in {"fallback_config_after_fx_error", "fx_rate_missing", "fx_rate_invalid"}:
            fx_source = "fallback_config"

    rows: list[AssetValuation] = []
    total_usdt = Decimal("0")
    for holding in config.holdings:
        if holding.quantity == 0:
            rows.append(
                AssetValuation(
                    asset=holding.asset,
                    quantity=_money(holding.quantity),
                    price_usdt=None,
                    value_usdt="0",
                    value_usd="0",
                    value_local="0",
                    price_status="zero_quantity",
                )
            )
            continue
        try:
            price = pricing.price_usdt(holding.asset)
        except requests.RequestException:
            price = None
        if price is None:
            rows.append(
                AssetValuation(
                    asset=holding.asset,
                    quantity=_money(holding.quantity),
                    price_usdt=None,
                    value_usdt="0",
                    value_usd="0",
                    value_local="0",
                    price_status="missing_public_price",
                )
            )
            continue
        value_usdt = holding.quantity * price
        total_usdt += value_usdt
        rows.append(
            AssetValuation(
                asset=holding.asset,
                quantity=_money(holding.quantity),
                price_usdt=_money(price),
                value_usdt=_money(value_usdt),
                value_usd=_money(value_usdt),
                value_local=_money(value_usdt * fx_rate),
                price_status="public_price",
            )
        )
    return PortfolioValuation(
        generated_at=datetime.now(timezone.utc).isoformat(),
        source=str(config.path),
        fx_source=fx_source,
        local_currency=config.local_currency,
        usd_to_local_rate=_money(fx_rate),
        total_usdt=_money(total_usdt),
        total_usd=_money(total_usdt),
        total_local=_money(total_usdt * fx_rate),
        holdings=rows,
        note="Local holdings valuation only; balances are user-entered and prices are public-data estimates.",
    )


def load_and_value_portfolio(
    path: str | Path | None = None,
    use_live_fx: bool = True,
) -> PortfolioValuation:
    return value_portfolio(load_portfolio_config(path), use_live_fx=use_live_fx)
