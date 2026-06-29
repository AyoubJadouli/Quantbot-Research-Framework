from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import requests


PUBLIC_REST_BASE = "https://data-api.binance.vision"
STABLE_OR_FIAT_BASES = {
    "USDC",
    "USD1",
    "FDUSD",
    "TUSD",
    "USDP",
    "USDE",
    "BUSD",
    "DAI",
    "RLUSD",
    "PYUSD",
    "GUSD",
    "EUR",
    "EURI",
    "GBP",
    "TRY",
    "BRL",
    "AUD",
    "ARS",
    "UAH",
    "ZAR",
    "PLN",
    "RON",
    "AEUR",
}
WRAPPER_OR_YIELD_BASES = {"BETH", "WBETH", "STETH", "WSTETH", "RETH", "LDOT"}
LEVERAGED_SUFFIXES = ("UP", "DOWN", "BULL", "BEAR")


@dataclass(frozen=True)
class UniverseSymbol:
    symbol: str
    base_asset: str
    quote_asset: str
    quote_volume_24h: float
    price_change_percent_24h: float
    status: str
    is_spot_trading_allowed: bool


@dataclass(frozen=True)
class SmaScanRow:
    rank: int
    symbol: str
    base_asset: str
    quote_asset: str
    quote_volume_24h: float
    last_close: float
    sma_fast: float
    sma_slow: float
    sma_fast_over_slow_bps: float
    price_over_sma_slow_bps: float
    momentum_7d_bps: float
    realized_vol_30d_bps: float
    avg_quote_volume_20d: float
    score: float
    halal_review_status: str
    pre_screen_reason: str


class BinancePublicResearchClient:
    def __init__(self, rest_base: str = PUBLIC_REST_BASE, timeout_seconds: float = 15.0) -> None:
        self.rest_base = rest_base.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def _get_json(self, path: str, params: dict[str, object] | None = None) -> Any:
        response = requests.get(
            f"{self.rest_base}{path}",
            params=params,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        return response.json()

    def exchange_info(self) -> dict[str, Any]:
        data = self._get_json("/api/v3/exchangeInfo")
        if not isinstance(data, dict):
            raise ValueError("exchangeInfo response must be a JSON object")
        return data

    def ticker_24h(self) -> list[dict[str, Any]]:
        data = self._get_json("/api/v3/ticker/24hr")
        if not isinstance(data, list):
            raise ValueError("ticker response must be a JSON array")
        return [item for item in data if isinstance(item, dict)]

    def klines(self, symbol: str, interval: str = "1d", limit: int = 120) -> list[list[Any]]:
        data = self._get_json(
            "/api/v3/klines",
            {"symbol": symbol, "interval": interval, "limit": limit},
        )
        if not isinstance(data, list):
            raise ValueError("klines response must be a JSON array")
        return [item for item in data if isinstance(item, list)]


def _float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def pre_screen_asset(base_asset: str) -> tuple[str, str]:
    if not base_asset.isascii() or not base_asset.replace("1000", "").isalnum():
        return "excluded_pre_screen", "unsupported_asset_code"
    if base_asset in STABLE_OR_FIAT_BASES:
        return "excluded_pre_screen", "stable_or_fiat_base"
    if base_asset in WRAPPER_OR_YIELD_BASES:
        return "excluded_pre_screen", "wrapper_or_yield_base"
    if any(base_asset.endswith(suffix) for suffix in LEVERAGED_SUFFIXES):
        return "excluded_pre_screen", "leveraged_token_suffix"
    return "needs_scholar_review", "mechanical_pre_screen_passed"


def current_top_usdt_symbols(client: BinancePublicResearchClient, limit: int = 100) -> list[UniverseSymbol]:
    exchange_symbols = {
        item.get("symbol"): item
        for item in client.exchange_info().get("symbols", [])
        if isinstance(item, dict)
    }
    tickers = client.ticker_24h()
    rows: list[UniverseSymbol] = []
    for ticker in tickers:
        symbol = str(ticker.get("symbol", ""))
        info = exchange_symbols.get(symbol)
        if not info:
            continue
        if info.get("quoteAsset") != "USDT":
            continue
        if info.get("status") != "TRADING":
            continue
        if info.get("isSpotTradingAllowed") is not True:
            continue
        rows.append(
            UniverseSymbol(
                symbol=symbol,
                base_asset=str(info.get("baseAsset", "")),
                quote_asset=str(info.get("quoteAsset", "")),
                quote_volume_24h=_float(ticker.get("quoteVolume")),
                price_change_percent_24h=_float(ticker.get("priceChangePercent")),
                status=str(info.get("status", "")),
                is_spot_trading_allowed=bool(info.get("isSpotTradingAllowed")),
            )
        )
    rows.sort(key=lambda row: row.quote_volume_24h, reverse=True)
    return rows[:limit]


def _sma(values: list[float], window: int) -> float:
    if len(values) < window:
        return 0.0
    return mean(values[-window:])


def _returns(values: list[float]) -> list[float]:
    out: list[float] = []
    for previous, current in zip(values, values[1:], strict=False):
        if previous > 0:
            out.append(current / previous - 1.0)
    return out


def score_symbol(
    rank: int,
    symbol: UniverseSymbol,
    klines: list[list[Any]],
    fast_window: int = 20,
    slow_window: int = 50,
) -> SmaScanRow | None:
    closes = [_float(row[4]) for row in klines if len(row) > 7]
    quote_volumes = [_float(row[7]) for row in klines if len(row) > 7]
    if len(closes) < slow_window or not closes:
        return None
    last_close = closes[-1]
    sma_fast = _sma(closes, fast_window)
    sma_slow = _sma(closes, slow_window)
    if sma_slow <= 0 or sma_fast <= 0:
        return None
    momentum_7d_bps = ((last_close / closes[-8]) - 1.0) * 10000 if len(closes) >= 8 else 0.0
    daily_returns = _returns(closes[-31:])
    realized_vol_30d_bps = pstdev(daily_returns) * math.sqrt(30) * 10000 if daily_returns else 0.0
    avg_quote_volume_20d = mean(quote_volumes[-20:]) if quote_volumes else 0.0
    sma_fast_over_slow_bps = ((sma_fast / sma_slow) - 1.0) * 10000
    price_over_sma_slow_bps = ((last_close / sma_slow) - 1.0) * 10000
    liquidity_bonus = min(math.log10(max(avg_quote_volume_20d, 1.0)), 10.0) * 15.0
    score = (
        sma_fast_over_slow_bps
        + 0.35 * momentum_7d_bps
        + 0.15 * price_over_sma_slow_bps
        + liquidity_bonus
        - 0.20 * realized_vol_30d_bps
    )
    status, reason = pre_screen_asset(symbol.base_asset)
    return SmaScanRow(
        rank=rank,
        symbol=symbol.symbol,
        base_asset=symbol.base_asset,
        quote_asset=symbol.quote_asset,
        quote_volume_24h=symbol.quote_volume_24h,
        last_close=last_close,
        sma_fast=sma_fast,
        sma_slow=sma_slow,
        sma_fast_over_slow_bps=sma_fast_over_slow_bps,
        price_over_sma_slow_bps=price_over_sma_slow_bps,
        momentum_7d_bps=momentum_7d_bps,
        realized_vol_30d_bps=realized_vol_30d_bps,
        avg_quote_volume_20d=avg_quote_volume_20d,
        score=score,
        halal_review_status=status,
        pre_screen_reason=reason,
    )


def scan_top_usdt_pairs(
    client: BinancePublicResearchClient | None = None,
    top: int = 100,
    fast_window: int = 20,
    slow_window: int = 50,
    kline_limit: int = 120,
) -> list[SmaScanRow]:
    client = client or BinancePublicResearchClient()
    symbols = current_top_usdt_symbols(client, limit=top)
    rows: list[SmaScanRow] = []
    for rank, symbol in enumerate(symbols, start=1):
        result = score_symbol(
            rank,
            symbol,
            client.klines(symbol.symbol, interval="1d", limit=kline_limit),
            fast_window=fast_window,
            slow_window=slow_window,
        )
        if result is not None:
            rows.append(result)
    rows.sort(
        key=lambda row: (
            row.halal_review_status == "needs_scholar_review",
            row.score,
            row.quote_volume_24h,
        ),
        reverse=True,
    )
    return rows


def write_scan_artifacts(rows: list[SmaScanRow], out: str | Path) -> dict[str, str]:
    outdir = Path(out)
    outdir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()
    records = [asdict(row) for row in rows]
    summary = {
        "generated_at": generated_at,
        "source": PUBLIC_REST_BASE,
        "row_count": len(rows),
        "candidate_count": sum(row.halal_review_status == "needs_scholar_review" for row in rows),
        "note": "Research shortlist only; not a fatwa or approval.",
    }
    summary_path = outdir / "summary.json"
    rows_path = outdir / "sma_universe_scan.json"
    csv_path = outdir / "sma_universe_scan.csv"
    candidates_path = outdir / "halal_review_candidates.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    rows_path.write_text(json.dumps(records, indent=2, sort_keys=True), encoding="utf-8")
    candidate_records = [
        record for record in records if record["halal_review_status"] == "needs_scholar_review"
    ]
    candidates_path.write_text(
        json.dumps(candidate_records, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    if records:
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
    else:
        csv_path.write_text("", encoding="utf-8")
    return {
        "summary": str(summary_path),
        "rows": str(rows_path),
        "csv": str(csv_path),
        "halal_review_candidates": str(candidates_path),
    }
