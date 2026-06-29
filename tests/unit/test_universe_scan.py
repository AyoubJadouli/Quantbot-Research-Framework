from __future__ import annotations

import json

from quantbot.adapters.binance_public.universe_scan import (
    BinancePublicResearchClient,
    current_top_usdt_symbols,
    pre_screen_asset,
    scan_top_usdt_pairs,
    write_scan_artifacts,
)


class FakeClient(BinancePublicResearchClient):
    def __init__(self) -> None:
        pass

    def exchange_info(self) -> dict[str, object]:
        return {
            "symbols": [
                {
                    "symbol": "BTCUSDT",
                    "baseAsset": "BTC",
                    "quoteAsset": "USDT",
                    "status": "TRADING",
                    "isSpotTradingAllowed": True,
                },
                {
                    "symbol": "ETHUSDT",
                    "baseAsset": "ETH",
                    "quoteAsset": "USDT",
                    "status": "TRADING",
                    "isSpotTradingAllowed": True,
                },
                {
                    "symbol": "USDCUSDT",
                    "baseAsset": "USDC",
                    "quoteAsset": "USDT",
                    "status": "TRADING",
                    "isSpotTradingAllowed": True,
                },
                {
                    "symbol": "BTCBUSD",
                    "baseAsset": "BTC",
                    "quoteAsset": "BUSD",
                    "status": "TRADING",
                    "isSpotTradingAllowed": True,
                },
            ]
        }

    def ticker_24h(self) -> list[dict[str, object]]:
        return [
            {"symbol": "ETHUSDT", "quoteVolume": "3000", "priceChangePercent": "1.5"},
            {"symbol": "BTCUSDT", "quoteVolume": "5000", "priceChangePercent": "2.0"},
            {"symbol": "USDCUSDT", "quoteVolume": "4000", "priceChangePercent": "0.01"},
            {"symbol": "BTCBUSD", "quoteVolume": "9000", "priceChangePercent": "2.0"},
        ]

    def klines(self, symbol: str, interval: str = "1d", limit: int = 120) -> list[list[object]]:
        base = 100.0 if symbol == "BTCUSDT" else 50.0
        if symbol == "USDCUSDT":
            base = 1.0
        rows: list[list[object]] = []
        for idx in range(60):
            close = base + idx * (1.0 if symbol == "BTCUSDT" else 0.2)
            rows.append([idx, "0", "0", "0", str(close), "0", idx, str(close * 1000)])
        return rows


def test_current_top_usdt_symbols_filters_and_sorts() -> None:
    rows = current_top_usdt_symbols(FakeClient(), limit=10)

    assert [row.symbol for row in rows] == ["BTCUSDT", "USDCUSDT", "ETHUSDT"]


def test_scan_scores_and_marks_halal_review_candidates(tmp_path) -> None:
    rows = scan_top_usdt_pairs(FakeClient(), top=10)

    assert rows[0].symbol == "BTCUSDT"
    assert rows[0].halal_review_status == "needs_scholar_review"
    assert any(row.symbol == "USDCUSDT" and row.halal_review_status == "excluded_pre_screen" for row in rows)
    artifacts = write_scan_artifacts(rows, tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    candidates = json.loads((tmp_path / "halal_review_candidates.json").read_text())

    assert summary["candidate_count"] == len(candidates)
    assert artifacts["csv"].endswith("sma_universe_scan.csv")


def test_pre_screen_rejects_obvious_non_candidates() -> None:
    assert pre_screen_asset("USDC") == ("excluded_pre_screen", "stable_or_fiat_base")
    assert pre_screen_asset("USD1") == ("excluded_pre_screen", "stable_or_fiat_base")
    assert pre_screen_asset("RLUSD") == ("excluded_pre_screen", "stable_or_fiat_base")
    assert pre_screen_asset("WBETH") == ("excluded_pre_screen", "wrapper_or_yield_base")
    assert pre_screen_asset("ETHUP") == ("excluded_pre_screen", "leveraged_token_suffix")
    assert pre_screen_asset("币安人生") == ("excluded_pre_screen", "unsupported_asset_code")
    assert pre_screen_asset("BTC") == ("needs_scholar_review", "mechanical_pre_screen_passed")
