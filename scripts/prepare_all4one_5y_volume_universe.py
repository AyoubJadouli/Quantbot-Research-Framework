from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from shutil import disk_usage
from typing import Any

import pandas as pd

from quantbot.adapters.binance_public.klines import BinancePublicKlineClient, INTERVAL_MS
from quantbot.adapters.binance_public.universe_scan import BinancePublicResearchClient, current_top_usdt_symbols, pre_screen_asset
from quantbot.research.cross_pair_target import (
    _append_candles_from_public_api,
    _candle_file_usable,
    _last_candle_open_ms,
    _write_candles_from_public_api,
    _write_candles_from_public_archives,
)


def _daily_volume_summary(
    client: BinancePublicKlineClient,
    symbol: str,
    *,
    start_ms: int,
    end_ms: int,
) -> dict[str, Any] | None:
    rows: list[list[Any]] = []
    cursor = start_ms
    one_day_ms = INTERVAL_MS["1d"]
    while cursor <= end_ms:
        page = client.klines(symbol=symbol, interval="1d", limit=1000, start_time_ms=cursor, end_time_ms=end_ms)
        if not page:
            break
        rows.extend(page)
        next_cursor = int(page[-1][0]) + one_day_ms
        if next_cursor <= cursor or len(page) < 1000:
            break
        cursor = next_cursor
    if not rows:
        return None
    frame = pd.DataFrame(
        rows,
        columns=[
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trade_count",
            "taker_buy_base_volume",
            "taker_buy_quote_volume",
            "ignore",
        ],
    )
    frame["open_time"] = pd.to_numeric(frame["open_time"], errors="coerce")
    frame["quote_volume"] = pd.to_numeric(frame["quote_volume"], errors="coerce").fillna(0.0)
    frame = frame[(frame["open_time"] >= start_ms) & (frame["open_time"] <= end_ms)].copy()
    if frame.empty:
        return None
    return {
        "first_open_time": int(frame["open_time"].min()),
        "last_open_time": int(frame["open_time"].max()),
        "daily_rows": int(len(frame)),
        "quote_volume_5y": float(frame["quote_volume"].sum()),
        "avg_daily_quote_volume_5y": float(frame["quote_volume"].mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare top mechanically screened 5-year-volume All4One candle universe.")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--search-limit", type=int, default=120)
    parser.add_argument("--lookback-days", type=float, default=1826.0)
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--out", type=Path, default=Path("data/klines/public_5y_top_halal_volume_5m"))
    parser.add_argument("--manifest", type=Path, default=Path("labs/results/all4one_5y_volume/halal_top10_5y_volume_5m.json"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--reuse-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--min-free-gib-after", type=float, default=2.0)
    parser.add_argument("--coverage-grace-days", type=float, default=7.0)
    parser.add_argument("--rest-base", default="https://api.binance.com")
    parser.add_argument("--timeout-seconds", type=float, default=90.0)
    args = parser.parse_args()

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=args.lookback_days)
    start_ms = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    coverage_grace_ms = int(args.coverage_grace_days * 24 * 60 * 60 * 1000)
    universe_client = BinancePublicResearchClient(rest_base=args.rest_base, timeout_seconds=args.timeout_seconds)
    kline_client = BinancePublicKlineClient(rest_base=args.rest_base, timeout_seconds=args.timeout_seconds)
    rows: list[dict[str, Any]] = []
    for rank, symbol_row in enumerate(current_top_usdt_symbols(universe_client, limit=args.search_limit), start=1):
        status, reason = pre_screen_asset(symbol_row.base_asset)
        if status != "needs_scholar_review":
            continue
        volume_summary = _daily_volume_summary(kline_client, symbol_row.symbol, start_ms=start_ms, end_ms=end_ms)
        if volume_summary is None:
            continue
        existed_at_start = volume_summary["first_open_time"] <= start_ms + coverage_grace_ms
        rows.append(
            {
                "current_24h_rank": rank,
                "symbol": symbol_row.symbol,
                "base_asset": symbol_row.base_asset,
                "quote_asset": symbol_row.quote_asset,
                "current_quote_volume_24h": symbol_row.quote_volume_24h,
                "halal_review_status": status,
                "pre_screen_reason": reason,
                "existed_at_5y_start": bool(existed_at_start),
                **volume_summary,
            }
        )
    eligible = [row for row in rows if row["existed_at_5y_start"]]
    eligible.sort(key=lambda row: row["quote_volume_5y"], reverse=True)
    selected = []
    for idx, row in enumerate(eligible[: args.top], start=1):
        selected.append({**row, "rank_by_5y_quote_volume": idx})

    args.out.mkdir(parents=True, exist_ok=True)
    free_gib = disk_usage(args.out).free / (1024**3)
    estimated_gib = args.top * (args.lookback_days / 365.0) * 0.02
    if args.download and free_gib - estimated_gib < args.min_free_gib_after:
        raise SystemExit(
            f"not enough disk: free_gib={free_gib:.2f}, estimated_gib={estimated_gib:.2f}, "
            f"min_free_gib_after={args.min_free_gib_after:.2f}"
        )

    candle_paths: dict[str, str] = {}
    if args.download:
        interval_ms = INTERVAL_MS[args.interval]
        for row in selected:
            symbol = str(row["symbol"])
            path = args.out / f"{symbol}_{args.interval}.csv.gz"
            if args.reuse_existing and path.exists() and path.stat().st_size > 0 and _candle_file_usable(path):
                last_existing_open_ms = _last_candle_open_ms(path)
                if last_existing_open_ms is not None and last_existing_open_ms >= end_ms - coverage_grace_ms:
                    candle_paths[symbol] = str(path)
                    continue
            rows_written = _write_candles_from_public_archives(
                symbol=symbol,
                interval=args.interval,
                path=path,
                start_ms=start_ms,
                end_ms=end_ms,
                start=start,
                end=end,
            )
            last_open_ms = _last_candle_open_ms(path) if rows_written > 0 else None
            if last_open_ms is not None and last_open_ms < end_ms - interval_ms * 2:
                rows_written += _append_candles_from_public_api(
                    symbol=symbol,
                    interval=args.interval,
                    path=path,
                    start_ms=last_open_ms + interval_ms,
                    end_ms=end_ms,
                    client=kline_client,
                )
            if rows_written == 0:
                rows_written = _write_candles_from_public_api(
                    symbol=symbol,
                    interval=args.interval,
                    path=path,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    client=kline_client,
                )
            if rows_written > 0:
                candle_paths[symbol] = str(path)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "research_only_mechanical_halal_prescreen_not_fatwa",
        "top": args.top,
        "search_limit": args.search_limit,
        "interval": args.interval,
        "lookback_days": args.lookback_days,
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "download": args.download,
        "free_gib_before": free_gib,
        "ranked_candidates": rows,
        "selected_symbols": selected,
        "candle_paths": candle_paths,
        "note": "Selected by summed actual daily quote volume over lookback among mechanically pre-screened USDT spot pairs that existed at window start.",
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"manifest": str(args.manifest), "selected": selected, "candle_paths": candle_paths}, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
