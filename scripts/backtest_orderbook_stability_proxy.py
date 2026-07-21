#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import requests
import yaml

from quantbot.research.orderbook_stability_proxy import ProxyBacktestConfig, run_proxy_backtest


BASE_URL = "https://data.binance.vision/data/spot"
KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trade_count", "taker_base", "taker_quote", "ignore",
]


def _month_starts(start: date, end: date) -> list[date]:
    cursor = start.replace(day=1)
    months: list[date] = []
    while cursor <= end:
        months.append(cursor)
        cursor = date(cursor.year + (cursor.month == 12), 1 if cursor.month == 12 else cursor.month + 1, 1)
    return months


def _month_end(month: date) -> date:
    following = date(month.year + (month.month == 12), 1 if month.month == 12 else month.month + 1, 1)
    return following - timedelta(days=1)


def _fetch_zip(url: str, cache_path: Path) -> bytes | None:
    if cache_path.exists():
        return cache_path.read_bytes()
    response = requests.get(url, timeout=30)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(response.content)
    return response.content


def _parse_zip(payload: bytes) -> pd.DataFrame:
    with ZipFile(BytesIO(payload)) as archive:
        member = next(name for name in archive.namelist() if name.endswith(".csv"))
        frame = pd.read_csv(archive.open(member), header=None, names=KLINE_COLUMNS)
    timestamps = pd.to_numeric(frame["open_time"], errors="coerce")
    unit = "us" if timestamps.dropna().median() > 100_000_000_000_000 else "ms"
    frame.index = pd.to_datetime(timestamps, unit=unit, utc=True)
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame[["open", "high", "low", "close", "volume"]].dropna()


def _load_symbol(symbol: str, start: date, end: date, cache_dir: Path) -> tuple[str, pd.DataFrame, list[str]]:
    pieces: list[pd.DataFrame] = []
    missing: list[str] = []
    for month in _month_starts(start, end):
        month_name = f"{month.year:04d}-{month.month:02d}"
        filename = f"{symbol}-1m-{month_name}.zip"
        url = f"{BASE_URL}/monthly/klines/{symbol}/1m/{filename}"
        payload = _fetch_zip(url, cache_dir / filename)
        if payload is not None:
            pieces.append(_parse_zip(payload))
            continue
        day = max(start, month)
        final_day = min(end, _month_end(month))
        while day <= final_day:
            day_name = day.isoformat()
            filename = f"{symbol}-1m-{day_name}.zip"
            url = f"{BASE_URL}/daily/klines/{symbol}/1m/{filename}"
            payload = _fetch_zip(url, cache_dir / filename)
            if payload is None:
                missing.append(day_name)
            else:
                pieces.append(_parse_zip(payload))
            day += timedelta(days=1)
    if not pieces:
        return symbol, pd.DataFrame(), missing
    frame = pd.concat(pieces).sort_index()
    lower = pd.Timestamp(start, tz="UTC")
    upper = pd.Timestamp(end + timedelta(days=1), tz="UTC")
    return symbol, frame[(frame.index >= lower) & (frame.index < upper)], missing


def _symbols_from_config(path: Path) -> list[str]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [str(symbol).upper() for symbol in raw.get("symbols", [])][:10]


def _write_outputs(
    out: Path,
    summary: dict[str, object],
    trades: pd.DataFrame,
    attempts: pd.DataFrame,
    equity: pd.DataFrame,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    trades.to_csv(out / "trades.csv", index=False)
    attempts.to_csv(out / "attempts.csv", index=False)
    if not equity.empty:
        daily = equity.set_index("timestamp")["equity"].resample("1D").last().dropna().reset_index()
    else:
        daily = equity
    daily.to_csv(out / "daily_equity.csv", index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Optimistic OHLC proxy for the order-book stability strategy.")
    parser.add_argument("--start", default="2026-04-01")
    parser.add_argument("--end", default="2026-06-30", help="Inclusive date.")
    parser.add_argument("--config", type=Path, default=Path("config/orderbook-stability-sim.example.yaml"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/private/tmp/quantbot-binance-1m"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("labs/results/orderbook-stability-proxy-2026-04-01_2026-06-30"),
    )
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    if end < start:
        raise SystemExit("--end must be on or after --start")
    symbols = _symbols_from_config(args.config)
    if len(symbols) != 10:
        raise SystemExit("configuration must provide exactly ten symbols")

    frames: dict[str, pd.DataFrame] = {}
    missing_by_symbol: dict[str, list[str]] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {
            executor.submit(_load_symbol, symbol, start, end, args.cache_dir): symbol
            for symbol in symbols
        }
        for future in as_completed(futures):
            symbol, frame, missing = future.result()
            if not frame.empty:
                frames[symbol] = frame
            missing_by_symbol[symbol] = missing
            print(f"loaded {symbol}: {len(frame):,} minutes; missing_days={len(missing)}", flush=True)

    decision_start = pd.Timestamp(start, tz="UTC")
    end_exclusive = pd.Timestamp(end + timedelta(days=1), tz="UTC")
    # Stop new entries five hours early so the one-hour pending and four-hour
    # holding windows are fully observed inside the requested period.
    entry_cutoff = end_exclusive - timedelta(hours=5)
    config = ProxyBacktestConfig()
    summary, trades, attempts, equity = run_proxy_backtest(
        frames,
        decision_start=decision_start,
        decision_end=end_exclusive,
        entry_cutoff=entry_cutoff,
        config=config,
    )
    summary.update(
        {
            "requested_end_inclusive": end.isoformat(),
            "configured_symbols": symbols,
            "available_symbols": sorted(frames),
            "missing_days_by_symbol": missing_by_symbol,
            "source": "official Binance public one-minute kline archive",
            "source_base_url": BASE_URL,
        }
    )
    _write_outputs(args.out, summary, trades, attempts, equity)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    print(f"artifacts: {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
