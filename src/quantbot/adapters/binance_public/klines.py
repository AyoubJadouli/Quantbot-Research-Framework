from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

import requests

from quantbot.adapters.replay.recorder import write_events
from quantbot.domain.events import EventEnvelope


PUBLIC_REST_BASE = "https://data-api.binance.vision"
INTERVAL_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}


class BinancePublicKlineClient:
    def __init__(self, rest_base: str = PUBLIC_REST_BASE, timeout_seconds: float = 12.0) -> None:
        self.rest_base = rest_base.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def klines(
        self,
        symbol: str,
        interval: str = "1m",
        limit: int = 1000,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
    ) -> list[list[Any]]:
        params: dict[str, object] = {"symbol": symbol.upper(), "interval": interval, "limit": limit}
        if start_time_ms is not None:
            params["startTime"] = start_time_ms
        if end_time_ms is not None:
            params["endTime"] = end_time_ms
        response = requests.get(
            f"{self.rest_base}/api/v3/klines",
            params=params,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, list):
            raise ValueError("klines response must be a JSON array")
        return [row for row in data if isinstance(row, list)]

    def klines_between(
        self,
        symbol: str,
        interval: str,
        start_time_ms: int,
        end_time_ms: int,
        page_limit: int = 1000,
        max_rows: int | None = None,
        progress_callback: Callable[[str, int, int], None] | None = None,
    ) -> list[list[Any]]:
        interval_ms = INTERVAL_MS.get(interval)
        if interval_ms is None:
            raise ValueError(f"unsupported interval for pagination: {interval}")
        rows: list[list[Any]] = []
        cursor = start_time_ms
        while cursor <= end_time_ms:
            page = self.klines(
                symbol=symbol,
                interval=interval,
                limit=min(page_limit, 1000),
                start_time_ms=cursor,
                end_time_ms=end_time_ms,
            )
            if not page:
                break
            rows.extend(page)
            if progress_callback is not None:
                progress_callback(symbol.upper(), len(rows), int(page[-1][0]))
            if max_rows is not None and len(rows) >= max_rows:
                return rows[:max_rows]
            last_open = int(page[-1][0])
            next_cursor = last_open + interval_ms
            if next_cursor <= cursor:
                break
            cursor = next_cursor
            if len(page) < min(page_limit, 1000):
                break
        return rows


def _utc_from_ms(value: object) -> datetime:
    return datetime.fromtimestamp(int(value) / 1000, tz=timezone.utc)


def _event(
    event_type: str,
    symbol: str,
    ts: datetime,
    seq: int,
    payload: dict[str, object],
) -> EventEnvelope:
    return EventEnvelope.create(
        event_type=event_type,
        symbol=symbol,
        exchange_time=ts,
        local_receive_time=ts,
        monotonic_ns=seq * 1_000_000,
        sequence=seq,
        source="binance_public_klines",
        payload=payload,
        replay=False,
        trace_id=f"public-{symbol}-{seq}",
        correlation_id=f"public-{symbol}",
        event_id=f"public-{symbol}-{seq}-{event_type}",
    )


def kline_rows_to_events(symbol: str, rows: list[list[Any]]) -> list[EventEnvelope]:
    events: list[EventEnvelope] = []
    seq = 1
    previous_close: Decimal | None = None
    for row in rows:
        if len(row) < 8:
            continue
        ts = _utc_from_ms(row[0])
        open_price = Decimal(str(row[1]))
        high = Decimal(str(row[2]))
        low = Decimal(str(row[3]))
        close = Decimal(str(row[4]))
        volume = Decimal(str(row[5]))
        quote_volume = Decimal(str(row[7]))
        trade_sign = 0
        if previous_close is not None:
            trade_sign = 1 if close >= previous_close else -1
        elif close >= open_price:
            trade_sign = 1
        else:
            trade_sign = -1
        spread_bps = Decimal("6")
        spread = close * spread_bps / Decimal("10000")
        bid = close - spread / Decimal("2")
        ask = close + spread / Decimal("2")
        bid_qty = max(volume * Decimal("2"), Decimal("0.00000001"))
        ask_qty = max(volume * Decimal("1.8"), Decimal("0.00000001"))
        candle_payload = {
            "open": str(open_price),
            "high": str(high),
            "low": str(low),
            "close": str(close),
            "volume": str(volume),
            "quote_volume": str(quote_volume),
            "regime": "public_kline",
            "stale": False,
            "missing_hint": False,
        }
        events.append(_event("candle", symbol, ts, seq, candle_payload))
        seq += 1
        events.append(
            _event(
                "book_ticker",
                symbol,
                ts,
                seq,
                {
                    "bid_price": str(bid),
                    "bid_qty": str(bid_qty),
                    "ask_price": str(ask),
                    "ask_qty": str(ask_qty),
                    "levels": [[str(bid), str(bid_qty)], [str(ask), str(ask_qty)]],
                },
            )
        )
        seq += 1
        events.append(
            _event(
                "agg_trade",
                symbol,
                ts,
                seq,
                {
                    "price": str(close),
                    "qty": str(max(volume / Decimal("3"), Decimal("0.00000001"))),
                    "side_sign": trade_sign,
                    "quote_qty": str(max(quote_volume / Decimal("3"), Decimal("0.00000001"))),
                },
            )
        )
        seq += 1
        previous_close = close
    return events


def download_public_kline_replay(
    symbol: str,
    out: str | Path,
    interval: str = "1m",
    limit: int = 1000,
    start_time_ms: int | None = None,
    end_time_ms: int | None = None,
    client: BinancePublicKlineClient | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> Path:
    public_client = client or BinancePublicKlineClient()
    if start_time_ms is not None and end_time_ms is not None:
        if progress_callback is None:
            rows = public_client.klines_between(
                symbol=symbol,
                interval=interval,
                start_time_ms=start_time_ms,
                end_time_ms=end_time_ms,
                max_rows=limit,
            )
        else:
            rows = public_client.klines_between(
                symbol=symbol,
                interval=interval,
                start_time_ms=start_time_ms,
                end_time_ms=end_time_ms,
                max_rows=limit,
                progress_callback=progress_callback,
            )
    else:
        rows = public_client.klines(symbol=symbol, interval=interval, limit=limit)
    events = kline_rows_to_events(symbol.upper(), rows)
    if not events:
        raise ValueError(f"no public kline events for {symbol}")
    return write_events(out, events)
