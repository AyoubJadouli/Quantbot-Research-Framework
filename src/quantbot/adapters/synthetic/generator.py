from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
import gzip
import json
import random
from typing import Iterable

from quantbot.domain.events import EventEnvelope


def _env(event_type: str, symbol: str, ts: datetime, seq: int, payload: dict[str, object]) -> EventEnvelope:
    return EventEnvelope.create(
        event_type=event_type,
        symbol=symbol,
        exchange_time=ts,
        local_receive_time=ts + timedelta(milliseconds=5),
        monotonic_ns=seq * 1_000_000,
        sequence=seq,
        source="offline_synthetic",
        payload=payload,
        trace_id=f"synthetic-{symbol}-{seq}",
        correlation_id=f"synthetic-{symbol}",
        event_id=f"synthetic-{symbol}-{seq}-{event_type}",
    )


def generate_events(symbol: str = "BTCUSDT", seed: int = 42, n: int = 600, start_price: Decimal = Decimal("50000")) -> list[EventEnvelope]:
    rng = random.Random(seed)  # nosec B311
    ts = datetime(2026, 1, 1, tzinfo=timezone.utc)
    price = float(start_price)
    events: list[EventEnvelope] = []
    seq = 1
    for i in range(n):
        if i < n * 0.25:
            drift, vol = 0.00025, 0.001
            regime = "trending"
        elif i < n * 0.50:
            drift, vol = -0.25 * ((price - float(start_price)) / float(start_price)), 0.0013
            regime = "mean_reverting"
        elif i < n * 0.75:
            drift, vol = 0.00005, 0.004
            regime = "high_volatility"
        else:
            drift, vol = -0.00005, 0.0015
            regime = "low_liquidity"
        if i == int(n * 0.70):
            price *= 1.025
            regime = "price_gap"
        ret = drift + rng.gauss(0, vol)
        open_p = price
        close = max(100.0, price * (1 + ret))
        high = max(open_p, close) * (1 + abs(rng.gauss(0, vol / 2)))
        low = min(open_p, close) * (1 - abs(rng.gauss(0, vol / 2)))
        volume = max(0.01, rng.lognormvariate(2.0, 0.7))
        if i > n * 0.75:
            volume *= 0.2
        spread_bps = 4 + (50 if i in {int(n * 0.58), int(n * 0.81)} else rng.random() * (8 if regime != "low_liquidity" else 30))
        spread = close * spread_bps / 10000.0
        bid = close - spread / 2
        ask = close + spread / 2
        candle_payload = {
            "open": f"{open_p:.8f}", "high": f"{high:.8f}", "low": f"{low:.8f}", "close": f"{close:.8f}",
            "volume": f"{volume:.8f}", "quote_volume": f"{volume * close:.8f}", "regime": regime,
            "stale": i in {int(n * 0.44)}, "missing_hint": i in {int(n * 0.33)},
        }
        events.append(_env("candle", symbol, ts, seq, candle_payload)); seq += 1
        book_payload = {"bid_price": f"{bid:.8f}", "bid_qty": f"{max(volume * 3, 0.01):.8f}", "ask_price": f"{ask:.8f}", "ask_qty": f"{max(volume * 2.7, 0.01):.8f}", "levels": [[f"{bid-j*spread:.8f}", f"{volume*(j+1):.8f}"] for j in range(3)]}
        events.append(_env("book_ticker", symbol, ts + timedelta(milliseconds=50), seq, book_payload)); seq += 1
        trade_sign = 1 if close >= open_p else -1
        trade_payload = {"price": f"{close:.8f}", "qty": f"{volume/3:.8f}", "side_sign": trade_sign, "quote_qty": f"{close*volume/3:.8f}"}
        events.append(_env("agg_trade", symbol, ts + timedelta(milliseconds=100), seq, trade_payload)); seq += 1
        if i == int(n * 0.33):
            seq += 2  # deliberate sequence gap
        if i == int(n * 0.42):
            events.append(events[-1])  # deliberate duplicate
        if i == int(n * 0.63):
            # out-of-order event timestamp and latency spike
            events.append(_env("network_fault", symbol, ts - timedelta(seconds=5), seq, {"fault": "out_of_order_latency_spike"})); seq += 1
        price = close
        ts += timedelta(seconds=1)
    return events


def write_events(events: Iterable[EventEnvelope], out: str | Path) -> Path:
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") if str(path).endswith(".gz") else path.open("w", encoding="utf-8") as fh:
        for event in events:
            fh.write(json.dumps(event.to_json_dict(), sort_keys=True) + "\n")
    return path


def generate_to_file(out: str | Path, symbol: str = "BTCUSDT", seed: int = 42, n: int = 600) -> Path:
    return write_events(generate_events(symbol=symbol, seed=seed, n=n), out)
