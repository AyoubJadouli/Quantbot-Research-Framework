#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import time
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import websockets
import yaml


def _load_config(path: Path) -> tuple[str, list[str], Path]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    symbols = [str(symbol).upper() for symbol in raw.get("symbols", [])][:10]
    if len(symbols) != 10:
        raise ValueError("AegisFlow recorder requires exactly 10 symbols")
    stream_base = str(raw.get("stream_base", "wss://data-stream.binance.vision")).rstrip("/")
    output_dir = Path(raw.get("recorder", {}).get("output_directory", "data/raw/aegis-flow-l2"))
    return stream_base, symbols, output_dir


def _stream_url(stream_base: str, symbols: list[str]) -> str:
    streams: list[str] = []
    for symbol in symbols:
        lower = symbol.lower()
        streams.extend((f"{lower}@depth20@100ms", f"{lower}@aggTrade"))
    return f"{stream_base}/stream?streams={'/'.join(streams)}&timeUnit=MICROSECOND"


def _normalize(message: str, received_at_ns: int) -> dict[str, object] | None:
    envelope = json.loads(message)
    stream = str(envelope.get("stream", ""))
    data = envelope.get("data", {})
    if not isinstance(data, dict):
        return None
    symbol = stream.split("@", maxsplit=1)[0].upper()
    if "@depth20" in stream:
        return {
            "kind": "depth20",
            "symbol": symbol,
            "received_at_ns": received_at_ns,
            "last_update_id": int(data.get("lastUpdateId", 0)),
            "bids": data.get("bids", []),
            "asks": data.get("asks", []),
        }
    if "@aggTrade" in stream:
        return {
            "kind": "agg_trade",
            "symbol": symbol,
            "received_at_ns": received_at_ns,
            "event_time_us": int(data.get("E", 0)),
            "trade_time_us": int(data.get("T", 0)),
            "aggregate_trade_id": int(data.get("a", 0)),
            "price": str(data.get("p", "0")),
            "quantity": str(data.get("q", "0")),
            "buyer_is_maker": bool(data.get("m", False)),
        }
    return None


async def _record(url: str, output: Path, duration_seconds: float) -> dict[str, object]:
    started_monotonic = time.monotonic()
    started_at = datetime.now(UTC)
    counts = {"depth20": 0, "agg_trade": 0}
    first_received_ns: int | None = None
    last_received_ns: int | None = None
    reconnects = 0
    output.parent.mkdir(parents=True, exist_ok=True)

    with gzip.open(output, "wt", encoding="utf-8") as handle:
        while duration_seconds <= 0 or time.monotonic() - started_monotonic < duration_seconds:
            try:
                async with websockets.connect(
                    url,
                    ping_interval=20,
                    ping_timeout=60,
                    close_timeout=5,
                    max_size=None,
                ) as websocket:
                    while (
                        duration_seconds <= 0
                        or time.monotonic() - started_monotonic < duration_seconds
                    ):
                        remaining = (
                            1.0
                            if duration_seconds <= 0
                            else max(
                                0.05,
                                min(1.0, duration_seconds - (time.monotonic() - started_monotonic)),
                            )
                        )
                        try:
                            message = await asyncio.wait_for(websocket.recv(), timeout=remaining)
                        except TimeoutError:
                            continue
                        received_at_ns = time.time_ns()
                        record = _normalize(str(message), received_at_ns)
                        if record is None:
                            continue
                        kind = str(record["kind"])
                        counts[kind] += 1
                        first_received_ns = first_received_ns or received_at_ns
                        last_received_ns = received_at_ns
                        handle.write(json.dumps(record, sort_keys=True) + "\n")
                        if sum(counts.values()) % 1000 == 0:
                            handle.flush()
            except (OSError, websockets.WebSocketException):
                reconnects += 1
                if (
                    duration_seconds > 0
                    and time.monotonic() - started_monotonic >= duration_seconds
                ):
                    break
                await asyncio.sleep(1)

    digest = sha256(output.read_bytes()).hexdigest()
    return {
        "mode": "public_data_only",
        "paper_only": True,
        "started_at": started_at.isoformat(),
        "completed_at": datetime.now(UTC).isoformat(),
        "duration_seconds": time.monotonic() - started_monotonic,
        "counts": counts,
        "first_received_ns": first_received_ns,
        "last_received_ns": last_received_ns,
        "reconnects": reconnects,
        "sha256": digest,
        "data_file": str(output),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Record public Binance Spot depth20 and aggregate trades for AegisFlow research."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/aegis-flow.high-selectivity.research.yaml"),
    )
    parser.add_argument(
        "--duration-seconds",
        type=float,
        default=0,
        help="Zero records until interrupted.",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    stream_base, symbols, output_dir = _load_config(args.config)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = args.out or output_dir / f"aegis-flow-l2-{timestamp}.jsonl.gz"
    manifest = output.with_suffix(output.suffix + ".manifest.json")
    try:
        result = asyncio.run(
            _record(_stream_url(stream_base, symbols), output, args.duration_seconds)
        )
    except KeyboardInterrupt:
        print("recording interrupted before manifest finalization", flush=True)
        return 130
    result["symbols"] = symbols
    manifest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    print(f"manifest: {manifest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
