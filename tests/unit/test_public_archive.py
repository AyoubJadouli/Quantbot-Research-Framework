from __future__ import annotations

import csv
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import requests

from quantbot.data.public_archive import OUTPUT_COLUMNS, load_spot_klines


def _kline_row(open_time: int, close: str, trade_count: int = 7) -> list[object]:
    return [
        open_time,
        "100.0",
        "102.0",
        "99.0",
        close,
        "12.5",
        open_time + 59_999,
        "1262.5",
        trade_count,
        "6.0",
        "606.0",
        "0",
    ]


def _zip_rows(filename: str, rows: list[list[object]]) -> bytes:
    text = StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerows(rows)
    payload = BytesIO()
    with ZipFile(payload, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(filename, text.getvalue())
    return payload.getvalue()


def _response(status: int, content: bytes = b"") -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = content
    response.headers = {}
    response.url = "https://data.binance.vision/test"
    return response


def test_monthly_cache_parses_milliseconds_filters_bounds_and_deduplicates(
    tmp_path: Path,
) -> None:
    start = pd.Timestamp("2025-04-01T00:00:00Z")
    end = pd.Timestamp("2025-04-01T00:02:00Z")
    start_ms = int(start.timestamp() * 1_000)
    payload = _zip_rows(
        "BTCUSDT-1m-2025-04.csv",
        [
            _kline_row(start_ms - 60_000, "98.0"),
            _kline_row(start_ms, "100.5", trade_count=8),
            _kline_row(start_ms, "101.5", trade_count=9),
            _kline_row(start_ms + 60_000, "102.5", trade_count=10),
            _kline_row(start_ms + 120_000, "103.5"),
        ],
    )
    archive_path = (
        tmp_path
        / "cache"
        / "BTCUSDT"
        / "BTCUSDT-1m-2025-04.zip"
    )
    archive_path.parent.mkdir(parents=True)
    archive_path.write_bytes(payload)

    def unexpected_get(*args: object, **kwargs: object) -> requests.Response:
        raise AssertionError("a valid cached monthly archive must avoid the network")

    result = load_spot_klines(
        symbol="btcusdt",
        interval="1m",
        start=start,
        end=end,
        cache_dir=tmp_path / "cache",
        http_get=unexpected_get,
    )

    assert list(result.candles.columns) == list(OUTPUT_COLUMNS)
    assert result.candles["timestamp"].tolist() == [
        start,
        start + pd.Timedelta(minutes=1),
    ]
    assert result.candles["symbol"].tolist() == ["BTCUSDT", "BTCUSDT"]
    assert result.candles["close"].tolist() == [101.5, 102.5]
    assert result.candles["trade_count"].tolist() == [9, 10]
    assert result.missing_days == ()
    assert len(result.source_files) == 1
    source = result.source_files[0]
    assert source.kind == "monthly"
    assert source.period == "2025-04"
    assert source.path == str(archive_path)
    assert source.size == len(payload)
    assert source.sha256 == sha256(payload).hexdigest()
    assert "/data/spot/monthly/klines/BTCUSDT/1m/" in source.url


def test_daily_fallback_parses_microseconds_retries_and_reports_missing_days(
    tmp_path: Path,
) -> None:
    start = pd.Timestamp("2025-04-01T00:00:00Z")
    end = pd.Timestamp("2025-04-03T00:00:00Z")
    start_us = int(start.timestamp() * 1_000_000)
    payload = _zip_rows(
        "ETHUSDT-1m-2025-04-01.csv",
        [
            _kline_row(start_us, "200.5", trade_count=11),
            _kline_row(start_us + 60_000_000, "201.5", trade_count=12),
        ],
    )
    calls: dict[str, int] = {}

    def fake_get(url: str, *, timeout: float) -> requests.Response:
        assert timeout == 2.0
        calls[url] = calls.get(url, 0) + 1
        if "/monthly/" in url:
            return _response(404)
        if url.endswith("2025-04-01.zip"):
            if calls[url] == 1:
                return _response(503)
            return _response(200, payload)
        if url.endswith("2025-04-02.zip"):
            return _response(404)
        raise AssertionError(f"unexpected archive URL: {url}")

    result = load_spot_klines(
        symbol="ETHUSDT",
        interval="1m",
        start=start,
        end=end,
        cache_dir=tmp_path / "cache",
        timeout_seconds=2.0,
        max_retries=1,
        backoff_seconds=0.0,
        http_get=fake_get,
    )

    assert result.candles["timestamp"].tolist() == [
        start,
        start + pd.Timedelta(minutes=1),
    ]
    assert result.candles["close"].tolist() == [200.5, 201.5]
    assert result.candles["taker_base"].tolist() == [6.0, 6.0]
    assert result.candles["taker_quote"].tolist() == [606.0, 606.0]
    assert result.missing_days == ("2025-04-02",)
    assert len(result.source_files) == 1
    source = result.source_files[0]
    assert source.kind == "daily"
    assert source.period == "2025-04-01"
    assert source.size == len(payload)
    assert source.sha256 == sha256(payload).hexdigest()
    assert Path(source.path).parent.name == "ETHUSDT"
    assert Path(source.path).read_bytes() == payload
    daily_url = next(url for url in calls if url.endswith("2025-04-01.zip"))
    assert calls[daily_url] == 2
