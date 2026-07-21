from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any, Literal
from zipfile import BadZipFile, ZipFile

import pandas as pd
import requests

PUBLIC_SPOT_ARCHIVE_BASE = "https://data.binance.vision/data/spot"
SUPPORTED_INTERVALS = frozenset(
    {
        "1s",
        "1m",
        "3m",
        "5m",
        "15m",
        "30m",
        "1h",
        "2h",
        "4h",
        "6h",
        "8h",
        "12h",
        "1d",
        "3d",
        "1w",
        "1mo",
    }
)
TRANSIENT_STATUS_CODES = frozenset({408, 425, 429, 500, 502, 503, 504})
RAW_KLINE_COLUMNS = (
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trade_count",
    "taker_base",
    "taker_quote",
    "ignore",
)
OUTPUT_COLUMNS = (
    "timestamp",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trade_count",
    "taker_base",
    "taker_quote",
)


@dataclass(frozen=True, slots=True)
class ArchiveSourceFile:
    kind: Literal["monthly", "daily"]
    period: str
    url: str
    path: str
    sha256: str
    size: int


@dataclass(frozen=True)
class PublicArchiveLoadResult:
    """A half-open UTC slice of official public Binance Spot klines."""

    candles: pd.DataFrame
    missing_days: tuple[str, ...]
    source_files: tuple[ArchiveSourceFile, ...]

    @property
    def frame(self) -> pd.DataFrame:
        """Alias useful to callers that treat the result as a generic data frame."""

        return self.candles


HttpGet = Callable[..., Any]


def _utc_bound(value: str | pd.Timestamp, name: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError(f"{name} must include an explicit timezone")
    return timestamp.tz_convert("UTC")


def _validate_symbol(symbol: str) -> str:
    normalized = symbol.strip().upper()
    if re.fullmatch(r"[A-Z0-9]{2,30}", normalized) is None:
        raise ValueError("symbol must contain only 2-30 ASCII letters or digits")
    return normalized


def _validate_interval(interval: str) -> str:
    if interval not in SUPPORTED_INTERVALS:
        raise ValueError(f"unsupported Binance Spot kline interval: {interval}")
    return interval


def _month_starts(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    final_inclusive = end - pd.Timedelta(nanoseconds=1)
    cursor = pd.Timestamp(year=start.year, month=start.month, day=1, tz="UTC")
    final = pd.Timestamp(
        year=final_inclusive.year,
        month=final_inclusive.month,
        day=1,
        tz="UTC",
    )
    months: list[pd.Timestamp] = []
    while cursor <= final:
        months.append(cursor)
        cursor = cursor + pd.offsets.MonthBegin(1)
    return months


def _days_in_overlap(
    month: pd.Timestamp,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> list[pd.Timestamp]:
    month_end = month + pd.offsets.MonthBegin(1)
    cursor = max(month, start.floor("D"))
    final = min(month_end, end)
    days: list[pd.Timestamp] = []
    while cursor < final:
        days.append(cursor)
        cursor += pd.Timedelta(days=1)
    return days


def _retry_delay(response: Any | None, base_seconds: float, attempt: int) -> float:
    retry_after = None if response is None else response.headers.get("Retry-After")
    if retry_after is not None:
        try:
            return max(float(retry_after), 0.0)
        except (TypeError, ValueError):
            pass
    return base_seconds * float(1 << attempt)


def _fetch_archive(
    *,
    url: str,
    path: Path,
    timeout_seconds: float,
    max_retries: int,
    backoff_seconds: float,
    http_get: HttpGet,
) -> bytes | None:
    if path.exists() and path.stat().st_size > 0:
        return path.read_bytes()

    for attempt in range(max_retries + 1):
        response = None
        try:
            response = http_get(url, timeout=timeout_seconds)
            if response.status_code == 404:
                return None
            if response.status_code not in TRANSIENT_STATUS_CODES:
                response.raise_for_status()
                payload = bytes(response.content)
                if not payload:
                    raise ValueError(f"empty public archive response: {url}")
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(path.suffix + ".part")
                temporary.write_bytes(payload)
                temporary.replace(path)
                return payload
        except requests.RequestException:
            if attempt >= max_retries:
                raise
        if attempt >= max_retries:
            status = None if response is None else response.status_code
            raise requests.HTTPError(
                f"public archive request failed after {max_retries + 1} attempts: "
                f"status={status}, url={url}",
                response=response,
            )
        time.sleep(_retry_delay(response, backoff_seconds, attempt))
    raise RuntimeError("unreachable public archive retry state")


def _timestamp_unit(values: pd.Series) -> Literal["ms", "us"]:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        raise ValueError("public kline archive contains no valid open timestamps")
    return "us" if float(numeric.abs().median()) >= 100_000_000_000_000 else "ms"


def _parse_archive(payload: bytes, symbol: str) -> pd.DataFrame:
    try:
        with ZipFile(BytesIO(payload)) as archive:
            members = sorted(name for name in archive.namelist() if name.lower().endswith(".csv"))
            if not members:
                raise ValueError("public kline archive contains no CSV member")
            raw = pd.read_csv(
                archive.open(members[0]),
                header=None,
                names=RAW_KLINE_COLUMNS,
                usecols=range(len(RAW_KLINE_COLUMNS)),
            )
    except BadZipFile as exc:
        raise ValueError("invalid public kline ZIP archive") from exc

    unit = _timestamp_unit(raw["open_time"])
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                pd.to_numeric(raw["open_time"], errors="coerce"),
                unit=unit,
                utc=True,
                errors="coerce",
            ),
            "symbol": symbol,
        }
    )
    numeric_columns = (
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "trade_count",
        "taker_base",
        "taker_quote",
    )
    for column in numeric_columns:
        frame[column] = pd.to_numeric(raw[column], errors="coerce")
    frame = frame.dropna(subset=["timestamp", "open", "high", "low", "close", "volume"])
    frame["trade_count"] = frame["trade_count"].astype("int64")
    return frame[list(OUTPUT_COLUMNS)]


def _source_metadata(
    *,
    payload: bytes,
    kind: Literal["monthly", "daily"],
    period: str,
    url: str,
    path: Path,
) -> ArchiveSourceFile:
    return ArchiveSourceFile(
        kind=kind,
        period=period,
        url=url,
        path=str(path),
        sha256=sha256(payload).hexdigest(),
        size=len(payload),
    )


def _empty_candles() -> pd.DataFrame:
    return pd.DataFrame(columns=OUTPUT_COLUMNS)


def load_spot_klines(
    *,
    symbol: str,
    interval: str,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    cache_dir: str | Path,
    base_url: str = PUBLIC_SPOT_ARCHIVE_BASE,
    timeout_seconds: float = 30.0,
    max_retries: int = 3,
    backoff_seconds: float = 0.5,
    http_get: HttpGet | None = None,
) -> PublicArchiveLoadResult:
    """Load official public Spot klines for the half-open UTC interval ``[start, end)``.

    Monthly archives are preferred. When a monthly archive is not published (HTTP 404),
    only the overlapping daily archives are requested. No authenticated API or order path
    is used.
    """

    normalized_symbol = _validate_symbol(symbol)
    normalized_interval = _validate_interval(interval)
    lower = _utc_bound(start, "start")
    upper = _utc_bound(end, "end")
    if upper <= lower:
        raise ValueError("end must be later than start")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    if max_retries < 0:
        raise ValueError("max_retries must be non-negative")
    if backoff_seconds < 0:
        raise ValueError("backoff_seconds must be non-negative")

    get = http_get or requests.get
    root = Path(cache_dir) / normalized_symbol
    archive_base = base_url.rstrip("/")
    frames: list[pd.DataFrame] = []
    missing_days: list[str] = []
    source_files: list[ArchiveSourceFile] = []

    for month in _month_starts(lower, upper):
        month_name = month.strftime("%Y-%m")
        filename = f"{normalized_symbol}-{normalized_interval}-{month_name}.zip"
        url = (
            f"{archive_base}/monthly/klines/{normalized_symbol}/"
            f"{normalized_interval}/{filename}"
        )
        path = root / filename
        payload = _fetch_archive(
            url=url,
            path=path,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            backoff_seconds=backoff_seconds,
            http_get=get,
        )
        if payload is not None:
            frames.append(_parse_archive(payload, normalized_symbol))
            source_files.append(
                _source_metadata(
                    payload=payload,
                    kind="monthly",
                    period=month_name,
                    url=url,
                    path=path,
                )
            )
            continue

        for day in _days_in_overlap(month, lower, upper):
            day_name = day.strftime("%Y-%m-%d")
            filename = f"{normalized_symbol}-{normalized_interval}-{day_name}.zip"
            url = (
                f"{archive_base}/daily/klines/{normalized_symbol}/"
                f"{normalized_interval}/{filename}"
            )
            path = root / filename
            payload = _fetch_archive(
                url=url,
                path=path,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
                backoff_seconds=backoff_seconds,
                http_get=get,
            )
            if payload is None:
                missing_days.append(day_name)
                continue
            frames.append(_parse_archive(payload, normalized_symbol))
            source_files.append(
                _source_metadata(
                    payload=payload,
                    kind="daily",
                    period=day_name,
                    url=url,
                    path=path,
                )
            )

    if not frames:
        candles = _empty_candles()
    else:
        candles = pd.concat(frames, ignore_index=True)
        candles = candles[
            (candles["timestamp"] >= lower) & (candles["timestamp"] < upper)
        ]
        candles = (
            candles.drop_duplicates(subset=["timestamp"], keep="last")
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
    return PublicArchiveLoadResult(
        candles=candles,
        missing_days=tuple(sorted(set(missing_days))),
        source_files=tuple(source_files),
    )
