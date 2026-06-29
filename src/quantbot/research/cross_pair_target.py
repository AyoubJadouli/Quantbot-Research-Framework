from __future__ import annotations

import io
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import csv
import gzip
import json
import math
from pathlib import Path
from shutil import disk_usage
from typing import Any
import zipfile

import numpy as np
import pandas as pd
import requests

from quantbot.adapters.binance_public.klines import BinancePublicKlineClient, INTERVAL_MS
from quantbot.adapters.binance_public.universe_scan import (
    BinancePublicResearchClient,
    current_top_usdt_symbols,
    pre_screen_asset,
)
from quantbot.adapters.replay.recorder import read_events
from quantbot.data.features import events_to_frame
from quantbot.research.public_workflow import download_public_replays


@dataclass(frozen=True)
class CrossPairTargetParams:
    lookback_minutes: int
    min_momentum_bps: float
    min_volume_zscore: float
    stop_loss_bps: float
    volume_weight: float = 5.0
    liquidity_weight: float = 2.0
    target_gross_bps: float = 30.0
    roundtrip_fee_bps: float = 20.0
    max_hold_minutes: int = 60


PUBLIC_KLINE_ARCHIVE_BASE = "https://data.binance.vision/data/spot/monthly/klines"
CANDLE_COLUMNS = [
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
]


def select_halal_top_usdt_symbols(
    *,
    top: int = 50,
    search_limit: int = 200,
    client: BinancePublicResearchClient | None = None,
) -> list[dict[str, Any]]:
    public_client = client or BinancePublicResearchClient()
    symbols = current_top_usdt_symbols(public_client, limit=search_limit)
    selected: list[dict[str, Any]] = []
    for symbol in symbols:
        status, reason = pre_screen_asset(symbol.base_asset)
        if status != "needs_scholar_review":
            continue
        selected.append(
            {
                "rank": len(selected) + 1,
                "symbol": symbol.symbol,
                "base_asset": symbol.base_asset,
                "quote_asset": symbol.quote_asset,
                "quote_volume_24h": symbol.quote_volume_24h,
                "price_change_percent_24h": symbol.price_change_percent_24h,
                "halal_review_status": status,
                "pre_screen_reason": reason,
            }
        )
        if len(selected) >= top:
            break
    return selected


def _month_starts(start: datetime, end: datetime) -> list[datetime]:
    cursor = datetime(start.year, start.month, 1, tzinfo=timezone.utc)
    final = datetime(end.year, end.month, 1, tzinfo=timezone.utc)
    months: list[datetime] = []
    while cursor <= final:
        months.append(cursor)
        if cursor.month == 12:
            cursor = datetime(cursor.year + 1, 1, 1, tzinfo=timezone.utc)
        else:
            cursor = datetime(cursor.year, cursor.month + 1, 1, tzinfo=timezone.utc)
    return months


def _candle_file_usable(path: Path) -> bool:
    try:
        with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header != CANDLE_COLUMNS:
                return False
            return next(reader, None) is not None
    except (OSError, EOFError, gzip.BadGzipFile, UnicodeDecodeError):
        return False


def _last_candle_open_ms(path: Path) -> int | None:
    try:
        last_row: list[str] | None = None
        with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            next(reader, None)
            for row in reader:
                if row:
                    last_row = row
        return int(last_row[0]) if last_row else None
    except (OSError, EOFError, gzip.BadGzipFile, UnicodeDecodeError, ValueError):
        return None


def _download_public_archive_month(
    *,
    symbol: str,
    interval: str,
    month: datetime,
    timeout_seconds: float = 30.0,
) -> list[list[str]]:
    url = (
        f"{PUBLIC_KLINE_ARCHIVE_BASE}/{symbol.upper()}/{interval}/"
        f"{symbol.upper()}-{interval}-{month.year:04d}-{month.month:02d}.zip"
    )
    response = requests.get(url, timeout=timeout_seconds)
    if response.status_code == 404:
        return []
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        csv_names = [name for name in archive.namelist() if name.endswith(".csv")]
        if not csv_names:
            return []
        with archive.open(csv_names[0]) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            return [row[:12] for row in csv.reader(text) if len(row) >= 12]


def _write_candles_from_public_archives(
    *,
    symbol: str,
    interval: str,
    path: Path,
    start_ms: int,
    end_ms: int,
    start: datetime,
    end: datetime,
) -> int:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    rows_written = 0
    with gzip.open(tmp_path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CANDLE_COLUMNS)
        for month in _month_starts(start, end):
            rows = _download_public_archive_month(symbol=symbol, interval=interval, month=month)
            for row in rows:
                open_time = int(row[0])
                if start_ms <= open_time <= end_ms:
                    writer.writerow(row)
                    rows_written += 1
    if rows_written == 0:
        tmp_path.unlink(missing_ok=True)
        return 0
    tmp_path.replace(path)
    return rows_written


def _write_candles_from_public_api(
    *,
    symbol: str,
    interval: str,
    path: Path,
    start_ms: int,
    end_ms: int,
    client: BinancePublicKlineClient,
) -> int:
    interval_ms = INTERVAL_MS[interval]
    cursor = start_ms
    rows_written = 0
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp_path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CANDLE_COLUMNS)
        while cursor <= end_ms:
            page = client.klines(
                symbol=symbol,
                interval=interval,
                limit=1000,
                start_time_ms=cursor,
                end_time_ms=end_ms,
            )
            if not page:
                break
            for candle in page:
                writer.writerow(candle[:12])
            rows_written += len(page)
            last_open = int(page[-1][0])
            next_cursor = last_open + interval_ms
            if next_cursor <= cursor or len(page) < 1000:
                break
            cursor = next_cursor
    if rows_written == 0:
        tmp_path.unlink(missing_ok=True)
        return 0
    tmp_path.replace(path)
    return rows_written


def _append_candles_from_public_api(
    *,
    symbol: str,
    interval: str,
    path: Path,
    start_ms: int,
    end_ms: int,
    client: BinancePublicKlineClient,
) -> int:
    if start_ms > end_ms:
        return 0
    rows: list[list[Any]] = []
    interval_ms = INTERVAL_MS[interval]
    cursor = start_ms
    while cursor <= end_ms:
        page = client.klines(
            symbol=symbol,
            interval=interval,
            limit=1000,
            start_time_ms=cursor,
            end_time_ms=end_ms,
        )
        if not page:
            break
        rows.extend(page)
        last_open = int(page[-1][0])
        next_cursor = last_open + interval_ms
        if next_cursor <= cursor or len(page) < 1000:
            break
        cursor = next_cursor
    if not rows:
        return 0
    with gzip.open(path, "at", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        for candle in rows:
            writer.writerow(candle[:12])
    return len(rows)


def prepare_halal_top_replays(
    *,
    top: int = 50,
    search_limit: int = 200,
    out_dir: str | Path = Path("data/replays/public_1y_top_halal"),
    manifest_out: str | Path = Path("labs/results/cross_pair_target/halal_top_symbols.json"),
    interval: str = "1m",
    lookback_days: float = 365.0,
    limit_per_symbol: int = 525_600,
    reuse_existing: bool = True,
    download: bool = False,
    min_free_gib_after: float = 1.5,
    client: BinancePublicResearchClient | None = None,
) -> dict[str, Any]:
    selected = select_halal_top_usdt_symbols(top=top, search_limit=search_limit, client=client)
    manifest_path = Path(manifest_out)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    free_gib = disk_usage(out).free / (1024**3)
    estimated_replay_gib = top * 0.14
    if download and free_gib - estimated_replay_gib < min_free_gib_after:
        raise ValueError(
            f"not enough disk for {top} one-year 1m replay files: free_gib={free_gib:.2f}, "
            f"estimated_needed_gib={estimated_replay_gib:.2f}, min_free_gib_after={min_free_gib_after:.2f}"
        )
    replay_paths: dict[str, str] = {}
    if download:
        replay_paths = download_public_replays(
            [row["symbol"] for row in selected],
            out,
            interval=interval,
            limit=limit_per_symbol,
            lookback_days=lookback_days,
            reuse_existing=reuse_existing,
        )
    else:
        for row in selected:
            path = out / f"{row['symbol']}_{interval}.jsonl.gz"
            if path.exists():
                replay_paths[row["symbol"]] = str(path)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "top": top,
        "search_limit": search_limit,
        "interval": interval,
        "lookback_days": lookback_days,
        "download": download,
        "free_gib_before": free_gib,
        "symbols": selected,
        "replay_paths": replay_paths,
        "note": "Mechanical pre-screen shortlist only; not a fatwa or approval.",
    }
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return {**payload, "manifest_path": str(manifest_path)}


def prepare_halal_top_candles(
    *,
    top: int = 10,
    search_limit: int = 200,
    out_dir: str | Path = Path("data/klines/public_1y_top_halal"),
    manifest_out: str | Path = Path("labs/results/cross_pair_target/halal_top10_candles.json"),
    interval: str = "1m",
    lookback_days: float = 365.0,
    reuse_existing: bool = True,
    download: bool = False,
    min_free_gib_after: float = 1.0,
    universe_client: BinancePublicResearchClient | None = None,
    kline_client: BinancePublicKlineClient | None = None,
) -> dict[str, Any]:
    selected = select_halal_top_usdt_symbols(top=top, search_limit=search_limit, client=universe_client)
    manifest_path = Path(manifest_out)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    free_gib = disk_usage(out).free / (1024**3)
    estimated_gib = top * 0.02
    if download and free_gib - estimated_gib < min_free_gib_after:
        raise ValueError(
            f"not enough disk for {top} compact candle files: free_gib={free_gib:.2f}, "
            f"estimated_needed_gib={estimated_gib:.2f}, min_free_gib_after={min_free_gib_after:.2f}"
        )
    candle_paths: dict[str, str] = {}
    if download:
        client = kline_client or BinancePublicKlineClient(timeout_seconds=20.0)
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=lookback_days)
        start_ms = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)
        interval_ms = INTERVAL_MS[interval]
        for row in selected:
            symbol = row["symbol"]
            path = out / f"{symbol}_{interval}.csv.gz"
            if reuse_existing and path.exists() and path.stat().st_size > 0 and _candle_file_usable(path):
                candle_paths[symbol] = str(path)
                continue
            rows_written = 0
            if kline_client is None:
                rows_written = _write_candles_from_public_archives(
                    symbol=symbol,
                    interval=interval,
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
                        interval=interval,
                        path=path,
                        start_ms=last_open_ms + interval_ms,
                        end_ms=end_ms,
                        client=client,
                    )
            if rows_written == 0:
                rows_written = _write_candles_from_public_api(
                    symbol=symbol,
                    interval=interval,
                    path=path,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    client=client,
                )
            if rows_written == 0:
                path.unlink(missing_ok=True)
                continue
            candle_paths[symbol] = str(path)
    else:
        for row in selected:
            path = out / f"{row['symbol']}_{interval}.csv.gz"
            if path.exists():
                candle_paths[row["symbol"]] = str(path)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "top": top,
        "search_limit": search_limit,
        "interval": interval,
        "lookback_days": lookback_days,
        "download": download,
        "free_gib_before": free_gib,
        "symbols": selected,
        "candle_paths": candle_paths,
        "note": "Compact public candles for research only; mechanical pre-screen is not a fatwa.",
    }
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return {**payload, "manifest_path": str(manifest_path)}


def _validation_window_from_replays(replay_paths: list[Path], test_months: float, test_end: str | None) -> tuple[pd.Timestamp, pd.Timestamp]:
    if test_end:
        end = pd.Timestamp(test_end)
        end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
        return end - pd.Timedelta(days=30.4375 * test_months), end
    max_ts: pd.Timestamp | None = None
    for path in replay_paths:
        events = read_events(path)
        candles = [event.exchange_time for event in events if event.event_type == "candle"]
        if not candles:
            continue
        ts = pd.Timestamp(max(candles))
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        max_ts = ts if max_ts is None else min(max_ts, ts)
    if max_ts is None:
        raise ValueError("no candle timestamps found in replay paths")
    return max_ts - pd.Timedelta(days=30.4375 * test_months), max_ts


def _validation_window_from_candles(candle_paths: list[Path], test_months: float, test_end: str | None) -> tuple[pd.Timestamp, pd.Timestamp]:
    if test_end:
        end = pd.Timestamp(test_end)
        end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
        return end - pd.Timedelta(days=30.4375 * test_months), end
    max_ts: pd.Timestamp | None = None
    for path in candle_paths:
        try:
            frame = pd.read_csv(path, usecols=["open_time"])
        except ValueError:
            continue
        if frame.empty:
            continue
        ts = pd.to_datetime(int(frame["open_time"].iloc[-1]), unit="ms", utc=True)
        max_ts = ts if max_ts is None else min(max_ts, ts)
    if max_ts is None:
        raise ValueError("no candle timestamps found in candle paths")
    return max_ts - pd.Timedelta(days=30.4375 * test_months), max_ts


def _outcome_for_stop(
    entry: float,
    future_high: np.ndarray,
    future_low: np.ndarray,
    future_close: np.ndarray,
    future_ts: list[Any],
    *,
    target_bps: float,
    stop_bps: float,
) -> tuple[float, Any, str]:
    target_price = entry * (1.0 + target_bps / 10000.0)
    stop_price = entry * (1.0 - stop_bps / 10000.0)
    for high, low, ts in zip(future_high, future_low, future_ts, strict=False):
        if low <= stop_price:
            return -stop_bps, ts, "stop"
        if high >= target_price:
            return target_bps, ts, "target"
    if len(future_close) == 0:
        return 0.0, None, "no_forward_window"
    gross = (float(future_close[-1]) / entry - 1.0) * 10000.0
    return gross, future_ts[-1], "timeout"


def _candidate_rows_for_symbol(
    path: Path,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    lookbacks: tuple[int, ...],
    stop_losses: tuple[float, ...],
    target_gross_bps: float,
    max_hold_minutes: int,
) -> tuple[list[dict[str, Any]], float | None]:
    events = read_events(path)
    frame = events_to_frame(events)
    if frame.empty:
        return [], None
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    warm_start = start - pd.Timedelta(minutes=max(max(lookbacks), max_hold_minutes) + 5)
    frame = frame[(frame["timestamp"] >= warm_start) & (frame["timestamp"] <= end + pd.Timedelta(minutes=max_hold_minutes + 1))].copy()
    if len(frame) < max(max(lookbacks), max_hold_minutes) + 2:
        return [], None
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    close = frame["close"].astype(float)
    high = frame["high"].astype(float).to_numpy()
    low = frame["low"].astype(float).to_numpy()
    close_values = close.to_numpy()
    quote_volume = frame.get("quote_volume", close * frame["volume"].astype(float)).astype(float)
    qv_mean = quote_volume.rolling(240, min_periods=30).mean()
    qv_std = quote_volume.rolling(240, min_periods=30).std().replace(0, np.nan)
    frame["volume_zscore_240"] = ((quote_volume - qv_mean) / qv_std).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    frame["quote_volume_60m"] = quote_volume.rolling(60, min_periods=10).sum().fillna(0.0)
    for lookback in lookbacks:
        frame[f"return_{lookback}_bps"] = (close / close.shift(lookback) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0) * 10000.0
    symbol = str(frame["symbol"].iloc[0])
    rows: list[dict[str, Any]] = []
    decision_indexes = frame.index[
        (frame["timestamp"] >= start)
        & (frame["timestamp"] <= end)
        & (frame["timestamp"].dt.minute == 0)
    ].tolist()
    ts_values = frame["timestamp"].tolist()
    for idx in decision_indexes:
        forward_slice = slice(idx + 1, min(idx + max_hold_minutes + 1, len(frame)))
        if forward_slice.start >= forward_slice.stop:
            continue
        row: dict[str, Any] = {
            "timestamp": frame.at[idx, "timestamp"].isoformat(),
            "symbol": symbol,
            "entry_price": float(close_values[idx]),
            "volume_zscore_240": float(frame.at[idx, "volume_zscore_240"]),
            "quote_volume_60m": float(frame.at[idx, "quote_volume_60m"]),
        }
        for lookback in lookbacks:
            row[f"return_{lookback}_bps"] = float(frame.at[idx, f"return_{lookback}_bps"])
        future_high = high[forward_slice]
        future_low = low[forward_slice]
        future_close = close_values[forward_slice]
        future_ts = ts_values[forward_slice]
        for stop in stop_losses:
            gross, exit_ts, outcome = _outcome_for_stop(
                float(close_values[idx]),
                future_high,
                future_low,
                future_close,
                future_ts,
                target_bps=target_gross_bps,
                stop_bps=stop,
            )
            row[f"gross_bps_stop_{int(stop)}"] = gross
            row[f"exit_timestamp_stop_{int(stop)}"] = exit_ts.isoformat() if exit_ts is not None else ""
            row[f"outcome_stop_{int(stop)}"] = outcome
        rows.append(row)
    hold_frame = frame[(frame["timestamp"] >= start) & (frame["timestamp"] <= end)]
    hold_bps = None
    if len(hold_frame) > 1:
        hold_bps = (float(hold_frame["close"].iloc[-1]) / float(hold_frame["close"].iloc[0]) - 1.0) * 10000.0
    return rows, hold_bps


def _candidate_rows_for_candles(
    path: Path,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    lookbacks: tuple[int, ...],
    stop_losses: tuple[float, ...],
    target_gross_bps: float,
    max_hold_minutes: int,
) -> tuple[list[dict[str, Any]], float | None]:
    frame = pd.read_csv(path)
    if frame.empty:
        return [], None
    symbol = path.name.split("_", 1)[0].upper()
    frame["timestamp"] = pd.to_datetime(frame["open_time"].astype("int64"), unit="ms", utc=True)
    for column in ("open", "high", "low", "close", "volume", "quote_volume"):
        frame[column] = frame[column].astype(float)
    warm_start = start - pd.Timedelta(minutes=max(max(lookbacks), max_hold_minutes) + 5)
    frame = frame[(frame["timestamp"] >= warm_start) & (frame["timestamp"] <= end + pd.Timedelta(minutes=max_hold_minutes + 1))].copy()
    if len(frame) < max(max(lookbacks), max_hold_minutes) + 2:
        return [], None
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    close = frame["close"].astype(float)
    high = frame["high"].astype(float).to_numpy()
    low = frame["low"].astype(float).to_numpy()
    close_values = close.to_numpy()
    quote_volume = frame["quote_volume"].astype(float)
    qv_mean = quote_volume.rolling(240, min_periods=30).mean()
    qv_std = quote_volume.rolling(240, min_periods=30).std().replace(0, np.nan)
    frame["volume_zscore_240"] = ((quote_volume - qv_mean) / qv_std).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    frame["quote_volume_60m"] = quote_volume.rolling(60, min_periods=10).sum().fillna(0.0)
    for lookback in lookbacks:
        frame[f"return_{lookback}_bps"] = (close / close.shift(lookback) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0) * 10000.0
    rows: list[dict[str, Any]] = []
    decision_indexes = frame.index[
        (frame["timestamp"] >= start)
        & (frame["timestamp"] <= end)
        & (frame["timestamp"].dt.minute == 0)
    ].tolist()
    ts_values = frame["timestamp"].tolist()
    for idx in decision_indexes:
        forward_slice = slice(idx + 1, min(idx + max_hold_minutes + 1, len(frame)))
        if forward_slice.start >= forward_slice.stop:
            continue
        row: dict[str, Any] = {
            "timestamp": frame.at[idx, "timestamp"].isoformat(),
            "symbol": symbol,
            "entry_price": float(close_values[idx]),
            "volume_zscore_240": float(frame.at[idx, "volume_zscore_240"]),
            "quote_volume_60m": float(frame.at[idx, "quote_volume_60m"]),
        }
        for lookback in lookbacks:
            row[f"return_{lookback}_bps"] = float(frame.at[idx, f"return_{lookback}_bps"])
        future_high = high[forward_slice]
        future_low = low[forward_slice]
        future_close = close_values[forward_slice]
        future_ts = ts_values[forward_slice]
        for stop in stop_losses:
            gross, exit_ts, outcome = _outcome_for_stop(
                float(close_values[idx]),
                future_high,
                future_low,
                future_close,
                future_ts,
                target_bps=target_gross_bps,
                stop_bps=stop,
            )
            row[f"gross_bps_stop_{int(stop)}"] = gross
            row[f"exit_timestamp_stop_{int(stop)}"] = exit_ts.isoformat() if exit_ts is not None else ""
            row[f"outcome_stop_{int(stop)}"] = outcome
        rows.append(row)
    hold_frame = frame[(frame["timestamp"] >= start) & (frame["timestamp"] <= end)]
    hold_bps = None
    if len(hold_frame) > 1:
        hold_bps = (float(hold_frame["close"].iloc[-1]) / float(hold_frame["close"].iloc[0]) - 1.0) * 10000.0
    return rows, hold_bps


def _simulate(candidate_frame: pd.DataFrame, params: CrossPairTargetParams) -> dict[str, Any]:
    if candidate_frame.empty:
        return {
            "return_bps": 0.0,
            "fills": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "avg_net_bps": 0.0,
            "trades": [],
        }
    ret_col = f"return_{params.lookback_minutes}_bps"
    gross_col = f"gross_bps_stop_{int(params.stop_loss_bps)}"
    exit_col = f"exit_timestamp_stop_{int(params.stop_loss_bps)}"
    outcome_col = f"outcome_stop_{int(params.stop_loss_bps)}"
    rows = candidate_frame[
        (candidate_frame[ret_col] >= params.min_momentum_bps)
        & (candidate_frame["volume_zscore_240"] >= params.min_volume_zscore)
        & (candidate_frame[gross_col].notna())
    ].copy()
    if rows.empty:
        return {
            "return_bps": 0.0,
            "fills": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "avg_net_bps": 0.0,
            "trades": [],
        }
    rows["score"] = (
        rows[ret_col].astype(float)
        + params.volume_weight * rows["volume_zscore_240"].astype(float)
        + params.liquidity_weight * np.log10(rows["quote_volume_60m"].astype(float).clip(lower=1.0))
    )
    rows["timestamp_dt"] = pd.to_datetime(rows["timestamp"], utc=True)
    rows = rows.sort_values(["timestamp_dt", "score"], ascending=[True, False])
    current_exit = pd.Timestamp.min.tz_localize("UTC")
    trades: list[dict[str, Any]] = []
    for _, group in rows.groupby("timestamp_dt", sort=True):
        ts = group["timestamp_dt"].iloc[0]
        if ts < current_exit:
            continue
        selected = group.iloc[0]
        exit_ts = pd.Timestamp(selected[exit_col]) if selected[exit_col] else ts + pd.Timedelta(minutes=params.max_hold_minutes)
        exit_ts = exit_ts.tz_localize("UTC") if exit_ts.tzinfo is None else exit_ts.tz_convert("UTC")
        gross = float(selected[gross_col])
        net = gross - params.roundtrip_fee_bps
        trade = {
            "timestamp": ts.isoformat(),
            "exit_timestamp": exit_ts.isoformat(),
            "symbol": str(selected["symbol"]),
            "gross_bps": gross,
            "net_bps": net,
            "outcome": str(selected[outcome_col]),
            "score": float(selected["score"]),
            "lookback_return_bps": float(selected[ret_col]),
            "volume_zscore_240": float(selected["volume_zscore_240"]),
            "quote_volume_60m": float(selected["quote_volume_60m"]),
        }
        trades.append(trade)
        current_exit = exit_ts
    total = float(sum(trade["net_bps"] for trade in trades))
    wins = sum(1 for trade in trades if trade["net_bps"] > 0)
    losses = sum(1 for trade in trades if trade["net_bps"] < 0)
    return {
        "return_bps": total,
        "fills": len(trades),
        "wins": wins,
        "losses": losses,
        "win_rate": wins / len(trades) if trades else 0.0,
        "avg_net_bps": total / len(trades) if trades else 0.0,
        "trades": trades,
    }


def optimize_cross_pair_target(
    *,
    replay_dir: str | Path = Path("data/replays/public_1y_top_halal"),
    candle_dir: str | Path | None = None,
    symbols: list[str] | None = None,
    out_dir: str | Path = Path("labs/results/cross_pair_target"),
    interval: str = "1m",
    test_months: float = 3.0,
    test_end: str | None = None,
    target_gross_bps: float = 30.0,
    roundtrip_fee_bps: float = 20.0,
    max_hold_minutes: int = 60,
    max_symbols: int | None = None,
) -> dict[str, Any]:
    candle_paths: list[Path] = []
    replay_paths: list[Path] = []
    source_root: Path
    source_kind: str
    if candle_dir is not None:
        source_root = Path(candle_dir)
        source_kind = "candles"
        if symbols:
            candle_paths = [source_root / f"{symbol.upper()}_{interval}.csv.gz" for symbol in symbols]
        else:
            candle_paths = sorted(source_root.glob(f"*_{interval}.csv.gz"))
        candle_paths = [path for path in candle_paths if path.exists()]
        if max_symbols is not None:
            candle_paths = candle_paths[:max_symbols]
        if not candle_paths:
            raise ValueError(f"no candle files found in {source_root}")
    else:
        source_root = Path(replay_dir)
        source_kind = "replays"
        if symbols:
            replay_paths = [source_root / f"{symbol.upper()}_{interval}.jsonl.gz" for symbol in symbols]
        else:
            replay_paths = sorted(source_root.glob(f"*_{interval}.jsonl.gz"))
        replay_paths = [path for path in replay_paths if path.exists()]
        if max_symbols is not None:
            replay_paths = replay_paths[:max_symbols]
        if not replay_paths:
            raise ValueError(f"no replay files found in {source_root}")
    lookbacks = (15, 30, 60)
    stop_losses = (5.0, 10.0, 15.0, 20.0, 30.0, 40.0)
    start, end = (
        _validation_window_from_candles(candle_paths, test_months, test_end)
        if source_kind == "candles"
        else _validation_window_from_replays(replay_paths, test_months, test_end)
    )
    candidate_rows: list[dict[str, Any]] = []
    hold_returns: dict[str, float] = {}
    paths = candle_paths if source_kind == "candles" else replay_paths
    for path in paths:
        builder = _candidate_rows_for_candles if source_kind == "candles" else _candidate_rows_for_symbol
        rows, hold_bps = builder(
            path,
            start=start,
            end=end,
            lookbacks=lookbacks,
            stop_losses=stop_losses,
            target_gross_bps=target_gross_bps,
            max_hold_minutes=max_hold_minutes,
        )
        candidate_rows.extend(rows)
        if rows and hold_bps is not None:
            hold_returns[str(rows[0]["symbol"])] = hold_bps
    candidates = pd.DataFrame(candidate_rows)
    if candidates.empty:
        raise ValueError("no hourly candidates built")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    candidates_path = out / "hourly_candidates.csv"
    candidates.to_csv(candidates_path, index=False)

    trial_rows: list[dict[str, Any]] = []
    best: tuple[float, dict[str, Any], dict[str, Any]] | None = None
    for lookback in lookbacks:
        for min_momentum in (10.0, 20.0, 30.0, 45.0, 60.0, 80.0, 100.0, 150.0):
            for min_volume_z in (-1.0, 0.0, 0.5, 1.0, 1.5, 2.0):
                for stop in stop_losses:
                    params = CrossPairTargetParams(
                        lookback_minutes=lookback,
                        min_momentum_bps=min_momentum,
                        min_volume_zscore=min_volume_z,
                        stop_loss_bps=stop,
                        target_gross_bps=target_gross_bps,
                        roundtrip_fee_bps=roundtrip_fee_bps,
                        max_hold_minutes=max_hold_minutes,
                    )
                    result = _simulate(candidates, params)
                    row = {
                        **asdict(params),
                        "return_bps": result["return_bps"],
                        "fills": result["fills"],
                        "wins": result["wins"],
                        "losses": result["losses"],
                        "win_rate": result["win_rate"],
                        "avg_net_bps": result["avg_net_bps"],
                    }
                    trial_rows.append(row)
                    score = float(result["return_bps"])
                    if best is None or score > best[0]:
                        best = (score, row, result)
    if best is None:
        raise ValueError("no cross-pair target trials ran")
    _, best_row, best_result = best
    leaderboard = pd.DataFrame(trial_rows).sort_values(
        ["return_bps", "win_rate", "fills"],
        ascending=[False, False, False],
    )
    trials_path = out / "cross_pair_target_trials.csv"
    trades_path = out / "selected_trades.json"
    leaderboard.to_csv(trials_path, index=False)
    trades_path.write_text(json.dumps(best_result["trades"], indent=2, sort_keys=True), encoding="utf-8")
    equal_hold_bps = sum(hold_returns.values()) / len(hold_returns) if hold_returns else 0.0
    summary = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "source_kind": source_kind,
        "source_dir": str(source_root),
        "replay_dir": str(source_root) if source_kind == "replays" else None,
        "candle_dir": str(source_root) if source_kind == "candles" else None,
        "symbols": sorted(hold_returns),
        "symbol_count": len(hold_returns),
        "candidate_rows": int(len(candidates)),
        "split": {
            "test_start": start.isoformat(),
            "test_end": end.isoformat(),
            "test_months": test_months,
        },
        "target_gross_bps": target_gross_bps,
        "roundtrip_fee_bps": roundtrip_fee_bps,
        "max_hold_minutes": max_hold_minutes,
        "selected": best_row,
        "selected_trades": str(trades_path),
        "trials_csv": str(trials_path),
        "candidates_csv": str(candidates_path),
        "equal_weight_hold_bps": equal_hold_bps,
        "return_minus_equal_hold_bps": float(best_row["return_bps"]) - equal_hold_bps,
        "no_trade_return_bps": 0.0,
        "note": "Research-only cross-pair target/stop simulation; overfit-prone and not live trading evidence.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary
