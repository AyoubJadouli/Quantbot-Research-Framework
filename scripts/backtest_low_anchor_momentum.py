#!/usr/bin/env python3
"""Run the research-only low-anchor momentum backtest from local ZIP archives."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields, is_dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from zipfile import BadZipFile, ZipFile

import numpy as np
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantbot.research.low_anchor_momentum import (
    BOOTSTRAP_CONFIDENCE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    FROZEN_PROFILES,
    PROFILE_NAMES,
    EntryAttempt,
    LowAnchorConfig,
    LowAnchorTrade,
    MarketBars,
    ProfileResult,
    run_all_profiles,
    terminal_status,
)

ONE_MINUTE_NS = 60_000_000_000
HISTORY_START_NS = int(np.datetime64("2025-03-01T00:00:00", "ns").astype(np.int64))
TRADE_START_NS = int(np.datetime64("2025-04-01T00:00:00", "ns").astype(np.int64))
TRADE_STOP_NS = int(np.datetime64("2026-07-01T00:00:00", "ns").astype(np.int64))
EXPECTED_HISTORY_ROWS = 44_640
EXPECTED_TRADE_ROWS = 656_640
EXPECTED_TOTAL_ROWS = 701_280
EXPECTED_TOTAL_ARCHIVES = 450
COMMON_TAIL_CUTOFF_BARS = 209
SYMBOLS = (
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "BNBUSDT",
    "DOGEUSDT",
    "SHIBUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "TRXUSDT",
)
SOURCE_PATHS = (
    Path(__file__),
    Path("src/quantbot/research/low_anchor_momentum.py"),
)
RAW_DTYPE = np.dtype(
    [
        ("timestamp", "<i8"),
        ("open", "<f8"),
        ("high", "<f8"),
        ("low", "<f8"),
        ("close", "<f8"),
    ]
)


@dataclass(frozen=True)
class ArchiveSpec:
    symbol: str
    kind: str
    period: str
    path: Path
    start_ns: int
    stop_ns: int


@dataclass(frozen=True)
class ArchiveProvenance:
    symbol: str
    kind: str
    period: str
    path: str
    sha256: str
    size_bytes: int
    rows: int
    first_timestamp_ns: int
    last_timestamp_ns: int


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Backtest five frozen low-anchor momentum profiles from local official "
            "Binance Spot 1m ZIPs. No API, broker, credential, or order path is used."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/low-anchor-momentum.research.yaml"),
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--smoke-days",
        type=int,
        help="Run one to thirty April 2025 decision days; never valid evidence.",
    )
    return parser


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return {str(key): item for key, item in value.items()}


def _sequence(value: object, name: str) -> list[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be a sequence")
    return list(value)


def _expect_exact(actual: object, expected: object, name: str) -> None:
    if actual != expected:
        raise ValueError(f"low-anchor {name} contract changed")


def _expected_profile_rows() -> list[dict[str, object]]:
    return [
        {
            "name": "primary_above_low_fixed_3h",
            "entry_offset_bps": 20.0,
            "entry_trade_through_bps": 0.0,
            "exit_mode": "fixed_target",
            "exit_trade_through_bps": 0.0,
            "maximum_hold_minutes": 180,
        },
        {
            "name": "above_low_dynamic_trail_3h",
            "entry_offset_bps": 20.0,
            "entry_trade_through_bps": 0.0,
            "exit_mode": "dynamic_trail",
            "exit_trade_through_bps": 0.0,
            "maximum_hold_minutes": 180,
        },
        {
            "name": "above_low_fixed_3m",
            "entry_offset_bps": 20.0,
            "entry_trade_through_bps": 0.0,
            "exit_mode": "fixed_target",
            "exit_trade_through_bps": 0.0,
            "maximum_hold_minutes": 3,
        },
        {
            "name": "below_low_fixed_3h",
            "entry_offset_bps": -20.0,
            "entry_trade_through_bps": 0.0,
            "exit_mode": "fixed_target",
            "exit_trade_through_bps": 0.0,
            "maximum_hold_minutes": 180,
        },
        {
            "name": "above_low_trade_through_3h",
            "entry_offset_bps": 20.0,
            "entry_trade_through_bps": 1.0,
            "exit_mode": "fixed_target",
            "exit_trade_through_bps": 1.0,
            "maximum_hold_minutes": 180,
        },
    ]


def _load_config(path: Path) -> dict[str, Any]:
    config = _mapping(yaml.safe_load(path.read_text(encoding="utf-8")), "config")
    _expect_exact(
        config.get("campaign_id"),
        "low_anchor_momentum_limit_backtest_v1",
        "campaign",
    )
    _expect_exact(config.get("mode"), "research_only_no_orders", "mode")
    _expect_exact(
        config.get("results_dir"),
        "labs/results/low-anchor-momentum",
        "results directory",
    )
    _expect_exact(
        _mapping(config.get("safety"), "safety"),
        {
            "research_only": True,
            "paper_only": True,
            "deployment_ready": False,
            "trade_authorized": False,
            "default_action": "NO_TRADE",
            "operational_action": "NO_TRADE",
            "no_mainnet_order_path": True,
            "local_archives_only": True,
        },
        "safety",
    )
    _expect_exact(
        _mapping(config.get("archive"), "archive"),
        {
            "root": "data/raw/overwiner-15m-1m",
            "source": "official_binance_spot_public_archive",
            "interval": "1m",
            "monthly_first": "2025-03",
            "monthly_last": "2026-05",
            "daily_first": "2026-06-01",
            "daily_last": "2026-06-30",
            "expected_monthly_files_per_symbol": 15,
            "expected_daily_files_per_symbol": 30,
            "expected_total_files": EXPECTED_TOTAL_ARCHIVES,
        },
        "archive",
    )
    _expect_exact(tuple(_sequence(config.get("symbols"), "symbols")), SYMBOLS, "symbols")
    _expect_exact(
        _mapping(config.get("window"), "window"),
        {
            "history_start": "2025-03-01T00:00:00Z",
            "trade_start": "2025-04-01T00:00:00Z",
            "trade_end_exclusive": "2026-07-01T00:00:00Z",
            "expected_history_rows": EXPECTED_HISTORY_ROWS,
            "expected_trade_rows": EXPECTED_TRADE_ROWS,
            "expected_total_rows": EXPECTED_TOTAL_ROWS,
            "expected_calendar_months": 15,
        },
        "window",
    )
    _expect_exact(
        _mapping(config.get("strategy"), "strategy"),
        {
            "return_lookback_minutes": 120,
            "strict_return_threshold": 0.005,
            "low_lookback_minutes": 60,
            "pending_bars": 30,
            "pending_active_first_bar": 1,
            "pending_active_last_bar": 30,
            "cancel_at_close_offset_bars": 30,
            "cancel_close_can_resignal": True,
            "target_gross_bps": 40.0,
            "dynamic_activation_bps": 40.0,
            "dynamic_trail_bps": 20.0,
            "dynamic_fill_bar_close_can_arm": True,
            "dynamic_completed_close_affects_next_bar_only": True,
            "base_round_trip_cost_bps": 21.0,
            "additional_stress_bps": 10.0,
            "one_global_capital_slot": True,
            "signal_pair_tie_break": "lowest_pair_index",
            "same_bar_entry_exit_forbidden": True,
            "exit_first_bar_after_fill": 1,
            "three_hour_timeout_offset_from_fill": 179,
            "three_minute_timeout_offset_from_fill": 2,
            "target_or_stop_precedes_timeout_close": True,
            "fixed_exit_gap_fill": "target_not_open",
            "exit_close_can_resignal": True,
            "common_signal_tail_cutoff_bars": COMMON_TAIL_CUTOFF_BARS,
            "require_full_pending_and_hold_tail": True,
            "attribution_timestamp": "exit_bar_open_utc_time",
            "effective_event_timestamp_is_diagnostic_only": True,
            "effective_gap_timestamp": "exit_bar_open",
            "effective_touch_or_timeout_timestamp": ("exit_bar_open_plus_one_minute"),
        },
        "strategy",
    )
    configured_profiles = [
        _mapping(value, "profile") for value in _sequence(config.get("profiles"), "profiles")
    ]
    _expect_exact(configured_profiles, _expected_profile_rows(), "profiles")
    _expect_exact(tuple(row["name"] for row in configured_profiles), PROFILE_NAMES, "profile order")
    _expect_exact(
        [asdict(profile) for profile in FROZEN_PROFILES],
        configured_profiles,
        "core profile definitions",
    )
    _expect_exact(
        _mapping(config.get("gate"), "gate"),
        {
            "minimum_completed_trades": 100,
            "minimum_base_compounded_return_bps": 0.0,
            "minimum_stressed_compounded_return_bps": 0.0,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_confidence": BOOTSTRAP_CONFIDENCE,
            "bootstrap_lower_mean_bps": 0.0,
            "bootstrap_cluster": "exit_bar_open_utc_day",
            "bootstrap_include_zero_trade_days": True,
            "bootstrap_statistic": "equal_weight_mean_daily_stressed_log_growth",
            "minimum_positive_stressed_months": 12,
            "expected_months": 15,
            "blocks": [
                {
                    "name": "apr_aug_2025",
                    "start": "2025-04-01T00:00:00Z",
                    "end_exclusive": "2025-09-01T00:00:00Z",
                },
                {
                    "name": "sep_2025_jan_2026",
                    "start": "2025-09-01T00:00:00Z",
                    "end_exclusive": "2026-02-01T00:00:00Z",
                },
                {
                    "name": "feb_jun_2026",
                    "start": "2026-02-01T00:00:00Z",
                    "end_exclusive": "2026-07-01T00:00:00Z",
                },
            ],
            "maximum_drawdown_bps": 1000.0,
            "maximum_symbol_trade_share": 0.40,
        },
        "gate",
    )
    _expect_exact(
        _mapping(config.get("runtime"), "runtime"),
        {"parser_workers": 1},
        "runtime",
    )
    _expect_exact(
        _mapping(config.get("reporting"), "reporting"),
        {
            "persist_attempts_csv": True,
            "persist_trades_csv": True,
            "persist_daily_csv": True,
            "persist_monthly_csv": True,
            "persist_profiles_csv": True,
            "persist_market_arrays": False,
        },
        "reporting",
    )
    if len(FROZEN_PROFILES) != 5:
        raise ValueError("pure core no longer exposes exactly five profiles")
    return config


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _source_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in SOURCE_PATHS:
        resolved = path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"low-anchor source is missing: {resolved}")
        hashes[str(resolved)] = _sha256_file(resolved)
    return hashes


def _next_month(value: date) -> date:
    if value.month == 12:
        return date(value.year + 1, 1, 1)
    return date(value.year, value.month + 1, 1)


def _date_ns(value: date) -> int:
    return int(np.datetime64(value.isoformat(), "ns").astype(np.int64))


def _archive_specs(
    root: Path,
    symbols: Sequence[str],
    *,
    load_stop_ns: int,
) -> tuple[ArchiveSpec, ...]:
    if load_stop_ns <= HISTORY_START_NS or load_stop_ns > TRADE_STOP_NS:
        raise ValueError("archive load stop is outside the frozen data interval")
    stop_date = date.fromisoformat(
        str(np.datetime64(load_stop_ns - 1, "ns").astype("datetime64[D]"))
    )
    specs: list[ArchiveSpec] = []
    for symbol in symbols:
        month = date(2025, 3, 1)
        while month <= min(stop_date.replace(day=1), date(2026, 5, 1)):
            following = _next_month(month)
            period = month.strftime("%Y-%m")
            filename = f"{symbol}-1m-{period}.zip"
            specs.append(
                ArchiveSpec(
                    symbol=symbol,
                    kind="monthly",
                    period=period,
                    path=root / symbol / filename,
                    start_ns=_date_ns(month),
                    stop_ns=_date_ns(following),
                )
            )
            month = following
        if stop_date >= date(2026, 6, 1):
            day = date(2026, 6, 1)
            last = min(stop_date, date(2026, 6, 30))
            while day <= last:
                period = day.isoformat()
                filename = f"{symbol}-1m-{period}.zip"
                specs.append(
                    ArchiveSpec(
                        symbol=symbol,
                        kind="daily",
                        period=period,
                        path=root / symbol / filename,
                        start_ns=_date_ns(day),
                        stop_ns=_date_ns(day + timedelta(days=1)),
                    )
                )
                day += timedelta(days=1)
    return tuple(specs)


def _timestamp_ns(raw: np.ndarray) -> np.ndarray:
    values = np.asarray(raw, dtype=np.int64)
    if values.ndim != 1 or len(values) == 0 or np.any(values <= 0):
        raise ValueError("archive timestamps must be positive one-dimensional integers")
    median = int(np.median(values))
    if median >= 100_000_000_000_000:
        multiplier = 1_000
    elif median >= 100_000_000_000:
        multiplier = 1_000_000
    else:
        raise ValueError("archive timestamp unit is neither microseconds nor milliseconds")
    if int(values.max()) > np.iinfo(np.int64).max // multiplier:
        raise OverflowError("archive timestamp conversion would overflow int64")
    return values * multiplier


def _read_archive(spec: ArchiveSpec) -> tuple[np.ndarray, ArchiveProvenance]:
    resolved = spec.path.resolve()
    root = spec.path.parents[1].resolve()
    if root not in resolved.parents or not resolved.is_file():
        raise FileNotFoundError(f"required local archive is missing: {spec.path}")
    digest = _sha256_file(resolved)
    size = resolved.stat().st_size
    if size <= 0:
        raise ValueError(f"local archive is empty: {spec.path}")
    expected_member = spec.path.with_suffix(".csv").name
    try:
        with ZipFile(resolved) as archive:
            members = [
                name
                for name in archive.namelist()
                if not name.endswith("/") and name.lower().endswith(".csv")
            ]
            if members != [expected_member]:
                raise ValueError(f"archive must contain exactly {expected_member}: {spec.path}")
            with archive.open(members[0]) as handle:
                values = np.loadtxt(
                    handle,
                    delimiter=",",
                    usecols=(0, 1, 2, 3, 4),
                    dtype=RAW_DTYPE,
                )
    except BadZipFile as exc:
        raise ValueError(f"invalid local ZIP archive: {spec.path}") from exc
    values = np.atleast_1d(values)
    timestamps = _timestamp_ns(values["timestamp"])
    expected = np.arange(spec.start_ns, spec.stop_ns, ONE_MINUTE_NS, dtype=np.int64)
    if not np.array_equal(timestamps, expected):
        raise ValueError(f"archive does not match its exact contiguous UTC period: {spec.path}")
    prices = np.column_stack(
        (values["open"], values["high"], values["low"], values["close"])
    ).astype(np.float64, copy=False)
    _validate_ohlc(prices, name=str(spec.path))
    provenance = ArchiveProvenance(
        symbol=spec.symbol,
        kind=spec.kind,
        period=spec.period,
        path=str(resolved),
        sha256=digest,
        size_bytes=size,
        rows=len(timestamps),
        first_timestamp_ns=int(timestamps[0]),
        last_timestamp_ns=int(timestamps[-1]),
    )
    combined = np.empty((len(timestamps), 5), dtype=np.float64)
    combined[:, 0] = timestamps
    combined[:, 1:] = prices
    return combined, provenance


def _validate_ohlc(prices: np.ndarray, *, name: str) -> None:
    values = np.asarray(prices, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError(f"{name} OHLC must have shape [time, 4]")
    if not bool(np.isfinite(values).all()) or bool(np.any(values <= 0.0)):
        raise ValueError(f"{name} OHLC must be positive and finite")
    opens, highs, lows, closes = values.T
    if bool(
        np.any(highs < np.maximum(opens, closes))
        or np.any(lows > np.minimum(opens, closes))
        or np.any(highs < lows)
    ):
        raise ValueError(f"{name} violates OHLC envelope invariants")


def _load_market(
    config: Mapping[str, object],
    *,
    decision_stop_ns: int,
) -> tuple[MarketBars, tuple[ArchiveProvenance, ...]]:
    archive = _mapping(config.get("archive"), "archive")
    root = Path(str(archive["root"]))
    specs = _archive_specs(root, SYMBOLS, load_stop_ns=decision_stop_ns)
    if decision_stop_ns == TRADE_STOP_NS and len(specs) != EXPECTED_TOTAL_ARCHIVES:
        raise RuntimeError("full run must use exactly 450 local ZIP archives")
    expected_rows = (decision_stop_ns - HISTORY_START_NS) // ONE_MINUTE_NS
    if expected_rows <= EXPECTED_HISTORY_ROWS + COMMON_TAIL_CUTOFF_BARS:
        raise ValueError("decision interval is too short for history and tail cutoff")
    timestamps = np.arange(
        HISTORY_START_NS,
        decision_stop_ns,
        ONE_MINUTE_NS,
        dtype=np.int64,
    )
    if len(timestamps) != expected_rows:
        raise RuntimeError("market grid row count changed")
    opens = np.empty((expected_rows, len(SYMBOLS)), dtype=np.float64)
    highs = np.empty_like(opens)
    lows = np.empty_like(opens)
    closes = np.empty_like(opens)
    provenance: list[ArchiveProvenance] = []
    by_symbol: dict[str, list[ArchiveSpec]] = {symbol: [] for symbol in SYMBOLS}
    for spec in specs:
        by_symbol[spec.symbol].append(spec)
    for pair_index, symbol in enumerate(SYMBOLS):
        pieces: list[np.ndarray] = []
        for spec in by_symbol[symbol]:
            values, source = _read_archive(spec)
            pieces.append(values)
            provenance.append(source)
        if not pieces:
            raise FileNotFoundError(f"no local archives selected for {symbol}")
        joined = np.concatenate(pieces, axis=0)
        joined_timestamps = joined[:, 0].astype(np.int64, copy=False)
        mask = (joined_timestamps >= HISTORY_START_NS) & (joined_timestamps < decision_stop_ns)
        joined = joined[mask]
        joined_timestamps = joined[:, 0].astype(np.int64, copy=False)
        if not np.array_equal(joined_timestamps, timestamps):
            raise ValueError(f"{symbol} does not form the exact frozen one-minute grid")
        _validate_ohlc(joined[:, 1:], name=symbol)
        opens[:, pair_index] = joined[:, 1]
        highs[:, pair_index] = joined[:, 2]
        lows[:, pair_index] = joined[:, 3]
        closes[:, pair_index] = joined[:, 4]
    market = MarketBars(
        timestamps_ns=timestamps,
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
        symbols=SYMBOLS,
        decision_start_ns=TRADE_START_NS,
        decision_stop_ns=decision_stop_ns,
    )
    return market, tuple(provenance)


def _provenance_hashes(
    provenance: Sequence[ArchiveProvenance],
) -> dict[str, str]:
    return {item.path: item.sha256 for item in provenance}


def _rehash_archives(provenance: Sequence[ArchiveProvenance]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for item in provenance:
        path = Path(item.path)
        if path.stat().st_size != item.size_bytes:
            raise RuntimeError(f"local archive size changed during run: {path}")
        hashes[item.path] = _sha256_file(path)
    return hashes


def _json_safe(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _json_safe(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        raise ValueError("market or result arrays cannot be serialized into summary JSON")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("result contains a non-finite number")
    return value


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    fields = sorted({str(key) for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        if not fields:
            return
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _record_rows(
    results: Sequence[ProfileResult],
    attribute: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for result in results:
        profile_name = result.profile.name
        if attribute == "attempts":
            records: Sequence[EntryAttempt | LowAnchorTrade] = result.attempts
        elif attribute == "trades":
            records = result.trades
        else:
            raise ValueError("record attribute must be attempts or trades")
        for record in records:
            row = cast(dict[str, object], asdict(record))
            row["profile_name"] = profile_name
            rows.append(row)
    return rows


def _daily_rows(
    results: Sequence[ProfileResult],
    *,
    decision_stop_ns: int,
) -> list[dict[str, object]]:
    first_day = np.datetime64("2025-04-01", "D")
    final_day = np.datetime64(decision_stop_ns - 1, "ns").astype("datetime64[D]")
    days = np.arange(first_day, final_day + np.timedelta64(1, "D"), dtype="datetime64[D]")
    rows: list[dict[str, object]] = []
    for result in results:
        by_day: dict[str, list[object]] = {}
        for trade in result.trades:
            exit_ns = trade.exit_bar_open_time_ns
            day = str(np.datetime64(exit_ns, "ns").astype("datetime64[D]"))
            by_day.setdefault(day, []).append(trade)
        for day_value in days:
            day = str(day_value)
            trades = cast(list[LowAnchorTrade], by_day.get(day, []))
            base = np.asarray(
                [trade.net_return_bps for trade in trades],
                dtype=np.float64,
            )
            stressed = np.asarray(
                [trade.stressed_net_return_bps for trade in trades],
                dtype=np.float64,
            )
            base_log = float(np.log1p(base / 10_000.0).sum()) if len(base) else 0.0
            stressed_log = float(np.log1p(stressed / 10_000.0).sum()) if len(stressed) else 0.0
            rows.append(
                {
                    "profile_name": result.profile.name,
                    "exit_utc_day": day,
                    "trades": len(trades),
                    "base_log_growth": base_log,
                    "stressed_log_growth": stressed_log,
                    "base_compounded_return_bps": float(np.expm1(base_log) * 10_000.0),
                    "stressed_compounded_return_bps": float(np.expm1(stressed_log) * 10_000.0),
                }
            )
    return rows


def _monthly_rows(results: Sequence[ProfileResult]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for result in results:
        for performance in result.monthly_performance:
            row = cast(dict[str, object], asdict(performance))
            row["profile_name"] = result.profile.name
            rows.append(row)
    return rows


def _profile_rows(results: Sequence[ProfileResult]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for result in results:
        rows.append(
            {
                "profile_name": result.profile.name,
                "attempts": result.attempt_count,
                "filled_attempts": result.filled_attempts,
                "expired_attempts": result.expired_attempts,
                "fill_rate": result.fill_rate,
                "base_compounded_return_bps": result.base_performance.compounded_return_bps,
                "stressed_compounded_return_bps": (
                    result.stressed_performance.compounded_return_bps
                ),
                "base_maximum_drawdown_bps": (result.base_performance.maximum_drawdown_bps),
                "maximum_symbol_trade_share": (result.base_performance.maximum_symbol_trade_share),
                "bootstrap_lower_mean_daily_log_growth": (
                    result.stressed_daily_bootstrap.lower_mean_daily_log_growth
                ),
                "gate_passed": result.gate.passed,
                "gate_reasons": "|".join(result.gate.reasons),
            }
        )
    return rows


def _compact_result(result: ProfileResult) -> dict[str, object]:
    return {
        "profile": asdict(result.profile),
        "attempt_count": result.attempt_count,
        "filled_attempts": result.filled_attempts,
        "expired_attempts": result.expired_attempts,
        "fill_rate": result.fill_rate,
        "base_performance": asdict(result.base_performance),
        "stressed_performance": asdict(result.stressed_performance),
        "monthly_performance": [asdict(value) for value in result.monthly_performance],
        "block_performance": [asdict(value) for value in result.block_performance],
        "stressed_daily_bootstrap": asdict(result.stressed_daily_bootstrap),
        "gate": asdict(result.gate),
        "research_only": result.research_only,
        "trade_authorized": result.trade_authorized,
        "operational_action": result.operational_action,
    }


def _artifact_hashes(output: Path, names: Sequence[str]) -> dict[str, str]:
    return {name: _sha256_file(output / name) for name in names}


def _smoke_stop(days: int | None) -> int:
    if days is None:
        return TRADE_STOP_NS
    if not 1 <= days <= 30:
        raise ValueError("smoke-days must be between one and thirty")
    return TRADE_START_NS + days * 1_440 * ONE_MINUTE_NS


def _terminal_status(
    results: Sequence[ProfileResult],
    *,
    smoke: bool,
) -> str:
    if smoke:
        return "SMOKE_COMPLETED_NO_INTERPRETATION"
    return terminal_status(results)


def main() -> int:
    args = _parser().parse_args()
    started = datetime.now(UTC)
    monotonic_start = time.monotonic()
    config = _load_config(args.config)
    decision_stop_ns = _smoke_stop(args.smoke_days)
    smoke = args.smoke_days is not None
    if args.validate_only and smoke:
        raise ValueError("validate-only and smoke-days cannot be combined")
    source_hashes = _source_hashes()
    config_hash = _sha256_file(args.config.resolve())
    market, provenance = _load_market(config, decision_stop_ns=decision_stop_ns)
    archive_hashes = _provenance_hashes(provenance)
    if _rehash_archives(provenance) != archive_hashes:
        raise RuntimeError("local archives changed while validation was running")
    validation = {
        "rows": len(market.timestamps_ns),
        "symbols": list(market.symbols),
        "first_timestamp_ns": int(market.timestamps_ns[0]),
        "last_timestamp_ns": int(market.timestamps_ns[-1]),
        "decision_start_ns": market.decision_start_ns,
        "decision_stop_ns": market.decision_stop_ns,
        "archive_count": len(provenance),
        "local_archives_only": True,
        "exact_contiguous_utc_grid": True,
        "ohlc_valid": True,
    }
    if args.validate_only:
        print(
            json.dumps(
                {
                    "status": "VALID_LOCAL_ARCHIVES_NO_BACKTEST",
                    "operational_action": "NO_TRADE",
                    "validation": validation,
                    "configuration_sha256": config_hash,
                    "source_hashes": source_hashes,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    output = args.out or Path(str(config["results_dir"])) / started.strftime("run-%Y%m%dT%H%M%SZ")
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "resolved-config.json", config)
    resolved_config_hash = _sha256_file(output / "resolved-config.json")
    _write_json(output / "validation.json", validation)
    _write_json(output / "source-hashes.json", source_hashes)
    _write_json(output / "archive-provenance.json", provenance)
    _write_json(
        output / "configuration-hashes.json",
        {
            str(args.config.resolve()): config_hash,
            str((output / "resolved-config.json").resolve()): resolved_config_hash,
        },
    )

    results = run_all_profiles(market, config=LowAnchorConfig())
    if tuple(result.profile.name for result in results) != PROFILE_NAMES:
        raise RuntimeError("core changed the five frozen profile order")
    status = _terminal_status(results, smoke=smoke)
    attempts = _record_rows(results, "attempts")
    trades = _record_rows(results, "trades")
    daily = _daily_rows(results, decision_stop_ns=decision_stop_ns)
    monthly = _monthly_rows(results)
    profiles = _profile_rows(results)
    _write_csv(output / "attempts.csv", attempts)
    _write_csv(output / "trades.csv", trades)
    _write_csv(output / "daily.csv", daily)
    _write_csv(output / "monthly.csv", monthly)
    _write_csv(output / "profiles.csv", profiles)
    artifact_hashes = _artifact_hashes(
        output,
        ("attempts.csv", "trades.csv", "daily.csv", "monthly.csv", "profiles.csv"),
    )

    if _source_hashes() != source_hashes:
        raise RuntimeError("low-anchor source changed during backtest")
    if _sha256_file(args.config.resolve()) != config_hash:
        raise RuntimeError("low-anchor YAML changed during backtest")
    if _sha256_file(output / "resolved-config.json") != resolved_config_hash:
        raise RuntimeError("low-anchor resolved configuration changed during backtest")
    if _rehash_archives(provenance) != archive_hashes:
        raise RuntimeError("local archives changed during backtest")

    summary = {
        "campaign_id": config["campaign_id"],
        "status": status,
        "research_only": True,
        "consumed_descriptive_evidence": not smoke,
        "smoke": smoke,
        "evidence_eligible": not smoke,
        "trade_authorized": False,
        "deployment_ready": False,
        "operational_action": "NO_TRADE",
        "profile_count": len(results),
        "profiles": [_compact_result(result) for result in results],
        "validation": validation,
        "attempt_rows": len(attempts),
        "trade_rows": len(trades),
        "daily_rows": len(daily),
        "monthly_rows": len(monthly),
        "archive_count": len(provenance),
        "archive_sha256": archive_hashes,
        "source_hashes": source_hashes,
        "configuration_hashes": {
            str(args.config.resolve()): config_hash,
            str((output / "resolved-config.json").resolve()): resolved_config_hash,
        },
        "artifact_sha256": artifact_hashes,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "started_at": started.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "elapsed_seconds": time.monotonic() - monotonic_start,
        "limitations": [
            "One-minute OHLC touch fills do not model queue position or intrabar ordering.",
            "The 15 months are consumed descriptive evidence, not a pristine holdout.",
            "A passing profile still requires prospective paper confirmation.",
            "No result grants paper, testnet, mainnet, broker, or order authority.",
        ],
    }
    _write_json(output / "summary.json", summary)
    print(
        f"status={status} smoke={smoke} operational_action=NO_TRADE output={output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
