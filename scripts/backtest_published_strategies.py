#!/usr/bin/env python3
"""Run the frozen, research-only published-strategy comparison.

The runner downloads only official public Binance Spot daily archives. It has no
authenticated client, broker adapter, credential input, or order-submission path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantbot.data.public_archive import PublicArchiveLoadResult, load_spot_klines
from quantbot.research import published_strategy_comparison as comparison_core

DEFAULT_CONFIG = Path("config/published-strategy-comparison.research.yaml")
EXPECTED_SCHEMA_VERSION = "published-strategy-comparison.v1"
EXPECTED_CAMPAIGN_ID = "published-strategy-three-month-20260703-v1"
EXPECTED_STRATEGIES = (
    "ctrend_top2",
    "ctrend_top1_net_gate",
    "donchian_ensemble",
    "tsmom_12m_long_cash",
    "tsmom_blend_1_3_12_long_cash",
    "equal_weight_buy_hold",
    "btc_buy_hold",
    "regime_rotation_30d_top1",
    "no_trade",
)
FRAME_HASH_COLUMNS = (
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "quote_volume",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Backtest the frozen published-strategy adaptations on official Binance "
            "Spot daily archives. Research only; operational action remains NO_TRADE."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Download/cache and validate the frozen source slice without backtesting.",
    )
    parser.add_argument(
        "--smoke",
        nargs="?",
        const=0,
        type=int,
        metavar="DAYS",
        help=(
            "Run a non-evidence smoke comparison. Omitting DAYS uses the YAML default; "
            "the YAML bounds the accepted duration."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="Public archive download workers; changes runtime only, never the strategy.",
    )
    return parser


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a mapping")
    return {str(key): item for key, item in value.items()}


def _sequence(value: object, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list")
    return list(value)


def _expect_exact(actual: object, expected: object, name: str) -> None:
    if actual != expected:
        raise ValueError(f"frozen {name} changed: expected {expected!r}, received {actual!r}")


def _utc(value: object, name: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError(f"{name} must be a valid timestamp")
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    if timestamp != timestamp.floor("D"):
        raise ValueError(f"{name} must be aligned to a UTC day")
    return timestamp


def _validate_frozen_config(config: dict[str, Any]) -> None:
    _expect_exact(config.get("schema_version"), EXPECTED_SCHEMA_VERSION, "schema version")
    _expect_exact(config.get("campaign_id"), EXPECTED_CAMPAIGN_ID, "campaign id")
    _expect_exact(config.get("research_only"), True, "research-only flag")
    _expect_exact(config.get("trade_authorized"), False, "trade-authorized flag")
    _expect_exact(config.get("operational_action"), "NO_TRADE", "operational action")
    compliance = _mapping(config.get("compliance"), "compliance")
    _expect_exact(
        compliance.get("policy_mode"),
        "research_only_no_orders",
        "compliance policy mode",
    )
    _expect_exact(
        compliance.get("universe_status"),
        "needs_scholar_review",
        "universe screening status",
    )
    _expect_exact(compliance.get("spot_only"), True, "Spot-only policy")
    _expect_exact(compliance.get("fully_funded"), True, "fully-funded policy")
    _expect_exact(
        tuple(str(value) for value in _sequence(config.get("symbols"), "symbols")),
        tuple(comparison_core.SYMBOLS),
        "symbol universe",
    )

    data = _mapping(config.get("data"), "data")
    _expect_exact(data.get("source"), "official_binance_public_spot_archive", "data source")
    _expect_exact(
        data.get("source_base"),
        "https://data.binance.vision/data/spot",
        "official archive base URL",
    )
    _expect_exact(data.get("interval"), "1d", "data interval")
    history_start = _utc(data.get("history_start"), "history_start")
    validation_start = _utc(data.get("validation_start"), "validation_start")
    validation_end = _utc(data.get("validation_end_exclusive"), "validation_end_exclusive")
    terminal_open = _utc(data.get("terminal_open_time"), "terminal_open_time")
    archive_end = _utc(data.get("archive_end_exclusive"), "archive_end_exclusive")
    _expect_exact(history_start, pd.Timestamp("2024-09-01", tz="UTC"), "history start")
    _expect_exact(validation_start, pd.Timestamp("2026-04-01", tz="UTC"), "validation start")
    _expect_exact(validation_end, pd.Timestamp("2026-07-01", tz="UTC"), "validation end")
    _expect_exact(terminal_open, validation_end, "terminal open")
    _expect_exact(archive_end, validation_end + pd.Timedelta(days=1), "archive end")
    if not history_start < validation_start < validation_end < archive_end:
        raise ValueError("frozen history/validation/archive bounds are not ordered")
    _expect_exact(data.get("require_complete_daily_grid"), True, "complete-grid policy")
    _expect_exact(data.get("require_valid_ohlc"), True, "OHLC policy")

    portfolio = _mapping(config.get("portfolio"), "portfolio")
    costs = tuple(
        float(value)
        for value in _sequence(
            portfolio.get("round_trip_cost_scenarios_bps"),
            "round_trip_cost_scenarios_bps",
        )
    )
    _expect_exact(
        costs,
        tuple(float(value) for value in comparison_core.ROUND_TRIP_COST_SCENARIOS_BPS),
        "round-trip cost scenarios",
    )
    _expect_exact(
        float(portfolio.get("base_gate_round_trip_cost_bps", -1.0)),
        21.0,
        "CTREND gate cost",
    )
    for field, expected in (
        ("long_only", True),
        ("fully_funded", True),
        ("allow_short", False),
        ("allow_leverage", False),
        ("terminal_liquidation", True),
        ("credit_cash_yield", False),
    ):
        _expect_exact(portfolio.get(field), expected, f"portfolio {field}")
    if float(portfolio.get("starting_equity_usdt", 0.0)) <= 0.0:
        raise ValueError("starting_equity_usdt must be positive")

    strategies = _mapping(config.get("strategies"), "strategies")
    ctrend = _mapping(strategies.get("ctrend"), "strategies.ctrend")
    _expect_exact(ctrend.get("feature_count"), 28, "CTREND feature count")
    _expect_exact(len(comparison_core.CTREND_FEATURE_NAMES), 28, "core CTREND feature count")
    _expect_exact(
        _mapping(ctrend.get("oscillator_periods"), "CTREND oscillator periods"),
        {
            "rsi": 14,
            "stochastic_rsi": 14,
            "stochastic_k": 14,
            "stochastic_d": 3,
            "cci": 20,
        },
        "CTREND oscillator periods",
    )
    _expect_exact(
        tuple(int(value) for value in ctrend.get("price_sma_windows", [])),
        (3, 5, 10, 20, 50, 100, 200),
        "CTREND price SMA windows",
    )
    _expect_exact(
        tuple(int(value) for value in ctrend.get("quote_volume_sma_windows", [])),
        (3, 5, 10, 20, 50, 100, 200),
        "CTREND volume SMA windows",
    )
    _expect_exact(
        _mapping(ctrend.get("price_macd"), "CTREND price MACD"),
        {"fast": 12, "slow": 26, "signal": 9},
        "CTREND price MACD",
    )
    _expect_exact(
        _mapping(ctrend.get("quote_volume_macd"), "CTREND volume MACD"),
        {"fast": 12, "slow": 26, "signal": 9},
        "CTREND volume MACD",
    )
    _expect_exact(ctrend.get("training_cross_sections"), 52, "CTREND training weeks")
    _expect_exact(ctrend.get("chaikin_money_flow_window"), 21, "CTREND CMF window")
    _expect_exact(
        _mapping(ctrend.get("bollinger"), "CTREND Bollinger parameters"),
        {"window": 20, "standard_deviations": 2.0},
        "CTREND Bollinger parameters",
    )
    _expect_exact(
        tuple(float(value) for value in ctrend.get("cross_section_rank_range", [])),
        (-0.5, 0.5),
        "CTREND rank range",
    )
    _expect_exact(ctrend.get("decision_weekday_utc"), "Sunday", "CTREND decision day")
    _expect_exact(float(ctrend.get("l1_ratio", -1.0)), 0.5, "CTREND l1 ratio")
    _expect_exact(ctrend.get("alpha_selector"), "corrected_aic", "CTREND alpha selector")
    _expect_exact(
        tuple(float(value) for value in ctrend.get("alpha_grid", [])),
        (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1),
        "CTREND alpha grid",
    )
    ctrend_portfolios = _mapping(ctrend.get("portfolios"), "CTREND portfolios")
    _expect_exact(
        _mapping(ctrend_portfolios.get("ctrend_top2"), "ctrend_top2"),
        {"selected_pairs": 2, "equal_weight": True, "always_invest": True},
        "ctrend_top2 policy",
    )
    _expect_exact(
        _mapping(ctrend_portfolios.get("ctrend_top1_net_gate"), "ctrend_top1_net_gate"),
        {"selected_pairs": 1, "equal_weight": True, "minimum_forecast_bps": 21.0},
        "ctrend_top1_net_gate policy",
    )

    donchian = _mapping(strategies.get("donchian_ensemble"), "donchian ensemble")
    _expect_exact(
        tuple(int(value) for value in donchian.get("horizons_days", [])),
        (5, 10, 20, 30, 60, 90, 150, 250, 360),
        "Donchian horizons",
    )
    _expect_exact(donchian.get("volatility_window_days"), 90, "Donchian vol window")
    _expect_exact(
        float(donchian.get("annualized_volatility_target", -1.0)),
        0.25,
        "Donchian vol target",
    )
    _expect_exact(
        float(donchian.get("volatility_rebalance_relative_threshold", -1.0)),
        0.2,
        "Donchian turnover threshold",
    )
    _expect_exact(float(donchian.get("per_asset_sleeve", -1.0)), 0.1, "Donchian sleeve")
    _expect_exact(
        float(donchian.get("per_horizon_leverage_cap", -1.0)),
        1.0,
        "Donchian leverage cap",
    )
    _expect_exact(
        donchian.get("stop"),
        "nondecreasing_donchian_midpoint",
        "Donchian stop policy",
    )
    _expect_exact(donchian.get("same_day_stop_allowed"), False, "Donchian stop timing")

    tsmom = _mapping(strategies.get("time_series_momentum"), "time-series momentum")
    _expect_exact(tsmom.get("volatility_window_days"), 90, "TSMOM vol window")
    _expect_exact(float(tsmom.get("maximum_pair_weight", -1.0)), 0.25, "TSMOM cap")
    _expect_exact(
        tsmom.get("allocation"),
        "inverse_volatility_with_cash_remainder",
        "TSMOM allocation",
    )
    variants = _mapping(tsmom.get("variants"), "time-series momentum variants")
    _expect_exact(
        tuple(
            int(value)
            for value in _mapping(variants.get("tsmom_12m_long_cash"), "tsmom_12m_long_cash").get(
                "lookbacks_days", []
            )
        ),
        (365,),
        "12-month TSMOM lookbacks",
    )
    _expect_exact(
        tuple(
            int(value)
            for value in _mapping(
                variants.get("tsmom_blend_1_3_12_long_cash"),
                "tsmom_blend_1_3_12_long_cash",
            ).get("lookbacks_days", [])
        ),
        (30, 90, 365),
        "blended TSMOM lookbacks",
    )

    benchmarks = _mapping(config.get("benchmarks"), "benchmarks")
    _expect_exact(
        tuple(benchmarks),
        (
            "equal_weight_buy_hold",
            "btc_buy_hold",
            "regime_rotation_30d_top1",
            "no_trade",
        ),
        "benchmark order",
    )
    _expect_exact(
        _mapping(benchmarks.get("equal_weight_buy_hold"), "equal-weight benchmark"),
        {"pair_weight": 0.1},
        "equal-weight benchmark",
    )
    _expect_exact(
        _mapping(benchmarks.get("btc_buy_hold"), "BTC benchmark"),
        {"symbol": "BTCUSDT", "weight": 1.0},
        "BTC benchmark",
    )
    _expect_exact(
        _mapping(benchmarks.get("regime_rotation_30d_top1"), "regime benchmark"),
        {
            "formation_days": 30,
            "market_regime": "equal_weight_mean_return_strictly_positive",
            "selection": "highest_pair_return",
            "selected_pairs": 1,
        },
        "regime benchmark",
    )
    _expect_exact(
        _mapping(benchmarks.get("no_trade"), "no-trade benchmark"),
        {"cash_weight": 1.0},
        "no-trade benchmark",
    )
    smoke = _mapping(config.get("smoke"), "smoke")
    minimum = int(smoke.get("minimum_days", 0))
    default = int(smoke.get("default_days", 0))
    maximum = int(smoke.get("maximum_days", 0))
    if not 1 <= minimum <= default <= maximum <= 31:
        raise ValueError("smoke duration must be frozen inside [1, 31] days")
    _expect_exact(smoke.get("evidence_eligible"), False, "smoke evidence policy")
    results = _mapping(config.get("results"), "results")
    _expect_exact(
        results.get("output_dir"),
        "labs/results/published-strategy-comparison/three-month-20260703-v1",
        "comparison output directory",
    )
    _expect_exact(results.get("require_new_directory"), True, "output overwrite policy")
    for field in (
        "write_daily_equity",
        "write_daily_weights",
        "write_decisions",
        "write_leaderboard",
        "write_provenance",
    ):
        _expect_exact(results.get(field), True, f"results {field}")


def _load_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    config = _mapping(raw, "configuration root")
    _validate_frozen_config(config)
    return config


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame_sha256(frame: pd.DataFrame, symbol: str) -> str:
    digest = hashlib.sha256(symbol.encode("ascii"))
    timestamps = pd.to_datetime(frame["timestamp"], utc=True).astype("int64")
    digest.update(np.asarray(timestamps, dtype="<i8").tobytes(order="C"))
    for column in FRAME_HASH_COLUMNS[1:]:
        values = pd.to_numeric(frame[column], errors="raise")
        digest.update(np.asarray(values, dtype="<f8").tobytes(order="C"))
    return digest.hexdigest()


def _validate_symbol_frame(
    frame: pd.DataFrame,
    *,
    symbol: str,
    expected_dates: pd.DatetimeIndex,
) -> dict[str, Any]:
    missing_columns = sorted(set(FRAME_HASH_COLUMNS).difference(frame.columns))
    if missing_columns:
        raise ValueError(f"{symbol} archive is missing columns: {missing_columns}")
    timestamps = pd.DatetimeIndex(pd.to_datetime(frame["timestamp"], utc=True))
    if timestamps.has_duplicates:
        raise ValueError(f"{symbol} archive contains duplicate daily timestamps")
    if not timestamps.is_monotonic_increasing:
        raise ValueError(f"{symbol} archive timestamps are not increasing")
    if not timestamps.equals(expected_dates):
        missing = expected_dates.difference(timestamps)
        extra = timestamps.difference(expected_dates)
        raise ValueError(
            f"{symbol} daily coverage mismatch: missing={len(missing)} extra={len(extra)}"
        )

    numeric: dict[str, np.ndarray] = {}
    for column in FRAME_HASH_COLUMNS[1:]:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype="float64")
        if not bool(np.isfinite(values).all()):
            raise ValueError(f"{symbol} {column} contains non-finite values")
        numeric[column] = values
    for column in ("open", "high", "low", "close"):
        if bool(np.any(numeric[column] <= 0.0)):
            raise ValueError(f"{symbol} {column} contains non-positive values")
    if bool(np.any(numeric["quote_volume"] < 0.0)):
        raise ValueError(f"{symbol} quote_volume contains negative values")
    if bool(
        np.any(numeric["high"] < numeric["open"])
        or np.any(numeric["high"] < numeric["close"])
        or np.any(numeric["high"] < numeric["low"])
        or np.any(numeric["low"] > numeric["open"])
        or np.any(numeric["low"] > numeric["close"])
    ):
        raise ValueError(f"{symbol} daily OHLC invariants are violated")
    return {
        "rows": len(frame),
        "first_timestamp": timestamps[0].isoformat(),
        "last_timestamp": timestamps[-1].isoformat(),
        "frame_sha256": _frame_sha256(frame, symbol),
        "complete_daily_grid": True,
        "ohlc_valid": True,
    }


def _load_one_symbol(
    symbol: str,
    *,
    data_config: dict[str, Any],
) -> PublicArchiveLoadResult:
    return load_spot_klines(
        symbol=symbol,
        interval="1d",
        start=data_config["history_start"],
        end=data_config["archive_end_exclusive"],
        cache_dir=Path(str(data_config["cache_dir"])),
        base_url=str(data_config["source_base"]),
    )


def _load_archives(
    config: dict[str, Any],
    *,
    workers_override: int | None,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any], dict[str, str]]:
    data = _mapping(config["data"], "data")
    workers = int(data.get("workers", len(comparison_core.SYMBOLS)))
    if workers_override is not None:
        workers = workers_override
    if not 1 <= workers <= len(comparison_core.SYMBOLS):
        raise ValueError(f"workers must be between 1 and {len(comparison_core.SYMBOLS)}")

    loads: dict[str, PublicArchiveLoadResult] = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_load_one_symbol, symbol, data_config=data): symbol
            for symbol in comparison_core.SYMBOLS
        }
        for future in as_completed(futures):
            symbol = futures[future]
            result = future.result()
            loads[symbol] = result
            print(
                f"loaded {symbol}: rows={len(result.candles)} "
                f"files={len(result.source_files)} missing_days={len(result.missing_days)}",
                flush=True,
            )

    lower = _utc(data["history_start"], "history_start")
    upper = _utc(data["archive_end_exclusive"], "archive_end_exclusive")
    expected_dates = pd.date_range(lower, upper, freq="1D", inclusive="left")
    frames: dict[str, pd.DataFrame] = {}
    source_files: dict[str, list[dict[str, Any]]] = {}
    coverage: dict[str, dict[str, Any]] = {}
    archive_hashes: dict[str, str] = {}
    for symbol in comparison_core.SYMBOLS:
        result = loads[symbol]
        if result.missing_days:
            raise RuntimeError(f"{symbol} has missing archive days: {result.missing_days}")
        frame = result.candles.copy()
        coverage[symbol] = _validate_symbol_frame(
            frame,
            symbol=symbol,
            expected_dates=expected_dates,
        )
        frames[symbol] = frame
        rows = [asdict(source) for source in result.source_files]
        source_files[symbol] = rows
        for row in rows:
            path = str(row["path"])
            digest = str(row["sha256"])
            if path in archive_hashes and archive_hashes[path] != digest:
                raise RuntimeError(f"conflicting archive hashes for {path}")
            archive_hashes[path] = digest

    provenance = {
        "source": data["source"],
        "source_base": data["source_base"],
        "interval": data["interval"],
        "loaded_period": [lower.isoformat(), upper.isoformat()],
        "symbols": list(comparison_core.SYMBOLS),
        "expected_daily_rows_per_symbol": len(expected_dates),
        "coverage": coverage,
        "source_files": source_files,
        "archive_count": len(archive_hashes),
        "official_public_data_only": True,
        "authenticated_exchange_access": False,
    }
    return frames, provenance, archive_hashes


def _rehash_archives(expected: dict[str, str]) -> dict[str, str]:
    actual: dict[str, str] = {}
    for raw_path in sorted(expected):
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"archive disappeared during run: {path}")
        actual[raw_path] = _sha256_file(path)
    return actual


def _source_hashes() -> dict[str, str]:
    core_path = Path(str(comparison_core.__file__)).resolve()
    paths = (Path(__file__).resolve(), core_path)
    return {str(path): _sha256_file(path) for path in paths}


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _smoke_days(config: dict[str, Any], requested: int | None) -> int | None:
    if requested is None:
        return None
    smoke = _mapping(config["smoke"], "smoke")
    days = int(smoke["default_days"]) if requested == 0 else requested
    minimum = int(smoke["minimum_days"])
    maximum = int(smoke["maximum_days"])
    if not minimum <= days <= maximum:
        raise ValueError(f"smoke DAYS must be between {minimum} and {maximum}")
    return days


def _effective_validation_end(config: dict[str, Any], smoke_days: int | None) -> pd.Timestamp:
    data = _mapping(config["data"], "data")
    validation_start = _utc(data["validation_start"], "validation_start")
    validation_end = _utc(data["validation_end_exclusive"], "validation_end_exclusive")
    if smoke_days is None:
        return validation_end
    smoke_end = validation_start + pd.Timedelta(days=smoke_days)
    if smoke_end > validation_end:
        raise ValueError("smoke duration exceeds the frozen validation interval")
    return smoke_end


def _scenario_summaries(comparison: Any) -> dict[str, dict[str, Any]]:
    scenarios = comparison.scenarios
    if not isinstance(scenarios, dict):
        raise TypeError("ComparisonResults.scenarios must be a mapping")
    output: dict[str, dict[str, Any]] = {}
    for raw_cost, strategy_results in sorted(scenarios.items(), key=lambda item: float(item[0])):
        if not isinstance(strategy_results, dict):
            raise TypeError("each cost scenario must map strategy id to PortfolioResult")
        cost_key = f"{float(raw_cost):g}"
        output[cost_key] = {}
        for strategy_id in EXPECTED_STRATEGIES:
            if strategy_id not in strategy_results:
                raise RuntimeError(f"cost scenario {raw_cost} is missing strategy {strategy_id}")
            result = strategy_results[strategy_id]
            output[cost_key][strategy_id] = dict(result.summary)
    return output


def _normalize_artifact_paths(out: Path, artifacts: dict[str, str]) -> dict[str, Path]:
    normalized: dict[str, Path] = {}
    for name, raw_path in artifacts.items():
        path = Path(raw_path)
        if not path.is_absolute() and not path.exists():
            path = out / path
        if not path.is_file():
            raise FileNotFoundError(f"core did not write artifact {name}: {path}")
        normalized[str(name)] = path
    return normalized


def _material_artifact_hashes(out: Path) -> dict[str, str]:
    excluded = {"artifact-hashes.json", "summary.json"}
    return {
        str(path.relative_to(out)): _sha256_file(path)
        for path in sorted(out.rglob("*"))
        if path.is_file() and path.name not in excluded
    }


def main() -> int:
    args = _parser().parse_args()
    if args.validate_only and args.smoke is not None:
        raise ValueError("validate-only and smoke cannot be combined")
    if args.validate_only and args.out is not None:
        raise ValueError("validate-only does not write an output directory")

    config_path = args.config.resolve()
    config = _load_config(config_path)
    smoke_days = _smoke_days(config, args.smoke)
    effective_end = _effective_validation_end(config, smoke_days)
    data_config = _mapping(config["data"], "data")
    validation_start = _utc(data_config["validation_start"], "validation_start")
    portfolio_config = _mapping(config["portfolio"], "portfolio")
    costs = tuple(float(value) for value in portfolio_config["round_trip_cost_scenarios_bps"])
    starting_equity = float(portfolio_config["starting_equity_usdt"])
    gate_cost = float(portfolio_config["base_gate_round_trip_cost_bps"])

    source_hashes = _source_hashes()
    config_hash = _sha256_file(config_path)
    frames, provenance, archive_hashes = _load_archives(
        config,
        workers_override=args.workers,
    )
    if _rehash_archives(archive_hashes) != archive_hashes:
        raise RuntimeError("public archive files changed during source validation")

    validation = {
        "history_start": _utc(data_config["history_start"], "history_start").isoformat(),
        "validation_start": validation_start.isoformat(),
        "frozen_validation_end_exclusive": _utc(
            data_config["validation_end_exclusive"], "validation_end_exclusive"
        ).isoformat(),
        "effective_validation_end_exclusive": effective_end.isoformat(),
        "scored_days": int((effective_end - validation_start) / pd.Timedelta(days=1)),
        "terminal_open_present": True,
        "symbols": list(comparison_core.SYMBOLS),
        "pair_count": len(comparison_core.SYMBOLS),
        "daily_rows_per_symbol": provenance["expected_daily_rows_per_symbol"],
        "archive_count": provenance["archive_count"],
        "complete_daily_grid": True,
        "ohlc_valid": True,
        "consumed_period": True,
    }
    if args.validate_only:
        print(
            json.dumps(
                {
                    "status": "VALID_OFFICIAL_ARCHIVES_NO_BACKTEST",
                    "research_only": True,
                    "trade_authorized": False,
                    "operational_action": "NO_TRADE",
                    "validation": validation,
                    "configuration_sha256": config_hash,
                    "source_sha256": source_hashes,
                    "archive_sha256": archive_hashes,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    panel = comparison_core.load_daily_panel(frames, symbols=comparison_core.SYMBOLS)
    weights = comparison_core.build_strategy_weights(
        panel,
        validation_start=validation_start,
        validation_end=effective_end,
        gate_round_trip_cost_bps=gate_cost,
    )
    if tuple(weights) != EXPECTED_STRATEGIES:
        raise RuntimeError(
            f"core strategy order changed: expected {EXPECTED_STRATEGIES}, got {tuple(weights)}"
        )
    comparison = comparison_core.run_cost_scenarios(
        panel,
        weights,
        validation_start=validation_start,
        validation_end=effective_end,
        costs=costs,
        starting_equity=starting_equity,
    )
    scenario_summaries = _scenario_summaries(comparison)

    results_config = _mapping(config["results"], "results")
    if args.out is not None:
        out = args.out
    elif smoke_days is not None:
        out = Path(str(results_config["output_dir"])).parent / f"smoke-{smoke_days}d"
    else:
        out = Path(str(results_config["output_dir"]))
    if out.exists():
        raise FileExistsError(f"refusing to overwrite comparison output: {out}")

    resolved_config = deepcopy(config)
    resolved_config["runtime"] = {
        "smoke": smoke_days is not None,
        "smoke_days": smoke_days,
        "effective_validation_end_exclusive": effective_end.isoformat(),
        "evidence_eligible": smoke_days is None,
    }
    artifacts = comparison_core.write_artifacts(
        out,
        comparison,
        provenance=provenance,
        frozen_config=resolved_config,
    )
    normalized_artifacts = _normalize_artifact_paths(out, artifacts)
    _write_json(out / "validation.json", validation)
    _write_json(out / "source-hashes.json", source_hashes)
    _write_json(
        out / "configuration-hashes.json",
        {str(config_path): config_hash},
    )

    if _source_hashes() != source_hashes:
        raise RuntimeError("runner or comparison core changed during the backtest")
    if _sha256_file(config_path) != config_hash:
        raise RuntimeError("frozen comparison YAML changed during the backtest")
    if _rehash_archives(archive_hashes) != archive_hashes:
        raise RuntimeError("public archive files changed during the backtest")

    summary = {
        "schema_version": EXPECTED_SCHEMA_VERSION,
        "campaign_id": config["campaign_id"],
        "status": (
            "SMOKE_COMPLETED_NO_INTERPRETATION"
            if smoke_days is not None
            else "CONSUMED_DESCRIPTIVE_COMPARISON_COMPLETED"
        ),
        "research_only": True,
        "trade_authorized": False,
        "deployment_ready": False,
        "operational_action": "NO_TRADE",
        "smoke": smoke_days is not None,
        "smoke_days": smoke_days,
        "descriptive_evidence_eligible": smoke_days is None,
        "promotion_eligible": False,
        "validation": validation,
        "strategy_ids": list(EXPECTED_STRATEGIES),
        "cost_scenarios_bps": list(costs),
        "scenario_summaries": scenario_summaries,
        "artifacts": {name: str(path) for name, path in normalized_artifacts.items()},
        "source_sha256": source_hashes,
        "configuration_sha256": config_hash,
        "archive_sha256": archive_hashes,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "platform": platform.platform(),
        },
        "limitations": list(config.get("limitations", [])),
    }
    _write_json(out / "summary.json", summary)
    artifact_hashes = _material_artifact_hashes(out)
    _write_json(out / "artifact-hashes.json", artifact_hashes)
    print(
        f"status={summary['status']} operational_action=NO_TRADE output={out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
