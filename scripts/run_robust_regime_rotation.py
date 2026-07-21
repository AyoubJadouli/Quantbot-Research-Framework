#!/usr/bin/env python3
"""Run the frozen, research-only robust regime-rotation campaign.

Only official public Binance Spot daily archives are downloaded.  This runner
has no authenticated client, credential input, broker adapter, or order path.
Every mode preserves the operational ``NO_TRADE`` decision.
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
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantbot.data import public_archive as archive_core
from quantbot.research import published_strategy_comparison as portfolio_core
from quantbot.research import robust_regime_rotation as rotation_core

DEFAULT_CONFIG = Path("config/robust-regime-rotation.research.yaml")
EXPECTED_SCHEMA_VERSION = "robust-regime-rotation.v1"
EXPECTED_CAMPAIGN_ID = "robust-regime-rotation-consumed-5y-20260705-v3"
EXPECTED_SYMBOLS = tuple(portfolio_core.SYMBOLS)
EXPECTED_STRATEGIES = tuple(rotation_core.STRATEGY_IDS)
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
            "Rebuild guarded monthly regime rotation on official public Spot daily data. "
            "Research only; operational action remains NO_TRADE."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Download/cache and validate the frozen daily panel without backtesting.",
    )
    parser.add_argument(
        "--smoke",
        nargs="?",
        const=0,
        type=int,
        metavar="MONTHS",
        help=(
            "Run a non-evidence smoke campaign. Omitting MONTHS uses the YAML default; "
            "the accepted range is frozen in the YAML."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="Public archive download workers; changes runtime only, never policy values.",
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
    if timestamp != timestamp.normalize():
        raise ValueError(f"{name} must be aligned to a UTC day open")
    return timestamp


def _spec_from_config(config: dict[str, Any]) -> rotation_core.GuardedRotationSpec:
    rotation = _mapping(config.get("rotation"), "rotation")
    penalties = _mapping(
        rotation.get("family_complexity_penalties_bps"),
        "rotation.family_complexity_penalties_bps",
    )
    bootstrap = _mapping(rotation.get("bootstrap"), "rotation.bootstrap")
    challenger = _mapping(rotation.get("challenger"), "rotation.challenger")
    return rotation_core.GuardedRotationSpec(
        formation_days_values=tuple(
            int(value)
            for value in _sequence(
                rotation.get("formation_days_values"),
                "rotation.formation_days_values",
            )
        ),
        top_k_values=tuple(
            int(value) for value in _sequence(rotation.get("top_k_values"), "rotation.top_k_values")
        ),
        market_threshold_bps_values=tuple(
            float(value)
            for value in _sequence(
                rotation.get("market_threshold_bps_values"),
                "rotation.market_threshold_bps_values",
            )
        ),
        min_selected_formation_bps_values=tuple(
            float(value)
            for value in _sequence(
                rotation.get("min_selected_formation_bps_values"),
                "rotation.min_selected_formation_bps_values",
            )
        ),
        calibration_windows=int(rotation.get("calibration_windows", 0)),
        required_history_days=int(rotation.get("required_history_days", 0)),
        min_calibration_trades=int(rotation.get("min_calibration_trades", -1)),
        selection_round_trip_cost_bps=float(rotation.get("selection_round_trip_cost_bps", -1.0)),
        max_drawdown_weight=float(rotation.get("max_drawdown_weight", -1.0)),
        loss_penalty_bps=float(rotation.get("loss_penalty_bps", -1.0)),
        low_trade_penalty_bps=float(rotation.get("low_trade_penalty_bps", -1.0)),
        concentration_limit=float(rotation.get("concentration_limit", -1.0)),
        concentration_penalty_bps=float(rotation.get("concentration_penalty_bps", -1.0)),
        simple_complexity_penalty_bps=float(penalties.get("simple", -1.0)),
        generalized_complexity_penalty_bps=float(penalties.get("generalized", -1.0)),
        topk_risk_complexity_penalty_bps=float(penalties.get("topk_risk", -1.0)),
        challenger_pair_weight=float(challenger.get("pair_weight", -1.0)),
        bootstrap_seed=int(bootstrap.get("seed", 0)),
        bootstrap_samples=int(bootstrap.get("samples", 0)),
        bootstrap_block_months=int(bootstrap.get("block_months", 0)),
    )


def _validate_frozen_config(config: dict[str, Any]) -> None:
    _expect_exact(config.get("schema_version"), EXPECTED_SCHEMA_VERSION, "schema version")
    _expect_exact(config.get("campaign_id"), EXPECTED_CAMPAIGN_ID, "campaign id")
    for field, expected in (
        ("research_only", True),
        ("trade_authorized", False),
        ("deployment_ready", False),
        ("operational_action", "NO_TRADE"),
        ("consumed_evidence", True),
        ("promotion_eligible", False),
    ):
        _expect_exact(config.get(field), expected, field.replace("_", " "))

    compliance = _mapping(config.get("compliance"), "compliance")
    _expect_exact(
        compliance,
        {
            "policy_mode": "research_only_no_orders",
            "universe_status": "needs_scholar_review",
            "spot_only": True,
            "fully_funded": True,
        },
        "compliance policy",
    )
    symbols = tuple(str(value) for value in _sequence(config.get("symbols"), "symbols"))
    _expect_exact(symbols, EXPECTED_SYMBOLS, "symbol universe and order")

    data = _mapping(config.get("data"), "data")
    _expect_exact(data.get("source"), "official_binance_public_spot_archive", "data source")
    _expect_exact(
        data.get("source_base"),
        archive_core.PUBLIC_SPOT_ARCHIVE_BASE,
        "official archive base URL",
    )
    _expect_exact(data.get("interval"), "1d", "data interval")
    _expect_exact(
        data.get("cache_dir"),
        "data/raw/robust-regime-rotation-1d",
        "archive cache directory",
    )
    history_start = _utc(data.get("history_start"), "history_start")
    validation_start = _utc(data.get("validation_start"), "validation_start")
    validation_end = _utc(data.get("validation_end_exclusive"), "validation_end_exclusive")
    terminal_open = _utc(data.get("terminal_open_time"), "terminal_open_time")
    archive_end = _utc(data.get("archive_end_exclusive"), "archive_end_exclusive")
    _expect_exact(history_start, pd.Timestamp("2021-06-01", tz="UTC"), "history start")
    _expect_exact(validation_start, pd.Timestamp("2022-10-01", tz="UTC"), "validation start")
    _expect_exact(validation_end, pd.Timestamp("2026-07-01", tz="UTC"), "validation end")
    _expect_exact(terminal_open, validation_end, "terminal open")
    _expect_exact(archive_end, validation_end + pd.Timedelta(days=1), "archive end")
    if not history_start < validation_start < validation_end < archive_end:
        raise ValueError("frozen history/validation/archive bounds are not ordered")
    for field in (
        "require_complete_daily_grid",
        "require_valid_ohlc",
        "point_in_time_eligibility_only",
        "prohibit_full_sample_row_filter",
    ):
        _expect_exact(data.get(field), True, f"data {field}")
    _expect_exact(
        int(data.get("expected_scored_complete_months", 0)),
        45,
        "expected scored months",
    )
    workers = int(data.get("workers", 0))
    if not 1 <= workers <= len(EXPECTED_SYMBOLS):
        raise ValueError(f"data workers must be between 1 and {len(EXPECTED_SYMBOLS)}")

    spec = _spec_from_config(config)
    _expect_exact(spec, rotation_core.GuardedRotationSpec(), "guarded rotation spec")
    rotation = _mapping(config.get("rotation"), "rotation")
    _expect_exact(
        int(rotation.get("minimum_complex_family_history_months", 0)),
        12,
        "minimum complex-family history",
    )
    _expect_exact(
        tuple(str(value) for value in _sequence(rotation.get("families"), "rotation.families")),
        ("simple", "generalized", "topk_risk", "no_trade"),
        "rotation family order",
    )
    _expect_exact(
        rotation.get("stable_tie_break"),
        "parameter_then_universe_order",
        "stable tie break",
    )
    challenger = _mapping(rotation.get("challenger"), "rotation.challenger")
    _expect_exact(
        challenger,
        {
            "strategy_id": "guard12_cap2",
            "reuse_baseline_policy": True,
            "maximum_selected_pairs": 2,
            "maximum_pair_weight": 0.5,
            "pair_weight": 0.5,
            "require_individually_positive_momentum": True,
            "require_chosen_minimum_momentum": True,
            "leave_unused_allocation_in_cash": True,
        },
        "sole challenger",
    )

    controls = _mapping(config.get("controls"), "controls")
    _expect_exact(
        tuple(
            str(value)
            for value in _sequence(controls.get("strategy_order"), "controls.strategy_order")
        ),
        EXPECTED_STRATEGIES,
        "strategy order",
    )
    _expect_exact(
        _mapping(controls.get("fixed60_top1"), "controls.fixed60_top1"),
        {
            "formation_days": 60,
            "top_k": 1,
            "market_threshold_bps": 0.0,
            "min_selected_formation_bps": 0.0,
        },
        "fixed 60-day control",
    )
    _expect_exact(
        _mapping(controls.get("equal_weight_hold"), "controls.equal_weight_hold"),
        {"pair_weight": 0.1},
        "equal-weight control",
    )
    _expect_exact(
        _mapping(controls.get("no_trade"), "controls.no_trade"),
        {"cash_weight": 1.0},
        "cash control",
    )

    portfolio = _mapping(config.get("portfolio"), "portfolio")
    costs = tuple(
        float(value)
        for value in _sequence(
            portfolio.get("round_trip_cost_scenarios_bps"),
            "portfolio.round_trip_cost_scenarios_bps",
        )
    )
    _expect_exact(costs, (21.0, 31.0, 51.0), "round-trip cost scenarios")
    _expect_exact(float(portfolio.get("starting_equity_usdt", 0.0)), 100.0, "starting equity")
    _expect_exact(float(portfolio.get("primary_decision_cost_bps", -1.0)), 31.0, "primary cost")
    for field, expected in (
        ("long_only", True),
        ("fully_funded", True),
        ("allow_short", False),
        ("allow_leverage", False),
        ("terminal_liquidation", True),
        ("credit_cash_yield", False),
        ("drift_aware_weights", True),
        ("next_open_execution", True),
    ):
        _expect_exact(portfolio.get(field), expected, f"portfolio {field}")

    decision = _mapping(config.get("historical_decision_rule"), "historical_decision_rule")
    _expect_exact(
        decision,
        {
            "label_if_all_gates_pass": "historical_improvement_diagnostic",
            "otherwise": "historical_challenger_rejected",
            "positive_at_31bps": True,
            "beats_baseline_at_31bps": True,
            "drawdown_no_worse_than_baseline": True,
            "maximum_pair_weight": 0.5,
            "positive_first_half": True,
            "positive_second_half": True,
            "positive_at_51bps": True,
            "leave_one_traded_month_out_above_start": True,
            "prospective_promotion_outside_campaign": True,
        },
        "historical decision rule",
    )
    _expect_exact(
        _mapping(config.get("prospective_lock"), "prospective_lock"),
        {
            "outside_current_campaign": True,
            "minimum_completed_months": 24,
            "minimum_traded_months": 12,
            "maximum_completed_months": 36,
            "single_evaluation": True,
        },
        "prospective lock",
    )

    smoke = _mapping(config.get("smoke"), "smoke")
    minimum = int(smoke.get("minimum_months", 0))
    default = int(smoke.get("default_months", 0))
    maximum = int(smoke.get("maximum_months", 0))
    if not 1 <= minimum <= default <= maximum <= 3:
        raise ValueError("smoke duration must be frozen inside [1, 3] months")
    _expect_exact(smoke.get("evidence_eligible"), False, "smoke evidence policy")

    results = _mapping(config.get("results"), "results")
    _expect_exact(
        results.get("output_dir"),
        "labs/results/robust-regime-rotation/consumed-5y-20260705-v3",
        "campaign output directory",
    )
    _expect_exact(results.get("require_new_directory"), True, "output overwrite policy")
    _expect_exact(
        results.get("require_new_evidence_output"),
        True,
        "new evidence output policy",
    )
    for field in (
        "write_daily_equity",
        "write_daily_weights",
        "write_decisions",
        "write_monthly_returns",
        "write_provenance",
        "write_source_hashes",
        "write_artifact_hashes",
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
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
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
    archive_end: pd.Timestamp,
) -> archive_core.PublicArchiveLoadResult:
    return archive_core.load_spot_klines(
        symbol=symbol,
        interval="1d",
        start=data_config["history_start"],
        end=archive_end,
        cache_dir=Path(str(data_config["cache_dir"])),
        base_url=str(data_config["source_base"]),
    )


def _load_archives(
    config: dict[str, Any],
    *,
    archive_end: pd.Timestamp,
    workers_override: int | None,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any], dict[str, str]]:
    data = _mapping(config["data"], "data")
    workers = int(data.get("workers", len(EXPECTED_SYMBOLS)))
    if workers_override is not None:
        workers = workers_override
    if not 1 <= workers <= len(EXPECTED_SYMBOLS):
        raise ValueError(f"workers must be between 1 and {len(EXPECTED_SYMBOLS)}")

    loads: dict[str, archive_core.PublicArchiveLoadResult] = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _load_one_symbol,
                symbol,
                data_config=data,
                archive_end=archive_end,
            ): symbol
            for symbol in EXPECTED_SYMBOLS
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
    expected_dates = pd.date_range(lower, archive_end, freq="1D", inclusive="left")
    frames: dict[str, pd.DataFrame] = {}
    coverage: dict[str, dict[str, Any]] = {}
    source_files: dict[str, list[dict[str, Any]]] = {}
    archive_hashes: dict[str, str] = {}
    for symbol in EXPECTED_SYMBOLS:
        result = loads[symbol]
        if result.missing_days:
            raise RuntimeError(f"{symbol} has missing official archive days: {result.missing_days}")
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
        "loaded_period": [lower.isoformat(), archive_end.isoformat()],
        "symbols": list(EXPECTED_SYMBOLS),
        "expected_daily_rows_per_symbol": len(expected_dates),
        "coverage": coverage,
        "source_files": source_files,
        "archive_count": len(archive_hashes),
        "official_public_data_only": True,
        "authenticated_exchange_access": False,
        "point_in_time_eligibility_only": True,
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
    paths = (
        Path(__file__).resolve(),
        Path(str(rotation_core.__file__)).resolve(),
        Path(str(portfolio_core.__file__)).resolve(),
        Path(str(archive_core.__file__)).resolve(),
    )
    return {str(path): _sha256_file(path) for path in paths}


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _smoke_months(config: dict[str, Any], requested: int | None) -> int | None:
    if requested is None:
        return None
    smoke = _mapping(config["smoke"], "smoke")
    months = int(smoke["default_months"]) if requested == 0 else requested
    minimum = int(smoke["minimum_months"])
    maximum = int(smoke["maximum_months"])
    if not minimum <= months <= maximum:
        raise ValueError(f"smoke MONTHS must be between {minimum} and {maximum}")
    return months


def _effective_validation_end(config: dict[str, Any], smoke_months: int | None) -> pd.Timestamp:
    data = _mapping(config["data"], "data")
    validation_start = _utc(data["validation_start"], "validation_start")
    validation_end = _utc(data["validation_end_exclusive"], "validation_end_exclusive")
    if smoke_months is None:
        return validation_end
    smoke_end = validation_start + pd.offsets.MonthBegin(smoke_months)
    if smoke_end > validation_end:
        raise ValueError("smoke duration exceeds the frozen validation interval")
    return smoke_end


def _material_artifact_hashes(out: Path) -> dict[str, str]:
    return {
        str(path.relative_to(out)): _sha256_file(path)
        for path in sorted(out.rglob("*"))
        if path.is_file() and path.name != "artifact-hashes.json"
    }


def _validation_payload(
    config: dict[str, Any],
    *,
    effective_end: pd.Timestamp,
    archive_end: pd.Timestamp,
    provenance: dict[str, Any],
    smoke_months: int | None,
) -> dict[str, Any]:
    data = _mapping(config["data"], "data")
    validation_start = _utc(data["validation_start"], "validation_start")
    score_months = len(pd.date_range(validation_start, effective_end, freq="MS", inclusive="left"))
    if smoke_months is None and score_months != 45:
        raise RuntimeError(
            f"frozen consumed replication must contain 45 months, got {score_months}"
        )
    return {
        "history_start": _utc(data["history_start"], "history_start").isoformat(),
        "validation_start": validation_start.isoformat(),
        "frozen_validation_end_exclusive": _utc(
            data["validation_end_exclusive"], "validation_end_exclusive"
        ).isoformat(),
        "effective_validation_end_exclusive": effective_end.isoformat(),
        "effective_archive_end_exclusive": archive_end.isoformat(),
        "score_months": score_months,
        "terminal_open_present": True,
        "symbols": list(EXPECTED_SYMBOLS),
        "pair_count": len(EXPECTED_SYMBOLS),
        "daily_rows_per_symbol": provenance["expected_daily_rows_per_symbol"],
        "archive_count": provenance["archive_count"],
        "complete_daily_grid": True,
        "ohlc_valid": True,
        "point_in_time_eligibility_only": True,
        "consumed_period": True,
        "smoke": smoke_months is not None,
        "historical_diagnostic_eligible": smoke_months is None,
        "promotion_evidence_eligible": False,
    }


def main() -> int:
    args = _parser().parse_args()
    if args.validate_only and args.smoke is not None:
        raise ValueError("validate-only and smoke cannot be combined")
    if args.validate_only and args.out is not None:
        raise ValueError("validate-only does not write an output directory")

    config_path = args.config.resolve()
    config = _load_config(config_path)
    spec = _spec_from_config(config)
    smoke_months = _smoke_months(config, args.smoke)
    effective_end = _effective_validation_end(config, smoke_months)
    effective_archive_end = effective_end + pd.Timedelta(days=1)
    data = _mapping(config["data"], "data")
    validation_start = _utc(data["validation_start"], "validation_start")
    portfolio = _mapping(config["portfolio"], "portfolio")
    costs = tuple(float(value) for value in portfolio["round_trip_cost_scenarios_bps"])
    starting_equity = float(portfolio["starting_equity_usdt"])

    results = _mapping(config["results"], "results")
    if args.out is not None:
        out = args.out
    elif smoke_months is not None:
        out = Path(str(results["output_dir"])).parent / f"smoke-{smoke_months}m"
    else:
        out = Path(str(results["output_dir"]))
    if not args.validate_only and out.exists():
        raise FileExistsError(f"refusing to overwrite robust rotation output: {out}")

    source_hashes = _source_hashes()
    config_hash = _sha256_file(config_path)
    frames, provenance, archive_hashes = _load_archives(
        config,
        archive_end=effective_archive_end,
        workers_override=args.workers,
    )
    if _rehash_archives(archive_hashes) != archive_hashes:
        raise RuntimeError("public archive files changed during source validation")
    validation = _validation_payload(
        config,
        effective_end=effective_end,
        archive_end=effective_archive_end,
        provenance=provenance,
        smoke_months=smoke_months,
    )
    if args.validate_only:
        print(
            json.dumps(
                {
                    "status": "VALID_OFFICIAL_ARCHIVES_NO_BACKTEST",
                    "schema_version": EXPECTED_SCHEMA_VERSION,
                    "campaign_id": EXPECTED_CAMPAIGN_ID,
                    "research_only": True,
                    "trade_authorized": False,
                    "deployment_ready": False,
                    "operational_action": "NO_TRADE",
                    "promotion_eligible": False,
                    "validation": validation,
                    "configuration_sha256": {str(config_path): config_hash},
                    "source_sha256": source_hashes,
                    "archive_sha256": archive_hashes,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    panel = portfolio_core.load_daily_panel(frames, symbols=EXPECTED_SYMBOLS)
    built, comparison = rotation_core.evaluate_rotation_strategies(
        panel,
        validation_start=validation_start,
        validation_end=effective_end,
        costs=costs,
        starting_equity=starting_equity,
        spec=spec,
    )
    if tuple(built.strategies) != EXPECTED_STRATEGIES:
        raise RuntimeError(
            f"core strategy order changed: expected {EXPECTED_STRATEGIES}, "
            f"got {tuple(built.strategies)}"
        )

    resolved_config = deepcopy(config)
    resolved_config["runtime"] = {
        "smoke": smoke_months is not None,
        "smoke_months": smoke_months,
        "effective_validation_end_exclusive": effective_end.isoformat(),
        "effective_archive_end_exclusive": effective_archive_end.isoformat(),
        "historical_diagnostic_eligible": smoke_months is None,
        "promotion_evidence_eligible": False,
    }
    provenance.update(
        {
            "configuration_sha256": {str(config_path): config_hash},
            "source_sha256": source_hashes,
            "archive_sha256": archive_hashes,
        }
    )
    bundle = rotation_core.write_rotation_artifacts(
        out,
        built=built,
        comparison=comparison,
        spec=spec,
        starting_equity=starting_equity,
        provenance=provenance,
        frozen_config=resolved_config,
    )

    if _source_hashes() != source_hashes:
        raise RuntimeError("runner or research modules changed during the backtest")
    if _sha256_file(config_path) != config_hash:
        raise RuntimeError("frozen robust rotation YAML changed during the backtest")
    if _rehash_archives(archive_hashes) != archive_hashes:
        raise RuntimeError("public archive files changed during the backtest")

    _write_json(out / "validation.json", validation)
    _write_json(out / "source-hashes.json", source_hashes)
    _write_json(out / "configuration-hashes.json", {str(config_path): config_hash})
    _write_json(out / "archive-hashes.json", archive_hashes)

    core_summary = _mapping(bundle.get("summary"), "core campaign summary")
    economic_status = str(core_summary.get("status"))
    summary = {
        **core_summary,
        "schema_version": EXPECTED_SCHEMA_VERSION,
        "campaign_id": EXPECTED_CAMPAIGN_ID,
        "status": (
            "SMOKE_COMPLETED_NO_INTERPRETATION" if smoke_months is not None else economic_status
        ),
        "historical_economic_status": economic_status,
        "research_only": True,
        "trade_authorized": False,
        "deployment_ready": False,
        "operational_action": "NO_TRADE",
        "consumed_evidence": True,
        "smoke": smoke_months is not None,
        "smoke_months": smoke_months,
        "historical_diagnostic_eligible": smoke_months is None,
        "promotion_eligible": False,
        "validation": validation,
        "cost_scenarios_bps": list(costs),
        "configuration_sha256": {str(config_path): config_hash},
        "source_sha256": source_hashes,
        "archive_sha256": archive_hashes,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "platform": platform.platform(),
        },
        "limitations": list(config.get("limitations", [])),
    }
    artifact_paths = _mapping(summary.get("artifacts"), "campaign artifacts")
    artifact_paths.update(
        {
            "validation": str(out / "validation.json"),
            "source_hashes": str(out / "source-hashes.json"),
            "configuration_hashes": str(out / "configuration-hashes.json"),
            "archive_hashes": str(out / "archive-hashes.json"),
            "artifact_hashes": str(out / "artifact-hashes.json"),
        }
    )
    summary["artifacts"] = artifact_paths
    _write_json(out / "summary.json", summary)
    _write_json(out / "artifact-hashes.json", _material_artifact_hashes(out))
    print(
        f"status={summary['status']} operational_action=NO_TRADE output={out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
