#!/usr/bin/env python3
"""Run the controlled, spot-safe inverse-weakness low-anchor backtest."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantbot.research.low_anchor_inverse import (
    ACTUAL_RETURN_THRESHOLD_BPS,
    INVERSE_RANKING_THRESHOLD_BPS,
    RANKING_TRANSFORM,
    SELECTOR_NAME,
    InverseWeaknessConfig,
    run_all_inverse_profiles,
    terminal_status,
)
from quantbot.research.low_anchor_momentum import (
    BOOTSTRAP_CONFIDENCE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    PROFILE_NAMES,
    LowAnchorConfig,
    ProfileResult,
)
from scripts import backtest_low_anchor_momentum as base

BASE_CONFIG_SHA256 = "2a52dec2184720926a4e89803342c246a8768f1730eee657d67f6e03ad6826f0"
BASE_CORE_SHA256 = "871d1e71dd7f4d3616a38467b41fe44af37ae6faa9938b58fcd83a68c6a5460a"
BASE_RUNNER_SHA256 = "5fd10f01b83fc4ab308fbb8ba7b19f2d7b15ee895239d6b6e471d3f49315a94c"
BASE_SUMMARY_SHA256 = "690e06adb69f06eb8d2377c3aa7628fff66f2ba933e82869ab3f427964dd3693"
BASE_CONTRACT = {
    "config_path": "config/low-anchor-momentum.research.yaml",
    "config_sha256": BASE_CONFIG_SHA256,
    "core_path": "src/quantbot/research/low_anchor_momentum.py",
    "core_sha256": BASE_CORE_SHA256,
    "runner_path": "scripts/backtest_low_anchor_momentum.py",
    "runner_sha256": BASE_RUNNER_SHA256,
    "full_summary_path": ("labs/results/low-anchor-momentum/full-20260703-v1/summary.json"),
    "full_summary_sha256": BASE_SUMMARY_SHA256,
}
SOURCE_PATHS = (
    Path(__file__),
    Path("src/quantbot/research/low_anchor_inverse.py"),
    Path(BASE_CONTRACT["core_path"]),
    Path(BASE_CONTRACT["runner_path"]),
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Backtest the controlled long-only inverse-weakness selector using local "
            "official Spot archives. No short, broker, API, credential, or order path."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/low-anchor-inverse.research.yaml"),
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
        raise ValueError(f"inverse weakness {name} contract changed")


def _load_config(path: Path) -> dict[str, Any]:
    config = _mapping(yaml.safe_load(path.read_text(encoding="utf-8")), "config")
    _expect_exact(
        config.get("campaign_id"),
        "low_anchor_inverse_weakness_backtest_v1",
        "campaign",
    )
    _expect_exact(config.get("mode"), "research_only_no_orders", "mode")
    _expect_exact(
        config.get("results_dir"),
        "labs/results/low-anchor-inverse",
        "results directory",
    )
    _expect_exact(
        _mapping(config.get("safety"), "safety"),
        {
            "research_only": True,
            "paper_only": True,
            "spot_only": True,
            "long_only": True,
            "fully_funded": True,
            "deployment_ready": False,
            "trade_authorized": False,
            "default_action": "NO_TRADE",
            "operational_action": "NO_TRADE",
            "no_mainnet_order_path": True,
            "no_margin": True,
            "no_borrowing": True,
            "no_derivatives": True,
            "no_short_selling": True,
            "local_archives_only": True,
        },
        "safety",
    )
    _expect_exact(
        _mapping(config.get("controlled_base"), "controlled_base"),
        BASE_CONTRACT,
        "Plan0053 base",
    )
    _expect_exact(
        _mapping(config.get("archive"), "archive"),
        {
            "root": "data/raw/overwiner-15m-1m",
            "source": "official_binance_spot_public_archive",
            "interval": "1m",
            "expected_total_files": 450,
        },
        "archive",
    )
    _expect_exact(
        tuple(_sequence(config.get("symbols"), "symbols")),
        base.SYMBOLS,
        "symbols",
    )
    _expect_exact(
        _mapping(config.get("window"), "window"),
        {
            "history_start": "2025-03-01T00:00:00Z",
            "trade_start": "2025-04-01T00:00:00Z",
            "trade_end_exclusive": "2026-07-01T00:00:00Z",
            "expected_history_rows": base.EXPECTED_HISTORY_ROWS,
            "expected_trade_rows": base.EXPECTED_TRADE_ROWS,
            "expected_total_rows": base.EXPECTED_TOTAL_ROWS,
            "expected_calendar_days": 456,
            "expected_calendar_months": 15,
        },
        "window",
    )
    _expect_exact(
        _mapping(config.get("inverse_signal"), "inverse_signal"),
        {
            "return_lookback_minutes": 120,
            "actual_return_threshold_bps": ACTUAL_RETURN_THRESHOLD_BPS,
            "inverse_ranking_threshold_bps": INVERSE_RANKING_THRESHOLD_BPS,
            "eligibility_operator": "less_than",
            "selector": SELECTOR_NAME,
            "pair_tie_break": "lowest_pair_index",
            "persisted_attempt_return": "actual_negative_return",
            "ranking_transform": RANKING_TRANSFORM,
            "only_controlled_change_from_plan0053": ("cross_pair_selection_sign"),
        },
        "inverse signal",
    )
    _expect_exact(
        tuple(_sequence(config.get("profiles"), "profiles")),
        PROFILE_NAMES,
        "profiles",
    )
    _expect_exact(
        _mapping(config.get("economics"), "economics"),
        {
            "base_round_trip_cost_bps": 21.0,
            "additional_stress_bps": 10.0,
            "one_global_capital_slot": True,
            "sequential_compounding": True,
        },
        "economics",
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
            "bootstrap_cluster": "exit_bar_open_utc_day",
            "bootstrap_include_zero_trade_days": True,
            "bootstrap_statistic": ("equal_weight_mean_daily_stressed_log_growth"),
            "minimum_positive_stressed_months": 12,
            "expected_months": 15,
            "require_every_five_month_block_positive": True,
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
            "literal_short_diagnostic_enabled": False,
        },
        "reporting",
    )
    InverseWeaknessConfig()
    return config


def _source_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in SOURCE_PATHS:
        resolved = path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"inverse source is missing: {resolved}")
        hashes[str(resolved)] = base._sha256_file(resolved)
    return hashes


def _verify_base_contract(config: Mapping[str, object]) -> tuple[dict[str, Any], dict[str, str]]:
    controlled = _mapping(config.get("controlled_base"), "controlled_base")
    expected = {
        str(Path(str(controlled["config_path"])).resolve()): str(controlled["config_sha256"]),
        str(Path(str(controlled["core_path"])).resolve()): str(controlled["core_sha256"]),
        str(Path(str(controlled["runner_path"])).resolve()): str(controlled["runner_sha256"]),
        str(Path(str(controlled["full_summary_path"])).resolve()): str(
            controlled["full_summary_sha256"]
        ),
    }
    for raw_path, expected_hash in expected.items():
        path = Path(raw_path)
        if not path.is_file() or base._sha256_file(path) != expected_hash:
            raise ValueError(f"frozen Plan0053 base hash mismatch: {path}")
    base_config = base._load_config(Path(str(controlled["config_path"])))
    base_archive = _mapping(base_config.get("archive"), "base archive")
    inverse_archive = _mapping(config.get("archive"), "inverse archive")
    if base_archive["root"] != inverse_archive["root"]:
        raise ValueError("inverse archive root differs from Plan0053")
    base_symbols = tuple(_sequence(base_config.get("symbols"), "base symbols"))
    inverse_symbols = tuple(_sequence(config.get("symbols"), "inverse symbols"))
    if base_symbols != inverse_symbols:
        raise ValueError("inverse symbols differ from Plan0053")
    base_window = _mapping(base_config.get("window"), "base window")
    inverse_window = _mapping(config.get("window"), "inverse window")
    for key in (
        "history_start",
        "trade_start",
        "trade_end_exclusive",
        "expected_history_rows",
        "expected_trade_rows",
        "expected_total_rows",
        "expected_calendar_months",
    ):
        if base_window[key] != inverse_window[key]:
            raise ValueError(f"inverse window differs from Plan0053: {key}")
    summary = _mapping(
        json.loads(Path(str(controlled["full_summary_path"])).read_text(encoding="utf-8")),
        "Plan0053 summary",
    )
    if (
        summary.get("status") != "NO_SUPPORTED_LOW_ANCHOR_MOMENTUM_PROFILE"
        or summary.get("operational_action") != "NO_TRADE"
        or summary.get("smoke") is not False
    ):
        raise ValueError("Plan0053 reference summary lost its frozen rejection")
    artifact_hashes = _mapping(
        summary.get("artifact_sha256"),
        "Plan0053 artifact hashes",
    )
    expected_artifact_names = {
        "attempts.csv",
        "trades.csv",
        "daily.csv",
        "monthly.csv",
        "profiles.csv",
    }
    if set(artifact_hashes) != expected_artifact_names:
        raise ValueError("Plan0053 reference artifact set changed")
    artifact_root = Path(str(controlled["full_summary_path"])).parent
    for name, expected_hash in artifact_hashes.items():
        path = (artifact_root / name).resolve()
        if not path.is_file() or base._sha256_file(path) != str(expected_hash):
            raise ValueError(f"frozen Plan0053 artifact hash mismatch: {path}")
        expected[str(path)] = str(expected_hash)
    return base_config, expected


def _terminal_status(
    results: Sequence[ProfileResult],
    *,
    smoke: bool,
) -> str:
    if smoke:
        return "SMOKE_COMPLETED_NO_INTERPRETATION"
    return terminal_status(results)


def _validate_inverse_attempts(results: Sequence[ProfileResult]) -> None:
    for result in results:
        for attempt in result.attempts:
            if not attempt.trailing_2h_return_bps < ACTUAL_RETURN_THRESHOLD_BPS:
                raise RuntimeError(
                    "persisted inverse attempt is not an actual return below -50 bps"
                )


def main() -> int:
    args = _parser().parse_args()
    started = datetime.now(UTC)
    monotonic_start = time.monotonic()
    config = _load_config(args.config)
    decision_stop_ns = base._smoke_stop(args.smoke_days)
    smoke = args.smoke_days is not None
    if args.validate_only and smoke:
        raise ValueError("validate-only and smoke-days cannot be combined")
    base_config, base_contract_hashes = _verify_base_contract(config)
    source_hashes = _source_hashes()
    configuration_hashes = {
        str(args.config.resolve()): base._sha256_file(args.config.resolve()),
        str(Path(BASE_CONTRACT["config_path"]).resolve()): BASE_CONFIG_SHA256,
    }
    market, provenance = base._load_market(
        base_config,
        decision_stop_ns=decision_stop_ns,
    )
    archive_hashes = base._provenance_hashes(provenance)
    if base._rehash_archives(provenance) != archive_hashes:
        raise RuntimeError("local archives changed while inverse validation was running")
    validation = {
        "rows": len(market.timestamps_ns),
        "symbols": list(market.symbols),
        "first_timestamp_ns": int(market.timestamps_ns[0]),
        "last_timestamp_ns": int(market.timestamps_ns[-1]),
        "decision_start_ns": market.decision_start_ns,
        "decision_stop_ns": market.decision_stop_ns,
        "archive_count": len(provenance),
        "full_archive_contract": (len(provenance) == 450 if not smoke else False),
        "local_archives_only": True,
        "exact_contiguous_utc_grid": True,
        "ohlc_valid": True,
        "selector": SELECTOR_NAME,
        "actual_return_threshold_bps": ACTUAL_RETURN_THRESHOLD_BPS,
        "long_only_spot_safe": True,
    }
    if args.validate_only:
        if len(provenance) != 450:
            raise RuntimeError("full validate-only requires exactly 450 archives")
        if _verify_base_contract(config)[1] != base_contract_hashes:
            raise RuntimeError("Plan0053 base contract changed during validation")
        if _source_hashes() != source_hashes:
            raise RuntimeError("inverse sources changed during validation")
        if (
            base._sha256_file(args.config.resolve())
            != configuration_hashes[str(args.config.resolve())]
        ):
            raise RuntimeError("inverse YAML changed during validation")
        print(
            json.dumps(
                {
                    "status": "VALID_LOCAL_ARCHIVES_INVERSE_NO_BACKTEST",
                    "operational_action": "NO_TRADE",
                    "validation": validation,
                    "configuration_hashes": configuration_hashes,
                    "base_contract_hashes": base_contract_hashes,
                    "source_hashes": source_hashes,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    output = args.out or Path(str(config["results_dir"])) / started.strftime("run-%Y%m%dT%H%M%SZ")
    output.mkdir(parents=True, exist_ok=False)
    base._write_json(output / "resolved-config.json", config)
    resolved_hash = base._sha256_file(output / "resolved-config.json")
    configuration_hashes[str((output / "resolved-config.json").resolve())] = resolved_hash
    base._write_json(output / "validation.json", validation)
    base._write_json(output / "source-hashes.json", source_hashes)
    base._write_json(output / "base-contract-hashes.json", base_contract_hashes)
    base._write_json(output / "archive-provenance.json", provenance)
    base._write_json(output / "configuration-hashes.json", configuration_hashes)

    results = run_all_inverse_profiles(
        market,
        base_config=LowAnchorConfig(),
        inverse_config=InverseWeaknessConfig(),
    )
    if tuple(result.profile.name for result in results) != PROFILE_NAMES:
        raise RuntimeError("inverse core changed the five frozen profile order")
    _validate_inverse_attempts(results)
    status = _terminal_status(results, smoke=smoke)
    attempts = base._record_rows(results, "attempts")
    trades = base._record_rows(results, "trades")
    daily = base._daily_rows(results, decision_stop_ns=decision_stop_ns)
    monthly = base._monthly_rows(results)
    profiles = base._profile_rows(results)
    base._write_csv(output / "attempts.csv", attempts)
    base._write_csv(output / "trades.csv", trades)
    base._write_csv(output / "daily.csv", daily)
    base._write_csv(output / "monthly.csv", monthly)
    base._write_csv(output / "profiles.csv", profiles)
    artifact_hashes = base._artifact_hashes(
        output,
        ("attempts.csv", "trades.csv", "daily.csv", "monthly.csv", "profiles.csv"),
    )

    if _source_hashes() != source_hashes:
        raise RuntimeError("inverse sources changed during backtest")
    if _verify_base_contract(config)[1] != base_contract_hashes:
        raise RuntimeError("Plan0053 base contract changed during inverse backtest")
    if base._sha256_file(args.config.resolve()) != configuration_hashes[str(args.config.resolve())]:
        raise RuntimeError("inverse YAML changed during backtest")
    if base._sha256_file(output / "resolved-config.json") != resolved_hash:
        raise RuntimeError("inverse resolved configuration changed during backtest")
    if base._rehash_archives(provenance) != archive_hashes:
        raise RuntimeError("local archives changed during inverse backtest")

    summary = {
        "campaign_id": config["campaign_id"],
        "status": status,
        "strategy_kind": "spot_safe_long_only_inverse_weakness",
        "selector": SELECTOR_NAME,
        "ranking_transform": RANKING_TRANSFORM,
        "actual_return_threshold_bps": ACTUAL_RETURN_THRESHOLD_BPS,
        "research_only": True,
        "post_hoc_exploratory_only": True,
        "consumed_descriptive_evidence": not smoke,
        "smoke": smoke,
        "evidence_eligible": not smoke,
        "trade_authorized": False,
        "deployment_ready": False,
        "short_selling_allowed": False,
        "operational_action": "NO_TRADE",
        "profile_count": len(results),
        "profiles": [base._compact_result(result) for result in results],
        "validation": validation,
        "attempt_rows": len(attempts),
        "trade_rows": len(trades),
        "daily_rows": len(daily),
        "monthly_rows": len(monthly),
        "archive_count": len(provenance),
        "archive_sha256": archive_hashes,
        "source_hashes": source_hashes,
        "base_contract_hashes": base_contract_hashes,
        "configuration_hashes": configuration_hashes,
        "artifact_sha256": artifact_hashes,
        "literal_short_diagnostic": {
            "enabled": False,
            "promotion_gate": False,
            "executable": False,
        },
        "software": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "started_at": started.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "elapsed_seconds": time.monotonic() - monotonic_start,
        "limitations": [
            "Only cross-pair signal ranking is inverted relative to Plan0053.",
            "The inverse remains long-only fully funded Spot research, not a short.",
            "One-minute OHLC touch fills do not model queue position or intrabar ordering.",
            "The complete interval is consumed descriptive evidence, not a holdout.",
            "No result grants paper, testnet, mainnet, broker, or order authority.",
        ],
    }
    base._write_json(output / "summary.json", summary)
    print(
        f"status={status} smoke={smoke} operational_action=NO_TRADE output={output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
