#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from quantbot.data.public_archive import PublicArchiveLoadResult, load_spot_klines
from quantbot.ml.overwiner import OverWinerArrayStore, overwiner_output_schema
from quantbot.research.overwiner import (
    DEFAULT_SYMBOLS,
    FEATURE_COLUMNS,
    FIXED_EXIT_MINUTES,
    OverWinerConfig,
    build_outcome_targets,
    build_synchronized_panel,
    optimize_oracle_upper_bound,
)


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return sha256(payload.encode()).hexdigest()


def _date_bound(value: str) -> pd.Timestamp:
    return pd.Timestamp(date.fromisoformat(value), tz="UTC")


def _load_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("OverWiner configuration must be a mapping")
    return raw


def _parser(defaults: dict[str, Any]) -> argparse.ArgumentParser:
    data = defaults.get("data", {})
    labels = defaults.get("labels", {})
    costs = defaults.get("costs", {})
    results = defaults.get("results", {})
    parser = argparse.ArgumentParser(
        description="Build the 15-month OverWiner one-minute oracle/dataset artifacts."
    )
    parser.add_argument(
        "--config", type=Path, default=Path("config/overwiner.research.yaml")
    )
    parser.add_argument("--warmup-start", default=data.get("warmup_start", "2025-03-01"))
    parser.add_argument("--start", default=data.get("start", "2025-04-01"))
    parser.add_argument("--end", default=data.get("end_inclusive", "2026-06-30"))
    parser.add_argument("--symbols", nargs="+", default=defaults.get("symbols", DEFAULT_SYMBOLS))
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(data.get("cache_dir", "data/raw/overwiner-15m-1m")),
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(data.get("dataset_dir", "data/processed/overwiner-15m-1m")),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(results.get("out", "labs/results/overwiner-15m-1m")),
    )
    parser.add_argument(
        "--roundtrip-fee-bps",
        type=float,
        default=float(costs.get("round_trip_cost_bps", 21.0)),
    )
    parser.add_argument(
        "--maximum-holding-minutes",
        type=int,
        default=int(labels.get("maximum_holding_minutes", 60)),
    )
    parser.add_argument(
        "--minimum-oracle-net-bps",
        type=float,
        default=float(labels.get("minimum_oracle_net_bps", 0.0)),
    )
    parser.add_argument(
        "--net-target-bps", type=float, default=float(labels.get("net_target_bps", 30.0))
    )
    parser.add_argument(
        "--gross-stop-bps", type=float, default=float(labels.get("gross_stop_bps", 50.0))
    )
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _load_all_symbols(
    symbols: tuple[str, ...],
    warmup_start: pd.Timestamp,
    end_exclusive: pd.Timestamp,
    cache_dir: Path,
    workers: int,
) -> dict[str, PublicArchiveLoadResult]:
    results: dict[str, PublicArchiveLoadResult] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(
                load_spot_klines,
                symbol=symbol,
                interval="1m",
                start=warmup_start,
                end=end_exclusive,
                cache_dir=cache_dir,
            ): symbol
            for symbol in symbols
        }
        for future in as_completed(futures):
            symbol = futures[future]
            result = future.result()
            results[symbol] = result
            print(
                f"loaded {symbol}: rows={len(result.candles):,} "
                f"missing_days={len(result.missing_days)} files={len(result.source_files)}",
                flush=True,
            )
    return results


def _validate_coverage(
    loads: dict[str, PublicArchiveLoadResult],
    symbols: tuple[str, ...],
    warmup_start: pd.Timestamp,
    end_exclusive: pd.Timestamp,
) -> dict[str, dict[str, object]]:
    expected = pd.date_range(warmup_start, end_exclusive, freq="1min", inclusive="left")
    coverage: dict[str, dict[str, object]] = {}
    for symbol in symbols:
        result = loads[symbol]
        actual = pd.DatetimeIndex(result.candles["timestamp"])
        missing = expected.difference(actual)
        extra = actual.difference(expected)
        duplicated = int(actual.duplicated().sum())
        coverage[symbol] = {
            "expected_rows": len(expected),
            "actual_rows": len(actual),
            "missing_minutes": len(missing),
            "extra_minutes": len(extra),
            "duplicate_minutes": duplicated,
            "first_timestamp": actual[0].isoformat() if len(actual) else None,
            "last_timestamp": actual[-1].isoformat() if len(actual) else None,
            "missing_archive_days": list(result.missing_days),
        }
        if len(missing) or len(extra) or duplicated or result.missing_days:
            first_missing = missing[0].isoformat() if len(missing) else None
            raise RuntimeError(
                f"incomplete one-minute history for {symbol}: missing={len(missing)} "
                f"extra={len(extra)} duplicates={duplicated} first_missing={first_missing}"
            )
    return coverage


def _walk_forward_folds() -> list[dict[str, object]]:
    folds: list[dict[str, object]] = []
    test_starts = pd.date_range("2026-02-01", "2026-06-01", freq="MS", tz="UTC")
    for fold, test_start in enumerate(test_starts, start=1):
        calibration_start = test_start - pd.offsets.MonthBegin(1)
        test_end = test_start + pd.offsets.MonthBegin(1)
        train_end = calibration_start - pd.Timedelta(minutes=60)
        calibration_end = test_start - pd.Timedelta(minutes=60)
        folds.append(
            {
                "fold": fold,
                "train_start": "2025-04-01T00:00:00+00:00",
                "train_end_exclusive_after_purge": train_end.isoformat(),
                "calibration_start": calibration_start.isoformat(),
                "calibration_end_exclusive_after_purge": calibration_end.isoformat(),
                "test_start": test_start.isoformat(),
                "test_end_exclusive": test_end.isoformat(),
                "purge_minutes": 60,
            }
        )
    return folds


def _write_dataset_card(
    path: Path,
    symbols: tuple[str, ...],
    score_start: pd.Timestamp,
    end_exclusive: pd.Timestamp,
    valid_rows: int,
) -> None:
    path.write_text(
        "\n".join(
            [
                "# OverWiner 15-Month One-Minute Dataset",
                "",
                "Research-only synchronized Binance Spot candle dataset. It is not a live-trading ",
                "model, halal ruling, or promise of profit.",
                "",
                (
                    f"- Period: `{score_start.isoformat()}` to "
                    f"`{end_exclusive.isoformat()}` exclusive."
                ),
                f"- Symbols: `{', '.join(symbols)}`.",
                f"- Fully labeled timestamps: `{valid_rows:,}`; final 60 minutes are masked.",
                "- Feature time: latest completed one-minute candle; entry target: next ",
                "  minute open.",
                "- Cost: 21 bps total per completed buy/sell round trip.",
                "- Feature and target arrays are physically separate.",
                "- Exact best-pair/best-exit fields use future data and are teacher/oracle ",
                "  labels only.",
                "- Recommended model predicts ordered executable-net quantiles, calibrated ",
                "  win/downside probabilities, CVaR, uncertainty, and conservative pair ",
                "  utility with `NO_TRADE`.",
                "- Lazy windows or chronological chunks carry historical context without ",
                "  expanding-copy tensors. Previous labels become eligible only after their ",
                "  60-minute horizon closes.",
                "- The pair list is mechanically pre-screened and still needs qualified ",
                "  scholar review.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> int:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=Path("config/overwiner.research.yaml"))
    known, _ = pre.parse_known_args()
    defaults = _load_config(known.config)
    args = _parser(defaults).parse_args()

    symbols = tuple(str(symbol).upper() for symbol in args.symbols)
    if len(symbols) != 10 or len(set(symbols)) != 10:
        raise SystemExit("OverWiner requires exactly ten unique symbols")
    warmup_start = _date_bound(args.warmup_start)
    score_start = _date_bound(args.start)
    end_inclusive = date.fromisoformat(args.end)
    end_exclusive = pd.Timestamp(end_inclusive + timedelta(days=1), tz="UTC")
    if not warmup_start < score_start < end_exclusive:
        raise SystemExit("require warmup_start < start < end_exclusive")
    config = OverWinerConfig(
        maximum_holding_minutes=args.maximum_holding_minutes,
        round_trip_cost_bps=args.roundtrip_fee_bps,
        minimum_oracle_net_bps=args.minimum_oracle_net_bps,
        net_target_bps=args.net_target_bps,
        gross_stop_bps=args.gross_stop_bps,
        expected_symbol_count=len(symbols),
    )
    if config.maximum_holding_minutes != 60:
        raise SystemExit("OverWiner v1 artifact contract requires a 60-minute horizon")

    loads = _load_all_symbols(
        symbols, warmup_start, end_exclusive, args.cache_dir, args.workers
    )
    coverage = _validate_coverage(
        loads, symbols, warmup_start, end_exclusive
    )
    candles = {symbol: loads[symbol].candles for symbol in symbols}
    print("building synchronized causal feature tensor", flush=True)
    panel = build_synchronized_panel(
        candles,
        symbols,
        score_start,
        end_exclusive,
        require_complete=True,
    )
    del candles
    print(
        f"building fee-aware targets: rows={len(panel.timestamps):,} pairs={len(symbols)}",
        flush=True,
    )
    targets = build_outcome_targets(panel, config)
    print("optimizing non-overlapping hindsight upper bound", flush=True)
    oracle = optimize_oracle_upper_bound(panel, targets, config)

    timestamp_ns = panel.timestamps.astype("datetime64[ns]").astype("int64")
    target_arrays = {
        "terminal_net_bps": targets.terminal_net_bps,
        "best_net_by_exit_minute": targets.best_net_by_exit_minute,
        "best_pair_by_exit_minute": targets.best_pair_by_exit_minute,
        "best_close_net_bps": targets.best_close_net_bps,
        "best_close_exit_minute": targets.best_close_exit_minute,
        "mfe_net_bps_60": targets.mfe_net_bps_60,
        "mae_net_bps_60": targets.mae_net_bps_60,
        "target_first_minute": targets.target_first_minute,
        "stop_first_minute": targets.stop_first_minute,
        "policy_outcome": targets.policy_outcome,
        "timeout_net_bps_60": targets.timeout_net_bps_60,
        "winner_symbol_id": targets.winner_symbol_id,
        "label_mask": targets.label_mask,
        "oracle_action_pair": oracle.action_pair,
        "oracle_action_holding_minutes": oracle.action_holding_minutes,
    }
    print(f"writing model-ready arrays to {args.dataset_dir}", flush=True)
    store = OverWinerArrayStore.create(
        args.dataset_dir,
        features=panel.features,
        timestamps=timestamp_ns,
        availability=panel.availability,
        targets=target_arrays,
        symbols=symbols,
        feature_names=FEATURE_COLUMNS,
        overwrite=args.overwrite,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    oracle.trades.to_csv(args.out / "oracle-trades.csv", index=False)
    oracle.monthly.to_csv(args.out / "monthly-results.csv", index=False)
    oracle.equity.to_csv(args.out / "oracle-equity.csv", index=False)
    valid_rows = targets.label_mask.all(axis=1)
    sample_index = pd.DataFrame(
        {
            "sample_id": np.arange(len(timestamp_ns), dtype="int64"),
            "decision_time": pd.to_datetime(timestamp_ns, utc=True),
            "history_start_idx": np.zeros(len(timestamp_ns), dtype="int64"),
            "history_end_idx": np.arange(len(timestamp_ns), dtype="int64"),
            "label_end_time": pd.to_datetime(timestamp_ns, utc=True) + pd.Timedelta(minutes=60),
            "valid": valid_rows,
            "invalid_reason": np.where(valid_rows, "", "incomplete_60m_future_label"),
        }
    )
    sample_index.to_csv(args.out / "sample-index.csv.gz", index=False, compression="gzip")
    folds = _walk_forward_folds()
    (args.out / "walk-forward-folds.json").write_text(
        json.dumps(folds, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    source_files = {
        symbol: [asdict(item) for item in loads[symbol].source_files] for symbol in symbols
    }
    target_schema = {
        name: {"shape": list(values.shape), "dtype": str(values.dtype)}
        for name, values in target_arrays.items()
    }
    manifest = {
        "source": "official Binance public Spot kline archive",
        "source_base": "https://data.binance.vision/data/spot",
        "paper_research_only": True,
        "screening_status": "mechanical pre-screen only; every asset needs scholar review",
        "warmup_start": warmup_start.isoformat(),
        "score_start": score_start.isoformat(),
        "end_exclusive": end_exclusive.isoformat(),
        "timestamp_semantics": (
            "feature row includes the completed candle at decision_time; simulated entry is the "
            "next minute open; future targets span minutes 1 through 60"
        ),
        "symbols": list(symbols),
        "coverage": coverage,
        "source_files": source_files,
        "feature_columns": list(FEATURE_COLUMNS),
        "feature_schema_sha256": _json_hash(list(FEATURE_COLUMNS)),
        "target_schema": target_schema,
        "target_schema_sha256": _json_hash(target_schema),
        "config": asdict(config),
        "config_sha256": _sha256_file(args.config),
        "research_code_sha256": _sha256_file(Path("src/quantbot/research/overwiner.py")),
        "runner_sha256": _sha256_file(Path(__file__)),
        "array_store": str(store.root),
        "array_manifest_sha256": _sha256_file(store.root / "array-manifest.json"),
    }
    (args.out / "data-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    local_winner_counts = {
        symbols[pair]: int((targets.winner_symbol_id == pair).sum())
        for pair in range(len(symbols))
    }
    positive_teacher_rows = int(((targets.winner_symbol_id >= 0) & valid_rows).sum())
    valid_pair_labels = targets.label_mask
    policy_counts = {
        "target_first": int(((targets.policy_outcome == 0) & valid_pair_labels).sum()),
        "stop_first": int(((targets.policy_outcome == 1) & valid_pair_labels).sum()),
        "timeout": int(((targets.policy_outcome == 2) & valid_pair_labels).sum()),
    }
    fixed_exit_positive_rates = {
        str(minute): float(
            ((targets.terminal_net_bps[:, :, index] > 0.0) & valid_pair_labels).sum()
            / max(valid_pair_labels.sum(), 1)
        )
        for index, minute in enumerate(FIXED_EXIT_MINUTES)
    }
    oracle_symbol_counts = (
        oracle.trades["symbol"].value_counts().sort_index().astype(int).to_dict()
        if not oracle.trades.empty
        else {}
    )
    summary = {
        "strategy": "OverWiner",
        "experiment": "15-month one-minute teacher/oracle dataset",
        "paper_research_only": True,
        "trained_model_present": False,
        "causal_model_backtest_present": False,
        "deployment_ready": False,
        "operational_decision": "NO_TRADE_UNTIL_CAUSAL_MODEL_IS_TRAINED_AND_VALIDATED",
        "period": [score_start.isoformat(), end_exclusive.isoformat()],
        "calendar_months": 15,
        "rows": len(timestamp_ns),
        "fully_labeled_rows": int(valid_rows.sum()),
        "masked_tail_rows": int((~valid_rows).sum()),
        "symbols": list(symbols),
        "feature_count_per_pair": len(FEATURE_COLUMNS),
        "fixed_exit_minutes": list(FIXED_EXIT_MINUTES),
        "config": asdict(config),
        "local_teacher_winner_counts": local_winner_counts,
        "local_teacher_no_trade_rows": int((targets.winner_symbol_id < 0).sum()),
        "local_teacher_positive_rows": positive_teacher_rows,
        "local_teacher_positive_rate_on_labeled_rows": (
            positive_teacher_rows / max(int(valid_rows.sum()), 1)
        ),
        "fixed_exit_positive_rate_by_minute": fixed_exit_positive_rates,
        "target30_stop50_60m_outcome_counts": policy_counts,
        "oracle_trade_symbol_counts": oracle_symbol_counts,
        "oracle_upper_bound": oracle.summary,
        "recommended_model_output": overwiner_output_schema(),
        "walk_forward_protocol": folds,
        "artifacts": {
            "array_store": str(store.root),
            "data_manifest": str(args.out / "data-manifest.json"),
            "sample_index": str(args.out / "sample-index.csv.gz"),
            "oracle_trades": str(args.out / "oracle-trades.csv"),
            "monthly_results": str(args.out / "monthly-results.csv"),
            "oracle_equity": str(args.out / "oracle-equity.csv"),
        },
        "warning": (
            "The oracle uses future prices and is only an upper-bound teacher. It is not model "
            "performance. Spread and slippage are zero because one-minute candles cannot identify "
            "them; actual executable net would be lower."
        ),
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    _write_dataset_card(
        args.out / "dataset-card.md", symbols, score_start, end_exclusive, int(valid_rows.sum())
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
