#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
import yaml

from quantbot.data.public_archive import PublicArchiveLoadResult, load_spot_klines
from quantbot.ml.four_hour_extrema_campaign import (
    EventGroupSelection,
    PolicyEvaluation,
    PolicySelection,
    PolicySelectionCriteria,
    PolicyThresholds,
    PredictiveMetrics,
    build_48_feature_panel,
    compute_predictive_metrics,
    dense_supervision_from_targets,
    enumerate_policy_thresholds,
    select_policy_evaluation,
)
from quantbot.ml.four_hour_extrema_lstm import (
    FourHourExtremaEpochMetrics,
    FourHourExtremaLossConfig,
    FourHourExtremaLSTM,
    FourHourExtremaPredictions,
    FourHourExtremaSequenceDataset,
    FourHourExtremaTrainingConfig,
    TrainingOnlyRobustScaler,
    predict_four_hour_extrema,
    train_four_hour_extrema_model,
)
from quantbot.ml.overwiner import OverWinerArrayStore
from quantbot.research.four_hour_extrema import (
    MAX_EVENT_SPAN,
    ONE_MINUTE_NS,
    PURGE_ROWS,
    CausalExtremaFeatures,
    ExtremaEvent,
    ExtremaTargets,
    MinuteBars,
    build_causal_features,
    build_extrema_targets,
    purged_train_mask,
)
from quantbot.research.four_hour_extrema_backtest import (
    BacktestThresholds,
    PaperBacktestResult,
    PaperPredictions,
    PaperTrade,
    run_one_slot_backtest,
)
from quantbot.research.four_hour_extrema_oracle import (
    HindsightOracleResult,
    run_hindsight_oracle_upper_bound,
)

EXPECTED_CAMPAIGN_ID = "four-hour-extrema-three-point-lstm-20260704-v2"
EXPECTED_SYMBOLS = (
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
    Path("scripts/run_four_hour_extrema_lstm.py"),
    Path("src/quantbot/research/four_hour_extrema.py"),
    Path("src/quantbot/research/four_hour_extrema_backtest.py"),
    Path("src/quantbot/research/four_hour_extrema_oracle.py"),
    Path("src/quantbot/ml/four_hour_extrema_lstm.py"),
    Path("src/quantbot/ml/four_hour_extrema_campaign.py"),
)
COST_SCENARIOS_BPS = (21.0, 31.0, 51.0)
NO_ACTION_Q10_BPS = 1.0e12


class _OfflineNotFoundResponse:
    status_code = 404
    headers: dict[str, str] = {}

    def raise_for_status(self) -> None:
        return None


def _offline_not_found(*_args: object, **_kwargs: object) -> _OfflineNotFoundResponse:
    """Prevent network access; absent cache entries become explicit missing archives."""

    return _OfflineNotFoundResponse()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train and replay the research-only four-hour extrema LSTM. "
            "This command has no exchange order path."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/four-hour-extrema-lstm.research.yaml"),
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--torch-threads", type=int)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a bounded structural smoke; its output is never economic evidence.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate config, local archives, and feature-store provenance without training.",
    )
    return parser


def _load_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("four-hour extrema configuration must be a mapping")
    return cast(dict[str, Any], raw)


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    return cast(dict[str, Any], value)


def _sequence(value: object, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    return value


def _utc(value: object, name: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError(f"{name} must contain an explicit timezone")
    return timestamp.tz_convert("UTC")


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return sha256(payload.encode()).hexdigest()


def _source_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in SOURCE_PATHS:
        resolved = path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"required campaign source is missing: {resolved}")
        hashes[str(resolved)] = _sha256_file(resolved)
    return hashes


def _validate_config(config: dict[str, Any]) -> None:
    if int(config.get("schema_version", -1)) != 1:
        raise ValueError("unsupported four-hour extrema configuration schema")
    if config.get("campaign_id") != EXPECTED_CAMPAIGN_ID:
        raise ValueError("campaign_id changed from the frozen experiment")
    if config.get("mode") != "research_only_no_orders":
        raise ValueError("campaign must remain research_only_no_orders")
    if tuple(_sequence(config.get("symbols"), "symbols")) != EXPECTED_SYMBOLS:
        raise ValueError("campaign requires the frozen canonical ten-pair order")

    data = _mapping(config.get("data"), "data")
    if data.get("interval") != "1m" or data.get("local_archives_only") is not True:
        raise ValueError("data must remain local-only one-minute archives")
    if data.get("require_complete_grid") is not True:
        raise ValueError("complete one-minute coverage must be required")
    expected_data_strings = {
        "cache_dir": "data/raw/overwiner-15m-1m",
        "feature_store": "data/processed/overwiner-15m-1m",
        "provenance_manifest": "labs/results/overwiner-15m-1m/data-manifest.json",
        "array_manifest_sha256": (
            "303e0ccc47172e6aca4b8fd6dca3c27ddc72e3d91ab4bc371840411532d59648"
        ),
        "feature_schema_sha256": (
            "4f3edbeda6c8472c18d66654b5fa5577f27ffadf788eef87323207af0dcfda1e"
        ),
    }
    for name, expected_data_value in expected_data_strings.items():
        if data.get(name) != expected_data_value:
            raise ValueError(f"data.{name} changed from the frozen value")
    if _utc(data.get("load_start"), "data.load_start") != pd.Timestamp(
        "2025-12-31T19:00:00Z"
    ):
        raise ValueError("load_start changed from the frozen warm-up boundary")
    if _utc(data.get("load_end_exclusive"), "data.load_end_exclusive") != pd.Timestamp(
        "2026-07-01T00:00:00Z"
    ):
        raise ValueError("load_end_exclusive changed from the frozen boundary")

    labels = _mapping(config.get("labels"), "labels")
    expected_labels = {
        "rolling_window_minutes": 240,
        "range_threshold_bps": 80.0,
        "range_denominator": "trailing_median_close",
        "entry_open_offsets_minutes": [1, 2, 3],
        "future_peak_start_offset_minutes": 3,
        "future_peak_stop_offset_minutes_inclusive": 237,
        "exit_open_offsets_after_peak_minutes": [1, 2, 3],
        "round_trip_cost_bps": 21.0,
        "acceptable_net_bps_strictly_above": 0.0,
        "purge_rows": 241,
        "latest_equal_low_wins": True,
        "latest_equal_peak_wins": True,
    }
    for name, expected_label_value in expected_labels.items():
        if labels.get(name) != expected_label_value:
            raise ValueError(f"labels.{name} changed from the frozen value")

    model = _mapping(config.get("model"), "model")
    expected_model = {
        "architecture": "lstm",
        "sequence_length_minutes": 60,
        "pair_projection_size": 8,
        "input_projection_size": 64,
        "hidden_size": 32,
        "recurrent_layers": 1,
        "head_size": 64,
        "dropout": 0.10,
        "quantiles": [0.10, 0.50, 0.90],
        "seed": 20260704,
    }
    for name, expected_model_value in expected_model.items():
        if model.get(name) != expected_model_value:
            raise ValueError(f"model.{name} changed from the frozen value")

    features = _mapping(config.get("features"), "features")
    expected_features = {
        "base_feature_count_per_pair": 44,
        "appended_features": [
            "median_range_240_bps",
            "close_location_240",
            "minutes_since_low_240_scaled",
            "minutes_since_high_240_scaled",
        ],
        "close_location_formula": "(close - L4) / (H4 - L4)",
        "flat_range_close_location": 0.5,
        "extrema_age_divisor": 239.0,
        "rolling_minimum_periods": 240,
        "final_feature_count_per_pair": 48,
    }
    for name, expected_feature_value in expected_features.items():
        if features.get(name) != expected_feature_value:
            raise ValueError(f"features.{name} changed from the frozen value")

    training = _mapping(config.get("training"), "training")
    expected_training = {
        "epochs": 3,
        "batch_size": 256,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "gradient_clip": 1.0,
        "maximum_training_rows": 60000,
        "maximum_training_rows_algorithm": (
            "complete_event_groups_by_seeded_hash_capping_unique_decision_rows_"
            "then_chronological_rows"
        ),
        "scaler_scope": "all_uncapped_training_minutes",
        "deterministic_algorithms": True,
        "torch_threads": 8,
        "entry_loss_weight": 0.35,
        "exit_loss_weight": 0.25,
        "quantile_loss_weight": 0.40,
        "target_clip_bps": 500.0,
        "positive_weight_cap": 30.0,
    }
    for name, expected_training_value in expected_training.items():
        if training.get(name) != expected_training_value:
            raise ValueError(f"training.{name} changed from the frozen value")

    split_config = _mapping(config.get("splits"), "splits")
    expected_splits: dict[str, tuple[str, str, str, str, str]] = {
        "calibration": (
            "2026-01-01T00:00:00+00:00",
            "2026-04-01T00:00:00+00:00",
            "2026-04-01T00:00:00+00:00",
            "2026-04-30T20:00:00+00:00",
            "2026-05-01T00:00:00+00:00",
        ),
        "test_may": (
            "2026-02-01T00:00:00+00:00",
            "2026-05-01T00:00:00+00:00",
            "2026-05-01T00:00:00+00:00",
            "2026-05-31T20:00:00+00:00",
            "2026-06-01T00:00:00+00:00",
        ),
        "test_june": (
            "2026-03-01T00:00:00+00:00",
            "2026-06-01T00:00:00+00:00",
            "2026-06-01T00:00:00+00:00",
            "2026-06-30T20:00:00+00:00",
            "2026-07-01T00:00:00+00:00",
        ),
    }
    for name, expected_split_value in expected_splits.items():
        split = _mapping(split_config.get(name), f"splits.{name}")
        actual = tuple(
            _utc(split.get(field), f"splits.{name}.{field}").isoformat()
            for field in (
                "train_start",
                "train_end_exclusive",
                "score_start",
                "score_anchor_end_exclusive",
                "score_end_exclusive",
            )
        )
        if actual != expected_split_value:
            raise ValueError(f"splits.{name} changed from the frozen chronology")

    costs = _mapping(config.get("costs"), "costs")
    if costs.get("round_trip_scenarios_bps") != [21.0, 31.0, 51.0]:
        raise ValueError("cost scenarios changed from 21/31/51 bps")
    if costs.get("one_way_scenarios_bps") != [10.5, 15.5, 25.5]:
        raise ValueError("one-way fee scenarios changed from 10.5/15.5/25.5 bps")
    if costs.get("cash_yield_bps") != 0.0:
        raise ValueError("cash yield must remain zero")
    if costs.get("model_spread_slippage_impact_latency") is not False:
        raise ValueError("unmodelled execution frictions must remain explicitly false")

    selection = _mapping(config.get("policy_selection"), "policy_selection")
    expected_selection = {
        "entry_probability_thresholds": [0.50, 0.65, 0.80],
        "exit_probability_thresholds": [0.50, 0.65, 0.80],
        "q10_net_thresholds_bps": [10.0, 20.0, 30.0],
        "calibration_cost_bps": 31.0,
        "minimum_calibration_trades": 10,
        "minimum_calibration_compounded_return_bps": 0.0,
        "maximum_calibration_drawdown_bps": 500.0,
        "maximum_pair_trade_share": 0.50,
        "no_eligible_policy": "NO_TRADE",
        "primary_order": "maximum_31bps_compounded_return",
        "tie_break_order": [
            "maximum_31bps_sum_net_bps",
            "minimum_maximum_drawdown_bps",
            "maximum_trade_count",
            "maximum_entry_probability_threshold",
            "maximum_exit_probability_threshold",
            "maximum_q10_threshold",
        ],
    }
    for name, expected_selection_value in expected_selection.items():
        if selection.get(name) != expected_selection_value:
            raise ValueError(f"policy_selection.{name} changed from the frozen value")

    paper = _mapping(config.get("paper_policy"), "paper_policy")
    expected_paper = {
        "one_capital_slot": True,
        "fully_funded": True,
        "maximum_event_age_minutes": 240,
        "monthly_terminal_flat": True,
        "completed_close_stop_gross_bps": 80.0,
        "profitable_giveback_bps": 40.0,
        "giveback_reference": "maximum_completed_close_gross_return_since_entry",
        "giveback_activation": (
            "maximum_completed_close_net_at_31bps_strictly_positive"
        ),
        "giveback_exit_requires_current_close_net_at_31bps_strictly_positive": True,
        "model_exit_requires_current_close_net_at_31bps_strictly_positive": True,
        "execute_at_next_open": True,
        "suppress_remaining_entry_alternatives_after_fill": True,
        "stable_pair_order_ties": True,
    }
    for name, expected_paper_value in expected_paper.items():
        if paper.get(name) != expected_paper_value:
            raise ValueError(f"paper_policy.{name} changed from the frozen value")

    results = _mapping(config.get("results"), "results")
    if results.get("require_new_directory") is not True:
        raise ValueError("results.require_new_directory must remain true")
    for name in (
        "write_predictions",
        "write_events",
        "write_trades",
        "write_equity",
        "write_plots",
    ):
        if results.get(name) is not True:
            raise ValueError(f"results.{name} must remain true")

    safety = _mapping(config.get("safety"), "safety")
    required_true = (
        "paper_research_only",
        "no_mainnet_order_path",
        "no_authenticated_exchange_path",
        "no_broker_native_requests",
        "all_assets_require_scholar_review",
    )
    if safety.get("operational_action") != "NO_TRADE":
        raise ValueError("operational action must remain NO_TRADE")
    if safety.get("trade_authorized") is not False or safety.get("deployment_ready") is not False:
        raise ValueError("trade/deployment authorization must remain false")
    if any(safety.get(name) is not True for name in required_true):
        raise ValueError("safety constraints changed from fail-closed values")


def _load_local_archives(
    *,
    symbols: tuple[str, ...],
    start: pd.Timestamp,
    end: pd.Timestamp,
    cache_dir: Path,
    workers: int,
) -> dict[str, PublicArchiveLoadResult]:
    if workers < 1:
        raise ValueError("workers must be positive")
    results: dict[str, PublicArchiveLoadResult] = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                load_spot_klines,
                symbol=symbol,
                interval="1m",
                start=start,
                end=end,
                cache_dir=cache_dir,
                max_retries=0,
                http_get=_offline_not_found,
            ): symbol
            for symbol in symbols
        }
        for future in as_completed(futures):
            symbol = futures[future]
            result = future.result()
            results[symbol] = result
            print(
                f"loaded {symbol}: rows={len(result.candles):,} "
                f"files={len(result.source_files)} missing_days={len(result.missing_days)}",
                flush=True,
            )
    return results


def _validate_local_coverage(
    loads: dict[str, PublicArchiveLoadResult],
    *,
    symbols: tuple[str, ...],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> dict[str, dict[str, object]]:
    expected = pd.date_range(start, end, freq="1min", inclusive="left")
    coverage: dict[str, dict[str, object]] = {}
    for symbol in symbols:
        if symbol not in loads:
            raise ValueError(f"local loader did not return {symbol}")
        result = loads[symbol]
        timestamps = pd.DatetimeIndex(result.candles["timestamp"])
        missing = expected.difference(timestamps)
        extra = timestamps.difference(expected)
        duplicates = int(timestamps.duplicated().sum())
        frame = result.candles
        ohlc_valid = bool(
            (
                (frame["high"] >= frame[["open", "close"]].max(axis=1))
                & (frame["low"] <= frame[["open", "close"]].min(axis=1))
                & (frame[["open", "high", "low", "close"]] > 0.0).all(axis=1)
            ).all()
        )
        coverage[symbol] = {
            "rows": len(timestamps),
            "missing_minutes": len(missing),
            "extra_minutes": len(extra),
            "duplicates": duplicates,
            "missing_archive_days": list(result.missing_days),
            "ohlc_valid": ohlc_valid,
            "source_files": [asdict(item) for item in result.source_files],
        }
        if (
            len(missing)
            or len(extra)
            or duplicates
            or result.missing_days
            or not ohlc_valid
            or len(timestamps) != len(expected)
        ):
            raise ValueError(f"incomplete or invalid local one-minute history for {symbol}")
    return coverage


def _verify_feature_store(
    *,
    store: OverWinerArrayStore,
    dataset_dir: Path,
    provenance_path: Path,
    required_start: pd.Timestamp,
    required_end: pd.Timestamp,
) -> dict[str, object]:
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if tuple(provenance.get("symbols", ())) != EXPECTED_SYMBOLS:
        raise ValueError("feature-store provenance has a different symbol order")
    if tuple(store.symbols) != EXPECTED_SYMBOLS or store.feature_count != 44:
        raise ValueError("feature store does not match the frozen 10 x 44 schema")
    expected_manifest_hash = provenance.get("array_manifest_sha256")
    actual_manifest_hash = _sha256_file(dataset_dir / "array-manifest.json")
    if expected_manifest_hash != actual_manifest_hash or expected_manifest_hash != (
        "303e0ccc47172e6aca4b8fd6dca3c27ddc72e3d91ab4bc371840411532d59648"
    ):
        raise ValueError("feature-store manifest hash does not match provenance")
    if provenance.get("feature_schema_sha256") != (
        "4f3edbeda6c8472c18d66654b5fa5577f27ffadf788eef87323207af0dcfda1e"
    ):
        raise ValueError("feature schema hash changed from the frozen value")
    start_ns = int(required_start.value)
    end_ns = int(required_end.value)
    if int(store.timestamps[0]) > start_ns or int(store.timestamps[-1]) < end_ns - 60_000_000_000:
        raise ValueError("feature store does not cover the requested campaign interval")
    return {
        "array_manifest_sha256": actual_manifest_hash,
        "provenance_sha256": _sha256_file(provenance_path),
        "feature_rows": store.time_rows,
        "feature_count_per_pair": store.feature_count,
        "symbols": list(store.symbols),
    }


def _verify_loaded_sources_against_provenance(
    loads: dict[str, PublicArchiveLoadResult],
    *,
    provenance_path: Path,
) -> dict[str, str]:
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    raw_sources = provenance.get("source_files")
    if not isinstance(raw_sources, dict):
        raise ValueError("dataset provenance source_files must be a mapping")
    allowed: dict[str, str] = {}
    for symbol in EXPECTED_SYMBOLS:
        entries = raw_sources.get(symbol)
        if not isinstance(entries, list):
            raise ValueError(f"dataset provenance has no source list for {symbol}")
        for raw in entries:
            if not isinstance(raw, dict):
                raise ValueError("dataset provenance contains an invalid source entry")
            path = raw.get("path")
            digest = raw.get("sha256")
            if not isinstance(path, str) or not isinstance(digest, str):
                raise ValueError("dataset provenance source entry lacks path or hash")
            allowed[str(Path(path).resolve())] = digest

    observed: dict[str, str] = {}
    for symbol in EXPECTED_SYMBOLS:
        for source in loads[symbol].source_files:
            resolved = str(Path(source.path).resolve())
            expected = allowed.get(resolved)
            if expected is None or expected != source.sha256:
                raise ValueError(f"loaded source is absent or changed in provenance: {source.path}")
            if _sha256_file(Path(source.path)) != expected:
                raise ValueError(f"loaded source hash changed on disk: {source.path}")
            observed[resolved] = expected
    if not observed:
        raise ValueError("no provenance-approved local source files were loaded")
    return observed


def _aligned_prices(
    loads: dict[str, PublicArchiveLoadResult],
    *,
    symbols: tuple[str, ...],
    timestamps_ns: np.ndarray,
) -> dict[str, np.ndarray]:
    index = pd.DatetimeIndex(pd.to_datetime(timestamps_ns, unit="ns", utc=True))
    matrices = {
        name: np.full((len(index), len(symbols)), np.nan, dtype=np.float64)
        for name in ("open", "high", "low", "close")
    }
    for pair, symbol in enumerate(symbols):
        frame = loads[symbol].candles.set_index("timestamp").reindex(index)
        for name, values in matrices.items():
            values[:, pair] = pd.to_numeric(frame[name], errors="coerce").to_numpy(
                dtype=np.float64
            )
    if any(not bool(np.isfinite(values).all()) for values in matrices.values()):
        raise ValueError("aligned price matrices contain gaps or invalid values")
    return matrices


def _feature_slice(
    store: OverWinerArrayStore,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> tuple[slice, np.ndarray]:
    start_ns = int(start.value)
    end_ns = int(end.value)
    lower = int(np.searchsorted(store.timestamps, start_ns, side="left"))
    upper = int(np.searchsorted(store.timestamps, end_ns, side="left"))
    if lower >= upper:
        raise ValueError("feature-store slice is empty")
    timestamps = np.asarray(store.timestamps[lower:upper], dtype=np.int64)
    expected = np.arange(start_ns, end_ns, 60_000_000_000, dtype=np.int64)
    if not np.array_equal(timestamps, expected):
        raise ValueError("feature-store campaign slice is not a contiguous one-minute grid")
    return slice(lower, upper), timestamps


def _validation_payload(
    *,
    config: dict[str, Any],
    coverage: dict[str, dict[str, object]],
    feature_provenance: dict[str, object],
    source_hashes: dict[str, str],
) -> dict[str, object]:
    compact_coverage = {
        symbol: {
            key: value
            for key, value in details.items()
            if key != "source_files"
        }
        | {"source_file_count": len(cast(list[object], details["source_files"]))}
        for symbol, details in coverage.items()
    }
    return {
        "status": "VALID_LOCAL_ONE_MINUTE_DATA_NO_TRADE",
        "campaign_id": config["campaign_id"],
        "research_only": True,
        "trade_authorized": False,
        "operational_action": "NO_TRADE",
        "coverage": compact_coverage,
        "feature_store": feature_provenance,
        "source_file_count": len(source_hashes),
        "source_manifest_sha256": _json_hash(source_hashes),
    }


@dataclass(frozen=True)
class _FoldSpec:
    name: str
    train_start_index: int
    train_stop_index: int
    score_start_index: int
    score_anchor_stop_index: int
    score_stop_index: int


@dataclass(frozen=True)
class _FoldOutput:
    spec: _FoldSpec
    history: tuple[FourHourExtremaEpochMetrics, ...]
    predictions: FourHourExtremaPredictions
    predictive_metrics: PredictiveMetrics
    set_hit_metrics: dict[str, object]
    group_selection: EventGroupSelection
    reducer_metadata: dict[str, object]
    scaler: TrainingOnlyRobustScaler
    checkpoint_path: Path
    checkpoint_sha256: str


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(_json_safe(value), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for name in row:
            if name not in fieldnames:
                fieldnames.append(name)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(cast(dict[str, object], _json_safe(row)))


def _timestamp_iso(timestamp_ns: int) -> str:
    return str(pd.Timestamp(timestamp_ns, unit="ns", tz="UTC").isoformat())


def _exact_index(
    timestamps_ns: np.ndarray,
    timestamp: pd.Timestamp,
    name: str,
    *,
    allow_end_exclusive: bool = False,
) -> int:
    value = int(timestamp.value)
    index = int(np.searchsorted(timestamps_ns, value, side="left"))
    if index == len(timestamps_ns):
        expected_end = int(timestamps_ns[-1]) + ONE_MINUTE_NS
        if allow_end_exclusive and value == expected_end:
            return index
        raise ValueError(f"{name} is absent from the aligned one-minute grid")
    if int(timestamps_ns[index]) != value:
        raise ValueError(f"{name} is absent from the aligned one-minute grid")
    return index


def _boundary_timestamp_iso(timestamps_ns: np.ndarray, index: int) -> str:
    if not 0 <= index <= len(timestamps_ns):
        raise IndexError("boundary index is outside the aligned one-minute grid")
    if index == len(timestamps_ns):
        return _timestamp_iso(int(timestamps_ns[-1]) + ONE_MINUTE_NS)
    return _timestamp_iso(int(timestamps_ns[index]))


def _fold_specs(config: dict[str, Any], timestamps_ns: np.ndarray) -> tuple[_FoldSpec, ...]:
    splits = _mapping(config.get("splits"), "splits")
    specs: list[_FoldSpec] = []
    for name in ("calibration", "test_may", "test_june"):
        raw = _mapping(splits.get(name), f"splits.{name}")
        spec = _FoldSpec(
            name=name,
            train_start_index=_exact_index(
                timestamps_ns, _utc(raw["train_start"], f"splits.{name}.train_start"), name
            ),
            train_stop_index=_exact_index(
                timestamps_ns,
                _utc(raw["train_end_exclusive"], f"splits.{name}.train_end_exclusive"),
                name,
                allow_end_exclusive=True,
            ),
            score_start_index=_exact_index(
                timestamps_ns, _utc(raw["score_start"], f"splits.{name}.score_start"), name
            ),
            score_anchor_stop_index=_exact_index(
                timestamps_ns,
                _utc(
                    raw["score_anchor_end_exclusive"],
                    f"splits.{name}.score_anchor_end_exclusive",
                ),
                name,
                allow_end_exclusive=True,
            ),
            score_stop_index=_exact_index(
                timestamps_ns,
                _utc(raw["score_end_exclusive"], f"splits.{name}.score_end_exclusive"),
                name,
                allow_end_exclusive=True,
            ),
        )
        if spec.train_stop_index != spec.score_start_index:
            raise ValueError(f"{name} training must end exactly when scoring begins")
        if spec.score_anchor_stop_index + MAX_EVENT_SPAN != spec.score_stop_index:
            raise ValueError(f"{name} anchor embargo must be exactly four hours")
        specs.append(spec)
    return tuple(specs)


def _group_decision_rows(event: ExtremaEvent) -> tuple[int, ...]:
    entry_rows = (
        decision
        for decision, available in zip(
            event.entry_decision_indices, event.entry_available, strict=True
        )
        if available
    )
    return tuple(sorted(set((*entry_rows, *event.exit_decision_indices))))


def _group_digest(seed: int, event: ExtremaEvent) -> bytes:
    return sha256(f"{seed}|{event.anchor_time_ns}|{event.pair_index}".encode()).digest()


def _select_fold_event_groups(
    targets: ExtremaTargets,
    candidate_event_mask: np.ndarray,
    *,
    maximum_rows: int,
    seed: int,
) -> EventGroupSelection:
    candidate = np.asarray(candidate_event_mask, dtype=bool)
    if candidate.shape != targets.event_valid.shape:
        raise ValueError("candidate_event_mask does not match extrema targets")
    if bool(np.any(candidate & ~targets.event_valid)):
        raise ValueError("candidate_event_mask contains an incomplete event")
    if maximum_rows < 1:
        raise ValueError("maximum_rows must be positive")
    event_by_group = {
        (event.anchor_index, event.pair_index): event
        for event in targets.events
        if candidate[event.anchor_index, event.pair_index]
    }
    expected_groups = {
        (int(anchor), int(pair)) for anchor, pair in np.argwhere(candidate)
    }
    if set(event_by_group) != expected_groups:
        raise ValueError("complete event table does not match the fold event mask")
    groups = sorted(expected_groups)
    rows_by_group = {
        group: _group_decision_rows(event_by_group[group]) for group in groups
    }
    all_rows = {row for values in rows_by_group.values() for row in values}
    if len(all_rows) <= maximum_rows:
        selected_groups = groups
    else:
        selected_groups = []
        selected_rows: set[int] = set()
        ordered = sorted(
            groups,
            key=lambda group: (
                _group_digest(seed, event_by_group[group]),
                event_by_group[group].anchor_time_ns,
                group[1],
            ),
        )
        for group in ordered:
            combined_rows = selected_rows | set(rows_by_group[group])
            if len(combined_rows) > maximum_rows:
                break
            selected_groups.append(group)
            selected_rows = combined_rows
        selected_groups.sort()
    selected_mask = np.zeros_like(candidate)
    selected_end_rows: set[int] = set()
    for group in selected_groups:
        selected_mask[group] = True
        selected_end_rows.update(rows_by_group[group])
    return EventGroupSelection(
        event_mask=selected_mask,
        end_indices=np.asarray(sorted(selected_end_rows), dtype=np.int64),
        selected_groups=tuple(selected_groups),
        selected_supervision_rows=len(selected_end_rows),
        total_groups=len(groups),
        maximum_rows=maximum_rows,
        seed=seed,
    )


def _score_event_mask(targets: ExtremaTargets, spec: _FoldSpec) -> np.ndarray:
    rows = np.arange(len(targets.event_valid), dtype=np.int64)[:, None]
    return np.asarray(
        targets.event_valid
        & (rows >= spec.score_start_index)
        & (rows < spec.score_anchor_stop_index),
        dtype=bool,
    )


def _paper_predictions(
    row_count: int, predictions: FourHourExtremaPredictions
) -> PaperPredictions:
    entry = np.zeros((row_count, len(EXPECTED_SYMBOLS)), dtype=np.float64)
    exit_probability = np.zeros_like(entry)
    q10 = np.zeros_like(entry)
    indices = np.asarray(predictions.end_indices, dtype=np.int64)
    if len(indices) and (
        int(indices.min()) < 0
        or int(indices.max()) >= row_count
        or len(np.unique(indices)) != len(indices)
    ):
        raise ValueError("fold predictions contain invalid or duplicate end indices")
    entry[indices] = predictions.entry_probability
    exit_probability[indices] = predictions.exit_probability
    q10[indices] = predictions.net_quantiles_bps[..., 0]
    return PaperPredictions(entry, exit_probability, q10)


def _set_hit_metrics(
    predictions: FourHourExtremaPredictions,
    supervision: Any,
) -> dict[str, object]:
    indices = np.asarray(predictions.end_indices, dtype=np.int64)

    def score(
        probabilities: np.ndarray,
        targets: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[int, float | None, float | None]:
        target_rows = np.asarray(targets[indices], dtype=np.float64)
        valid_rows = np.asarray(mask[indices], dtype=bool)
        eligible = np.any(valid_rows & (target_rows > 0.5), axis=1)
        if not bool(np.any(eligible)):
            return 0, None, None
        hit1 = 0
        hit3 = 0
        for row in np.flatnonzero(eligible):
            valid_pairs = np.flatnonzero(valid_rows[row])
            ordered = sorted(
                (int(pair) for pair in valid_pairs),
                key=lambda pair: (-float(probabilities[row, pair]), pair),
            )
            hit1 += int(target_rows[row, ordered[0]] > 0.5)
            hit3 += int(any(target_rows[row, pair] > 0.5 for pair in ordered[:3]))
        count = int(np.sum(eligible))
        return count, hit1 / count, hit3 / count

    entry_count, entry_hit1, entry_hit3 = score(
        np.asarray(predictions.entry_probability),
        np.asarray(supervision.entry_targets),
        np.asarray(supervision.entry_mask),
    )
    exit_count, exit_hit1, exit_hit3 = score(
        np.asarray(predictions.exit_probability),
        np.asarray(supervision.exit_targets),
        np.asarray(supervision.exit_mask),
    )
    return {
        "definition": (
            "Among decision rows with at least one acceptable labeled pair, rank only labeled "
            "pairs by model probability with stable pair-order ties; report whether top-1 or "
            "any top-3 pair belongs to the acceptable set."
        ),
        "entry_positive_set_rows": entry_count,
        "entry_hit_at_1": entry_hit1,
        "entry_hit_at_3": entry_hit3,
        "exit_positive_set_rows": exit_count,
        "exit_hit_at_1": exit_hit1,
        "exit_hit_at_3": exit_hit3,
    }


def _baseline_predictions(row_count: int) -> PaperPredictions:
    shape = (row_count, len(EXPECTED_SYMBOLS))
    return PaperPredictions(
        entry_probability=np.ones(shape, dtype=np.float64),
        exit_probability=np.ones(shape, dtype=np.float64),
        q10_net_bps=np.full(shape, NO_ACTION_Q10_BPS, dtype=np.float64),
    )


def _backtest_thresholds(value: PolicyThresholds) -> BacktestThresholds:
    return BacktestThresholds(
        entry_probability=value.entry_probability,
        exit_probability=value.exit_probability,
        q10_net_bps=value.q10_net_bps,
    )


def _policy_evaluation(
    result: PaperBacktestResult,
    thresholds: PolicyThresholds,
    *,
    cost_bps: float,
) -> PolicyEvaluation:
    summary = result.scenarios[cost_bps].summary
    return PolicyEvaluation(
        thresholds=thresholds,
        round_trip_cost_bps=cost_bps,
        trade_count=summary.trade_count,
        compounded_return_bps=summary.compounded_return_bps,
        sum_net_bps=summary.sum_trade_net_bps,
        maximum_drawdown_bps=summary.maximum_drawdown_bps,
        maximum_pair_trade_share=summary.maximum_pair_trade_share,
    )


def _save_predictions(
    path: Path,
    timestamps_ns: np.ndarray,
    predictions: FourHourExtremaPredictions,
) -> None:
    indices = np.asarray(predictions.end_indices, dtype=np.int64)
    with path.open("wb") as handle:
        np.savez(
            handle,
            end_indices=indices,
            timestamps_ns=np.asarray(timestamps_ns[indices], dtype=np.int64),
            entry_probability=np.asarray(predictions.entry_probability, dtype=np.float32),
            exit_probability=np.asarray(predictions.exit_probability, dtype=np.float32),
            net_quantiles_bps=np.asarray(predictions.net_quantiles_bps, dtype=np.float32),
        )


def _train_fold(
    *,
    spec: _FoldSpec,
    timestamps_ns: np.ndarray,
    feature_panel: np.ndarray,
    availability: np.ndarray,
    feature_names: tuple[str, ...],
    targets: ExtremaTargets,
    config: dict[str, Any],
    checkpoints_dir: Path,
    predictions_dir: Path,
    smoke: bool,
    torch_threads_override: int | None,
) -> _FoldOutput:
    training = _mapping(config["training"], "training")
    train_anchor_mask = purged_train_mask(
        len(timestamps_ns),
        spec.train_stop_index,
        start_index=spec.train_start_index,
        purge_rows=PURGE_ROWS,
    )
    candidate_events = np.asarray(
        targets.event_valid & train_anchor_mask[:, None], dtype=bool
    )
    maximum_rows = int(training["maximum_training_rows"])
    if smoke:
        maximum_rows = min(maximum_rows, 2_048)
    selection = _select_fold_event_groups(
        targets,
        candidate_events,
        maximum_rows=maximum_rows,
        seed=int(_mapping(config["model"], "model")["seed"]),
    )
    if selection.selected_group_count < 1 or len(selection.end_indices) < 1:
        raise ValueError(f"{spec.name} contains no selected complete event groups")
    supervision = dense_supervision_from_targets(
        targets,
        selected_event_mask=selection.event_mask,
    )

    scaler_indices = np.arange(
        spec.train_start_index, spec.train_stop_index, dtype=np.int64
    )
    scaler = TrainingOnlyRobustScaler.fit(
        feature_panel,
        scaler_indices,
        availability=availability,
    )
    train_dataset = FourHourExtremaSequenceDataset(
        feature_panel,
        end_indices=selection.end_indices,
        entry_targets=supervision.entry_targets,
        exit_targets=supervision.exit_targets,
        net_targets_bps=supervision.net_targets_bps,
        entry_mask=supervision.entry_mask,
        exit_mask=supervision.exit_mask,
        quantile_mask=supervision.quantile_mask,
        availability=availability,
        scaler=scaler,
        timestamps_ns=timestamps_ns,
    )
    model = FourHourExtremaLSTM()
    threads = (
        int(training["torch_threads"])
        if torch_threads_override is None
        else int(torch_threads_override)
    )
    if threads < 1:
        raise ValueError("--torch-threads must be positive")
    training_config = FourHourExtremaTrainingConfig(
        epochs=1 if smoke else int(training["epochs"]),
        batch_size=int(training["batch_size"]),
        learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        gradient_clip=float(training["gradient_clip"]),
        maximum_training_rows=None,
        positive_weight_cap=float(training["positive_weight_cap"]),
        torch_threads=threads,
        seed=int(_mapping(config["model"], "model")["seed"]),
    )
    loss_config = FourHourExtremaLossConfig(
        entry_weight=float(training["entry_loss_weight"]),
        exit_weight=float(training["exit_loss_weight"]),
        quantile_weight=float(training["quantile_loss_weight"]),
        target_clip_bps=float(training["target_clip_bps"]),
    )
    history = train_four_hour_extrema_model(
        model,
        train_dataset,
        config=training_config,
        loss_config=loss_config,
    )

    score_end_indices = np.arange(
        spec.score_start_index, spec.score_stop_index, dtype=np.int64
    )
    score_dataset = FourHourExtremaSequenceDataset(
        feature_panel,
        end_indices=score_end_indices,
        availability=availability,
        scaler=scaler,
        timestamps_ns=timestamps_ns,
    )
    predictions = predict_four_hour_extrema(
        model,
        score_dataset,
        batch_size=int(training["batch_size"]),
    )
    score_supervision = dense_supervision_from_targets(
        targets,
        selected_event_mask=_score_event_mask(targets, spec),
    )
    predictive_metrics = compute_predictive_metrics(predictions, score_supervision)
    set_hit_metrics = _set_hit_metrics(predictions, score_supervision)

    checkpoint_path = checkpoints_dir / f"{spec.name}.pt"
    model.to("cpu")
    torch.save(
        {
            "model_state_dict": {
                name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
            },
            "model_metadata": model.metadata(),
            "scaler_median": torch.from_numpy(np.asarray(scaler.median).copy()),
            "scaler_scale": torch.from_numpy(np.asarray(scaler.scale).copy()),
            "scaler_clip": scaler.clip,
            "training_config": asdict(training_config),
            "loss_config": asdict(loss_config),
            "history": [asdict(item) for item in history],
            "feature_names": feature_names,
            "fold": asdict(spec),
            "research_only": True,
            "trade_authorized": False,
        },
        checkpoint_path,
    )
    checkpoint_hash = _sha256_file(checkpoint_path)
    _save_predictions(
        predictions_dir / f"{spec.name}.npz",
        timestamps_ns,
        predictions,
    )
    _write_json(
        checkpoints_dir / f"{spec.name}-scaler.json",
        scaler.to_dict(),
    )
    return _FoldOutput(
        spec=spec,
        history=history,
        predictions=predictions,
        predictive_metrics=predictive_metrics,
        set_hit_metrics=set_hit_metrics,
        group_selection=selection,
        reducer_metadata=supervision.reducer_metadata.to_dict(),
        scaler=scaler,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=checkpoint_hash,
    )


def _run_backtest(
    bars: MinuteBars,
    causal_features: CausalExtremaFeatures,
    predictions: PaperPredictions,
    thresholds: BacktestThresholds,
    spec: _FoldSpec,
) -> PaperBacktestResult:
    return run_one_slot_backtest(
        bars,
        causal_features,
        predictions,
        thresholds,
        decision_start_index=spec.score_start_index,
        entry_anchor_stop_index=spec.score_anchor_stop_index,
        decision_stop_index=spec.score_stop_index,
        cost_scenarios_bps=COST_SCENARIOS_BPS,
    )


def _select_april_policy(
    *,
    config: dict[str, Any],
    bars: MinuteBars,
    causal_features: CausalExtremaFeatures,
    predictions: PaperPredictions,
    spec: _FoldSpec,
) -> tuple[PolicySelection, tuple[PolicyEvaluation, ...], list[dict[str, object]]]:
    policy = _mapping(config["policy_selection"], "policy_selection")
    thresholds = enumerate_policy_thresholds(
        cast(list[float], policy["entry_probability_thresholds"]),
        cast(list[float], policy["exit_probability_thresholds"]),
        cast(list[float], policy["q10_net_thresholds_bps"]),
    )
    evaluations: list[PolicyEvaluation] = []
    rows: list[dict[str, object]] = []
    for item in thresholds:
        result = _run_backtest(
            bars,
            causal_features,
            predictions,
            _backtest_thresholds(item),
            spec,
        )
        evaluation = _policy_evaluation(
            result,
            item,
            cost_bps=float(policy["calibration_cost_bps"]),
        )
        evaluations.append(evaluation)
        rows.append(
            {
                **asdict(item),
                **{
                    key: value
                    for key, value in asdict(evaluation).items()
                    if key != "thresholds"
                },
            }
        )
    criteria = PolicySelectionCriteria(
        calibration_cost_bps=float(policy["calibration_cost_bps"]),
        minimum_trades=int(policy["minimum_calibration_trades"]),
        minimum_compounded_return_bps=float(
            policy["minimum_calibration_compounded_return_bps"]
        ),
        maximum_drawdown_bps=float(policy["maximum_calibration_drawdown_bps"]),
        maximum_pair_trade_share=float(policy["maximum_pair_trade_share"]),
    )
    selection = select_policy_evaluation(evaluations, criteria)
    return selection, tuple(evaluations), rows


def _fold_profile_backtests(
    *,
    bars: MinuteBars,
    causal_features: CausalExtremaFeatures,
    fold: _FoldOutput,
    selection: PolicySelection,
) -> dict[str, PaperBacktestResult]:
    actual = _paper_predictions(len(bars.timestamps_ns), fold.predictions)
    diagnostic = selection.best_active_diagnostic
    if diagnostic is None:
        raise RuntimeError("the April threshold grid produced no active diagnostic")
    if selection.selected is None:
        operational_thresholds = BacktestThresholds(1.0, 1.0, NO_ACTION_Q10_BPS)
    else:
        operational_thresholds = _backtest_thresholds(selection.selected.thresholds)
    return {
        "operational": _run_backtest(
            bars,
            causal_features,
            actual,
            operational_thresholds,
            fold.spec,
        ),
        "best_active_diagnostic": _run_backtest(
            bars,
            causal_features,
            actual,
            _backtest_thresholds(diagnostic.thresholds),
            fold.spec,
        ),
        "simple_post_low_baseline": _run_backtest(
            bars,
            causal_features,
            _baseline_predictions(len(bars.timestamps_ns)),
            BacktestThresholds(0.5, 0.5, 0.0),
            fold.spec,
        ),
    }


def _oracle_as_backtest(result: HindsightOracleResult) -> PaperBacktestResult:
    """Adapt the isolated hindsight ceiling to shared reporting types only."""

    return PaperBacktestResult(
        thresholds=BacktestThresholds(1.0, 1.0, NO_ACTION_Q10_BPS),
        decision_start_index=result.score_start_index,
        entry_anchor_stop_index=result.entry_anchor_stop_index,
        decision_stop_index=result.score_stop_index,
        trades=result.trades,
        scenarios=result.scenarios,
    )


def _gross_compounded_bps(result: PaperBacktestResult) -> float:
    if not result.trades:
        return 0.0
    factors = np.asarray(
        [trade.exit_price / trade.entry_price for trade in result.trades],
        dtype=np.float64,
    )
    return float((np.prod(factors) - 1.0) * 10_000.0)


def _scenario_rows(
    evaluations: dict[tuple[str, str], PaperBacktestResult],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for (fold, profile), result in sorted(evaluations.items()):
        duration_days = (
            result.decision_stop_index - result.decision_start_index
        ) / 1_440.0
        gross = _gross_compounded_bps(result)
        for _cost, replay in sorted(result.scenarios.items()):
            rows.append(
                {
                    "fold": fold,
                    "profile": profile,
                    **asdict(replay.summary),
                    "gross_compounded_return_bps": gross,
                    "trades_per_day": (
                        replay.summary.trade_count / duration_days
                        if duration_days > 0.0
                        else 0.0
                    ),
                    "positive_period": replay.summary.compounded_return_bps > 0.0,
                }
            )
    return rows


def _trade_rows(
    evaluations: dict[tuple[str, str], PaperBacktestResult],
    bars: MinuteBars,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for (fold, profile), result in sorted(evaluations.items()):
        for trade_index, trade in enumerate(result.trades):
            price_ratio = trade.exit_price / trade.entry_price
            row: dict[str, object] = {
                "fold": fold,
                "profile": profile,
                "trade_index": trade_index,
                **asdict(trade),
                "anchor_time": _timestamp_iso(int(bars.timestamps_ns[trade.anchor_index])),
                "signal_time": _timestamp_iso(int(bars.timestamps_ns[trade.signal_index])),
                "entry_time": _timestamp_iso(int(bars.timestamps_ns[trade.entry_index])),
                "exit_signal_time": _timestamp_iso(
                    int(bars.timestamps_ns[trade.exit_signal_index])
                ),
                "exit_time": _timestamp_iso(int(bars.timestamps_ns[trade.exit_index])),
                "gross_return_bps": (price_ratio - 1.0) * 10_000.0,
            }
            for cost in COST_SCENARIOS_BPS:
                one_way = cost / 2.0 / 10_000.0
                row[f"net_{int(cost)}bps"] = (
                    price_ratio * (1.0 - one_way) ** 2 - 1.0
                ) * 10_000.0
            rows.append(row)
    return rows


def _write_equity_csv(
    path: Path,
    evaluations: dict[tuple[str, str], PaperBacktestResult],
) -> None:
    fieldnames = (
        "fold",
        "profile",
        "round_trip_cost_bps",
        "timestamp_ns",
        "timestamp",
        "equity",
        "drawdown_bps",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for (fold, profile), result in sorted(evaluations.items()):
            for cost, replay in sorted(result.scenarios.items()):
                peak = np.maximum.accumulate(
                    np.concatenate(([replay.summary.starting_equity], replay.equity))
                )[1:]
                drawdown = (replay.equity / peak - 1.0) * 10_000.0
                for timestamp_ns, equity, drawdown_bps in zip(
                    replay.equity_timestamps_ns,
                    replay.equity,
                    drawdown,
                    strict=True,
                ):
                    writer.writerow(
                        {
                            "fold": fold,
                            "profile": profile,
                            "round_trip_cost_bps": cost,
                            "timestamp_ns": int(timestamp_ns),
                            "timestamp": _timestamp_iso(int(timestamp_ns)),
                            "equity": f"{float(equity):.12g}",
                            "drawdown_bps": f"{float(drawdown_bps):.12g}",
                        }
                    )


def _write_events_csv(path: Path, events: tuple[ExtremaEvent, ...]) -> None:
    fields = (
        "anchor_index",
        "anchor_time_ns",
        "anchor_time",
        "pair_index",
        "symbol",
        "range4_bps",
        "entry_indices",
        "entry_decision_indices",
        "entry_available",
        "peak_index",
        "peak_time_ns",
        "peak_time",
        "exit_indices",
        "exit_decision_indices",
        "net21_bps",
        "joint_acceptable",
        "entry_acceptable",
        "exit_acceptable",
        "best_entry_net21_bps",
        "no_opportunity",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for event in events:
            row = asdict(event)
            row["anchor_time"] = _timestamp_iso(event.anchor_time_ns)
            row["peak_time"] = _timestamp_iso(event.peak_time_ns)
            for name in (
                "entry_indices",
                "entry_decision_indices",
                "entry_available",
                "exit_indices",
                "exit_decision_indices",
                "net21_bps",
                "joint_acceptable",
                "entry_acceptable",
                "exit_acceptable",
                "best_entry_net21_bps",
            ):
                row[name] = json.dumps(row[name], separators=(",", ":"))
            writer.writerow(row)


def _pair_and_reason_rows(
    evaluations: dict[tuple[str, str], PaperBacktestResult],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    pair_rows: list[dict[str, object]] = []
    reason_rows: list[dict[str, object]] = []
    for (fold, profile), result in sorted(evaluations.items()):
        total = len(result.trades)
        for pair, symbol in enumerate(EXPECTED_SYMBOLS):
            count = sum(trade.pair_index == pair for trade in result.trades)
            pair_rows.append(
                {
                    "fold": fold,
                    "profile": profile,
                    "pair_index": pair,
                    "symbol": symbol,
                    "trades": count,
                    "trade_share": count / total if total else 0.0,
                }
            )
        reasons = sorted({trade.exit_reason for trade in result.trades})
        for reason in reasons:
            count = sum(trade.exit_reason == reason for trade in result.trades)
            reason_rows.append(
                {
                    "fold": fold,
                    "profile": profile,
                    "exit_reason": reason,
                    "trades": count,
                    "trade_share": count / total if total else 0.0,
                }
            )
    return pair_rows, reason_rows


def _aggregate_profile(
    results: list[PaperBacktestResult],
    *,
    cost_bps: float,
) -> dict[str, object]:
    equity = 100.0
    curves: list[np.ndarray] = []
    net_values: list[np.ndarray] = []
    trades: list[PaperTrade] = []
    fees = 0.0
    positive_periods = 0
    total_minutes = 0
    holding_minutes = 0
    for result in results:
        replay = result.scenarios[cost_bps]
        scale = equity / replay.summary.starting_equity
        curves.append(np.asarray(replay.equity, dtype=np.float64) * scale)
        fees += replay.summary.fees_paid * scale
        equity *= replay.summary.ending_equity / replay.summary.starting_equity
        net_values.append(np.asarray(replay.trade_net_bps, dtype=np.float64))
        trades.extend(result.trades)
        positive_periods += int(replay.summary.compounded_return_bps > 0.0)
        total_minutes += result.decision_stop_index - result.decision_start_index
        holding_minutes += sum(trade.holding_minutes for trade in result.trades)
    curve = np.concatenate(curves) if curves else np.asarray([100.0])
    peak = np.maximum.accumulate(np.concatenate(([100.0], curve)))[1:]
    maximum_drawdown = float(np.max((1.0 - curve / peak) * 10_000.0))
    combined_net = np.concatenate(net_values) if net_values else np.empty(0)
    pair_counts = np.bincount(
        [trade.pair_index for trade in trades], minlength=len(EXPECTED_SYMBOLS)
    )
    reason_counts: dict[str, int] = {}
    for trade in trades:
        reason_counts[trade.exit_reason] = reason_counts.get(trade.exit_reason, 0) + 1
    return {
        "round_trip_cost_bps": cost_bps,
        "starting_equity": 100.0,
        "ending_equity": equity,
        "compounded_return_bps": (equity / 100.0 - 1.0) * 10_000.0,
        "sum_trade_net_bps": float(combined_net.sum()),
        "maximum_drawdown_bps": maximum_drawdown,
        "trade_count": len(trades),
        "wins": int(np.sum(combined_net > 0.0)),
        "losses": int(np.sum(combined_net <= 0.0)),
        "win_rate": float(np.mean(combined_net > 0.0)) if len(combined_net) else 0.0,
        "maximum_pair_trade_share": (
            float(pair_counts.max() / len(trades)) if trades else 0.0
        ),
        "pair_trade_counts": {
            symbol: int(pair_counts[pair])
            for pair, symbol in enumerate(EXPECTED_SYMBOLS)
        },
        "exit_reason_counts": reason_counts,
        "average_holding_minutes": (
            holding_minutes / len(trades) if trades else 0.0
        ),
        "exposure_fraction": holding_minutes / total_minutes if total_minutes else 0.0,
        "fees_paid": fees,
        "positive_months": positive_periods,
        "months": len(results),
    }


def _plot_results(
    out: Path,
    evaluations: dict[tuple[str, str], PaperBacktestResult],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    profiles = ("operational", "best_active_diagnostic", "simple_post_low_baseline")
    fig, axis = plt.subplots(figsize=(11, 6))
    for profile in profiles:
        timestamps: list[np.ndarray] = []
        equities: list[np.ndarray] = []
        running = 100.0
        for fold in ("test_may", "test_june"):
            replay = evaluations[(fold, profile)].scenarios[21.0]
            timestamps.append(replay.equity_timestamps_ns)
            fold_equity = replay.equity * (running / replay.summary.starting_equity)
            equities.append(fold_equity)
            running = float(fold_equity[-1])
        axis.plot(
            pd.to_datetime(np.concatenate(timestamps), unit="ns", utc=True),
            np.concatenate(equities),
            label=profile.replace("_", " "),
        )
    axis.axhline(100.0, color="black", linewidth=0.8, alpha=0.5)
    axis.set_title("Four-hour extrema May-June paper equity (21 bps)")
    axis.set_ylabel("USDT from 100")
    axis.legend()
    axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "equity-curves.png", dpi=150, metadata={"Software": "quantbot"})
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 5))
    x = np.arange(len(COST_SCENARIOS_BPS))
    width = 0.24
    for offset, profile in enumerate(profiles):
        bar_values = [
            cast(
                float,
                _aggregate_profile(
                    [
                        evaluations[("test_may", profile)],
                        evaluations[("test_june", profile)],
                    ],
                    cost_bps=cost,
                )["compounded_return_bps"]
            )
            for cost in COST_SCENARIOS_BPS
        ]
        axis.bar(
            x + (offset - 1) * width,
            bar_values,
            width=width,
            label=profile.replace("_", " "),
        )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xticks(x, [f"{int(cost)} bps" for cost in COST_SCENARIOS_BPS])
    axis.set_ylabel("May-June compounded return (bps)")
    axis.set_title("Cost stress on identical paper trades")
    axis.legend()
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "cost-stress.png", dpi=150, metadata={"Software": "quantbot"})
    plt.close(fig)

    oracle_profile = "hindsight_3x3_action_space_ceiling_invalid"
    if all((fold, oracle_profile) in evaluations for fold in ("test_may", "test_june")):
        comparison_profiles = (
            "best_active_diagnostic",
            "simple_post_low_baseline",
            oracle_profile,
        )

        def chained_curve(profile: str) -> tuple[np.ndarray, np.ndarray]:
            timestamps: list[np.ndarray] = []
            equities: list[np.ndarray] = []
            running = 100.0
            for fold in ("test_may", "test_june"):
                replay = evaluations[(fold, profile)].scenarios[21.0]
                timestamps.append(replay.equity_timestamps_ns)
                values = replay.equity * (running / replay.summary.starting_equity)
                equities.append(values)
                running = float(values[-1])
            return np.concatenate(timestamps), np.concatenate(equities)

        fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
        labels = {
            "best_active_diagnostic": "LSTM best active diagnostic (rejected if NO_TRADE)",
            "simple_post_low_baseline": "causal post-low/post-high baseline",
            oracle_profile: "INVALID future-aware 3x3 action-space ceiling",
        }
        colors = {
            "best_active_diagnostic": "#2563eb",
            "simple_post_low_baseline": "#64748b",
            oracle_profile: "#dc2626",
        }
        for profile in comparison_profiles:
            time_values, equity_values = chained_curve(profile)
            axes[0].plot(
                pd.to_datetime(time_values, unit="ns", utc=True),
                equity_values,
                label=labels[profile],
                color=colors[profile],
            )
        axes[0].set_yscale("log")
        axes[0].set_ylabel("USDT from 100 (log scale)")
        axes[0].set_title(
            "May-June 2026: perfect-target possibility vs causal paper paths (21 bps)"
        )
        axes[0].legend()
        axes[0].grid(alpha=0.2)
        for profile in comparison_profiles[:-1]:
            time_values, equity_values = chained_curve(profile)
            axes[1].plot(
                pd.to_datetime(time_values, unit="ns", utc=True),
                equity_values,
                label=labels[profile],
                color=colors[profile],
            )
        axes[1].axhline(100.0, color="black", linewidth=0.8, alpha=0.5)
        axes[1].set_ylabel("USDT from 100")
        axes[1].set_title("Causal close-up (the red ceiling is intentionally omitted)")
        axes[1].legend()
        axes[1].grid(alpha=0.2)
        fig.text(
            0.5,
            0.01,
            "The red curve leaks future extrema and exact outcomes; it is not a strategy or "
            "a universal upper bound on stop/giveback/runtime policy actions.",
            ha="center",
            color="#991b1b",
            fontsize=9,
        )
        fig.tight_layout(rect=(0.0, 0.035, 1.0, 1.0))
        fig.savefig(
            out / "perfect-possibility-action-space.png",
            dpi=150,
            metadata={"Software": "quantbot"},
        )
        plt.close(fig)


def _artifact_hashes(out: Path) -> dict[str, str]:
    return {
        str(path.relative_to(out)): _sha256_file(path)
        for path in sorted(out.rglob("*"))
        if path.is_file() and path.name != "artifact-hashes.json"
    }


def _run_campaign(
    *,
    args: argparse.Namespace,
    config: dict[str, Any],
    config_path: Path,
    loads: dict[str, PublicArchiveLoadResult],
    coverage: dict[str, dict[str, object]],
    store: OverWinerArrayStore,
    feature_provenance: dict[str, object],
    archive_hashes: dict[str, str],
) -> int:
    data = _mapping(config["data"], "data")
    start = _utc(data["load_start"], "data.load_start")
    end = _utc(data["load_end_exclusive"], "data.load_end_exclusive")
    selected_slice, timestamps_ns = _feature_slice(store, start=start, end=end)
    prices = _aligned_prices(
        loads,
        symbols=EXPECTED_SYMBOLS,
        timestamps_ns=timestamps_ns,
    )
    bars = MinuteBars(
        timestamps_ns=timestamps_ns,
        symbols=EXPECTED_SYMBOLS,
        opens=prices["open"],
        highs=prices["high"],
        lows=prices["low"],
        closes=prices["close"],
    )
    causal_features = build_causal_features(bars)
    base_features = np.asarray(store.features[selected_slice], dtype=np.float32)
    base_availability = np.asarray(store.availability[selected_slice], dtype=bool)
    panel = build_48_feature_panel(
        base_features,
        causal_features,
        base_availability=base_availability,
        base_feature_names=store.feature_names,
    )
    targets = build_extrema_targets(bars, causal_features)
    specs = _fold_specs(config, timestamps_ns)

    results_config = _mapping(config["results"], "results")
    configured_out = Path(str(results_config["output_dir"]))
    out = args.out if args.out is not None else configured_out
    if args.smoke and args.out is None:
        out = configured_out.with_name(configured_out.name + "-smoke")
    out = out.resolve()
    if out.exists():
        raise FileExistsError(f"refusing to overwrite existing result directory: {out}")
    out.mkdir(parents=True)
    checkpoints_dir = out / "checkpoints"
    predictions_dir = out / "predictions"
    checkpoints_dir.mkdir()
    predictions_dir.mkdir()

    fold_outputs: dict[str, _FoldOutput] = {}
    for spec in specs:
        print(
            f"training {spec.name}: train={spec.train_start_index}:{spec.train_stop_index} "
            f"score={spec.score_start_index}:{spec.score_stop_index}",
            flush=True,
        )
        fold = _train_fold(
            spec=spec,
            timestamps_ns=timestamps_ns,
            feature_panel=panel.features,
            availability=panel.availability,
            feature_names=panel.feature_names,
            targets=targets,
            config=config,
            checkpoints_dir=checkpoints_dir,
            predictions_dir=predictions_dir,
            smoke=bool(args.smoke),
            torch_threads_override=args.torch_threads,
        )
        fold_outputs[spec.name] = fold
        print(
            f"finished {spec.name}: groups={fold.group_selection.selected_group_count:,} "
            f"rows={fold.group_selection.selected_supervision_rows:,}",
            flush=True,
        )

    calibration = fold_outputs["calibration"]
    selection, _evaluations, policy_grid_rows = _select_april_policy(
        config=config,
        bars=bars,
        causal_features=causal_features,
        predictions=_paper_predictions(len(timestamps_ns), calibration.predictions),
        spec=calibration.spec,
    )
    backtests: dict[tuple[str, str], PaperBacktestResult] = {}
    for name in ("calibration", "test_may", "test_june"):
        fold_results = _fold_profile_backtests(
            bars=bars,
            causal_features=causal_features,
            fold=fold_outputs[name],
            selection=selection,
        )
        for profile, result in fold_results.items():
            if result.trades and result.trades[-1].exit_index >= result.decision_stop_index:
                raise RuntimeError(f"{name}/{profile} is not terminal-flat")
            backtests[(name, profile)] = result

    oracle_profile = "hindsight_3x3_action_space_ceiling_invalid"
    oracle_results: dict[str, HindsightOracleResult] = {}
    if not args.smoke:
        for name in ("test_may", "test_june"):
            spec = fold_outputs[name].spec
            oracle = run_hindsight_oracle_upper_bound(
                bars,
                targets,
                score_start_index=spec.score_start_index,
                entry_anchor_stop_index=spec.score_anchor_stop_index,
                score_stop_index=spec.score_stop_index,
            )
            oracle_results[name] = oracle
            backtests[(name, oracle_profile)] = _oracle_as_backtest(oracle)

    _write_json(out / "resolved-config.json", config)
    _write_json(
        out / "configuration-hashes.json",
        {str(config_path): _sha256_file(config_path)},
    )
    code_hashes = _source_hashes()
    _write_json(out / "source-hashes.json", code_hashes)
    _write_json(out / "archive-hashes.json", archive_hashes)
    validation = _validation_payload(
        config=config,
        coverage=coverage,
        feature_provenance=feature_provenance,
        source_hashes=archive_hashes,
    )
    _write_json(out / "validation.json", validation)
    _write_json(
        out / "data-provenance.json",
        {
            "official_public_data_only": True,
            "authenticated_exchange_access": False,
            "loaded_period": [start.isoformat(), end.isoformat()],
            "archive_file_count": len(archive_hashes),
            "archive_manifest_sha256": _json_hash(archive_hashes),
            "feature_store": feature_provenance,
            "coverage": {
                symbol: {
                    key: value
                    for key, value in details.items()
                    if key != "source_files"
                }
                for symbol, details in coverage.items()
            },
        },
    )
    _write_json(
        out / "feature-schema.json",
        {
            "symbols": list(EXPECTED_SYMBOLS),
            "feature_names": list(panel.feature_names),
            "feature_count_per_pair": len(panel.feature_names),
            "feature_schema_sha256": _json_hash(panel.feature_names),
            "target_fields_are_model_inputs": False,
        },
    )
    _write_json(
        out / "split-boundaries.json",
        {
            fold.spec.name: {
                **asdict(fold.spec),
                "train_start": _timestamp_iso(
                    int(timestamps_ns[fold.spec.train_start_index])
                ),
                "train_end_exclusive": _boundary_timestamp_iso(
                    timestamps_ns, fold.spec.train_stop_index
                ),
                "score_start": _timestamp_iso(
                    int(timestamps_ns[fold.spec.score_start_index])
                ),
                "score_anchor_end_exclusive": _boundary_timestamp_iso(
                    timestamps_ns, fold.spec.score_anchor_stop_index
                ),
                "score_end_exclusive": _boundary_timestamp_iso(
                    timestamps_ns, fold.spec.score_stop_index
                ),
            }
            for fold in fold_outputs.values()
        },
    )

    training_rows: list[dict[str, object]] = []
    predictive_rows: list[dict[str, object]] = []
    model_metadata: dict[str, object] = {}
    for name, fold in fold_outputs.items():
        for epoch in fold.history:
            training_rows.append({"fold": name, **asdict(epoch)})
        predictive = fold.predictive_metrics.to_dict()
        predictive_rows.append(
            {
                "fold": name,
                "entry_count": predictive["entry_count"],
                "exit_count": predictive["exit_count"],
                "quantile_count": predictive["quantile_count"],
                "entry_brier": predictive["entry_brier"],
                "exit_brier": predictive["exit_brier"],
                "entry_ece": predictive["entry_ece"],
                "exit_ece": predictive["exit_ece"],
                "mean_quantile_pinball_bps": predictive[
                    "mean_quantile_pinball_bps"
                ],
                "mean_absolute_coverage_error": predictive[
                    "mean_absolute_coverage_error"
                ],
                **{
                    f"pinball_{key}": value
                    for key, value in cast(
                        dict[str, object], predictive["quantile_pinball_bps"]
                    ).items()
                },
                **{
                    f"coverage_{key}": value
                    for key, value in cast(
                        dict[str, object], predictive["quantile_coverage"]
                    ).items()
                },
                **fold.set_hit_metrics,
            }
        )
        _write_json(
            out / f"group-selection-{name}.json",
            {
                "selected_groups": fold.group_selection.selected_group_count,
                "selected_supervision_rows": (
                    fold.group_selection.selected_supervision_rows
                ),
                "total_eligible_groups": fold.group_selection.total_groups,
                "maximum_rows": fold.group_selection.maximum_rows,
                "seed": fold.group_selection.seed,
                "selected_group_ids": [
                    [anchor, pair]
                    for anchor, pair in fold.group_selection.selected_groups
                ],
            },
        )
        _write_json(out / f"reducer-metadata-{name}.json", fold.reducer_metadata)
        model_metadata[name] = {
            "checkpoint": str(fold.checkpoint_path.relative_to(out)),
            "checkpoint_sha256": fold.checkpoint_sha256,
            "scaler_fit_start_index": fold.spec.train_start_index,
            "scaler_fit_stop_index_exclusive": fold.spec.train_stop_index,
            "scaler_fit_rows": fold.spec.train_stop_index - fold.spec.train_start_index,
            "training_groups": fold.group_selection.selected_group_count,
            "training_supervision_rows": fold.group_selection.selected_supervision_rows,
            "prediction_rows": len(fold.predictions.end_indices),
            "smoke": bool(args.smoke),
        }
    _write_csv(out / "training-history.csv", training_rows)
    _write_csv(out / "predictive-metrics.csv", predictive_rows)
    _write_json(out / "model-metadata.json", model_metadata)
    _write_csv(out / "april-policy-grid.csv", policy_grid_rows)
    selection_payload = {
        "selection_month": "2026-04",
        "selected": asdict(selection.selected) if selection.selected is not None else None,
        "best_active_diagnostic": (
            asdict(selection.best_active_diagnostic)
            if selection.best_active_diagnostic is not None
            else None
        ),
        "eligible_count": selection.eligible_count,
        "no_trade": selection.no_trade,
        "operational_action": "NO_TRADE",
        "may_june_thresholds_frozen_from_april": True,
    }
    _write_json(out / "policy-selection.json", selection_payload)
    oracle_payload: dict[str, object]
    if oracle_results:
        oracle_payload = {
            "metadata": next(iter(oracle_results.values())).metadata.to_dict(),
            "folds": {
                name: {
                    "candidate_count": result.candidate_count,
                    "selected_trade_count": result.selected_trade_count,
                    "objective_total_log_return": result.objective_total_log_return,
                    "objective_log10_equity_multiple": (
                        result.objective_log10_equity_multiple
                    ),
                    "scenarios": {
                        str(int(cost)): asdict(replay.summary)
                        for cost, replay in result.scenarios.items()
                    },
                }
                for name, result in oracle_results.items()
            },
        }
    else:
        oracle_payload = {
            "status": "NOT_RUN_IN_STRUCTURAL_SMOKE",
            "target_leakage": True,
            "eligible_for_policy_selection": False,
            "operational_action": "NO_TRADE",
        }
    _write_json(out / "hindsight-action-space-ceiling.json", oracle_payload)

    scenario_rows = _scenario_rows(backtests)
    _write_csv(out / "scenario-summary.csv", scenario_rows)
    _write_csv(
        out / "baseline-summary.csv",
        [row for row in scenario_rows if row["profile"] == "simple_post_low_baseline"],
    )
    _write_csv(out / "trades.csv", _trade_rows(backtests, bars))
    _write_equity_csv(out / "equity.csv", backtests)
    pair_rows, reason_rows = _pair_and_reason_rows(backtests)
    _write_csv(out / "pair-summary.csv", pair_rows)
    _write_csv(out / "exit-reason-summary.csv", reason_rows)
    _write_events_csv(out / "events.csv", targets.events)
    _plot_results(out, backtests)

    reported: dict[str, object] = {}
    for profile in (
        "operational",
        "best_active_diagnostic",
        "simple_post_low_baseline",
    ):
        reported[profile] = {
            str(int(cost)): _aggregate_profile(
                [backtests[("test_may", profile)], backtests[("test_june", profile)]],
                cost_bps=cost,
            )
            for cost in COST_SCENARIOS_BPS
        }
    hindsight_reported: dict[str, object] | None = None
    if oracle_results:
        hindsight_reported = {
            str(int(cost)): _aggregate_profile(
                [backtests[("test_may", oracle_profile)], backtests[("test_june", oracle_profile)]],
                cost_bps=cost,
            )
            for cost in COST_SCENARIOS_BPS
        }
    summary = {
        "schema_version": "four-hour-extrema-lstm.v1",
        "campaign_id": config["campaign_id"],
        "status": "SMOKE_NON_ECONOMIC" if args.smoke else "CONSUMED_RESEARCH_COMPLETED",
        "smoke": bool(args.smoke),
        "research_only": True,
        "trade_authorized": False,
        "deployment_ready": False,
        "promotion_eligible": False,
        "operational_action": "NO_TRADE",
        "selection": selection_payload,
        "reported_period": "2026-05-01T00:00:00Z/2026-07-01T00:00:00Z",
        "reported_may_june": reported,
        "hindsight_3x3_action_space_ceiling_invalid": {
            "definition": (
                "Future-aware weighted-interval optimum over positive complete ExtremaTargets "
                "3x3 cells. It is not a strategy or a universal upper bound on the frozen "
                "stop/giveback/runtime policy."
            ),
            "eligible_for_policy_selection": False,
            "target_leakage": True,
            "reported_may_june": hindsight_reported,
        },
        "predictive_metrics": {
            name: {
                **fold.predictive_metrics.to_dict(),
                "set_hit_metrics": fold.set_hit_metrics,
            }
            for name, fold in fold_outputs.items()
        },
        "event_counts": {
            "causal_low_events": int(np.sum(targets.event_mask)),
            "complete_target_events": int(np.sum(targets.event_valid)),
            "no_opportunity_events": int(np.sum(targets.no_opportunity)),
            "incomplete_tail_events": int(
                np.sum(targets.event_mask & ~targets.event_valid)
            ),
        },
        "baseline_definition": (
            "While flat, take the first causally eligible post-low pair in stable universe "
            "order; while holding, request the first model-domain post-high exit whose current "
            "close remains positive at 31 bps, with the same stop/giveback/event-timeout rules."
        ),
        "friction_limitations": (
            "One-minute candles omit spread, queue priority, slippage, impact, latency, and "
            "fill uncertainty."
        ),
        "limitations": config.get("limitations", []),
        "artifacts": {
            "resolved_config": "resolved-config.json",
            "validation": "validation.json",
            "events": "events.csv",
            "training_history": "training-history.csv",
            "predictive_metrics": "predictive-metrics.csv",
            "policy_grid": "april-policy-grid.csv",
            "policy_selection": "policy-selection.json",
            "scenario_summary": "scenario-summary.csv",
            "trades": "trades.csv",
            "equity": "equity.csv",
            "pair_summary": "pair-summary.csv",
            "exit_reason_summary": "exit-reason-summary.csv",
            "equity_plot": "equity-curves.png",
            "cost_plot": "cost-stress.png",
            "perfect_possibility_plot": (
                None if args.smoke else "perfect-possibility-action-space.png"
            ),
            "hindsight_ceiling": "hindsight-action-space-ceiling.json",
            "checkpoints": "checkpoints/",
            "predictions": "predictions/",
        },
    }
    _write_json(out / "summary.json", summary)
    hashes = _artifact_hashes(out)
    _write_json(out / "artifact-hashes.json", hashes)
    print(
        json.dumps(
            {
                "status": summary["status"],
                "output": str(out),
                "policy_selected": selection.selected is not None,
                "eligible_policies": selection.eligible_count,
                "operational_action": "NO_TRADE",
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def main() -> int:
    # Training and paper replay are wired after the pure target and model modules are imported.
    # Keeping all data/config validation here makes the eventual campaign fail closed before
    # opening a model checkpoint or reading any future target arrays.
    args = _parser().parse_args()
    if args.validate_only and args.smoke:
        raise ValueError("--validate-only and --smoke cannot be combined")
    config_path = args.config.resolve()
    config = _load_config(config_path)
    _validate_config(config)
    data = _mapping(config["data"], "data")
    start = _utc(data["load_start"], "data.load_start")
    end = _utc(data["load_end_exclusive"], "data.load_end_exclusive")
    cache_dir = Path(str(data["cache_dir"]))
    loads = _load_local_archives(
        symbols=EXPECTED_SYMBOLS,
        start=start,
        end=end,
        cache_dir=cache_dir,
        workers=args.workers,
    )
    coverage = _validate_local_coverage(
        loads,
        symbols=EXPECTED_SYMBOLS,
        start=start,
        end=end,
    )
    dataset_dir = Path(str(data["feature_store"]))
    provenance_path = Path(str(data["provenance_manifest"]))
    source_hashes = _verify_loaded_sources_against_provenance(
        loads,
        provenance_path=provenance_path,
    )
    store = OverWinerArrayStore.open(dataset_dir)
    feature_provenance = _verify_feature_store(
        store=store,
        dataset_dir=dataset_dir,
        provenance_path=provenance_path,
        required_start=start,
        required_end=end,
    )
    if args.validate_only:
        print(
            json.dumps(
                _validation_payload(
                    config=config,
                    coverage=coverage,
                    feature_provenance=feature_provenance,
                    source_hashes=source_hashes,
                ),
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    return _run_campaign(
        args=args,
        config=config,
        config_path=config_path,
        loads=loads,
        coverage=coverage,
        store=store,
        feature_provenance=feature_provenance,
        archive_hashes=source_hashes,
    )


if __name__ == "__main__":
    raise SystemExit(main())
