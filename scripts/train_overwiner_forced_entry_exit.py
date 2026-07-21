#!/usr/bin/env python3
"""Train and score the research-only forced-entry / dynamic-exit OverWiner policy."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "quantbot-matplotlib"),
)

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from quantbot.data.public_archive import (  # noqa: E402
    PublicArchiveLoadResult,
    load_spot_klines,
)
from quantbot.ml.overwiner import (  # noqa: E402
    OverWinerArrayStore,
    TrainOnlyRobustScaler,
)
from quantbot.ml.overwiner_forced_entry_exit import (  # noqa: E402
    DEFAULT_TIMEOUTS,
    MARKET_INPUT_COUNT,
    PAIR_COUNT,
    EntryTargets,
    ExitSamples,
    ForcedEntryExitModelConfig,
    ForcedEntryModel,
    ForcedExitModel,
    ForcedReplayResult,
    build_entry_targets,
    build_exit_samples,
    forced_entry_loss,
    forced_exit_loss,
    model_parameter_count,
    replay_forced_policy,
    scale_safe_ohlcv_channels,
    select_forced_entry,
)
from quantbot.ml.overwiner_set_target_store import (  # noqa: E402
    OverWinerSetTargetStore,
)

DEFAULT_CONFIG = Path("config/overwiner-forced-entry-exit.research.yaml")
SELECTION_NAME = "selection-manifest.json"
SELECTION_SEAL_NAME = "selection-seal.json"
LOCKED_SCORE_OPENED_NAME = "locked-score-opened.json"
ENTRY_CHECKPOINT_NAME = "entry-model.pt"
EXIT_CHECKPOINT_NAME = "exit-model.pt"
TRIALS_NAME = "inner-fold-trials.csv"
CALIBRATION_NAME = "december-threshold-calibration.csv"
SUMMARY_NAME = "summary.json"
TRADES_NAME = "locked-test-trades.csv"
SCENARIOS_NAME = "scenario-summary.csv"
MONTHLY_NAME = "monthly-returns.csv"
PLOT_NAME = "forced-policy-equity.png"
ARTIFACT_MANIFEST_NAME = "artifact-manifest.json"
FROZEN_SYMBOLS = (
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


@dataclass(frozen=True)
class CampaignData:
    store: OverWinerArrayStore
    prices: OverWinerSetTargetStore
    high_prices: np.ndarray
    low_prices: np.ndarray
    base_volume: np.ndarray
    ohlcv_channels: np.ndarray
    source_files: dict[str, list[dict[str, object]]]
    validation: dict[str, object]


@dataclass(frozen=True)
class TrainedModels:
    config: ForcedEntryExitModelConfig
    entry_model: ForcedEntryModel
    exit_model: ForcedExitModel
    feature_scaler: TrainOnlyRobustScaler
    ohlcv_scaler: TrainOnlyRobustScaler
    pair_reference_prices: np.ndarray
    entry_epoch_metrics: tuple[dict[str, float], ...]
    exit_epoch_metrics: tuple[dict[str, float], ...]
    entry_rows: int
    exit_rows: int


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train or score the forced-active two-model OverWiner research policy. "
            "No broker or order path is created."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--validate-only", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--selection-only", action="store_true")
    mode.add_argument("--score-locked", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return {str(key): item for key, item in value.items()}


def _sequence(value: object, name: str) -> list[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be a sequence")
    return list(value)


def _load_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = _mapping(raw, "forced entry/exit config")
    if config.get("mode") != "research_only_no_orders":
        raise ValueError("campaign mode must remain research_only_no_orders")
    safety = _mapping(config.get("safety"), "safety")
    required = {
        "research_only": True,
        "forced_action_only_when_inputs_valid": True,
        "stale_gap_or_schema_failure_action": "NO_TRADE",
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "deployment_ready": False,
        "no_mainnet_order_path": True,
        "consumed_historical_evidence": True,
        "locked_score_may_not_repair_model_or_policy": True,
    }
    if any(safety.get(key) != value for key, value in required.items()):
        raise ValueError("configuration weakened a frozen safety boundary")
    data = _mapping(config.get("data"), "data")
    symbols = tuple(str(value) for value in _sequence(data.get("symbols"), "symbols"))
    if data.get("interval") != "1m" or symbols != FROZEN_SYMBOLS:
        raise ValueError("campaign requires the frozen one-minute ten-pair universe")
    execution = _mapping(config.get("execution"), "execution")
    if tuple(
        int(value)
        for value in _sequence(execution.get("timeout_minutes"), "timeouts")
    ) != DEFAULT_TIMEOUTS:
        raise ValueError("campaign requires the frozen 5/15/30/60-minute timeouts")
    if float(execution.get("round_trip_cost_bps", -1.0)) != 21.0:
        raise ValueError("campaign requires 21 bps round-trip cost")
    if (
        execution.get("buy_execution") != "next_open"
        or execution.get("sell_execution") != "next_open"
    ):
        raise ValueError("both entry and exit must execute at the next open")
    if execution.get("immediate_reentry") is not True:
        raise ValueError("forced campaign requires immediate re-entry")
    if int(execution.get("absolute_maximum_holding_minutes", -1)) != 60:
        raise ValueError("campaign requires an absolute 60-minute holding cap")
    if float(execution.get("acceptable_exit_tolerance_bps", -1.0)) != 5.0:
        raise ValueError("campaign requires the frozen five-bps acceptable-exit set")
    fee_stress = tuple(
        float(value)
        for value in _sequence(execution.get("fee_stress_bps"), "fee stress")
    )
    if fee_stress != (21.0, 31.0, 41.0):
        raise ValueError("campaign requires the frozen 21/31/41-bps fee stress")

    splits = _mapping(config.get("splits"), "splits")
    if int(splits.get("purge_minutes", -1)) != 61:
        raise ValueError("campaign requires the frozen 61-minute purge")
    expected_boundaries = {
        "final_train_end_exclusive": "2025-12-01T00:00:00Z",
        "policy_calibration_start": "2025-12-01T00:00:00Z",
        "policy_calibration_end_exclusive": "2026-01-01T00:00:00Z",
        "locked_score_start": "2026-01-01T00:00:00Z",
        "locked_score_end_exclusive": "2026-06-30T23:00:00Z",
    }
    for key, boundary in expected_boundaries.items():
        if pd.Timestamp(str(splits.get(key))) != pd.Timestamp(boundary):
            raise ValueError(f"campaign split boundary changed: {key}")
    folds = _sequence(splits.get("inner_folds"), "inner folds")
    expected_folds: tuple[tuple[str, str, str], ...] = (
        ("jul_2025", "2025-07-01T00:00:00Z", "2025-08-01T00:00:00Z"),
        ("sep_2025", "2025-09-01T00:00:00Z", "2025-10-01T00:00:00Z"),
        ("nov_2025", "2025-11-01T00:00:00Z", "2025-12-01T00:00:00Z"),
    )
    if len(folds) != len(expected_folds):
        raise ValueError("campaign requires exactly three frozen inner folds")
    for raw, fold_spec in zip(folds, expected_folds, strict=True):
        fold = _mapping(raw, "inner fold")
        name, start, end = fold_spec
        if (
            fold.get("name") != name
            or pd.Timestamp(str(fold.get("train_end_exclusive")))
            != pd.Timestamp(start)
            or pd.Timestamp(str(fold.get("validation_start")))
            != pd.Timestamp(start)
            or pd.Timestamp(str(fold.get("validation_end_exclusive")))
            != pd.Timestamp(end)
        ):
            raise ValueError(f"campaign inner fold changed: {name}")

    sampling = _mapping(config.get("sampling"), "sampling")
    elapsed = tuple(
        int(value)
        for value in _sequence(sampling.get("exit_elapsed_minutes"), "elapsed")
    )
    if elapsed != tuple(range(1, 61)):
        raise ValueError("exit model must train on every feasible elapsed minute")
    if any(
        int(sampling.get(key, 0)) < 1
        for key in (
            "search_entry_rows",
            "search_exit_entry_rows",
            "final_entry_rows",
            "final_exit_entry_rows",
        )
    ):
        raise ValueError("campaign sampling caps must be positive")

    search = _mapping(config.get("search"), "search")
    candidates = _sequence(search.get("candidates"), "candidates")
    if len(candidates) != 4:
        raise ValueError("the frozen bounded search must contain exactly four candidates")
    names = [str(_mapping(value, "candidate").get("name", "")) for value in candidates]
    if any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("candidate names must be non-empty and unique")
    expected_candidates = (
        ("compact_fast", 16, 4, 24, 32, 0.00, 0.0010, 0.00),
        ("compact_balanced", 24, 6, 32, 48, 0.05, 0.0008, 0.05),
        ("medium_balanced", 32, 8, 48, 64, 0.10, 0.0007, 0.10),
        ("compact_frequency", 24, 6, 32, 48, 0.10, 0.0008, 0.20),
    )
    actual_candidates = tuple(
        (
            str(candidate["name"]),
            int(candidate["pair_hidden"]),
            int(candidate["pair_embedding"]),
            int(candidate["context_size"]),
            int(candidate["exit_hidden"]),
            float(candidate["dropout"]),
            float(candidate["learning_rate"]),
            float(candidate["duration_penalty_bps_per_minute"]),
        )
        for candidate in (_mapping(value, "candidate") for value in candidates)
    )
    if actual_candidates != expected_candidates:
        raise ValueError("model search grid differs from the frozen four candidates")
    inner_threshold = float(search.get("inner_sell_probability_threshold", -1.0))
    thresholds = tuple(
        float(value)
        for value in _sequence(
            search.get("calibration_sell_probability_thresholds"),
            "calibration thresholds",
        )
    )
    if inner_threshold != 0.50 or thresholds != (0.35, 0.50, 0.65):
        raise ValueError("sell thresholds differ from the frozen bounded protocol")
    return config


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_array(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    raw = array.view(np.uint8).reshape(-1)
    digest = sha256()
    chunk_size = 1024 * 1024
    for start in range(0, len(raw), chunk_size):
        digest.update(raw[start : start + chunk_size].tobytes())
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )


def _write_json_exclusive(path: Path, value: object) -> None:
    payload = (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str)
        + "\n"
    )
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _timestamp_index(timestamps: np.ndarray, value: str) -> int:
    target = int(pd.Timestamp(value).as_unit("ns").value)
    index = int(np.searchsorted(timestamps, target, side="left"))
    if index >= len(timestamps) or int(timestamps[index]) != target:
        raise ValueError(f"timestamp boundary is absent from the panel: {value}")
    return index


def _load_symbol(
    symbol: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    cache_dir: Path,
) -> PublicArchiveLoadResult:
    return load_spot_klines(
        symbol=symbol,
        interval="1m",
        start=start,
        end=end,
        cache_dir=cache_dir,
    )


def _load_campaign_data(config: Mapping[str, Any], workers: int) -> CampaignData:
    data_config = _mapping(config.get("data"), "data")
    feature_root = Path(str(data_config["feature_store"]))
    price_root = Path(str(data_config["price_store"]))
    cache_root = Path(str(data_config["archive_cache"]))
    symbols = tuple(str(value) for value in _sequence(data_config.get("symbols"), "symbols"))
    if len(symbols) != PAIR_COUNT or len(set(symbols)) != PAIR_COUNT:
        raise ValueError("campaign requires ten unique symbols")
    store = OverWinerArrayStore.open(feature_root)
    prices = OverWinerSetTargetStore.open(price_root, verify_hashes=True)
    if store.symbols != symbols or prices.symbols != symbols:
        raise ValueError("feature/price-store symbol order differs from the campaign")
    if store.time_rows != prices.time_rows:
        raise ValueError("feature and price stores have different row counts")
    manifest_timestamps = _mapping(prices.manifest.get("timestamps"), "price timestamps")
    if _sha256_array(np.asarray(store.timestamps, dtype=np.int64)) != manifest_timestamps.get(
        "sha256_raw_int64"
    ):
        raise ValueError("feature timestamps do not match the immutable price store")
    if not bool(np.asarray(store.availability, dtype=bool).all()):
        raise ValueError("forced campaign requires every pair at every minute")
    timestamp_values = np.asarray(store.timestamps, dtype=np.int64)
    if len(timestamp_values) < 2 or not bool(
        np.all(np.diff(timestamp_values) == 60_000_000_000)
    ):
        raise ValueError("forced campaign requires a complete one-minute grid")
    start = pd.to_datetime(int(timestamp_values[0]), unit="ns", utc=True)
    end = pd.to_datetime(int(timestamp_values[-1]) + 60_000_000_000, unit="ns", utc=True)
    archive_start = start - pd.Timedelta(minutes=1)

    loads: dict[str, PublicArchiveLoadResult] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(_load_symbol, symbol, archive_start, end, cache_root): symbol
            for symbol in symbols
        }
        for future in as_completed(futures):
            symbol = futures[future]
            result = future.result()
            loads[symbol] = result
            print(
                f"loaded {symbol}: rows={len(result.candles):,} "
                f"files={len(result.source_files)} missing={len(result.missing_days)}",
                flush=True,
            )

    rows = store.time_rows
    highs = np.empty((rows, PAIR_COUNT), dtype=np.float32)
    lows = np.empty_like(highs)
    volumes = np.empty_like(highs)
    previous_close_seed = np.empty(PAIR_COUNT, dtype=np.float64)
    source_files: dict[str, list[dict[str, object]]] = {}
    maximum_open_error = 0.0
    maximum_close_error = 0.0
    for pair, symbol in enumerate(symbols):
        result = loads[symbol]
        frame = result.candles
        actual_timestamps = (
            frame["timestamp"].dt.as_unit("ns").astype("int64").to_numpy()
        )
        expected_timestamps = np.concatenate(
            (
                np.asarray([timestamp_values[0] - 60_000_000_000], dtype=np.int64),
                timestamp_values,
            )
        )
        if result.missing_days or not np.array_equal(
            actual_timestamps,
            expected_timestamps,
        ):
            raise ValueError(f"raw OHLCV grid does not match feature rows for {symbol}")
        previous_close_seed[pair] = float(frame.iloc[0]["close"])
        aligned = frame.iloc[1:]
        raw_open = aligned["open"].to_numpy(dtype=np.float64)
        raw_close = aligned["close"].to_numpy(dtype=np.float64)
        maximum_open_error = max(
            maximum_open_error,
            float(
                np.max(
                    np.abs(
                        raw_open
                        - np.asarray(prices.open_prices[:, pair], dtype=np.float64)
                    )
                )
            ),
        )
        maximum_close_error = max(
            maximum_close_error,
            float(
                np.max(
                    np.abs(
                        raw_close
                        - np.asarray(prices.close_prices[:, pair], dtype=np.float64)
                    )
                )
            ),
        )
        relative_open_error = np.max(
            np.abs(raw_open / np.asarray(prices.open_prices[:, pair]) - 1.0)
        )
        relative_close_error = np.max(
            np.abs(raw_close / np.asarray(prices.close_prices[:, pair]) - 1.0)
        )
        if max(float(relative_open_error), float(relative_close_error)) > 1e-6:
            raise ValueError(f"raw and aligned open/close prices differ for {symbol}")
        highs[:, pair] = aligned["high"].to_numpy(dtype=np.float32)
        lows[:, pair] = aligned["low"].to_numpy(dtype=np.float32)
        volumes[:, pair] = aligned["volume"].to_numpy(dtype=np.float32)
        source_files[symbol] = [asdict(item) for item in result.source_files]
    channels = scale_safe_ohlcv_channels(
        prices.open_prices,
        highs,
        lows,
        prices.close_prices,
        volumes,
        previous_close_seed=previous_close_seed,
    )
    validation = {
        "rows": rows,
        "pairs": PAIR_COUNT,
        "first_timestamp": start.isoformat(),
        "end_exclusive": end.isoformat(),
        "complete_one_minute_grid": True,
        "all_pairs_available": True,
        "raw_ohlcv_aligned": True,
        "previous_close_seed_timestamp": archive_start.isoformat(),
        "maximum_absolute_open_float32_error": maximum_open_error,
        "maximum_absolute_close_float32_error": maximum_close_error,
        "ohlcv_channels_sha256": _sha256_array(channels),
    }
    return CampaignData(
        store=store,
        prices=prices,
        high_prices=highs,
        low_prices=lows,
        base_volume=volumes,
        ohlcv_channels=channels,
        source_files=source_files,
        validation=validation,
    )


def _even_sample(start: int, stop: int, maximum_rows: int) -> np.ndarray:
    if not 0 <= start < stop or maximum_rows < 1:
        raise ValueError("invalid deterministic sample range or cap")
    rows = stop - start
    if rows <= maximum_rows:
        return np.arange(start, stop, dtype=np.int64)
    offsets = np.linspace(0, rows - 1, num=maximum_rows, dtype=np.int64)
    result = np.unique(offsets + start)
    if len(result) != maximum_rows:
        raise RuntimeError("deterministic sample unexpectedly contains duplicates")
    return result


def _fit_scalers(
    data: CampaignData,
    fit_stop: int,
) -> tuple[TrainOnlyRobustScaler, TrainOnlyRobustScaler, np.ndarray]:
    indices = np.arange(0, fit_stop, dtype=np.int64)
    feature_scaler = TrainOnlyRobustScaler.fit(
        data.store.features,
        indices,
        availability=data.store.availability,
    )
    ohlcv_scaler = TrainOnlyRobustScaler.fit(
        data.ohlcv_channels,
        indices,
        availability=data.store.availability,
    )
    references = np.median(
        np.asarray(data.prices.open_prices[indices + 1], dtype=np.float64),
        axis=0,
    )
    if not bool(np.isfinite(references).all() and (references > 0.0).all()):
        raise ValueError("training-only pair price references are invalid")
    return feature_scaler, ohlcv_scaler, references


def _market_rows(
    data: CampaignData,
    indices: np.ndarray,
    feature_scaler: TrainOnlyRobustScaler,
    ohlcv_scaler: TrainOnlyRobustScaler,
) -> np.ndarray:
    selected = np.asarray(indices, dtype=np.int64)
    availability = np.asarray(data.store.availability[selected], dtype=bool)
    indicators = feature_scaler.transform(
        np.asarray(data.store.features[selected]),
        availability=availability,
    )
    ohlcv = ohlcv_scaler.transform(
        np.asarray(data.ohlcv_channels[selected]),
        availability=availability,
    )
    market = np.concatenate((indicators, ohlcv), axis=-1).astype(np.float32)
    if market.shape != (len(selected), PAIR_COUNT, MARKET_INPUT_COUNT):
        raise RuntimeError("normalized market batch has an unexpected shape")
    return market


def _model_config(raw: Mapping[str, Any], seed: int) -> ForcedEntryExitModelConfig:
    return ForcedEntryExitModelConfig(
        name=str(raw["name"]),
        pair_hidden=int(raw["pair_hidden"]),
        pair_embedding=int(raw["pair_embedding"]),
        context_size=int(raw["context_size"]),
        exit_hidden=int(raw["exit_hidden"]),
        dropout=float(raw["dropout"]),
        learning_rate=float(raw["learning_rate"]),
        duration_penalty_bps_per_minute=float(
            raw["duration_penalty_bps_per_minute"]
        ),
        seed=seed,
    )


def _epoch_average(parts: list[tuple[int, dict[str, float]]]) -> dict[str, float]:
    total_rows = sum(rows for rows, _ in parts)
    if total_rows == 0:
        raise ValueError("training epoch contains no rows")
    keys = tuple(parts[0][1])
    return {
        key: sum(rows * metrics[key] for rows, metrics in parts) / total_rows
        for key in keys
    }


def _train_entry(
    model: ForcedEntryModel,
    data: CampaignData,
    sample_indices: np.ndarray,
    targets: EntryTargets,
    feature_scaler: TrainOnlyRobustScaler,
    ohlcv_scaler: TrainOnlyRobustScaler,
    training: Mapping[str, Any],
    epochs: int,
    device: torch.device,
) -> tuple[dict[str, float], ...]:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=model.config.learning_rate,
        weight_decay=float(training["weight_decay"]),
    )
    batch_size = int(training["batch_size"])
    rng = np.random.default_rng(model.config.seed)
    model.to(device)
    history: list[dict[str, float]] = []
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(sample_indices))
        weighted: list[tuple[int, dict[str, float]]] = []
        for start in range(0, len(order), batch_size):
            positions = order[start : start + batch_size]
            market = torch.from_numpy(
                _market_rows(
                    data,
                    sample_indices[positions],
                    feature_scaler,
                    ohlcv_scaler,
                )
            ).to(device)
            utility = torch.from_numpy(
                np.asarray(targets.ranking_utility_bps[positions], dtype=np.float32)
            ).to(device)
            best = torch.from_numpy(
                np.asarray(targets.best_action[positions], dtype=np.int64)
            ).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, parts = forced_entry_loss(
                model(market),
                utility,
                best,
                rank_weight=float(training["entry_rank_weight"]),
                regression_weight=float(training["entry_regression_weight"]),
                target_clip_bps=float(training["target_clip_bps"]),
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("entry training loss became non-finite")
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(training["gradient_clip"])
            )
            optimizer.step()
            weighted.append((len(positions), parts))
        metrics = _epoch_average(weighted)
        metrics["epoch"] = float(epoch + 1)
        history.append(metrics)
    return tuple(history)


def _train_exit(
    model: ForcedExitModel,
    data: CampaignData,
    samples: ExitSamples,
    feature_scaler: TrainOnlyRobustScaler,
    ohlcv_scaler: TrainOnlyRobustScaler,
    training: Mapping[str, Any],
    epochs: int,
    device: torch.device,
) -> tuple[dict[str, float], ...]:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=model.config.learning_rate,
        weight_decay=float(training["weight_decay"]),
    )
    batch_size = int(training["batch_size"])
    rng = np.random.default_rng(model.config.seed + 1)
    model.to(device)
    history: list[dict[str, float]] = []
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(samples.current_index))
        weighted: list[tuple[int, dict[str, float]]] = []
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            current_market = torch.from_numpy(
                _market_rows(
                    data,
                    samples.current_index[rows],
                    feature_scaler,
                    ohlcv_scaler,
                )
            ).to(device)
            entry_market = torch.from_numpy(
                _market_rows(
                    data,
                    samples.entry_decision_index[rows],
                    feature_scaler,
                    ohlcv_scaler,
                )
            ).to(device)
            pair = torch.from_numpy(
                np.asarray(samples.pair_id[rows], dtype=np.int64)
            ).to(device)
            position = torch.from_numpy(
                np.asarray(samples.position_features[rows], dtype=np.float32)
            ).to(device)
            acceptable = torch.from_numpy(
                np.asarray(samples.acceptable_remaining_mask[rows], dtype=bool)
            ).to(device)
            maximum_remaining = (
                np.asarray(samples.timeout_minutes[rows], dtype=np.int64)
                - np.asarray(samples.elapsed_minutes[rows], dtype=np.int64)
            )
            feasible = torch.from_numpy(
                np.arange(60, dtype=np.int64)[None, :]
                <= maximum_remaining[:, None]
            ).to(device)
            best_net = torch.from_numpy(
                np.asarray(samples.best_future_net_bps[rows], dtype=np.float32)
            ).to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(current_market, entry_market, pair, position)
            loss, parts = forced_exit_loss(
                outputs,
                acceptable,
                feasible,
                best_net,
                sell_weight=float(training["exit_sell_weight"]),
                set_time_weight=float(training["exit_set_time_weight"]),
                net_weight=float(training["exit_net_weight"]),
                target_clip_bps=float(training["target_clip_bps"]),
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("exit training loss became non-finite")
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(training["gradient_clip"])
            )
            optimizer.step()
            weighted.append((len(rows), parts))
        metrics = _epoch_average(weighted)
        metrics["epoch"] = float(epoch + 1)
        history.append(metrics)
    return tuple(history)


def _train_models(
    data: CampaignData,
    model_config: ForcedEntryExitModelConfig,
    *,
    fit_stop: int,
    entry_cap: int,
    exit_entry_cap: int,
    elapsed_grid: Sequence[int],
    execution: Mapping[str, Any],
    training: Mapping[str, Any],
    epochs: int,
    device: torch.device,
) -> TrainedModels:
    target_stop = fit_stop - 61
    if target_stop <= 0:
        raise ValueError("training interval is too short after the 61-minute purge")
    feature_scaler, ohlcv_scaler, references = _fit_scalers(data, target_stop)
    entry_indices = _even_sample(0, target_stop, entry_cap)
    entry_targets = build_entry_targets(
        data.prices.open_prices,
        entry_indices,
        timeouts=DEFAULT_TIMEOUTS,
        round_trip_cost_bps=float(execution["round_trip_cost_bps"]),
        duration_penalty_bps_per_minute=(
            model_config.duration_penalty_bps_per_minute
        ),
        timestamps_ns=data.store.timestamps,
    )
    entry_model = ForcedEntryModel(model_config)
    entry_history = _train_entry(
        entry_model,
        data,
        entry_indices,
        entry_targets,
        feature_scaler,
        ohlcv_scaler,
        training,
        epochs,
        device,
    )
    exit_indices = _even_sample(0, target_stop, exit_entry_cap)
    exit_samples = build_exit_samples(
        data.prices.open_prices,
        data.high_prices,
        data.low_prices,
        data.prices.close_prices,
        exit_indices,
        references,
        timeouts=DEFAULT_TIMEOUTS,
        elapsed_grid=elapsed_grid,
        round_trip_cost_bps=float(execution["round_trip_cost_bps"]),
        acceptable_tolerance_bps=float(execution["acceptable_exit_tolerance_bps"]),
        timestamps_ns=data.store.timestamps,
    )
    exit_model = ForcedExitModel(model_config)
    exit_history = _train_exit(
        exit_model,
        data,
        exit_samples,
        feature_scaler,
        ohlcv_scaler,
        training,
        epochs,
        device,
    )
    return TrainedModels(
        config=model_config,
        entry_model=entry_model,
        exit_model=exit_model,
        feature_scaler=feature_scaler,
        ohlcv_scaler=ohlcv_scaler,
        pair_reference_prices=references,
        entry_epoch_metrics=entry_history,
        exit_epoch_metrics=exit_history,
        entry_rows=len(entry_indices),
        exit_rows=len(exit_samples.current_index),
    )


def _predict_panels(
    data: CampaignData,
    models: TrainedModels,
    start: int,
    stop: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0 <= start < stop <= data.store.time_rows:
        raise ValueError("prediction slice is invalid")
    rows = stop - start
    scores = np.empty(
        (rows, PAIR_COUNT, len(DEFAULT_TIMEOUTS)), dtype=np.float32
    )
    contexts = np.empty(
        (rows, PAIR_COUNT, models.config.context_size), dtype=np.float32
    )
    models.entry_model.eval()
    models.exit_model.eval()
    with torch.no_grad():
        for local_start in range(0, rows, batch_size):
            local_stop = min(local_start + batch_size, rows)
            indices = np.arange(
                start + local_start, start + local_stop, dtype=np.int64
            )
            market = torch.from_numpy(
                _market_rows(
                    data,
                    indices,
                    models.feature_scaler,
                    models.ohlcv_scaler,
                )
            ).to(device)
            scores[local_start:local_stop] = (
                models.entry_model(market).detach().cpu().numpy()
            )
            contexts[local_start:local_stop] = (
                models.exit_model.encode(market).detach().cpu().numpy()
            )
    return scores, contexts


def _trade_frame(result: ForcedReplayResult, data: CampaignData) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    timestamps = np.asarray(data.store.timestamps, dtype=np.int64)
    for trade in result.trades:
        row = asdict(trade)
        row["symbol"] = data.store.symbols[trade.pair_id]
        row["entry_time"] = pd.to_datetime(
            int(timestamps[trade.entry_open_index]), unit="ns", utc=True
        )
        row["exit_time"] = pd.to_datetime(
            int(timestamps[trade.exit_open_index]), unit="ns", utc=True
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _performance(
    trades: pd.DataFrame,
    *,
    cost_bps: float,
    starting_cash: float,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
) -> dict[str, object]:
    gross = trades["gross_bps"].to_numpy(dtype=np.float64)
    net = gross - cost_bps
    factors = 1.0 + net / 10_000.0
    if not bool(np.isfinite(factors).all() and (factors > 0.0).all()):
        raise ValueError("trade path contains a non-positive equity factor")
    log_returns = np.log(factors)
    cumulative_log = np.cumsum(log_returns)
    equity = starting_cash * np.exp(np.maximum(cumulative_log, -745.0))
    peaks = np.maximum.accumulate(np.concatenate(([starting_cash], equity)))
    equity_with_start = np.concatenate(([starting_cash], equity))
    drawdown = equity_with_start / peaks - 1.0
    exit_times = pd.DatetimeIndex(pd.to_datetime(trades["exit_time"], utc=True))
    return_series = pd.Series(log_returns, index=exit_times)
    daily = return_series.groupby(exit_times.floor("D")).sum()
    last_day = (end_time - pd.Timedelta(nanoseconds=1)).floor("D")
    full_days = pd.date_range(start_time.floor("D"), last_day, freq="D")
    daily = daily.reindex(full_days, fill_value=0.0)
    monthly = return_series.groupby(
        exit_times.tz_localize(None).to_period("M")
    ).sum()
    gains = float(net[net > 0.0].sum())
    losses = float(-net[net < 0.0].sum())
    count_shares = trades["symbol"].value_counts(normalize=True)
    holding_by_symbol = trades.groupby("symbol")["holding_minutes"].sum()
    exposure_shares = holding_by_symbol / float(holding_by_symbol.sum())
    timeout_shares = trades["timeout_minutes"].value_counts(normalize=True).sort_index()
    duration_shares = trades["holding_minutes"].value_counts(normalize=True).sort_index()
    exit_reason_shares = trades["exit_reason"].value_counts(normalize=True).sort_index()
    elapsed_days = (end_time - start_time).total_seconds() / 86_400.0
    total_log = float(log_returns.sum())
    final_equity = float(starting_cash * np.exp(max(total_log, -745.0)))
    compounded_bps = float((np.exp(max(total_log, -745.0)) - 1.0) * 10_000.0)
    return {
        "cost_bps": cost_bps,
        "trades": len(trades),
        "trades_per_day": len(trades) / elapsed_days,
        "gross_mean_bps": float(gross.mean()),
        "gross_median_bps": float(np.median(gross)),
        "net_mean_bps": float(net.mean()),
        "net_median_bps": float(np.median(net)),
        "break_even_round_trip_cost_bps": float(gross.mean()),
        "wins": int((net > 0.0).sum()),
        "losses": int((net <= 0.0).sum()),
        "win_rate": float((net > 0.0).mean()),
        "profit_factor": gains / losses if losses > 0.0 else None,
        "total_log_return": total_log,
        "compounded_return_bps": compounded_bps,
        "final_equity": final_equity,
        "maximum_closed_trade_drawdown_bps": float(drawdown.min() * 10_000.0),
        "daily_cvar_10_log_return": float(
            daily.nsmallest(max(1, int(np.ceil(len(daily) * 0.10)))).mean()
        ),
        "positive_months": int((monthly > 0.0).sum()),
        "scored_months": int(len(monthly)),
        "average_holding_minutes": float(trades["holding_minutes"].mean()),
        "median_holding_minutes": float(trades["holding_minutes"].median()),
        "timeout_share": float((trades["exit_reason"] == "timeout").mean()),
        "maximum_symbol_trade_share": float(count_shares.max()),
        "maximum_symbol_exposure_share": float(exposure_shares.max()),
        "fee_drag_sum_bps": float(cost_bps * len(trades)),
        "exposure_fraction": 1.0,
        "valid_idle_minutes": 0,
        "monthly_log_returns": {
            str(period): float(value) for period, value in monthly.items()
        },
        "timeout_share_by_minutes": {
            str(int(timeout)): float(value) for timeout, value in timeout_shares.items()
        },
        "holding_share_by_minutes": {
            str(int(duration)): float(value)
            for duration, value in duration_shares.items()
        },
        "exit_reason_share": {
            str(reason): float(value) for reason, value in exit_reason_shares.items()
        },
        "symbol_trade_share": {
            str(symbol): float(value) for symbol, value in count_shares.items()
        },
        "symbol_exposure_share": {
            str(symbol): float(value) for symbol, value in exposure_shares.items()
        },
        "daily_log_returns": {
            timestamp.strftime("%Y-%m-%d"): float(value)
            for timestamp, value in daily.items()
        },
    }


def _conservative_intratrade_drawdown_bps(
    data: CampaignData,
    trades: pd.DataFrame,
    cost_bps: float,
) -> float:
    """Return a candle-envelope drawdown with the full fee charged at entry.

    The order of each candle's high and low is unknowable. Treating the high as
    preceding the low is deliberately conservative and prevents a recovered
    position from hiding a large intratrade excursion.
    """

    fee_factor = 1.0 - cost_bps / 10_000.0
    if not 0.0 < fee_factor <= 1.0:
        raise ValueError("intratrade drawdown requires a fee below 10,000 bps")
    pair_ids = trades["pair_id"].to_numpy(dtype=np.int64)
    entries = trades["entry_open_index"].to_numpy(dtype=np.int64)
    exits = trades["exit_open_index"].to_numpy(dtype=np.int64)
    entry_prices = trades["entry_price"].to_numpy(dtype=np.float64)
    gross = trades["gross_bps"].to_numpy(dtype=np.float64)
    capital_log = 0.0
    peak_log = 0.0
    minimum_drawdown_log = 0.0
    fee_log = float(np.log(fee_factor))
    for pair, entry, exit_open, entry_price, gross_bps in zip(
        pair_ids,
        entries,
        exits,
        entry_prices,
        gross,
        strict=True,
    ):
        highs = np.asarray(data.high_prices[entry:exit_open, pair], dtype=np.float64)
        lows = np.asarray(data.low_prices[entry:exit_open, pair], dtype=np.float64)
        high_logs = capital_log + np.log(highs / entry_price) + fee_log
        low_logs = capital_log + np.log(lows / entry_price) + fee_log
        running_peak = np.maximum.accumulate(np.maximum(high_logs, peak_log))
        minimum_drawdown_log = min(
            minimum_drawdown_log,
            float(np.min(low_logs - running_peak)),
        )
        peak_log = max(peak_log, float(np.max(high_logs)))
        net_factor = 1.0 + (gross_bps - cost_bps) / 10_000.0
        if net_factor <= 0.0:
            raise ValueError("intratrade path contains a non-positive equity factor")
        capital_log += float(np.log(net_factor))
        peak_log = max(peak_log, capital_log)
        minimum_drawdown_log = min(
            minimum_drawdown_log,
            capital_log - peak_log,
        )
    return float(np.expm1(max(minimum_drawdown_log, -745.0)) * 10_000.0)


def _replay_dynamic(
    data: CampaignData,
    models: TrainedModels,
    start_open: int,
    end_open: int,
    threshold: float,
    training: Mapping[str, Any],
    execution: Mapping[str, Any],
    device: torch.device,
) -> tuple[ForcedReplayResult, pd.DataFrame]:
    prediction_start = start_open - 1
    scores, contexts = _predict_panels(
        data,
        models,
        prediction_start,
        end_open,
        int(training["batch_size"]),
        device,
    )
    prior_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        result = replay_forced_policy(
            scores,
            contexts,
            models.exit_model,
            data.prices.open_prices,
            data.high_prices,
            data.low_prices,
            data.prices.close_prices,
            models.pair_reference_prices,
            start_open_index=start_open,
            end_open_index=end_open,
            sell_probability_threshold=threshold,
            round_trip_cost_bps=float(execution["round_trip_cost_bps"]),
            prediction_start_index=prediction_start,
            timeouts=DEFAULT_TIMEOUTS,
            timestamps_ns=data.store.timestamps,
            device=device,
        )
    finally:
        torch.set_num_threads(prior_threads)
    return result, _trade_frame(result, data)


def _entry_model_diagnostics(
    data: CampaignData,
    models: TrainedModels,
    entry_scores: np.ndarray,
    *,
    prediction_start: int,
    start_open: int,
    end_open: int,
) -> dict[str, float | int]:
    decision_start = start_open - 1
    decision_stop = min(end_open - 1, data.store.time_rows - 61)
    indices = np.arange(decision_start, decision_stop, dtype=np.int64)
    targets = build_entry_targets(
        data.prices.open_prices,
        indices,
        timeouts=DEFAULT_TIMEOUTS,
        round_trip_cost_bps=21.0,
        duration_penalty_bps_per_minute=(
            models.config.duration_penalty_bps_per_minute
        ),
        timestamps_ns=data.store.timestamps,
    )
    predicted_scores = np.asarray(
        entry_scores[indices - prediction_start],
        dtype=np.float64,
    ).reshape(len(indices), -1)
    predicted_action = predicted_scores.argmax(axis=1)
    oracle_action = np.asarray(targets.best_action, dtype=np.int64)
    row = np.arange(len(indices), dtype=np.int64)
    ranking = np.asarray(targets.ranking_utility_bps, dtype=np.float64).reshape(
        len(indices),
        -1,
    )
    economic = np.asarray(targets.realized_net_bps, dtype=np.float64).reshape(
        len(indices),
        -1,
    )
    ranking_regret = ranking.max(axis=1) - ranking[row, predicted_action]
    economic_regret = economic.max(axis=1) - economic[row, predicted_action]
    selected_score_error = (
        predicted_scores[row, predicted_action] - ranking[row, predicted_action]
    )
    return {
        "rows": len(indices),
        "exact_action_accuracy": float((predicted_action == oracle_action).mean()),
        "pair_accuracy": float(
            (
                predicted_action // len(DEFAULT_TIMEOUTS)
                == oracle_action // len(DEFAULT_TIMEOUTS)
            ).mean()
        ),
        "timeout_accuracy": float(
            (
                predicted_action % len(DEFAULT_TIMEOUTS)
                == oracle_action % len(DEFAULT_TIMEOUTS)
            ).mean()
        ),
        "mean_ranking_regret_bps": float(ranking_regret.mean()),
        "median_ranking_regret_bps": float(np.median(ranking_regret)),
        "mean_economic_regret_bps": float(economic_regret.mean()),
        "selected_score_mae_bps": float(np.abs(selected_score_error).mean()),
    }


def _exit_model_diagnostics(
    data: CampaignData,
    models: TrainedModels,
    replay: ForcedReplayResult,
    execution: Mapping[str, Any],
    training: Mapping[str, Any],
    device: torch.device,
    *,
    maximum_trades: int = 8_000,
    maximum_states: int = 120_000,
) -> dict[str, float | int]:
    eligible_trades = tuple(
        trade
        for trade in replay.trades
        if trade.entry_decision_index + 1 + trade.timeout_minutes
        < data.store.time_rows
    )
    selected_trade_rows = _even_sample(
        0,
        len(eligible_trades),
        min(maximum_trades, len(eligible_trades)),
    )
    selected_trades = tuple(eligible_trades[int(row)] for row in selected_trade_rows)
    decisions = np.asarray(
        [trade.entry_decision_index for trade in selected_trades],
        dtype=np.int64,
    )
    timeout_index = {timeout: index for index, timeout in enumerate(DEFAULT_TIMEOUTS)}
    actions = np.asarray(
        [
            trade.pair_id * len(DEFAULT_TIMEOUTS)
            + timeout_index[trade.timeout_minutes]
            for trade in selected_trades
        ],
        dtype=np.int64,
    )
    samples = build_exit_samples(
        data.prices.open_prices,
        data.high_prices,
        data.low_prices,
        data.prices.close_prices,
        decisions,
        models.pair_reference_prices,
        trajectory_actions=actions,
        timeouts=DEFAULT_TIMEOUTS,
        elapsed_grid=tuple(range(1, 61)),
        round_trip_cost_bps=float(execution["round_trip_cost_bps"]),
        acceptable_tolerance_bps=float(execution["acceptable_exit_tolerance_bps"]),
        timestamps_ns=data.store.timestamps,
    )
    reached_exit = {
        trade.entry_decision_index: trade.exit_decision_index
        for trade in selected_trades
    }
    observed = np.asarray(
        [
            current <= reached_exit[int(entry)]
            for entry, current in zip(
                samples.entry_decision_index,
                samples.current_index,
                strict=True,
            )
        ],
        dtype=bool,
    )
    observed_rows = np.flatnonzero(observed)
    if len(observed_rows) > maximum_states:
        observed_rows = observed_rows[
            _even_sample(0, len(observed_rows), maximum_states)
        ]
    batch_size = int(training["batch_size"])
    sell_probabilities: list[np.ndarray] = []
    remaining_logits: list[np.ndarray] = []
    best_net_predictions: list[np.ndarray] = []
    models.exit_model.eval()
    with torch.no_grad():
        for start in range(0, len(observed_rows), batch_size):
            rows = observed_rows[start : start + batch_size]
            current_market = torch.from_numpy(
                _market_rows(
                    data,
                    samples.current_index[rows],
                    models.feature_scaler,
                    models.ohlcv_scaler,
                )
            ).to(device)
            entry_market = torch.from_numpy(
                _market_rows(
                    data,
                    samples.entry_decision_index[rows],
                    models.feature_scaler,
                    models.ohlcv_scaler,
                )
            ).to(device)
            pair = torch.from_numpy(
                np.asarray(samples.pair_id[rows], dtype=np.int64)
            ).to(device)
            position = torch.from_numpy(
                np.asarray(samples.position_features[rows], dtype=np.float32)
            ).to(device)
            output = models.exit_model(current_market, entry_market, pair, position)
            sell_probabilities.append(
                torch.sigmoid(output["sell_logit"]).cpu().numpy()
            )
            remaining_logits.append(output["remaining_logits"].cpu().numpy())
            best_net_predictions.append(output["best_net_bps"].cpu().numpy())
    probability = np.concatenate(sell_probabilities).astype(np.float64)
    logits = np.concatenate(remaining_logits).astype(np.float64)
    best_net = np.concatenate(best_net_predictions).astype(np.float64)
    acceptable = np.asarray(
        samples.acceptable_remaining_mask[observed_rows],
        dtype=bool,
    )
    maximum_remaining = (
        np.asarray(samples.timeout_minutes[observed_rows], dtype=np.int64)
        - np.asarray(samples.elapsed_minutes[observed_rows], dtype=np.int64)
    )
    bins = np.arange(60, dtype=np.int64)
    feasible = bins[None, :] <= maximum_remaining[:, None]
    masked_logits = np.where(feasible, logits, -np.inf)
    shifted = masked_logits - np.max(masked_logits, axis=1, keepdims=True)
    probabilities = np.where(feasible, np.exp(shifted), 0.0)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    set_probability = (probabilities * acceptable).sum(axis=1)
    predicted_remaining = masked_logits.argmax(axis=1)
    time_distance = np.where(
        acceptable,
        np.abs(bins[None, :] - predicted_remaining[:, None]),
        61,
    ).min(axis=1)
    sell_target = acceptable[:, 0].astype(np.float64)
    target_best_net = np.asarray(
        samples.best_future_net_bps[observed_rows],
        dtype=np.float64,
    )
    return {
        "sampled_trades": len(selected_trades),
        "observed_states": len(observed_rows),
        "sell_target_rate": float(sell_target.mean()),
        "sell_brier": float(np.square(probability - sell_target).mean()),
        "acceptable_set_nll": float(
            -np.log(np.clip(set_probability, 1e-12, 1.0)).mean()
        ),
        "remaining_time_error_to_set_minutes": float(time_distance.mean()),
        "best_future_net_mae_bps": float(
            np.abs(best_net - target_best_net).mean()
        ),
    }


def _paired_daily_log_comparisons(
    scenario_diagnostics: Mapping[str, Mapping[str, object]],
) -> dict[str, dict[str, float | int]]:
    primary = cast(
        dict[str, float],
        scenario_diagnostics["two_model_dynamic_exit@21bps"]["daily_log_returns"],
    )
    comparisons: dict[str, dict[str, float | int]] = {}
    for key, diagnostics in scenario_diagnostics.items():
        if key == "two_model_dynamic_exit@21bps" or not key.endswith("@21bps"):
            continue
        baseline = cast(dict[str, float], diagnostics["daily_log_returns"])
        dates = sorted(set(primary) | set(baseline))
        differences = np.asarray(
            [primary.get(date, 0.0) - baseline.get(date, 0.0) for date in dates],
            dtype=np.float64,
        )
        comparisons[key.removesuffix("@21bps")] = {
            "days": len(dates),
            "mean_daily_log_difference": float(differences.mean()),
            "median_daily_log_difference": float(np.median(differences)),
            "total_log_difference": float(differences.sum()),
            "dynamic_better_day_fraction": float((differences > 0.0).mean()),
        }
    return comparisons


def _fixed_trade_frame(
    data: CampaignData,
    *,
    start_open: int,
    end_open: int,
    selector: str,
    entry_scores: np.ndarray | None = None,
    prediction_start: int = 0,
    constant_pair: int = 0,
    constant_timeout: int = 30,
    lookback_minutes: int = 15,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    entry_open = start_open
    trade_id = 0
    while entry_open < end_open:
        decision = entry_open - 1
        if selector == "learned":
            if entry_scores is None:
                raise ValueError("learned fixed replay requires entry scores")
            pair, timeout, _, _ = select_forced_entry(
                entry_scores[decision - prediction_start]
            )
        elif selector == "constant":
            pair, timeout = constant_pair, constant_timeout
        elif selector == "round_robin":
            pair, timeout = trade_id % PAIR_COUNT, constant_timeout
        elif selector in {"momentum", "reversal"}:
            if lookback_minutes < 1 or decision - lookback_minutes < 0:
                raise ValueError("cross-sectional baseline lacks lookback history")
            relative = (
                np.asarray(data.prices.close_prices[decision], dtype=np.float64)
                / np.asarray(
                    data.prices.close_prices[decision - lookback_minutes],
                    dtype=np.float64,
                )
                - 1.0
            )
            pair = int(np.argmax(relative) if selector == "momentum" else np.argmin(relative))
            timeout = constant_timeout
        else:
            raise ValueError("unknown fixed selector")
        exit_open = min(entry_open + timeout, end_open)
        entry_price = float(data.prices.open_prices[entry_open, pair])
        exit_price = float(data.prices.open_prices[exit_open, pair])
        gross = (exit_price / entry_price - 1.0) * 10_000.0
        rows.append(
            {
                "trade_id": trade_id,
                "pair_id": pair,
                "symbol": data.store.symbols[pair],
                "entry_open_index": entry_open,
                "exit_open_index": exit_open,
                "entry_time": pd.to_datetime(
                    int(data.store.timestamps[entry_open]), unit="ns", utc=True
                ),
                "exit_time": pd.to_datetime(
                    int(data.store.timestamps[exit_open]), unit="ns", utc=True
                ),
                "timeout_minutes": timeout,
                "holding_minutes": exit_open - entry_open,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "gross_bps": gross,
                "net_bps": gross - 21.0,
                "sell_probability": 0.0,
                "predicted_remaining_minutes": 0,
                "exit_reason": (
                    "terminal_liquidation"
                    if exit_open == end_open and exit_open - entry_open < timeout
                    else "timeout"
                ),
            }
        )
        entry_open = exit_open
        trade_id += 1
    return pd.DataFrame(rows)


def _candidate_order(rows: pd.DataFrame) -> list[str]:
    aggregate = rows.groupby("candidate", sort=False).agg(
        mean_log_return=("total_log_return", "mean"),
        worst_log_return=("total_log_return", "min"),
        mean_drawdown=("maximum_closed_trade_drawdown_bps", "mean"),
        parameters=("parameters", "max"),
    )
    ordered = aggregate.sort_values(
        ["mean_log_return", "worst_log_return", "mean_drawdown", "parameters"],
        ascending=[False, False, False, True],
        kind="stable",
    )
    return [str(value) for value in ordered.index]


def _source_and_data_hashes(
    config_path: Path,
    data: CampaignData,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    source_paths = (
        config_path,
        Path(__file__),
        Path("src/quantbot/ml/overwiner_forced_entry_exit.py"),
        Path("src/quantbot/ml/overwiner.py"),
        Path("src/quantbot/ml/overwiner_set_target_store.py"),
        Path("src/quantbot/data/public_archive.py"),
    )
    sources = {str(path): _sha256_file(path) for path in source_paths}
    feature_root = data.store.root
    price_root = data.prices.root
    data_paths = (
        feature_root / "array-manifest.json",
        feature_root / "features.npy",
        feature_root / "timestamps.npy",
        feature_root / "availability.npy",
        price_root / "manifest.json",
        price_root / "open_prices.npy",
        price_root / "close_prices.npy",
    )
    data_hashes = {str(path): _sha256_file(path) for path in data_paths}
    data_hashes["derived:scale_safe_ohlcv_channels"] = str(
        data.validation["ohlcv_channels_sha256"]
    )
    archives = {
        str(item["path"]): str(item["sha256"])
        for files in data.source_files.values()
        for item in files
    }
    return sources, data_hashes, dict(sorted(archives.items()))


def _save_selection(
    out: Path,
    config_path: Path,
    config: Mapping[str, Any],
    data: CampaignData,
    models: TrainedModels,
    selected_threshold: float,
    trials: pd.DataFrame,
    calibration: pd.DataFrame,
    elapsed_seconds: float,
    smoke: bool,
) -> dict[str, object]:
    sources, data_hashes, archives = _source_and_data_hashes(config_path, data)
    torch.save(models.entry_model.state_dict(), out / ENTRY_CHECKPOINT_NAME)
    torch.save(models.exit_model.state_dict(), out / EXIT_CHECKPOINT_NAME)
    trials.to_csv(out / TRIALS_NAME, index=False)
    calibration.to_csv(out / CALIBRATION_NAME, index=False)
    selection: dict[str, object] = {
        "schema_version": "overwiner-forced-entry-exit-selection.v1",
        "campaign_id": config["campaign_id"],
        "status": "SELECTION_FROZEN_LOCKED_SCORE_UNOPENED",
        "smoke": smoke,
        "research_only": True,
        "forced_valid_action": True,
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "deployment_ready": False,
        "consumed_historical_evidence": True,
        "selected_model_config": asdict(models.config),
        "selected_sell_probability_threshold": selected_threshold,
        "feature_scaler": models.feature_scaler.to_dict(),
        "ohlcv_scaler": models.ohlcv_scaler.to_dict(),
        "pair_reference_prices": models.pair_reference_prices.tolist(),
        "entry_model_metadata": models.entry_model.metadata(),
        "exit_model_metadata": models.exit_model.metadata(),
        "entry_training_rows": models.entry_rows,
        "exit_training_rows": models.exit_rows,
        "entry_epoch_metrics": list(models.entry_epoch_metrics),
        "exit_epoch_metrics": list(models.exit_epoch_metrics),
        "validation": data.validation,
        "source_sha256": sources,
        "data_sha256": data_hashes,
        "archive_sha256": archives,
        "entry_checkpoint_sha256": _sha256_file(out / ENTRY_CHECKPOINT_NAME),
        "exit_checkpoint_sha256": _sha256_file(out / EXIT_CHECKPOINT_NAME),
        "trials_sha256": _sha256_file(out / TRIALS_NAME),
        "calibration_sha256": _sha256_file(out / CALIBRATION_NAME),
        "selection_elapsed_seconds": elapsed_seconds,
        "locked_score_window": {
            "start": _mapping(config["splits"], "splits")["locked_score_start"],
            "end_exclusive": _mapping(config["splits"], "splits")[
                "locked_score_end_exclusive"
            ],
            "opened": False,
        },
    }
    _write_json(out / SELECTION_NAME, selection)
    _write_json(
        out / SELECTION_SEAL_NAME,
        {
            "schema_version": "overwiner-forced-entry-exit-selection-seal.v1",
            "campaign_id": config["campaign_id"],
            "selection_manifest_sha256": _sha256_file(out / SELECTION_NAME),
        },
    )
    return selection


def _run_selection(
    config_path: Path,
    config: dict[str, Any],
    data: CampaignData,
    out: Path,
    *,
    smoke: bool,
) -> dict[str, object]:
    if out.exists():
        raise FileExistsError(f"refusing to overwrite selection directory: {out}")
    out.mkdir(parents=True)
    started = time.monotonic()
    sampling = _mapping(config["sampling"], "sampling")
    training = _mapping(config["training"], "training")
    execution = _mapping(config["execution"], "execution")
    search = _mapping(config["search"], "search")
    splits = _mapping(config["splits"], "splits")
    folds = _sequence(splits["inner_folds"], "inner folds")
    candidates = _sequence(search["candidates"], "search candidates")
    if smoke:
        folds = folds[:1]
        candidates = candidates[:1]
    entry_cap = 1_024 if smoke else int(sampling["search_entry_rows"])
    exit_cap = 384 if smoke else int(sampling["search_exit_entry_rows"])
    epochs = 1 if smoke else int(training["search_epochs"])
    device = torch.device(str(training["device"]))
    torch.set_num_threads(int(training["torch_threads"]))
    trial_rows: list[dict[str, object]] = []
    base_seed = int(sampling["deterministic_seed"])
    for fold_index, raw_fold in enumerate(folds):
        fold = _mapping(raw_fold, "inner fold")
        fit_stop = _timestamp_index(
            data.store.timestamps, str(fold["train_end_exclusive"])
        )
        validation_start = _timestamp_index(
            data.store.timestamps, str(fold["validation_start"])
        )
        validation_end = _timestamp_index(
            data.store.timestamps, str(fold["validation_end_exclusive"])
        )
        if fit_stop != validation_start:
            raise ValueError("inner fold training end must equal validation start")
        for raw_candidate in candidates:
            candidate = _mapping(raw_candidate, "candidate")
            model_config = _model_config(
                candidate,
                base_seed + fold_index * 100,
            )
            print(
                f"training fold={fold['name']} candidate={model_config.name}",
                flush=True,
            )
            models = _train_models(
                data,
                model_config,
                fit_stop=fit_stop,
                entry_cap=entry_cap,
                exit_entry_cap=exit_cap,
                elapsed_grid=[
                    int(value)
                    for value in _sequence(
                        sampling["exit_elapsed_minutes"],
                        "elapsed",
                    )
                ],
                execution=execution,
                training=training,
                epochs=epochs,
                device=device,
            )
            result, trades = _replay_dynamic(
                data,
                models,
                validation_start,
                validation_end,
                float(search["inner_sell_probability_threshold"]),
                training,
                execution,
                device,
            )
            result.validate()
            start_time = pd.to_datetime(
                int(data.store.timestamps[validation_start]), unit="ns", utc=True
            )
            end_time = pd.to_datetime(
                int(data.store.timestamps[validation_end]), unit="ns", utc=True
            )
            metrics = _performance(
                trades,
                cost_bps=21.0,
                starting_cash=float(
                    _mapping(config["reporting"], "reporting")[
                        "starting_cash_usdt"
                    ]
                ),
                start_time=start_time,
                end_time=end_time,
            )
            trial_rows.append(
                {
                    "fold": fold["name"],
                    "candidate": model_config.name,
                    "seed": model_config.seed,
                    "parameters": model_parameter_count(models.entry_model)
                    + model_parameter_count(models.exit_model),
                    "entry_last_loss": models.entry_epoch_metrics[-1]["total"],
                    "exit_last_loss": models.exit_epoch_metrics[-1]["total"],
                    **{
                        key: value
                        for key, value in metrics.items()
                        if not isinstance(value, dict)
                    },
                }
            )
            print(
                f"  trades={len(trades):,} mean={metrics['net_mean_bps']:.3f}bps "
                f"return={metrics['compounded_return_bps']:.2f}bps",
                flush=True,
            )
    trials = pd.DataFrame(trial_rows)
    ordering = _candidate_order(trials)
    selected_name = ordering[0]
    selected_raw = next(
        _mapping(value, "candidate")
        for value in candidates
        if str(_mapping(value, "candidate")["name"]) == selected_name
    )
    final_config = _model_config(selected_raw, base_seed + 10_000)
    final_fit_stop = _timestamp_index(
        data.store.timestamps, str(splits["final_train_end_exclusive"])
    )
    final_models = _train_models(
        data,
        final_config,
        fit_stop=final_fit_stop,
        entry_cap=2_048 if smoke else int(sampling["final_entry_rows"]),
        exit_entry_cap=768 if smoke else int(sampling["final_exit_entry_rows"]),
        elapsed_grid=[
            int(value)
            for value in _sequence(
                sampling["exit_elapsed_minutes"],
                "elapsed",
            )
        ],
        execution=execution,
        training=training,
        epochs=1 if smoke else int(training["final_epochs"]),
        device=device,
    )
    calibration_start = _timestamp_index(
        data.store.timestamps, str(splits["policy_calibration_start"])
    )
    calibration_end = _timestamp_index(
        data.store.timestamps, str(splits["policy_calibration_end_exclusive"])
    )
    threshold_values = [
        float(value)
        for value in _sequence(
            search["calibration_sell_probability_thresholds"], "thresholds"
        )
    ]
    calibration_rows: list[dict[str, object]] = []
    for threshold in threshold_values:
        result, trades = _replay_dynamic(
            data,
            final_models,
            calibration_start,
            calibration_end,
            threshold,
            training,
            execution,
            device,
        )
        result.validate()
        metrics = _performance(
            trades,
            cost_bps=21.0,
            starting_cash=float(_mapping(config["reporting"], "reporting")["starting_cash_usdt"]),
            start_time=pd.to_datetime(
                int(data.store.timestamps[calibration_start]), unit="ns", utc=True
            ),
            end_time=pd.to_datetime(
                int(data.store.timestamps[calibration_end]), unit="ns", utc=True
            ),
        )
        calibration_rows.append(
            {
                "sell_probability_threshold": threshold,
                **{
                    key: value
                    for key, value in metrics.items()
                    if not isinstance(value, dict)
                },
            }
        )
    calibration = pd.DataFrame(calibration_rows).sort_values(
        ["total_log_return", "trades", "sell_probability_threshold"],
        ascending=[False, False, True],
        kind="stable",
    )
    selected_threshold = float(calibration.iloc[0]["sell_probability_threshold"])
    return _save_selection(
        out,
        config_path,
        config,
        data,
        final_models,
        selected_threshold,
        trials,
        calibration,
        time.monotonic() - started,
        smoke,
    )


def _scaler_from_dict(value: object) -> TrainOnlyRobustScaler:
    raw = _mapping(value, "scaler")
    return TrainOnlyRobustScaler(
        median=np.asarray(raw["median"], dtype=np.float32),
        scale=np.asarray(raw["scale"], dtype=np.float32),
        clip=float(raw["clip"]),
    )


def _load_frozen_models(
    out: Path,
    selection: Mapping[str, Any],
    device: torch.device,
) -> TrainedModels:
    config = ForcedEntryExitModelConfig(
        **_mapping(selection["selected_model_config"], "selected config")
    )
    entry = ForcedEntryModel(config).to(device)
    exit_model = ForcedExitModel(config).to(device)
    entry_state = torch.load(
        out / ENTRY_CHECKPOINT_NAME, map_location=device, weights_only=True
    )
    exit_state = torch.load(
        out / EXIT_CHECKPOINT_NAME, map_location=device, weights_only=True
    )
    entry.load_state_dict(cast(dict[str, torch.Tensor], entry_state), strict=True)
    exit_model.load_state_dict(cast(dict[str, torch.Tensor], exit_state), strict=True)
    return TrainedModels(
        config=config,
        entry_model=entry,
        exit_model=exit_model,
        feature_scaler=_scaler_from_dict(selection["feature_scaler"]),
        ohlcv_scaler=_scaler_from_dict(selection["ohlcv_scaler"]),
        pair_reference_prices=np.asarray(
            selection["pair_reference_prices"], dtype=np.float64
        ),
        entry_epoch_metrics=tuple(
            cast(list[dict[str, float]], selection["entry_epoch_metrics"])
        ),
        exit_epoch_metrics=tuple(
            cast(list[dict[str, float]], selection["exit_epoch_metrics"])
        ),
        entry_rows=int(selection["entry_training_rows"]),
        exit_rows=int(selection["exit_training_rows"]),
    )


def _verify_selection_integrity(
    out: Path,
    config_path: Path,
    selection: Mapping[str, Any],
    data: CampaignData,
) -> None:
    if selection.get("status") != "SELECTION_FROZEN_LOCKED_SCORE_UNOPENED":
        raise ValueError("locked score requires an unopened frozen selection")
    if selection.get("smoke") is not False:
        raise ValueError("smoke selections cannot open the locked score period")
    seal_path = out / SELECTION_SEAL_NAME
    if not seal_path.is_file():
        raise FileNotFoundError("locked score requires the selection seal")
    seal = _mapping(
        json.loads(seal_path.read_text(encoding="utf-8")),
        "selection seal",
    )
    if (
        seal.get("campaign_id") != selection.get("campaign_id")
        or seal.get("selection_manifest_sha256")
        != _sha256_file(out / SELECTION_NAME)
    ):
        raise ValueError("selection manifest differs from its frozen seal")
    sources, data_hashes, archives = _source_and_data_hashes(config_path, data)
    if selection.get("source_sha256") != sources:
        raise ValueError("current source/config hashes differ from frozen selection")
    if selection.get("data_sha256") != data_hashes:
        raise ValueError("current data hashes differ from frozen selection")
    if selection.get("archive_sha256") != archives:
        raise ValueError("current archive hashes differ from frozen selection")
    checks = {
        ENTRY_CHECKPOINT_NAME: selection["entry_checkpoint_sha256"],
        EXIT_CHECKPOINT_NAME: selection["exit_checkpoint_sha256"],
        TRIALS_NAME: selection["trials_sha256"],
        CALIBRATION_NAME: selection["calibration_sha256"],
    }
    for name, expected in checks.items():
        if _sha256_file(out / name) != expected:
            raise ValueError(f"frozen selection artifact hash mismatch: {name}")


def _plot_equity(
    path: Path,
    scenario_trades: Mapping[str, pd.DataFrame],
    starting_cash: float,
) -> None:
    figure, axis = plt.subplots(figsize=(14, 7), constrained_layout=True)
    figure.patch.set_facecolor("#F8FAFC")
    axis.set_facecolor("#FFFFFF")
    colors = {
        "two_model_dynamic_exit": "#7C3AED",
        "learned_entry_fixed_timeout": "#2563EB",
        "training_constant": "#EA580C",
        "round_robin_5m": "#0F766E",
        "round_robin_15m": "#16A34A",
        "round_robin_30m": "#DC2626",
        "round_robin_60m": "#64748B",
    }
    for name, trades in scenario_trades.items():
        net = trades["gross_bps"].to_numpy(dtype=float) - 21.0
        equity = starting_cash * np.exp(np.cumsum(np.log1p(net / 10_000.0)))
        axis.step(
            pd.to_datetime(trades["exit_time"], utc=True),
            np.maximum(equity, np.finfo(float).tiny),
            where="post",
            linewidth=1.5,
            color=colors.get(name),
            label=name.replace("_", " "),
        )
    axis.set_yscale("log")
    axis.set_title(
        "Forced-Active Entry / Dynamic-Exit Research — Locked Consumed Score",
        loc="left",
        fontsize=16,
        fontweight="bold",
    )
    axis.set_ylabel("Equity from 100 USDT · log scale")
    axis.set_xlabel("2026 UTC · every valid flat state immediately re-enters")
    axis.grid(True, which="both", color="#CBD5E1", alpha=0.55)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="best", frameon=False, fontsize=9)
    axis.text(
        0.5,
        0.50,
        "FORCED HISTORICAL DIAGNOSTIC · NOT TRADING AUTHORITY · NO_TRADE",
        transform=axis.transAxes,
        ha="center",
        va="center",
        rotation=14,
        fontsize=16,
        fontweight="bold",
        color="#DC2626",
        alpha=0.18,
    )
    figure.savefig(path, dpi=180, facecolor=figure.get_facecolor())
    plt.close(figure)


def _run_locked_score(
    config_path: Path,
    config: dict[str, Any],
    data: CampaignData,
    out: Path,
) -> dict[str, object]:
    selection_path = out / SELECTION_NAME
    if not selection_path.is_file():
        raise FileNotFoundError("locked score requires a frozen selection manifest")
    if (out / SUMMARY_NAME).exists():
        raise FileExistsError("refusing to overwrite an existing locked score")
    opened_path = out / LOCKED_SCORE_OPENED_NAME
    if opened_path.exists():
        raise FileExistsError("locked score was already opened; refusing to rerun")
    selection = _mapping(
        json.loads(selection_path.read_text(encoding="utf-8")), "selection manifest"
    )
    _verify_selection_integrity(out, config_path, selection, data)
    _write_json_exclusive(
        opened_path,
        {
            "schema_version": "overwiner-forced-entry-exit-score-opened.v1",
            "campaign_id": selection["campaign_id"],
            "selection_manifest_sha256": _sha256_file(selection_path),
            "opened_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "status": "LOCKED_SCORE_OPENED_IRREVERSIBLY",
        },
    )
    training = _mapping(config["training"], "training")
    execution = _mapping(config["execution"], "execution")
    reporting = _mapping(config["reporting"], "reporting")
    splits = _mapping(config["splits"], "splits")
    device = torch.device(str(training["device"]))
    torch.set_num_threads(int(training["torch_threads"]))
    models = _load_frozen_models(out, selection, device)
    start_open = _timestamp_index(
        data.store.timestamps, str(splits["locked_score_start"])
    )
    end_open = _timestamp_index(
        data.store.timestamps, str(splits["locked_score_end_exclusive"])
    )
    threshold = float(selection["selected_sell_probability_threshold"])
    dynamic_result, dynamic_trades = _replay_dynamic(
        data,
        models,
        start_open,
        end_open,
        threshold,
        training,
        execution,
        device,
    )
    dynamic_result.validate()
    prediction_start = start_open - 1
    entry_scores, _ = _predict_panels(
        data,
        models,
        prediction_start,
        end_open,
        int(training["batch_size"]),
        device,
    )
    entry_diagnostics = _entry_model_diagnostics(
        data,
        models,
        entry_scores,
        prediction_start=prediction_start,
        start_open=start_open,
        end_open=end_open,
    )
    exit_diagnostics = _exit_model_diagnostics(
        data,
        models,
        dynamic_result,
        execution,
        training,
        device,
    )
    learned_fixed = _fixed_trade_frame(
        data,
        start_open=start_open,
        end_open=end_open,
        selector="learned",
        entry_scores=entry_scores,
        prediction_start=prediction_start,
    )
    train_end = _timestamp_index(
        data.store.timestamps, str(splits["final_train_end_exclusive"])
    ) - 61
    constant_indices = _even_sample(0, train_end, min(120_000, train_end))
    constant_targets = build_entry_targets(
        data.prices.open_prices,
        constant_indices,
        duration_penalty_bps_per_minute=models.config.duration_penalty_bps_per_minute,
        timestamps_ns=data.store.timestamps,
    )
    mean_realized_net = constant_targets.realized_net_bps.mean(axis=0)
    constant_action = int(mean_realized_net.reshape(-1).argmax())
    constant_pair = constant_action // len(DEFAULT_TIMEOUTS)
    constant_timeout = DEFAULT_TIMEOUTS[constant_action % len(DEFAULT_TIMEOUTS)]
    constant = _fixed_trade_frame(
        data,
        start_open=start_open,
        end_open=end_open,
        selector="constant",
        constant_pair=constant_pair,
        constant_timeout=constant_timeout,
    )
    scenario_trades: dict[str, pd.DataFrame] = {
        "two_model_dynamic_exit": dynamic_trades,
        "learned_entry_fixed_timeout": learned_fixed,
        "training_constant": constant,
    }
    for timeout in DEFAULT_TIMEOUTS:
        scenario_trades[f"round_robin_{timeout}m"] = _fixed_trade_frame(
            data,
            start_open=start_open,
            end_open=end_open,
            selector="round_robin",
            constant_timeout=timeout,
        )
    for lookback in (15, 60):
        for selector in ("momentum", "reversal"):
            scenario_trades[f"{selector}_{lookback}m_hold_30m"] = _fixed_trade_frame(
                data,
                start_open=start_open,
                end_open=end_open,
                selector=selector,
                constant_timeout=30,
                lookback_minutes=lookback,
            )
    start_time = pd.to_datetime(
        int(data.store.timestamps[start_open]), unit="ns", utc=True
    )
    end_time = pd.to_datetime(
        int(data.store.timestamps[end_open]), unit="ns", utc=True
    )
    scenario_rows: list[dict[str, object]] = []
    scenario_diagnostics: dict[str, dict[str, object]] = {}
    for name, trades in scenario_trades.items():
        for cost in (21.0, 31.0, 41.0):
            metrics = _performance(
                trades,
                cost_bps=cost,
                starting_cash=float(reporting["starting_cash_usdt"]),
                start_time=start_time,
                end_time=end_time,
            )
            metrics["maximum_intratrade_drawdown_bps"] = (
                _conservative_intratrade_drawdown_bps(data, trades, cost)
            )
            scenario_rows.append(
                {
                    "scenario": name,
                    **{
                        key: value
                        for key, value in metrics.items()
                        if not isinstance(value, dict)
                    },
                }
            )
            scenario_diagnostics[f"{name}@{int(cost)}bps"] = metrics
    scenario_frame = pd.DataFrame(scenario_rows)
    paired_daily = _paired_daily_log_comparisons(scenario_diagnostics)
    primary = scenario_diagnostics["two_model_dynamic_exit@21bps"]
    baseline_rows = scenario_frame[
        (scenario_frame["cost_bps"] == 21.0)
        & (scenario_frame["scenario"] != "two_model_dynamic_exit")
    ]
    best_baseline = baseline_rows.sort_values(
        "total_log_return", ascending=False, kind="stable"
    ).iloc[0]
    total_log_return = float(cast(float, primary["total_log_return"]))
    positive_months = int(cast(int, primary["positive_months"]))
    maximum_drawdown = float(
        cast(float, primary["maximum_intratrade_drawdown_bps"])
    )
    maximum_symbol_share = float(
        cast(float, primary["maximum_symbol_exposure_share"])
    )
    stress_31 = scenario_diagnostics["two_model_dynamic_exit@31bps"]
    gates = {
        "positive_at_21bps": total_log_return > 0.0,
        "positive_at_least_four_of_six_months": positive_months >= 4,
        "maximum_drawdown_at_most_25pct": maximum_drawdown >= -2_500.0,
        "maximum_pair_exposure_at_most_35pct": maximum_symbol_share <= 0.35,
        "positive_at_31bps": float(
            cast(float, stress_31["total_log_return"])
        )
        > 0.0,
    }
    status = (
        "FORCED_HISTORICAL_DIAGNOSTIC_POSITIVE_NOT_PROMOTABLE"
        if all(gates.values())
        else "BEST_FORCED_CANDIDATE_UNPROFITABLE"
    )
    dynamic_trades.to_csv(out / TRADES_NAME, index=False)
    scenario_frame.to_csv(out / SCENARIOS_NAME, index=False)
    monthly_rows = [
        {
            "scenario_cost": key,
            "month": month,
            "log_return": value,
        }
        for key, diagnostics in scenario_diagnostics.items()
        for month, value in cast(
            dict[str, float], diagnostics["monthly_log_returns"]
        ).items()
    ]
    pd.DataFrame(monthly_rows).to_csv(out / MONTHLY_NAME, index=False)
    _plot_equity(
        out / PLOT_NAME,
        scenario_trades,
        float(reporting["starting_cash_usdt"]),
    )
    summary: dict[str, object] = {
        "schema_version": "overwiner-forced-entry-exit-result.v1",
        "campaign_id": config["campaign_id"],
        "status": status,
        "research_only": True,
        "forced_valid_action": True,
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "deployment_ready": False,
        "consumed_historical_evidence": True,
        "score_window": {
            "start": start_time.isoformat(),
            "end_exclusive": end_time.isoformat(),
        },
        "selected_model_config": selection["selected_model_config"],
        "selected_sell_probability_threshold": threshold,
        "historical_gates": gates,
        "primary": primary,
        "entry_model_diagnostics": entry_diagnostics,
        "exit_model_diagnostics": exit_diagnostics,
        "paired_daily_log_comparisons": paired_daily,
        "best_baseline_at_21bps": best_baseline.to_dict(),
        "scenario_diagnostics": scenario_diagnostics,
        "training_constant_action": {
            "pair_id": constant_pair,
            "symbol": data.store.symbols[constant_pair],
            "timeout_minutes": constant_timeout,
        },
        "forced_replay_invariants": {
            "valid_idle_minutes": dynamic_result.valid_idle_minutes,
            "maximum_concurrent_positions": dynamic_result.maximum_concurrent_positions,
            "first_entry_open_index": dynamic_result.trades[0].entry_open_index,
            "terminal_exit_open_index": dynamic_result.trades[-1].exit_open_index,
        },
        "selection_manifest_sha256": _sha256_file(selection_path),
        "locked_score_opened_sha256": _sha256_file(opened_path),
        "limitations": [
            "All history is consumed project evidence and not a pristine holdout.",
            "Forced activity removes cash only from valid offline decisions; "
            "operational failures still NO_TRADE.",
            "Candle execution omits spread, slippage, latency, impact and missed fills.",
            "The mechanical ten-pair universe still needs scholar review.",
            "No result creates paper, testnet or live order authority.",
        ],
    }
    _write_json(out / SUMMARY_NAME, summary)
    material = (
        SELECTION_NAME,
        SELECTION_SEAL_NAME,
        LOCKED_SCORE_OPENED_NAME,
        ENTRY_CHECKPOINT_NAME,
        EXIT_CHECKPOINT_NAME,
        TRIALS_NAME,
        CALIBRATION_NAME,
        SUMMARY_NAME,
        TRADES_NAME,
        SCENARIOS_NAME,
        MONTHLY_NAME,
        PLOT_NAME,
    )
    _write_json(
        out / ARTIFACT_MANIFEST_NAME,
        {name: _sha256_file(out / name) for name in material},
    )
    return summary


def main() -> int:
    args = _parser().parse_args()
    config = _load_config(args.config)
    reporting = _mapping(config["reporting"], "reporting")
    canonical_out = Path(str(reporting["output_dir"]))
    if args.smoke and (args.out is None or args.out == canonical_out):
        raise SystemExit("smoke mode requires an explicit noncanonical --out directory")
    out = args.out or canonical_out
    data = _load_campaign_data(config, args.workers)
    if args.validate_only:
        print(
            json.dumps(
                {
                    "status": "VALID_FORCED_RESEARCH_INPUTS_NO_TRAINING",
                    "operational_action": "NO_TRADE",
                    "validation": data.validation,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.smoke and args.score_locked:
        raise SystemExit("smoke mode cannot score the locked period")
    if args.score_locked:
        result = _run_locked_score(args.config, config, data, out)
    else:
        result = _run_selection(
            args.config,
            config,
            data,
            out,
            smoke=args.smoke,
        )
    display: dict[str, object] = {
        "status": result["status"],
        "campaign_id": result["campaign_id"],
        "operational_action": result["operational_action"],
        "output_dir": str(out),
        "selected_model_config": result["selected_model_config"],
        "selected_sell_probability_threshold": result[
            "selected_sell_probability_threshold"
        ],
    }
    if "primary" in result:
        display["primary"] = {
            key: value
            for key, value in _mapping(result["primary"], "primary").items()
            if not isinstance(value, dict)
        }
    print(json.dumps(display, indent=2, sort_keys=True, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
