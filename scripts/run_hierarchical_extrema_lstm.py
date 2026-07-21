#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import mean_absolute_error, roc_auc_score

from quantbot.data.public_archive import PublicArchiveLoadResult, load_spot_klines
from quantbot.ml.hierarchical_extrema_lstm import (
    EpochMetrics,
    ExtremaLSTMConfig,
    ExtremaSequenceDataset,
    ExtremaTimingLSTM,
    RobustScaler,
    TrainingConfig,
    build_causal_features,
    build_selector_feature_frame,
    exact_net_bps,
    extrema_labels_at_anchors,
    fit_pair_selector,
    fit_robust_scaler,
    predict_extrema,
    predict_pair_selector,
    schedule_daily_trade,
    train_extrema_model,
    valid_sequence_anchors,
)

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
SOURCE_FILES = (
    Path("scripts/run_hierarchical_extrema_lstm.py"),
    Path("src/quantbot/ml/hierarchical_extrema_lstm.py"),
    Path("config/hierarchical-extrema-lstm.research.yaml"),
)


class _OfflineNotFound:
    status_code = 404
    headers: dict[str, str] = {}

    def raise_for_status(self) -> None:
        return None


def _offline_not_found(*_args: object, **_kwargs: object) -> _OfflineNotFound:
    return _OfflineNotFound()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train and backtest the research-only hierarchical extrema LSTM. "
            "This command has no authenticated exchange or order path."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/hierarchical-extrema-lstm.research.yaml"),
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--torch-threads", type=int)
    return parser


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    return cast(dict[str, Any], value)


def _load_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(value, dict):
        raise ValueError("configuration must be a mapping")
    return cast(dict[str, Any], value)


def _utc(value: object, name: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError(f"{name} must have an explicit timezone")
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


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _json_default(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _validate_config(config: dict[str, Any]) -> None:
    if tuple(config.get("symbols", ())) != EXPECTED_SYMBOLS:
        raise ValueError("the frozen ten-pair universe changed")
    if config.get("mode") != "research_only_no_orders":
        raise ValueError("mode must remain research_only_no_orders")
    safety = _mapping(config.get("safety"), "safety")
    if safety.get("operational_action") != "NO_TRADE":
        raise ValueError("operational action must remain NO_TRADE")
    for key in (
        "paper_research_only",
        "no_mainnet_order_path",
        "no_authenticated_exchange_path",
        "no_broker_native_requests",
        "all_assets_require_scholar_review",
    ):
        if safety.get(key) is not True:
            raise ValueError(f"safety.{key} must remain true")
    if safety.get("trade_authorized") is not False or safety.get("deployment_ready") is not False:
        raise ValueError("trade and deployment authorization must remain false")
    selector = _mapping(config.get("selector"), "selector")
    if selector.get("cash_class") is not False:
        raise ValueError("the frozen mandatory research selector has no cash class")
    policy = _mapping(config.get("paper_policy"), "paper_policy")
    if policy.get("exactly_one_cycle_per_day") is not True:
        raise ValueError("paper policy must retain exactly one cycle per day")


def _load_symbol(
    symbol: str,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    cache_dir: Path,
) -> PublicArchiveLoadResult:
    result = load_spot_klines(
        symbol=symbol,
        interval="1m",
        start=start,
        end=end,
        cache_dir=cache_dir,
        max_retries=0,
        http_get=_offline_not_found,
    )
    expected = pd.date_range(start, end, freq="1min", inclusive="left")
    observed = pd.DatetimeIndex(result.candles["timestamp"])
    if result.missing_days or not observed.equals(expected):
        raise ValueError(f"{symbol} does not have a complete local one-minute grid")
    prices = result.candles[["open", "high", "low", "close"]]
    if not bool(
        (
            (prices["high"] >= prices[["open", "close"]].max(axis=1))
            & (prices["low"] <= prices[["open", "close"]].min(axis=1))
            & (prices > 0.0).all(axis=1)
        ).all()
    ):
        raise ValueError(f"{symbol} contains invalid OHLC bars")
    return result


def _indices_for_timestamps(
    timestamps_ns: np.ndarray, desired_ns: np.ndarray, name: str
) -> np.ndarray:
    values = np.asarray(timestamps_ns, dtype=np.int64)
    desired = np.asarray(desired_ns, dtype=np.int64)
    indices = np.searchsorted(values, desired, side="left")
    if bool(np.any(indices >= len(values))) or not np.array_equal(values[indices], desired):
        raise ValueError(f"{name} timestamps are absent from the feature grid")
    return indices.astype(np.int64, copy=False)


def _training_anchors(
    timestamps_ns: np.ndarray,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    horizon: int,
    stride: int,
) -> np.ndarray:
    lower = int(np.searchsorted(timestamps_ns, int(start.value), side="left"))
    upper = int(np.searchsorted(timestamps_ns, int(end.value), side="left"))
    stop = upper - horizon + 1
    if lower >= stop:
        raise ValueError("training interval has no complete target horizons")
    return np.arange(lower, stop, stride, dtype=np.int64)


def _model_config(
    section: dict[str, Any], *, feature_count: int, seed: int
) -> ExtremaLSTMConfig:
    return ExtremaLSTMConfig(
        feature_count=feature_count,
        lookback=int(section["lookback_bars"]),
        timing_classes=int(section["timing_classes"]),
        projection_size=int(section["projection_size"]),
        hidden_size=int(section["hidden_size"]),
        head_size=int(section["head_size"]),
        dropout=float(section["dropout"]),
        seed=seed,
    )


def _training_config(config: dict[str, Any], *, seed: int, threads: int | None) -> TrainingConfig:
    section = _mapping(config["training"], "training")
    return TrainingConfig(
        epochs=int(section["epochs"]),
        batch_size=int(section["batch_size"]),
        learning_rate=float(section["learning_rate"]),
        weight_decay=float(section["weight_decay"]),
        gradient_clip=float(section["gradient_clip"]),
        torch_threads=int(threads or section["torch_threads"]),
        class_balance=bool(section.get("class_balance", False)),
        class_weight_cap=float(section.get("class_weight_cap", 4.0)),
        seed=seed,
    )


def _checkpoint_payload(
    *,
    model: ExtremaTimingLSTM,
    scaler: RobustScaler,
    feature_names: tuple[str, ...],
    history: tuple[EpochMetrics, ...],
    symbol: str,
    timeframe: str,
    config_hash: str,
) -> dict[str, object]:
    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "model": model.metadata(),
        "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "scaler": scaler.to_dict(),
        "feature_names": list(feature_names),
        "training_history": [asdict(row) for row in history],
        "config_sha256": config_hash,
        "research_only": True,
        "operational_action": "NO_TRADE",
    }


def _candidate_rows_for_symbol(
    *,
    symbol: str,
    candles: pd.DataFrame,
    hourly_features: object,
    hourly_normalized: np.ndarray,
    hourly_model: ExtremaTimingLSTM,
    minute_features: object,
    minute_normalized: np.ndarray,
    minute_model: ExtremaTimingLSTM,
    dates: pd.DatetimeIndex,
    config: dict[str, Any],
) -> list[dict[str, object]]:
    hourly = cast(Any, hourly_features)
    minute = cast(Any, minute_features)
    day_ns = np.asarray(
        dates.to_numpy(dtype="datetime64[ns]"), dtype="datetime64[ns]"
    ).astype(np.int64, copy=False)
    hour_anchor = _indices_for_timestamps(hourly.timestamps_ns, day_ns, "daily hourly anchor")
    hour_prediction = predict_extrema(hourly_model, hourly_normalized, hour_anchor)
    hour_actual = extrema_labels_at_anchors(
        hourly.bars["high"].to_numpy(dtype=float),
        hourly.bars["low"].to_numpy(dtype=float),
        hour_anchor,
        horizon=24,
        timing_classes=24,
        ordered_high_after_low=True,
    )

    policy = _mapping(config["paper_policy"], "paper_policy")
    minute_section = _mapping(config["minute_model"], "minute_model")
    max_low = int(policy["maximum_low_anchor_hour"])
    max_high = int(policy["maximum_high_anchor_hour"])
    bucket_minutes = int(minute_section["timing_bucket_minutes"])
    midpoint = int(policy["minute_bucket_midpoint_offset"])

    low_hours = np.minimum(hour_prediction.low_class, max_low)
    low_anchor_ns = day_ns + low_hours.astype(np.int64) * 3_600_000_000_000
    low_anchor = _indices_for_timestamps(
        minute.timestamps_ns, low_anchor_ns, "minute low anchors"
    )
    minute_low_prediction = predict_extrema(minute_model, minute_normalized, low_anchor)
    minute_low_actual = extrema_labels_at_anchors(
        minute.bars["high"].to_numpy(dtype=float),
        minute.bars["low"].to_numpy(dtype=float),
        low_anchor,
        horizon=120,
        timing_classes=12,
        ordered_high_after_low=False,
    )

    preliminary = [
        schedule_daily_trade(
            predicted_low_hour=int(hour_prediction.low_class[row]),
            predicted_high_hour=int(hour_prediction.high_class[row]),
            predicted_low_minute_bucket=int(minute_low_prediction.low_class[row]),
            predicted_high_minute_bucket=0,
            bucket_minutes=bucket_minutes,
            bucket_midpoint=midpoint,
            maximum_low_anchor_hour=max_low,
            maximum_high_anchor_hour=max_high,
        )
        for row in range(len(dates))
    ]
    high_anchor_ns = day_ns + np.asarray(
        [item.high_anchor_hour for item in preliminary], dtype=np.int64
    ) * 3_600_000_000_000
    high_anchor = _indices_for_timestamps(
        minute.timestamps_ns, high_anchor_ns, "minute high anchors"
    )
    minute_high_prediction = predict_extrema(minute_model, minute_normalized, high_anchor)
    minute_high_actual = extrema_labels_at_anchors(
        minute.bars["high"].to_numpy(dtype=float),
        minute.bars["low"].to_numpy(dtype=float),
        high_anchor,
        horizon=120,
        timing_classes=12,
        ordered_high_after_low=False,
    )

    schedules = [
        schedule_daily_trade(
            predicted_low_hour=int(hour_prediction.low_class[row]),
            predicted_high_hour=int(hour_prediction.high_class[row]),
            predicted_low_minute_bucket=int(minute_low_prediction.low_class[row]),
            predicted_high_minute_bucket=int(minute_high_prediction.high_class[row]),
            bucket_minutes=bucket_minutes,
            bucket_midpoint=midpoint,
            maximum_low_anchor_hour=max_low,
            maximum_high_anchor_hour=max_high,
        )
        for row in range(len(dates))
    ]
    entry_ns = day_ns + np.asarray(
        [item.entry_minute for item in schedules], dtype=np.int64
    ) * 60_000_000_000
    exit_ns = day_ns + np.asarray(
        [item.exit_minute for item in schedules], dtype=np.int64
    ) * 60_000_000_000
    entry_index = _indices_for_timestamps(minute.timestamps_ns, entry_ns, "entries")
    exit_index = _indices_for_timestamps(minute.timestamps_ns, exit_ns, "exits")
    opens = minute.bars["open"].to_numpy(dtype=float)
    entries = opens[entry_index]
    exits = opens[exit_index]

    selector = _mapping(config["selector"], "selector")
    max_hour_error = int(selector["maximum_hour_error"])
    max_minute_error = int(selector["maximum_minute_bucket_error"])
    rows: list[dict[str, object]] = []
    for index, day in enumerate(dates):
        net = {
            cost: exact_net_bps(float(entries[index]), float(exits[index]), cost)
            for cost in (0.0, 20.0, 31.0, 51.0)
        }
        hour_high_ordered = max(
            int(hour_prediction.low_class[index]), int(hour_prediction.high_class[index])
        )
        hour_low_error = abs(
            int(hour_prediction.low_class[index]) - int(hour_actual.low_class[index])
        )
        hour_high_error = abs(hour_high_ordered - int(hour_actual.high_class[index]))
        minute_low_error = abs(
            int(minute_low_prediction.low_class[index])
            - int(minute_low_actual.low_class[index])
        )
        minute_high_error = abs(
            int(minute_high_prediction.high_class[index])
            - int(minute_high_actual.high_class[index])
        )
        good = (
            net[31.0] > 0.0
            and hour_low_error <= max_hour_error
            and hour_high_error <= max_hour_error
            and minute_low_error <= max_minute_error
            and minute_high_error <= max_minute_error
        )
        schedule = schedules[index]
        rows.append(
            {
                "date": day.isoformat(),
                "symbol": symbol,
                "entry_time": pd.Timestamp(entry_ns[index], tz="UTC").isoformat(),
                "exit_time": pd.Timestamp(exit_ns[index], tz="UTC").isoformat(),
                "entry_price": float(entries[index]),
                "exit_price": float(exits[index]),
                "holding_minutes": int(schedule.exit_minute - schedule.entry_minute),
                "net_bps_0": net[0.0],
                "net_bps_20": net[20.0],
                "net_bps_31": net[31.0],
                "net_bps_51": net[51.0],
                "win_31": int(net[31.0] > 0.0),
                "good_outcome": int(good),
                "hour_pred_low": int(hour_prediction.low_class[index]),
                "hour_pred_high": int(hour_prediction.high_class[index]),
                "hour_pred_high_ordered": hour_high_ordered,
                "hour_actual_low": int(hour_actual.low_class[index]),
                "hour_actual_high_ordered": int(hour_actual.high_class[index]),
                "hour_low_abs_error": hour_low_error,
                "hour_high_abs_error": hour_high_error,
                "hour_low_confidence": float(hour_prediction.low_confidence[index]),
                "hour_high_confidence": float(hour_prediction.high_confidence[index]),
                "hour_low_margin": float(hour_prediction.low_margin[index]),
                "hour_high_margin": float(hour_prediction.high_margin[index]),
                "hour_low_entropy": float(hour_prediction.low_entropy[index]),
                "hour_high_entropy": float(hour_prediction.high_entropy[index]),
                "hour_predicted_range_bps": float(
                    hour_prediction.predicted_range_bps[index]
                ),
                "hour_actual_range_bps": float(hour_actual.range_bps[index]),
                "hour_predicted_gap": int(
                    hour_high_ordered - int(hour_prediction.low_class[index])
                ),
                "hour_low_cap_flag": int(schedule.low_hour_was_capped),
                "hour_high_cap_flag": int(schedule.high_hour_was_capped),
                "minute_low_anchor_hour": int(schedule.low_anchor_hour),
                "minute_high_anchor_hour": int(schedule.high_anchor_hour),
                "minute_pred_low_bucket": int(minute_low_prediction.low_class[index]),
                "minute_actual_low_bucket": int(minute_low_actual.low_class[index]),
                "minute_low_bucket_abs_error": minute_low_error,
                "minute_low_confidence": float(
                    minute_low_prediction.low_confidence[index]
                ),
                "minute_low_entropy": float(minute_low_prediction.low_entropy[index]),
                "minute_pred_high_bucket": int(
                    minute_high_prediction.high_class[index]
                ),
                "minute_actual_high_bucket": int(minute_high_actual.high_class[index]),
                "minute_high_bucket_abs_error": minute_high_error,
                "minute_high_confidence": float(
                    minute_high_prediction.high_confidence[index]
                ),
                "minute_high_entropy": float(
                    minute_high_prediction.high_entropy[index]
                ),
                "minute_low_predicted_range_bps": float(
                    minute_low_prediction.predicted_range_bps[index]
                ),
                "minute_high_predicted_range_bps": float(
                    minute_high_prediction.predicted_range_bps[index]
                ),
            }
        )
    return rows


def _fit_pair_pipeline(
    *,
    symbol: str,
    pair_index: int,
    load: PublicArchiveLoadResult,
    dates: pd.DatetimeIndex,
    config: dict[str, Any],
    config_hash: str,
    checkpoints_dir: Path,
    threads: int | None,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, str]]:
    split = _mapping(config["splits"], "splits")
    training = _mapping(config["training"], "training")
    fit_start = _utc(split["base_fit_start"], "splits.base_fit_start")
    fit_end = _utc(split["base_fit_end_exclusive"], "splits.base_fit_end_exclusive")
    scaler_clip = float(training["scaler_clip"])
    base_seed = int(training["seed"]) + pair_index * 10
    history_rows: list[dict[str, object]] = []
    checkpoint_hashes: dict[str, str] = {}

    print(f"{symbol}: building 1h features", flush=True)
    hourly = build_causal_features(load.candles, "1h")
    hourly_fit_mask = hourly.timestamps_ns < int(fit_end.value)
    hourly_scaler = fit_robust_scaler(hourly.values, hourly_fit_mask, clip=scaler_clip)
    hourly_normalized = hourly_scaler.transform(hourly.values)
    hourly_section = _mapping(config["hourly_model"], "hourly_model")
    hourly_horizon = int(hourly_section["horizon_bars"])
    hourly_candidates = _training_anchors(
        hourly.timestamps_ns,
        start=fit_start,
        end=fit_end,
        horizon=hourly_horizon,
        stride=1,
    )
    hourly_config = _model_config(
        hourly_section, feature_count=len(hourly.names), seed=base_seed + 1
    )
    hourly_anchors = valid_sequence_anchors(
        hourly_normalized, hourly_candidates, lookback=hourly_config.lookback
    )
    hourly_labels = extrema_labels_at_anchors(
        hourly.bars["high"].to_numpy(dtype=float),
        hourly.bars["low"].to_numpy(dtype=float),
        hourly_anchors,
        horizon=hourly_horizon,
        timing_classes=hourly_config.timing_classes,
        ordered_high_after_low=True,
    )
    hourly_dataset = ExtremaSequenceDataset(
        hourly_normalized,
        hourly_anchors,
        lookback=hourly_config.lookback,
        labels=hourly_labels,
    )
    hourly_model = ExtremaTimingLSTM(hourly_config)
    print(f"{symbol}: training 1h LSTM on {len(hourly_dataset):,} anchors", flush=True)
    hourly_history = train_extrema_model(
        hourly_model,
        hourly_dataset,
        _training_config(config, seed=base_seed + 1, threads=threads),
    )
    for item in hourly_history:
        history_rows.append({"symbol": symbol, "timeframe": "1h", **asdict(item)})
        print(
            f"{symbol} 1h epoch {item.epoch}: loss={item.total_loss:.5f}", flush=True
        )
    hourly_path = checkpoints_dir / f"{symbol}-1h.pt"
    torch.save(
        _checkpoint_payload(
            model=hourly_model,
            scaler=hourly_scaler,
            feature_names=hourly.names,
            history=hourly_history,
            symbol=symbol,
            timeframe="1h",
            config_hash=config_hash,
        ),
        hourly_path,
    )
    checkpoint_hashes[hourly_path.name] = _sha256_file(hourly_path)

    print(f"{symbol}: building 1m features", flush=True)
    minute = build_causal_features(load.candles, "1m")
    minute_fit_mask = minute.timestamps_ns < int(fit_end.value)
    minute_scaler = fit_robust_scaler(minute.values, minute_fit_mask, clip=scaler_clip)
    minute_normalized = minute_scaler.transform(minute.values)
    minute_section = _mapping(config["minute_model"], "minute_model")
    minute_horizon = int(minute_section["horizon_bars"])
    minute_candidates = _training_anchors(
        minute.timestamps_ns,
        start=fit_start,
        end=fit_end,
        horizon=minute_horizon,
        stride=int(minute_section["training_anchor_stride_minutes"]),
    )
    minute_config = _model_config(
        minute_section, feature_count=len(minute.names), seed=base_seed + 2
    )
    minute_anchors = valid_sequence_anchors(
        minute_normalized, minute_candidates, lookback=minute_config.lookback
    )
    minute_labels = extrema_labels_at_anchors(
        minute.bars["high"].to_numpy(dtype=float),
        minute.bars["low"].to_numpy(dtype=float),
        minute_anchors,
        horizon=minute_horizon,
        timing_classes=minute_config.timing_classes,
        ordered_high_after_low=False,
    )
    minute_dataset = ExtremaSequenceDataset(
        minute_normalized,
        minute_anchors,
        lookback=minute_config.lookback,
        labels=minute_labels,
    )
    minute_model = ExtremaTimingLSTM(minute_config)
    print(f"{symbol}: training 1m LSTM on {len(minute_dataset):,} anchors", flush=True)
    minute_history = train_extrema_model(
        minute_model,
        minute_dataset,
        _training_config(config, seed=base_seed + 2, threads=threads),
    )
    for item in minute_history:
        history_rows.append({"symbol": symbol, "timeframe": "1m", **asdict(item)})
        print(
            f"{symbol} 1m epoch {item.epoch}: loss={item.total_loss:.5f}", flush=True
        )
    minute_path = checkpoints_dir / f"{symbol}-1m.pt"
    torch.save(
        _checkpoint_payload(
            model=minute_model,
            scaler=minute_scaler,
            feature_names=minute.names,
            history=minute_history,
            symbol=symbol,
            timeframe="1m",
            config_hash=config_hash,
        ),
        minute_path,
    )
    checkpoint_hashes[minute_path.name] = _sha256_file(minute_path)

    print(f"{symbol}: generating January-June staged predictions", flush=True)
    candidates = _candidate_rows_for_symbol(
        symbol=symbol,
        candles=load.candles,
        hourly_features=hourly,
        hourly_normalized=hourly_normalized,
        hourly_model=hourly_model,
        minute_features=minute,
        minute_normalized=minute_normalized,
        minute_model=minute_model,
        dates=dates,
        config=config,
    )
    return candidates, history_rows, checkpoint_hashes


def _predictive_metrics(
    candidates: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> dict[str, object]:
    dates = pd.to_datetime(candidates["date"], utc=True)
    frame = candidates[(dates >= start) & (dates < end)]
    predicted = frame["hour_predicted_range_bps"].to_numpy(dtype=float)
    actual = frame["hour_actual_range_bps"].to_numpy(dtype=float)
    correlation = float(np.corrcoef(predicted, actual)[0, 1]) if len(frame) > 1 else math.nan
    return {
        "candidate_rows": int(len(frame)),
        "hour_low_mae_hours": float(frame["hour_low_abs_error"].mean()),
        "hour_high_mae_hours": float(frame["hour_high_abs_error"].mean()),
        "hour_low_exact_accuracy": float((frame["hour_low_abs_error"] == 0).mean()),
        "hour_high_exact_accuracy": float((frame["hour_high_abs_error"] == 0).mean()),
        "minute_low_mae_buckets": float(frame["minute_low_bucket_abs_error"].mean()),
        "minute_high_mae_buckets": float(frame["minute_high_bucket_abs_error"].mean()),
        "minute_low_exact_accuracy": float(
            (frame["minute_low_bucket_abs_error"] == 0).mean()
        ),
        "minute_high_exact_accuracy": float(
            (frame["minute_high_bucket_abs_error"] == 0).mean()
        ),
        "hour_range_mae_bps": float(mean_absolute_error(actual, predicted)),
        "hour_range_correlation": correlation,
        "all_pair_mean_gross_bps": float(frame["net_bps_0"].mean()),
        "all_pair_mean_net31_bps": float(frame["net_bps_31"].mean()),
        "all_pair_win_rate_31": float(frame["win_31"].mean()),
        "good_outcome_rate": float(frame["good_outcome"].mean()),
    }


def _selected_indices(
    candidates: pd.DataFrame, policy: str, symbol_order: dict[str, int]
) -> np.ndarray:
    frame = candidates.copy()
    frame["symbol_order"] = frame["symbol"].map(symbol_order)
    frame = frame.sort_values(["date", "symbol_order"])
    if policy == "learned_selector":
        return np.asarray(
            frame.groupby("date", sort=True)["selector_score"].idxmax().to_numpy(),
            dtype=np.int64,
        )
    if policy == "highest_hourly_range":
        return np.asarray(
            frame.groupby("date", sort=True)["hour_predicted_range_bps"]
            .idxmax()
            .to_numpy(),
            dtype=np.int64,
        )
    if policy == "highest_hourly_confidence":
        quality = 0.5 * (
            frame["hour_low_confidence"].astype(float)
            + frame["hour_high_confidence"].astype(float)
        )
        frame = frame.assign(_quality=quality)
        return np.asarray(
            frame.groupby("date", sort=True)["_quality"].idxmax().to_numpy(),
            dtype=np.int64,
        )
    if policy == "always_btc":
        return np.asarray(
            frame[frame["symbol"] == "BTCUSDT"].index.to_numpy(), dtype=np.int64
        )
    if policy == "stable_rotation":
        output: list[int] = []
        for day_number, (_, group) in enumerate(frame.groupby("date", sort=True)):
            symbol = EXPECTED_SYMBOLS[day_number % len(EXPECTED_SYMBOLS)]
            output.append(int(group[group["symbol"] == symbol].index[0]))
        return np.asarray(output, dtype=np.int64)
    if policy == "hindsight_best_pair":
        return np.asarray(
            frame.groupby("date", sort=True)["net_bps_31"].idxmax().to_numpy(),
            dtype=np.int64,
        )
    raise ValueError(f"unknown policy {policy}")


def _policy_metrics(
    selected: pd.DataFrame, *, policy: str, cost: float
) -> dict[str, object]:
    column = f"net_bps_{int(cost)}"
    returns = selected[column].to_numpy(dtype=float)
    factors = 1.0 + returns / 10_000.0
    equity = 100.0 * np.cumprod(factors)
    running_peak = np.maximum.accumulate(np.concatenate(([100.0], equity)))
    full_equity = np.concatenate(([100.0], equity))
    drawdown = 1.0 - full_equity / running_peak
    counts = selected["symbol"].value_counts()
    return {
        "policy": policy,
        "future_aware": policy == "hindsight_best_pair",
        "round_trip_cost_bps": cost,
        "trades": int(len(selected)),
        "active_days": int(selected["date"].nunique()),
        "wins": int(np.sum(returns > 0.0)),
        "losses": int(np.sum(returns <= 0.0)),
        "mean_trade_bps": float(np.mean(returns)),
        "sum_net_bps": float(np.sum(returns)),
        "compounded_return_bps": float((np.prod(factors) - 1.0) * 10_000.0),
        "final_equity_usdt": float(equity[-1]),
        "maximum_drawdown_bps": float(np.max(drawdown) * 10_000.0),
        "maximum_pair_share": float(counts.max() / len(selected)),
        "mean_holding_minutes": float(selected["holding_minutes"].mean()),
        "pair_counts": {str(key): int(value) for key, value in counts.items()},
    }


def _selector_metrics(frame: pd.DataFrame, mask: np.ndarray) -> dict[str, object]:
    subset = frame[mask]
    actual = subset["net_bps_31"].to_numpy(dtype=float)
    predicted = subset["selector_predicted_net_bps"].to_numpy(dtype=float)
    good = subset["good_outcome"].to_numpy(dtype=int)
    probability = subset["selector_good_probability"].to_numpy(dtype=float)
    return {
        "rows": int(len(subset)),
        "net_mae_bps": float(mean_absolute_error(actual, predicted)),
        "net_correlation": float(np.corrcoef(actual, predicted)[0, 1]),
        "good_brier": float(np.mean((probability - good) ** 2)),
        "good_auc": float(roc_auc_score(good, probability)) if len(np.unique(good)) == 2 else None,
    }


def _run(args: argparse.Namespace) -> int:
    config_path = args.config.resolve()
    config = _load_config(config_path)
    _validate_config(config)
    config_hash = _sha256_file(config_path)
    data = _mapping(config["data"], "data")
    split = _mapping(config["splits"], "splits")
    results = _mapping(config["results"], "results")
    load_start = _utc(data["load_start"], "data.load_start")
    load_end = _utc(data["load_end_exclusive"], "data.load_end_exclusive")
    selector_start = _utc(split["selector_start"], "splits.selector_start")
    selector_end = _utc(split["selector_end_exclusive"], "splits.selector_end_exclusive")
    validation_start = _utc(split["validation_start"], "splits.validation_start")
    validation_end = _utc(split["validation_end_exclusive"], "splits.validation_end_exclusive")
    dates = pd.date_range(selector_start, validation_end, freq="1D", inclusive="left")

    configured_out = Path(str(results["output_dir"]))
    out = (args.out or configured_out).resolve()
    if out.exists():
        raise FileExistsError(f"refusing to overwrite result directory: {out}")
    out.mkdir(parents=True)
    checkpoints_dir = out / "checkpoints"
    checkpoints_dir.mkdir()
    shutil.copy2(config_path, out / "config.yaml")

    all_candidates: list[dict[str, object]] = []
    all_history: list[dict[str, object]] = []
    all_checkpoint_hashes: dict[str, str] = {}
    source_manifest: dict[str, list[dict[str, object]]] = {}
    cache_dir = Path(str(data["cache_dir"]))
    for pair_index, symbol in enumerate(EXPECTED_SYMBOLS):
        print(f"loading {symbol} local archives", flush=True)
        load = _load_symbol(
            symbol, start=load_start, end=load_end, cache_dir=cache_dir
        )
        source_manifest[symbol] = [asdict(item) for item in load.source_files]
        candidates, history, checkpoint_hashes = _fit_pair_pipeline(
            symbol=symbol,
            pair_index=pair_index,
            load=load,
            dates=dates,
            config=config,
            config_hash=config_hash,
            checkpoints_dir=checkpoints_dir,
            threads=args.torch_threads,
        )
        all_candidates.extend(candidates)
        all_history.extend(history)
        all_checkpoint_hashes.update(checkpoint_hashes)

    candidates = pd.DataFrame(all_candidates)
    symbol_order = {symbol: index for index, symbol in enumerate(EXPECTED_SYMBOLS)}
    candidates["symbol_order"] = candidates["symbol"].map(symbol_order)
    candidates["date"] = pd.to_datetime(candidates["date"], utc=True)
    candidates = candidates.sort_values(["date", "symbol_order"]).reset_index(drop=True)
    selector_config = _mapping(config["selector"], "selector")
    selector_features, selector_feature_names = build_selector_feature_frame(
        candidates,
        EXPECTED_SYMBOLS,
        include_calendar_features=bool(
            selector_config.get("include_calendar_features", True)
        ),
    )
    calibration_mask = (
        (candidates["date"] >= selector_start) & (candidates["date"] < selector_end)
    ).to_numpy()
    validation_mask = (
        (candidates["date"] >= validation_start)
        & (candidates["date"] < validation_end)
    ).to_numpy()
    print(
        f"training pair selector on {int(calibration_mask.sum()):,} out-of-sample candidate rows",
        flush=True,
    )
    regressor, classifier = fit_pair_selector(
        selector_features[calibration_mask],
        candidates.loc[calibration_mask, "net_bps_31"].to_numpy(dtype=float),
        candidates.loc[calibration_mask, "good_outcome"].to_numpy(dtype=int),
        trees=int(selector_config["trees"]),
        minimum_leaf_rows=int(selector_config["minimum_leaf_rows"]),
        maximum_features=float(selector_config["maximum_features"]),
        random_state=int(selector_config["random_state"]),
    )
    selector_prediction = predict_pair_selector(
        regressor,
        classifier,
        selector_features,
        uncertainty_penalty=float(selector_config["uncertainty_penalty"]),
        good_probability_weight_bps=float(
            selector_config["good_probability_weight_bps"]
        ),
    )
    candidates["selector_predicted_net_bps"] = selector_prediction.predicted_net_bps
    candidates["selector_prediction_dispersion_bps"] = (
        selector_prediction.prediction_dispersion_bps
    )
    candidates["selector_good_probability"] = selector_prediction.good_probability
    candidates["selector_score"] = selector_prediction.score
    joblib.dump(
        {
            "regressor": regressor,
            "classifier": classifier,
            "feature_names": selector_feature_names,
            "config_sha256": config_hash,
            "operational_action": "NO_TRADE",
        },
        out / "pair-selector.joblib",
    )

    candidates_for_csv = candidates.copy()
    candidates_for_csv["date"] = candidates_for_csv["date"].map(
        lambda value: value.isoformat()
    )
    candidates_for_csv.to_csv(out / "candidate-predictions.csv", index=False)
    pd.DataFrame(all_history).to_csv(out / "training-history.csv", index=False)
    _write_json(out / "data-sources.json", source_manifest)

    importance = pd.DataFrame(
        {
            "feature": selector_feature_names,
            "net_regressor_importance": regressor.feature_importances_,
            "good_classifier_importance": classifier.feature_importances_,
        }
    )
    importance["mean_importance"] = 0.5 * (
        importance["net_regressor_importance"]
        + importance["good_classifier_importance"]
    )
    importance = importance.sort_values("mean_importance", ascending=False)
    importance.to_csv(out / "selector-feature-importance.csv", index=False)

    validation = candidates[validation_mask].copy()
    calibration = candidates[calibration_mask].copy()
    policy_names = (
        "learned_selector",
        "highest_hourly_range",
        "highest_hourly_confidence",
        "always_btc",
        "stable_rotation",
        "hindsight_best_pair",
    )
    costs = tuple(float(value) for value in _mapping(config["costs"], "costs")["round_trip_bps"])
    policy_rows: list[dict[str, object]] = []
    primary_validation_trades: pd.DataFrame | None = None
    primary_calibration_trades: pd.DataFrame | None = None
    for period_name, period_frame in (
        ("selector_calibration", calibration),
        ("three_month_validation", validation),
    ):
        for policy_name in policy_names:
            selected = period_frame.loc[
                _selected_indices(period_frame, policy_name, symbol_order)
            ].sort_values("date")
            if policy_name == "learned_selector" and period_name == "three_month_validation":
                primary_validation_trades = selected.copy()
            if policy_name == "learned_selector" and period_name == "selector_calibration":
                primary_calibration_trades = selected.copy()
            for cost in costs:
                policy_rows.append(
                    {
                        "period": period_name,
                        **_policy_metrics(selected, policy=policy_name, cost=cost),
                    }
                )
    policy_frame = pd.DataFrame(policy_rows)
    policy_frame.to_csv(out / "policy-comparison.csv", index=False)
    if primary_validation_trades is None or primary_calibration_trades is None:
        raise RuntimeError("learned selector trades were not generated")
    for frame, filename in (
        (primary_calibration_trades, "selector-calibration-trades.csv"),
        (primary_validation_trades, "validation-trades.csv"),
    ):
        copy = frame.copy()
        copy["date"] = copy["date"].map(lambda value: value.isoformat())
        copy.to_csv(out / filename, index=False)

    primary = policy_frame[
        (policy_frame["period"] == "three_month_validation")
        & (policy_frame["policy"] == "learned_selector")
    ].sort_values("round_trip_cost_bps")
    summary = {
        "status": "COMPLETED_RESEARCH_ONLY_NO_TRADE",
        "campaign_id": config["campaign_id"],
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "research_only": True,
        "consumed_validation_evidence": True,
        "config_sha256": config_hash,
        "source_code_sha256": {
            str(path): _sha256_file(path) for path in SOURCE_FILES
        },
        "archive_manifest_sha256": _json_hash(source_manifest),
        "archive_file_count": int(
            sum(len(entries) for entries in source_manifest.values())
        ),
        "checkpoint_sha256": all_checkpoint_hashes,
        "chronology": {
            "base_fit_start": split["base_fit_start"],
            "base_fit_end_exclusive": split["base_fit_end_exclusive"],
            "selector_start": split["selector_start"],
            "selector_end_exclusive": split["selector_end_exclusive"],
            "validation_start": split["validation_start"],
            "validation_end_exclusive": split["validation_end_exclusive"],
        },
        "models": {
            "pair_specific_hourly_lstms": len(EXPECTED_SYMBOLS),
            "pair_specific_minute_lstms": len(EXPECTED_SYMBOLS),
            "selector_feature_count": len(selector_feature_names),
            "selector_feature_schema_sha256": _json_hash(selector_feature_names),
            "selector_forbids_current_day_minute_outputs": True,
            "selector_cash_class": False,
        },
        "predictive_metrics": {
            "selector_calibration": _predictive_metrics(
                candidates, selector_start, selector_end
            ),
            "three_month_validation": _predictive_metrics(
                candidates, validation_start, validation_end
            ),
        },
        "selector_model_metrics": {
            "calibration_in_sample": _selector_metrics(candidates, calibration_mask),
            "validation_out_of_sample": _selector_metrics(candidates, validation_mask),
        },
        "primary_three_month_validation": primary.to_dict(orient="records"),
        "policy_comparison": policy_frame.to_dict(orient="records"),
        "top_selector_features": importance.head(15).to_dict(orient="records"),
        "limitations": config.get("limitations", []),
    }
    _write_json(out / "summary.json", summary)
    artifact_hashes = {
        str(path.relative_to(out)): _sha256_file(path)
        for path in sorted(out.rglob("*"))
        if path.is_file() and path.name != "artifact-hashes.json"
    }
    _write_json(out / "artifact-hashes.json", artifact_hashes)
    print(primary.to_string(index=False), flush=True)
    print(f"wrote {out}", flush=True)
    return 0


def main() -> int:
    return _run(_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
