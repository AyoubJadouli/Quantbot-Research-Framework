#!/usr/bin/env python3
"""Train the research-only after-minimum buy and duration/stop sell policy.

This script is deliberately an offline, fail-closed experiment.  It imports the
immutable Plan 0058 panel loader, creates no broker object, and never exposes an
order-submission path.  Centered minima and future opens are labels only.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "quantbot-matplotlib"),
)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402

from quantbot.ml.overwiner import TrainOnlyRobustScaler  # noqa: E402
from quantbot.ml.overwiner_after_min_policy import (  # noqa: E402
    AfterMinBuyModelConfig,
    AfterMinBuySnapshotModel,
    AfterMinBuyTargets,
    SellSurfaceModel,
    SellSurfaceModelConfig,
    build_after_min_buy_targets,
    build_duration_stop_surface,
    buy_multitask_loss,
    default_duration_stop_actions,
    initial_class_balanced_weights,
    simulate_duration_stop_action,
    surface_loss,
    update_hard_negative_weights,
)
from quantbot.ml.overwiner_buy_refiner import wilson_lower_bound  # noqa: E402
from scripts import train_overwiner_forced_entry_exit as base  # noqa: E402

DEFAULT_CONFIG = Path("config/overwiner-after-min-buy-sell.research.yaml")
FROZEN_SYMBOLS = base.FROZEN_SYMBOLS
SUMMARY_NAME = "summary.json"
BUY_ROUNDS_NAME = "buy-rounds.csv"
THRESHOLD_FRONTIER_NAME = "threshold-frontier.csv"
SELL_SELECTION_NAME = "sell-model-selection.csv"
EPISODES_NAME = "frozen-oof-buy-episodes.csv"
SCENARIOS_NAME = "scenario-summary.csv"
SELECTION_NAME = "selection-manifest.json"
SELECTION_SEAL_NAME = "selection-seal.json"
CONSUMED_OPENED_NAME = "consumed-score-opened.json"
BUY_CHECKPOINT_NAME = "final-buy-model.pt"
SELL_CHECKPOINT_NAME = "final-sell-model.pt"
NOVEMBER_CONSTANT_NAME = "november-validation-constant-trades.csv"
NOVEMBER_METRICS_NAME = "november-validation-metrics.json"
ARTIFACT_MANIFEST_NAME = "artifact-manifest.json"
TRADE_NAMES = {
    "nov_2025": "november-validation-trades.csv",
    "dec_2025": "december-final-trades.csv",
    "consumed_2026h1": "consumed-2026h1-trades.csv",
}


@dataclass(frozen=True)
class PlattCalibrator:
    coefficient: float
    intercept: float

    def predict(self, logits: np.ndarray) -> np.ndarray:
        values = np.asarray(logits, dtype=np.float64)
        z = np.clip(self.coefficient * values + self.intercept, -60.0, 60.0)
        return np.asarray(1.0 / (1.0 + np.exp(-z)), dtype=np.float32)


@dataclass(frozen=True)
class BuyFit:
    model: AfterMinBuySnapshotModel
    feature_scaler: TrainOnlyRobustScaler
    ohlcv_scaler: TrainOnlyRobustScaler
    epoch_metrics: tuple[dict[str, float], ...]
    round_number: int


@dataclass(frozen=True)
class FrozenBuyPolicy:
    fit: BuyFit
    calibrator: PlattCalibrator
    threshold: float


@dataclass(frozen=True)
class EpisodeSet:
    frame: pd.DataFrame
    contexts: np.ndarray
    surfaces: np.ndarray
    reservation_minutes: int = 61

    def validate(self, input_size: int, actions: int) -> None:
        rows = len(self.frame)
        if self.contexts.shape != (rows, input_size):
            raise ValueError("sell contexts do not align with frozen episodes")
        if self.surfaces.shape != (rows, actions):
            raise ValueError("sell surfaces do not align with frozen episodes")
        if rows and not bool(np.isfinite(self.contexts).all()):
            raise ValueError("sell contexts contain non-finite values")
        if rows and not bool(np.isfinite(self.surfaces).all()):
            raise ValueError("sell surfaces contain non-finite values")
        if rows > 1:
            decisions = self.frame["decision_index"].to_numpy(dtype=np.int64)
            minimum_gap = max(1, self.reservation_minutes)
            if not bool(np.all(np.diff(decisions) >= minimum_gap)):
                raise ValueError("frozen buy episode decisions violate their reservation")


@dataclass(frozen=True)
class SellFeatureScaler:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> SellFeatureScaler:
        matrix = np.asarray(values, dtype=np.float64)
        if matrix.ndim != 2 or len(matrix) < 1:
            raise ValueError("sell feature scaler requires a non-empty matrix")
        mean = matrix.mean(axis=0)
        scale = matrix.std(axis=0)
        scale = np.where(scale > 1e-6, scale, 1.0)
        return cls(mean=mean.astype(np.float32), scale=scale.astype(np.float32))

    def transform(self, values: np.ndarray) -> np.ndarray:
        result = (np.asarray(values, dtype=np.float32) - self.mean) / self.scale
        return cast(np.ndarray, np.clip(result, -12.0, 12.0).astype(np.float32))

    def to_dict(self) -> dict[str, object]:
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist()}


@dataclass(frozen=True)
class SellCandidate:
    name: str
    kind: str
    model: object
    scaler: SellFeatureScaler
    epoch_metrics: tuple[dict[str, float], ...]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train the hindsight-labelled after-minimum buy and frozen "
            "duration/stop sell research campaign. No order path is created."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--validate-only", action="store_true")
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


def _require_exact(actual: object, expected: object, name: str) -> None:
    if actual != expected:
        raise ValueError(f"frozen {name} contract changed")


def _load_config(path: Path) -> dict[str, Any]:
    config = _mapping(yaml.safe_load(path.read_text(encoding="utf-8")), "config")
    expected_top = {
        "mode",
        "campaign_id",
        "data",
        "target",
        "buy_model",
        "sell_policy",
        "splits",
        "sampling",
        "training",
        "reporting",
        "safety",
    }
    if set(config) != expected_top:
        raise ValueError("after-min top-level configuration contract changed")
    _require_exact(config["mode"], "research_only_no_orders", "mode")
    _require_exact(
        config["campaign_id"],
        "overwiner_after_min_buy_sell_posthoc_20260705_v1",
        "campaign identity",
    )
    _require_exact(
        _mapping(config["data"], "data"),
        {
            "inherited_config": "config/overwiner-forced-entry-exit.research.yaml",
            "interval": "1m",
            "symbols": list(FROZEN_SYMBOLS),
        },
        "one-minute ten-pair data",
    )
    _require_exact(
        _mapping(config["target"], "target"),
        {
            "centered_low_radius_minutes": 60,
            "exit_horizon_minutes": 60,
            "minimum_hold_minutes": 1,
            "minimum_gross_gain_bps": 40.0,
            "centered_low_tie_rule": "earliest_exact_minimum",
            "after_min_offsets_inclusive": [-60, 0],
            "entry_fill": "next_open",
            "exit_observation": "future_next_opens",
            "purge_decisions": 61,
        },
        "centered-minimum target",
    )
    _require_exact(
        _mapping(config["buy_model"], "buy model"),
        {
            "market_input_count": 49,
            "pair_hidden": 32,
            "pair_embedding": 8,
            "context_hidden": 48,
            "dropout": 0.10,
            "learning_rate": 0.0007,
            "weight_decay": 0.0001,
            "gradient_clip": 1.0,
            "batch_size": 512,
            "epochs_per_round": 2,
            "maximum_rounds": 5,
            "mining_probability_threshold": 0.50,
            "hard_negative_multiplier": 2.0,
            "maximum_hard_negative_multiplier": 16.0,
            "acceptance_thresholds": [
                0.50,
                0.55,
                0.60,
                0.65,
                0.70,
                0.75,
                0.80,
                0.85,
                0.90,
                0.95,
                0.975,
                0.99,
            ],
            "minimum_accepted": 30,
            "minimum_active_days": 15,
            "minimum_symbols": 2,
        },
        "bounded two-epoch buy model",
    )
    _require_exact(
        _mapping(config["sell_policy"], "sell policy"),
        {
            "hold_minutes": [5, 10, 15, 30, 45, 60],
            "stop_bps": [None, 30.0, 60.0, 90.0, 120.0],
            "round_trip_cost_bps": 21.0,
            "stress_cost_bps": [31.0, 41.0],
            "hidden_candidates": [
                {"name": "ridge", "hidden": []},
                {"name": "mlp_64_32", "hidden": [64, 32], "dropout": 0.0},
                {
                    "name": "mlp_96_48_dropout",
                    "hidden": [96, 48],
                    "dropout": 0.10,
                },
            ],
            "learning_rate": 0.0005,
            "weight_decay": 0.0001,
            "gradient_clip": 1.0,
            "batch_size": 256,
            "epochs": 2,
            "minimum_fit_episodes": 500,
            "minimum_validation_episodes": 30,
        },
        "thirty-action sell policy",
    )
    expected_folds = [
        {
            "name": "jul_2025",
            "buy_fit_start": "2025-04-01T00:00:00Z",
            "buy_fit_end_exclusive": "2025-06-01T00:00:00Z",
            "calibration_start": "2025-06-01T00:00:00Z",
            "calibration_end_exclusive": "2025-07-01T00:00:00Z",
            "episode_start": "2025-07-01T00:00:00Z",
            "episode_end_exclusive": "2025-08-01T00:00:00Z",
        },
        {
            "name": "sep_2025",
            "buy_fit_start": "2025-04-01T00:00:00Z",
            "buy_fit_end_exclusive": "2025-08-01T00:00:00Z",
            "calibration_start": "2025-08-01T00:00:00Z",
            "calibration_end_exclusive": "2025-09-01T00:00:00Z",
            "episode_start": "2025-09-01T00:00:00Z",
            "episode_end_exclusive": "2025-10-01T00:00:00Z",
        },
        {
            "name": "nov_2025",
            "buy_fit_start": "2025-04-01T00:00:00Z",
            "buy_fit_end_exclusive": "2025-10-01T00:00:00Z",
            "calibration_start": "2025-10-01T00:00:00Z",
            "calibration_end_exclusive": "2025-11-01T00:00:00Z",
            "episode_start": "2025-11-01T00:00:00Z",
            "episode_end_exclusive": "2025-12-01T00:00:00Z",
        },
    ]
    _require_exact(
        _mapping(config["splits"], "splits"),
        {
            "folds": expected_folds,
            "calibration_fit_days": [1, 14],
            "calibration_embargo_day": 15,
            "calibration_threshold_days": [16, 31],
            "final_buy_fit_end_exclusive": "2025-12-01T00:00:00Z",
            "final_calibration_start": "2025-12-01T00:00:00Z",
            "final_calibration_fit_end_exclusive": "2025-12-15T00:00:00Z",
            "final_calibration_platt_days": [1, 7],
            "final_calibration_internal_embargo_day": 8,
            "final_calibration_threshold_days": [9, 14],
            "final_embargo_start": "2025-12-15T00:00:00Z",
            "final_joint_start": "2025-12-16T00:00:00Z",
            "final_joint_terminal_decision": "2025-12-31T22:58:00Z",
            "consumed_score_start": "2026-01-01T00:00:00Z",
            "consumed_score_terminal_decision": "2026-06-30T22:58:00Z",
        },
        "purged temporal splits",
    )
    _require_exact(
        _mapping(config["sampling"], "sampling"),
        {
            "maximum_buy_fit_rows_per_fold": 120_000,
            "maximum_sell_fit_episodes": 20_000,
            "deterministic_seed": 20_260_760,
        },
        "sampling",
    )
    _require_exact(
        _mapping(config["training"], "training"),
        {"device": "cpu", "torch_threads": 8},
        "deterministic training",
    )
    _require_exact(
        _mapping(config["reporting"], "reporting"),
        {
            "starting_cash_usdt": 100.0,
            "output_dir": (
                "labs/results/overwiner-after-min-buy-sell/"
                "posthoc-20260705-v1"
            ),
        },
        "reporting",
    )
    _require_exact(
        _mapping(config["safety"], "safety"),
        {
            "research_only": True,
            "post_hoc_consumed_evidence": True,
            "centered_future_values_are_targets_only": True,
            "stale_gap_or_schema_failure_action": "NO_TRADE",
            "operational_action": "NO_TRADE",
            "trade_authorized": False,
            "deployment_ready": False,
            "no_mainnet_order_path": True,
            "consumed_score_may_not_tune": True,
        },
        "research safety",
    )
    if len(default_duration_stop_actions()) != 30:
        raise ValueError("core duration/stop grid no longer contains thirty actions")
    return config


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_array(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = sha256()
    raw = array.view(np.uint8).reshape(-1)
    for start in range(0, len(raw), 1024 * 1024):
        digest.update(raw[start : start + 1024 * 1024].tobytes())
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str)
        + "\n",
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


def _validate_data_contract(
    config: Mapping[str, Any], data: base.CampaignData
) -> dict[str, object]:
    target = _mapping(config["target"], "target")
    symbols = tuple(str(value) for value in data.store.symbols)
    if symbols != FROZEN_SYMBOLS:
        raise ValueError("loaded panel symbol order differs from the frozen universe")
    if data.store.features.shape[1:] != (10, 44):
        raise ValueError("immutable feature panel must have shape [time,10,44]")
    if data.ohlcv_channels.shape != (data.store.time_rows, 10, 5):
        raise ValueError("derived OHLCV channels must have shape [time,10,5]")
    if int(_mapping(config["buy_model"], "buy model")["market_input_count"]) != 49:
        raise ValueError("buy model requires the frozen 49 causal inputs")
    timestamps = np.asarray(data.store.timestamps, dtype=np.int64)
    if len(timestamps) < 123 or not bool(np.all(np.diff(timestamps) == 60_000_000_000)):
        raise ValueError("after-min policy requires a complete one-minute grid")
    first = pd.to_datetime(int(timestamps[0]), unit="ns", utc=True)
    last = pd.to_datetime(int(timestamps[-1]), unit="ns", utc=True)
    splits = _mapping(config["splits"], "splits")
    required_first = pd.Timestamp("2025-04-01T00:00:00Z")
    required_last = pd.Timestamp(str(splits["consumed_score_terminal_decision"])) + pd.Timedelta(
        minutes=int(target["purge_decisions"])
    )
    if first != required_first or last < required_last:
        raise ValueError("immutable panel does not cover the frozen target/split horizon")
    if not bool(np.asarray(data.store.availability, dtype=bool).all()):
        raise ValueError("missing pair availability fails closed to NO_TRADE")
    validation = dict(data.validation)
    validation.update(
        {
            "first_decision_timestamp": first.isoformat(),
            "last_candle_timestamp": last.isoformat(),
            "causal_market_input_count": 49,
            "centered_minimum_is_target_only": True,
            "future_next_opens_are_target_only": True,
            "operational_action": "NO_TRADE",
        }
    )
    return validation


def _timestamp_index(timestamps: np.ndarray, value: str) -> int:
    return base._timestamp_index(timestamps, value)


def _decision_range(
    data: base.CampaignData,
    start: str,
    end_exclusive: str,
    *,
    purge_at_end: int = 61,
) -> np.ndarray:
    start_index = max(60, _timestamp_index(data.store.timestamps, start))
    end_index = _timestamp_index(data.store.timestamps, end_exclusive) - purge_at_end
    if end_index <= start_index:
        raise ValueError("purged decision range is empty")
    return np.arange(start_index, end_index, dtype=np.int64)


def _decision_through(
    data: base.CampaignData, start: str, terminal_decision: str
) -> np.ndarray:
    start_index = max(60, _timestamp_index(data.store.timestamps, start))
    terminal = _timestamp_index(data.store.timestamps, terminal_decision)
    if terminal < start_index or terminal + 61 >= data.store.time_rows:
        raise ValueError("terminal decision cannot supply a complete 60-minute path")
    return np.arange(start_index, terminal + 1, dtype=np.int64)


def _bounded_indices(indices: np.ndarray, maximum: int) -> np.ndarray:
    values = np.asarray(indices, dtype=np.int64)
    if len(values) <= maximum:
        return values
    positions = np.linspace(0, len(values) - 1, num=maximum, dtype=np.int64)
    return values[np.unique(positions)]


def _purged_partial_oof_partition(
    indices: np.ndarray,
    *,
    fit_fraction: float = 0.80,
    purge_decisions: int = 61,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return provisional-fit, purged-gap, and OOF-mining decision rows.

    If ``B`` is the first mining decision, every provisional label path must
    finish strictly before ``B``.  Therefore its last decision satisfies
    ``decision + purge_decisions < B``.  Gap rows receive no mined multiplier.
    """

    rows = np.asarray(indices, dtype=np.int64)
    if rows.ndim != 1 or len(rows) < 3 or not bool(np.all(np.diff(rows) > 0)):
        raise ValueError("partial OOF partition requires sorted unique decisions")
    if not 0.0 < fit_fraction < 1.0 or purge_decisions < 1:
        raise ValueError("partial OOF partition parameters are invalid")
    mine_start_position = max(1, min(len(rows) - 1, int(len(rows) * fit_fraction)))
    mine_start = int(rows[mine_start_position])
    provisional_stop = int(
        np.searchsorted(rows, mine_start - purge_decisions, side="left")
    )
    provisional = rows[:provisional_stop]
    gap = rows[provisional_stop:mine_start_position]
    mining = rows[mine_start_position:]
    if len(provisional) < 1 or len(mining) < 1:
        raise ValueError("partial OOF partition is empty after the target purge")
    if int(provisional[-1]) + purge_decisions >= int(mining[0]):
        raise RuntimeError("partial OOF target purge invariant failed")
    return provisional, gap, mining


def _calibration_parts(
    data: base.CampaignData,
    start: str,
    end_exclusive: str,
    *,
    smoke: bool,
) -> tuple[np.ndarray, np.ndarray]:
    all_rows = _decision_range(data, start, end_exclusive)
    dates = pd.to_datetime(
        np.asarray(data.store.timestamps[all_rows], dtype=np.int64), unit="ns", utc=True
    )
    fit = all_rows[dates.day <= 14]
    threshold = all_rows[dates.day >= 16]
    if smoke:
        fit = _bounded_indices(fit, 512)
        threshold = _bounded_indices(threshold, 1_024)
    if len(fit) < 1 or len(threshold) < 1:
        raise ValueError("calibration fit/threshold partitions are empty")
    return fit, threshold


def _final_calibration_parts(
    data: base.CampaignData,
    config: Mapping[str, Any],
    *,
    smoke: bool,
) -> tuple[np.ndarray, np.ndarray]:
    splits = _mapping(config["splits"], "splits")
    all_rows = _decision_range(
        data,
        str(splits["final_calibration_start"]),
        str(splits["final_calibration_fit_end_exclusive"]),
    )
    dates = pd.to_datetime(
        np.asarray(data.store.timestamps[all_rows], dtype=np.int64),
        unit="ns",
        utc=True,
    )
    fit_days = tuple(
        int(value)
        for value in _sequence(
            splits["final_calibration_platt_days"], "final Platt days"
        )
    )
    threshold_days = tuple(
        int(value)
        for value in _sequence(
            splits["final_calibration_threshold_days"], "final threshold days"
        )
    )
    embargo_day = int(splits["final_calibration_internal_embargo_day"])
    fit = all_rows[(dates.day >= fit_days[0]) & (dates.day <= fit_days[1])]
    threshold = all_rows[
        (dates.day >= threshold_days[0]) & (dates.day <= threshold_days[1])
    ]
    if bool((dates[np.isin(all_rows, fit)].day == embargo_day).any()) or bool(
        (dates[np.isin(all_rows, threshold)].day == embargo_day).any()
    ):
        raise RuntimeError("final calibration internal embargo leaked into a partition")
    if smoke:
        fit = _bounded_indices(fit, 512)
        threshold = _bounded_indices(threshold, 1_024)
    if len(fit) < 1 or len(threshold) < 1:
        raise ValueError("final Platt/threshold calibration partitions are empty")
    return fit, threshold


def _buy_model_config(config: Mapping[str, Any], seed: int) -> AfterMinBuyModelConfig:
    raw = _mapping(config["buy_model"], "buy model")
    return AfterMinBuyModelConfig(
        market_input_count=int(raw["market_input_count"]),
        pair_hidden=int(raw["pair_hidden"]),
        pair_embedding=int(raw["pair_embedding"]),
        context_hidden=int(raw["context_hidden"]),
        dropout=float(raw["dropout"]),
        seed=seed,
    )


def _target_labels(targets: object) -> np.ndarray:
    for name in ("buy_label", "buy_labels", "labels"):
        if hasattr(targets, name):
            values = np.asarray(getattr(targets, name), dtype=bool)
            if values.ndim == 2 and values.shape[1] == 10:
                return values
    raise AttributeError("AfterMinBuyTargets does not expose its [rows,10] buy labels")


def _target_best_gross(targets: object) -> np.ndarray:
    for name in ("best_gross_bps", "best_future_gross_bps"):
        if hasattr(targets, name):
            values = np.asarray(getattr(targets, name), dtype=np.float32)
            if values.ndim == 2 and values.shape[1] == 10:
                return values
    return np.where(_target_labels(targets), 40.0, 0.0).astype(np.float32)


def _build_buy_targets(
    data: base.CampaignData, indices: np.ndarray, config: Mapping[str, Any]
) -> AfterMinBuyTargets:
    raw = _mapping(config["target"], "target")
    return build_after_min_buy_targets(
        data.low_prices,
        data.prices.open_prices,
        np.asarray(indices, dtype=np.int64),
        radius=int(raw["centered_low_radius_minutes"]),
        horizon=int(raw["exit_horizon_minutes"]),
        min_gross_bps=float(raw["minimum_gross_gain_bps"]),
    )


def _predict_buy_logits(
    data: base.CampaignData,
    model: AfterMinBuySnapshotModel,
    feature_scaler: TrainOnlyRobustScaler,
    ohlcv_scaler: TrainOnlyRobustScaler,
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    selected = np.asarray(indices, dtype=np.int64)
    logits = np.empty((len(selected), 10), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(selected), batch_size):
            stop = min(start + batch_size, len(selected))
            market = base._market_rows(
                data, selected[start:stop], feature_scaler, ohlcv_scaler
            )
            output = model(torch.from_numpy(market).to(device))
            logits[start:stop] = cast(torch.Tensor, output["buy_logits"]).cpu().numpy()
    if not bool(np.isfinite(logits).all()):
        raise FloatingPointError("buy model produced non-finite logits")
    return logits


def _fit_buy_once(
    data: base.CampaignData,
    config: Mapping[str, Any],
    indices: np.ndarray,
    labels: np.ndarray,
    best_gross_bps: np.ndarray,
    best_exit_minute: np.ndarray,
    sample_weights: np.ndarray,
    feature_scaler: TrainOnlyRobustScaler,
    ohlcv_scaler: TrainOnlyRobustScaler,
    *,
    seed: int,
    device: torch.device,
) -> tuple[AfterMinBuySnapshotModel, tuple[dict[str, float], ...]]:
    raw = _mapping(config["buy_model"], "buy model")
    if int(raw["epochs_per_round"]) != 2:
        raise ValueError("every hard-negative fit must remain exactly two epochs")
    model = AfterMinBuySnapshotModel(_buy_model_config(config, seed)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(raw["learning_rate"]),
        weight_decay=float(raw["weight_decay"]),
    )
    rows = np.asarray(indices, dtype=np.int64)
    truth = np.asarray(labels, dtype=bool)
    gross_target = np.asarray(best_gross_bps, dtype=np.float32)
    exit_target = np.asarray(best_exit_minute, dtype=np.int64)
    weights = np.asarray(sample_weights, dtype=np.float32)
    if (
        truth.shape != (len(rows), 10)
        or weights.shape != truth.shape
        or gross_target.shape != truth.shape
        or exit_target.shape != truth.shape
    ):
        raise ValueError("buy multitask targets/weights do not align with decisions")
    rng = np.random.default_rng(seed)
    batch_size = int(raw["batch_size"])
    history: list[dict[str, float]] = []
    for epoch in range(2):
        model.train()
        order = rng.permutation(len(rows))
        total = 0.0
        count = 0
        component_totals: dict[str, float] = {}
        for offset in range(0, len(order), batch_size):
            batch = order[offset : offset + batch_size]
            market = base._market_rows(
                data, rows[batch], feature_scaler, ohlcv_scaler
            )
            output = model(torch.from_numpy(market).to(device))
            optimizer.zero_grad(set_to_none=True)
            loss, components = buy_multitask_loss(
                output,
                torch.from_numpy(truth[batch]).to(device),
                torch.from_numpy(gross_target[batch]).to(device),
                torch.from_numpy(exit_target[batch]).to(device),
                torch.from_numpy(weights[batch]).to(device),
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("buy loss became non-finite")
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(raw["gradient_clip"]))
            optimizer.step()
            total += float(loss.detach()) * len(batch)
            count += len(batch)
            for key, value in components.items():
                component_totals[key] = component_totals.get(key, 0.0) + float(
                    value
                ) * len(batch)
        history.append(
            {
                "epoch": float(epoch + 1),
                "multitask_loss": total / count,
                **{key: value / count for key, value in component_totals.items()},
            }
        )
    return model, tuple(history)


def _fit_platt(logits: np.ndarray, labels: np.ndarray, seed: int) -> PlattCalibrator:
    x = np.asarray(logits, dtype=np.float64).reshape(-1, 1)
    y = np.asarray(labels, dtype=np.int8).reshape(-1)
    if len(np.unique(y)) < 2:
        prevalence = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
        return PlattCalibrator(0.0, float(np.log(prevalence / (1.0 - prevalence))))
    model = LogisticRegression(C=1.0, max_iter=1_000, random_state=seed)
    model.fit(x, y)
    return PlattCalibrator(float(model.coef_[0, 0]), float(model.intercept_[0]))


def _threshold_frontier(
    data: base.CampaignData,
    config: Mapping[str, Any],
    indices: np.ndarray,
    probabilities: np.ndarray,
    labels: np.ndarray,
    best_gross_bps: np.ndarray,
    *,
    fold: str,
    round_number: int,
    smoke: bool,
    minimum_active_days_override: int | None = None,
) -> pd.DataFrame:
    raw = _mapping(config["buy_model"], "buy model")
    pair = np.asarray(probabilities, dtype=np.float64).argmax(axis=1)
    chosen_probability = probabilities[np.arange(len(indices)), pair]
    chosen_label = labels[np.arange(len(indices)), pair]
    chosen_gross = best_gross_bps[np.arange(len(indices)), pair]
    timestamps = pd.to_datetime(
        np.asarray(data.store.timestamps[indices], dtype=np.int64), unit="ns", utc=True
    )
    rows: list[dict[str, object]] = []
    for threshold in _sequence(raw["acceptance_thresholds"], "thresholds"):
        accepted = chosen_probability >= float(threshold)
        count = int(accepted.sum())
        wins = int(chosen_label[accepted].sum()) if count else 0
        active_days = int(pd.DatetimeIndex(timestamps[accepted]).floor("D").nunique())
        symbols = int(len(np.unique(pair[accepted]))) if count else 0
        net = chosen_gross[accepted].astype(np.float64) - 21.0
        valid_factor = bool(count and np.all(1.0 + net / 10_000.0 > 0.0))
        total_log = float(np.log1p(net / 10_000.0).sum()) if valid_factor else 0.0
        minimum_count = 1 if smoke else int(raw["minimum_accepted"])
        minimum_days = (
            1
            if smoke
            else (
                int(raw["minimum_active_days"])
                if minimum_active_days_override is None
                else minimum_active_days_override
            )
        )
        minimum_symbols = 1 if smoke else int(raw["minimum_symbols"])
        supported = (
            count >= minimum_count
            and active_days >= minimum_days
            and symbols >= minimum_symbols
        )
        rows.append(
            {
                "fold": fold,
                "round": round_number,
                "threshold": float(threshold),
                "accepted": count,
                "wins": wins,
                "precision": wins / count if count else 0.0,
                "precision_wilson_lower_95": wilson_lower_bound(wins, count),
                "active_days": active_days,
                "symbols": symbols,
                "mean_oracle_gross_bps": float(chosen_gross[accepted].mean()) if count else 0.0,
                "mean_oracle_net_21bps": float(net.mean()) if count else 0.0,
                "oracle_total_log_return_21bps": total_log,
                "supported": supported,
            }
        )
    return pd.DataFrame(rows)


def _select_threshold(frontier: pd.DataFrame) -> pd.Series:
    supported = frontier.loc[frontier["supported"].astype(bool)]
    if supported.empty:
        raise ValueError("no threshold meets the frozen minimum support contract")
    return supported.sort_values(
        [
            "precision_wilson_lower_95",
            "precision",
            "accepted",
            "threshold",
        ],
        ascending=[False, False, False, False],
        kind="stable",
    ).iloc[0]


def _select_round_and_threshold(all_frontiers: pd.DataFrame) -> tuple[int, float]:
    supported = all_frontiers.loc[all_frontiers["supported"].astype(bool)]
    if supported.empty:
        raise ValueError("no buy round has a supported threshold")
    best_per_round = supported.sort_values(
        [
            "round",
            "precision_wilson_lower_95",
            "precision",
            "accepted",
            "threshold",
        ],
        ascending=[True, False, False, False, False],
        kind="stable",
    ).groupby("round", sort=False).head(1)
    chosen = best_per_round.sort_values(
        [
            "precision_wilson_lower_95",
            "precision",
            "accepted",
            "threshold",
            "round",
        ],
        ascending=[False, False, False, False, True],
        kind="stable",
    ).iloc[0]
    return int(chosen["round"]), float(chosen["threshold"])


def _round_training(
    data: base.CampaignData,
    config: Mapping[str, Any],
    fit_indices: np.ndarray,
    calibration_fit: np.ndarray,
    calibration_threshold: np.ndarray,
    *,
    selected_round: int | None,
    fold: str,
    smoke: bool,
    device: torch.device,
    minimum_active_days_override: int | None = None,
) -> tuple[FrozenBuyPolicy, pd.DataFrame, pd.DataFrame, int]:
    sampling = _mapping(config["sampling"], "sampling")
    raw = _mapping(config["buy_model"], "buy model")
    seed = int(sampling["deterministic_seed"])
    cap = 2_048 if smoke else int(sampling["maximum_buy_fit_rows_per_fold"])
    rows = _bounded_indices(fit_indices, cap)
    targets = _build_buy_targets(data, rows, config)
    labels = _target_labels(targets)
    best_gross = _target_best_gross(targets)
    best_exit = np.asarray(targets.best_exit_minute, dtype=np.int64)
    weights = initial_class_balanced_weights(labels)
    if np.asarray(weights).shape != labels.shape:
        raise ValueError("core class-balanced weights do not align with buy labels")
    weights = np.asarray(weights, dtype=np.float32)
    fit_stop = int(fit_indices[-1]) + 1
    feature_scaler, ohlcv_scaler, _ = base._fit_scalers(data, fit_stop)
    calibration_fit_targets = _build_buy_targets(data, calibration_fit, config)
    calibration_threshold_targets = _build_buy_targets(data, calibration_threshold, config)
    fit_labels = _target_labels(calibration_fit_targets)
    threshold_labels = _target_labels(calibration_threshold_targets)
    threshold_best = _target_best_gross(calibration_threshold_targets)
    provisional_rows, purged_gap_rows, mine_rows = _purged_partial_oof_partition(
        rows,
        purge_decisions=int(_mapping(config["target"], "target")["purge_decisions"]),
    )
    provisional_count = len(provisional_rows)
    mine_start_position = len(rows) - len(mine_rows)
    mine_labels = labels[mine_start_position:]
    mine_feature_scaler, mine_ohlcv_scaler, _ = base._fit_scalers(
        data, int(provisional_rows[-1]) + 1
    )
    mine_base_weights = np.asarray(
        initial_class_balanced_weights(labels[:provisional_count]), dtype=np.float32
    )
    rounds = int(raw["maximum_rounds"])
    if smoke:
        rounds = min(rounds, 2)
    if selected_round is not None:
        rounds = selected_round
    audit_rows: list[dict[str, object]] = []
    frontier_frames: list[pd.DataFrame] = []
    policies: dict[int, FrozenBuyPolicy] = {}
    for round_number in range(1, rounds + 1):
        maximum_weight = float(weights.max())
        model, history = _fit_buy_once(
            data,
            config,
            rows,
            labels,
            best_gross,
            best_exit,
            weights,
            feature_scaler,
            ohlcv_scaler,
            seed=seed,
            device=device,
        )
        fit_logits = _predict_buy_logits(
            data,
            model,
            feature_scaler,
            ohlcv_scaler,
            calibration_fit,
            int(raw["batch_size"]),
            device,
        )
        calibrator = _fit_platt(fit_logits, fit_labels, seed)
        threshold_logits = _predict_buy_logits(
            data,
            model,
            feature_scaler,
            ohlcv_scaler,
            calibration_threshold,
            int(raw["batch_size"]),
            device,
        )
        probabilities = calibrator.predict(threshold_logits)
        frontier = _threshold_frontier(
            data,
            config,
            calibration_threshold,
            probabilities,
            threshold_labels,
            threshold_best,
            fold=fold,
            round_number=round_number,
            smoke=smoke,
            minimum_active_days_override=minimum_active_days_override,
        )
        frontier_frames.append(frontier)
        try:
            selected = _select_threshold(frontier)
            threshold = float(selected["threshold"])
            supported = True
        except ValueError:
            threshold = float(raw["acceptance_thresholds"][-1])
            supported = False
        policies[round_number] = FrozenBuyPolicy(
            fit=BuyFit(
                model=model,
                feature_scaler=feature_scaler,
                ohlcv_scaler=ohlcv_scaler,
                epoch_metrics=history,
                round_number=round_number,
            ),
            calibrator=calibrator,
            threshold=threshold,
        )
        # Mine only on rows excluded from the provisional fit.  The provisional
        # model is restarted from the same seed and never sees these rows.
        mine_model, mine_history = _fit_buy_once(
            data,
            config,
            provisional_rows,
            labels[:provisional_count],
            best_gross[:provisional_count],
            best_exit[:provisional_count],
            mine_base_weights,
            mine_feature_scaler,
            mine_ohlcv_scaler,
            seed=seed,
            device=device,
        )
        mine_logits = _predict_buy_logits(
            data,
            mine_model,
            mine_feature_scaler,
            mine_ohlcv_scaler,
            mine_rows,
            int(raw["batch_size"]),
            device,
        )
        mine_probability = 1.0 / (1.0 + np.exp(-np.clip(mine_logits, -60.0, 60.0)))
        updated, hard = update_hard_negative_weights(
            mine_probability,
            mine_labels,
            weights[mine_start_position:],
            threshold=float(raw["mining_probability_threshold"]),
            factor=float(raw["hard_negative_multiplier"]),
            maximum=float(raw["maximum_hard_negative_multiplier"]),
        )
        weights[mine_start_position:] = np.asarray(updated, dtype=np.float32)
        audit_rows.append(
            {
                "fold": fold,
                "round": round_number,
                "epochs": 2,
                "restart_seed": seed,
                "training_rows": len(rows),
                "oof_mining_rows": len(mine_rows),
                "oof_mining_fraction": len(mine_rows) / len(rows),
                "oof_target_purge_rows": len(purged_gap_rows),
                "oof_first_mining_decision": int(mine_rows[0]),
                "oof_last_provisional_decision": int(provisional_rows[-1]),
                "oof_target_purge_decisions": int(
                    _mapping(config["target"], "target")["purge_decisions"]
                ),
                "oof_scaler_fit_stop_exclusive": int(provisional_rows[-1]) + 1,
                "oof_class_weights_fit_on_prefix_only": True,
                "hard_negatives_discovered": int(np.asarray(hard, dtype=bool).sum()),
                "maximum_weight_used": maximum_weight,
                "maximum_weight_next_round": float(weights.max()),
                "supported_threshold": supported,
                "selected_threshold": threshold,
                "last_multitask_loss": history[-1]["multitask_loss"],
                "oof_last_multitask_loss": mine_history[-1]["multitask_loss"],
            }
        )
    all_frontiers = pd.concat(frontier_frames, ignore_index=True)
    if selected_round is None:
        chosen_round, chosen_threshold = _select_round_and_threshold(all_frontiers)
        policy = policies[chosen_round]
        policy = FrozenBuyPolicy(policy.fit, policy.calibrator, chosen_threshold)
    else:
        chosen_round = selected_round
        policy = policies[selected_round]
        frontier = all_frontiers.loc[all_frontiers["round"] == selected_round]
        selected = _select_threshold(frontier)
        policy = FrozenBuyPolicy(policy.fit, policy.calibrator, float(selected["threshold"]))
    return policy, pd.DataFrame(audit_rows), all_frontiers, chosen_round


def _sell_contexts(
    market: np.ndarray, probabilities: np.ndarray, pair_ids: np.ndarray
) -> np.ndarray:
    values = np.asarray(market, dtype=np.float32)
    probability = np.asarray(probabilities, dtype=np.float32)
    pairs = np.asarray(pair_ids, dtype=np.int64)
    if values.ndim != 3 or values.shape[1:] != (10, 49):
        raise ValueError("sell context requires [rows,10,49] causal market snapshots")
    if probability.shape != (len(values), 10) or pairs.shape != (len(values),):
        raise ValueError("sell probability/pair arrays do not align")
    one_hot = np.eye(10, dtype=np.float32)[pairs]
    selected = values[np.arange(len(values)), pairs]
    result = np.concatenate(
        (
            selected,
            values.mean(axis=1),
            values.std(axis=1),
            probability,
            one_hot,
        ),
        axis=1,
    ).astype(np.float32)
    if result.shape != (len(values), 167):
        raise RuntimeError("sell context has an unexpected feature count")
    return result


def _build_episode_set(
    data: base.CampaignData,
    config: Mapping[str, Any],
    policy: FrozenBuyPolicy,
    decision_indices: np.ndarray,
    *,
    fold: str,
    smoke: bool,
    device: torch.device,
    reservation_minutes: int = 61,
) -> EpisodeSet:
    raw = _mapping(config["buy_model"], "buy model")
    indices = np.asarray(decision_indices, dtype=np.int64)
    if smoke:
        indices = _bounded_indices(indices, 2_048)
    if reservation_minutes < 0:
        raise ValueError("episode reservation minutes cannot be negative")
    logits = _predict_buy_logits(
        data,
        policy.fit.model,
        policy.fit.feature_scaler,
        policy.fit.ohlcv_scaler,
        indices,
        int(raw["batch_size"]),
        device,
    )
    probabilities = policy.calibrator.predict(logits)
    pair = probabilities.argmax(axis=1).astype(np.int64)
    score = probabilities[np.arange(len(indices)), pair]
    chosen_positions: list[int] = []
    next_decision = -1
    for position, decision in enumerate(indices):
        if int(decision) < next_decision or float(score[position]) < policy.threshold:
            continue
        chosen_positions.append(position)
        next_decision = int(decision) + max(1, reservation_minutes)
    if not chosen_positions:
        return EpisodeSet(
            frame=pd.DataFrame(
                columns=[
                    "fold",
                    "episode_id",
                    "decision_index",
                    "decision_time",
                    "pair_id",
                    "symbol",
                    "buy_probability",
                    "buy_label",
                    "best_gross_bps",
                    "best_exit_minute",
                    "entry_open_index",
                    "entry_time",
                ]
            ),
            contexts=np.empty((0, 167), dtype=np.float32),
            surfaces=np.empty((0, 30), dtype=np.float32),
            reservation_minutes=reservation_minutes,
        )
    position_array = np.asarray(chosen_positions, dtype=np.int64)
    decisions = indices[position_array]
    pairs = pair[position_array]
    selected_probability = probabilities[position_array]
    market = base._market_rows(
        data,
        decisions,
        policy.fit.feature_scaler,
        policy.fit.ohlcv_scaler,
    )
    contexts = _sell_contexts(market, selected_probability, pairs)
    targets = _build_buy_targets(data, decisions, config)
    labels = _target_labels(targets)
    gross = _target_best_gross(targets)
    best_exit = np.asarray(targets.best_exit_minute, dtype=np.int16)
    actions = default_duration_stop_actions()
    surfaces = np.stack(
        [
            build_duration_stop_surface(
                data.prices.open_prices,
                data.low_prices,
                pair_id=int(selected_pair),
                decision_index=int(decision),
                actions=actions,
                cost_bps=21.0,
            )
            for decision, selected_pair in zip(decisions, pairs, strict=True)
        ],
        axis=0,
    ).astype(np.float32)
    timestamps = np.asarray(data.store.timestamps, dtype=np.int64)
    frame = pd.DataFrame(
        {
            "fold": fold,
            "episode_id": np.arange(len(decisions), dtype=np.int64),
            "decision_index": decisions,
            "decision_time": pd.to_datetime(timestamps[decisions], unit="ns", utc=True),
            "pair_id": pairs,
            "symbol": [data.store.symbols[int(value)] for value in pairs],
            "buy_probability": score[position_array],
            "buy_label": labels[np.arange(len(decisions)), pairs],
            "best_gross_bps": gross[np.arange(len(decisions)), pairs],
            "best_exit_minute": best_exit[np.arange(len(decisions)), pairs],
            "entry_open_index": decisions + 1,
            "entry_time": pd.to_datetime(timestamps[decisions + 1], unit="ns", utc=True),
        }
    )
    result = EpisodeSet(
        frame=frame,
        contexts=contexts,
        surfaces=surfaces,
        reservation_minutes=reservation_minutes,
    )
    result.validate(167, len(actions))
    return result


def _concat_episode_sets(values: Sequence[EpisodeSet]) -> EpisodeSet:
    nonempty = [value for value in values if len(value.frame)]
    if not nonempty:
        return EpisodeSet(
            frame=pd.DataFrame(),
            contexts=np.empty((0, 167), dtype=np.float32),
            surfaces=np.empty((0, 30), dtype=np.float32),
        )
    frame = pd.concat([value.frame for value in nonempty], ignore_index=True)
    frame["episode_id"] = np.arange(len(frame), dtype=np.int64)
    return EpisodeSet(
        frame=frame,
        contexts=np.concatenate([value.contexts for value in nonempty]),
        surfaces=np.concatenate([value.surfaces for value in nonempty]),
    )


def _fit_sell_mlp(
    name: str,
    hidden: tuple[int, ...],
    dropout: float,
    contexts: np.ndarray,
    surfaces: np.ndarray,
    config: Mapping[str, Any],
    scaler: SellFeatureScaler,
    device: torch.device,
) -> SellCandidate:
    raw = _mapping(config["sell_policy"], "sell policy")
    seed = int(_mapping(config["sampling"], "sampling")["deterministic_seed"])
    model = SellSurfaceModel(
        SellSurfaceModelConfig(
            input_size=contexts.shape[1],
            hidden_sizes=hidden,
            dropout=dropout,
            seed=seed,
        )
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(raw["learning_rate"]),
        weight_decay=float(raw["weight_decay"]),
    )
    x = scaler.transform(contexts)
    y = np.asarray(surfaces, dtype=np.float32)
    batch_size = int(raw["batch_size"])
    if int(raw["epochs"]) != 2:
        raise ValueError("sell MLP candidates must remain exactly two epochs")
    rng = np.random.default_rng(seed)
    history: list[dict[str, float]] = []
    for epoch in range(2):
        model.train()
        order = rng.permutation(len(x))
        total = 0.0
        count = 0
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            predicted = model(torch.from_numpy(x[rows]).to(device))
            loss = surface_loss(predicted, torch.from_numpy(y[rows]).to(device))
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("sell surface loss became non-finite")
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(raw["gradient_clip"]))
            optimizer.step()
            total += float(loss.detach()) * len(rows)
            count += len(rows)
        history.append({"epoch": float(epoch + 1), "surface_huber": total / count})
    return SellCandidate(name, "mlp", model, scaler, tuple(history))


def _fit_sell_candidates(
    episodes: EpisodeSet,
    config: Mapping[str, Any],
    *,
    smoke: bool,
    device: torch.device,
) -> list[SellCandidate]:
    if not len(episodes.frame):
        raise ValueError("sell candidate fitting requires frozen buy episodes")
    sampling = _mapping(config["sampling"], "sampling")
    cap = 512 if smoke else int(sampling["maximum_sell_fit_episodes"])
    rows = _bounded_indices(np.arange(len(episodes.frame), dtype=np.int64), cap)
    contexts = episodes.contexts[rows]
    surfaces = episodes.surfaces[rows]
    scaler = SellFeatureScaler.fit(contexts)
    normalized = scaler.transform(contexts)
    ridge = Ridge(alpha=1.0, fit_intercept=True)
    ridge.fit(normalized, surfaces)
    candidates = [SellCandidate("ridge", "ridge", ridge, scaler, ())]
    for raw_candidate in _sequence(
        _mapping(config["sell_policy"], "sell policy")["hidden_candidates"],
        "sell candidates",
    ):
        candidate = _mapping(raw_candidate, "sell candidate")
        if candidate["name"] == "ridge":
            continue
        candidates.append(
            _fit_sell_mlp(
                str(candidate["name"]),
                tuple(int(value) for value in candidate["hidden"]),
                float(candidate["dropout"]),
                contexts,
                surfaces,
                config,
                scaler,
                device,
            )
        )
    if [value.name for value in candidates] != [
        "ridge",
        "mlp_64_32",
        "mlp_96_48_dropout",
    ]:
        raise RuntimeError("sell candidate set differs from the frozen three models")
    return candidates


def _predict_sell(
    candidate: SellCandidate,
    contexts: np.ndarray,
    config: Mapping[str, Any],
    device: torch.device,
) -> np.ndarray:
    if len(contexts) == 0:
        return np.empty((0, 30), dtype=np.float32)
    x = candidate.scaler.transform(contexts)
    if candidate.kind == "ridge":
        predicted = cast(Ridge, candidate.model).predict(x)
    elif candidate.kind == "mlp":
        model = cast(SellSurfaceModel, candidate.model)
        batch_size = int(_mapping(config["sell_policy"], "sell policy")["batch_size"])
        chunks: list[np.ndarray] = []
        model.eval()
        with torch.no_grad():
            for start in range(0, len(x), batch_size):
                chunks.append(
                    model(torch.from_numpy(x[start : start + batch_size]).to(device))
                    .cpu()
                    .numpy()
                )
        predicted = np.concatenate(chunks) if chunks else np.empty((0, 30))
    else:
        raise ValueError("unknown sell candidate kind")
    result = np.asarray(predicted, dtype=np.float32)
    if result.shape != (len(contexts), 30) or not bool(np.isfinite(result).all()):
        raise ValueError("sell candidate produced an invalid utility surface")
    return result


def _sell_selection(
    candidates: Sequence[SellCandidate],
    episodes: EpisodeSet,
    config: Mapping[str, Any],
    device: torch.device,
) -> tuple[SellCandidate, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for candidate in candidates:
        prediction = _predict_sell(candidate, episodes.contexts, config, device)
        residual = prediction - episodes.surfaces
        absolute = np.abs(residual)
        huber = np.where(absolute <= 1.0, 0.5 * residual**2, absolute - 0.5)
        selected = prediction.argmax(axis=1)
        realized = episodes.surfaces[np.arange(len(selected)), selected]
        oracle = episodes.surfaces.max(axis=1)
        regret = oracle - realized
        factors = 1.0 + realized.astype(np.float64) / 10_000.0
        sequential_log = (
            float(np.log(factors).sum())
            if bool((factors > 0.0).all())
            else float("-inf")
        )
        rows.append(
            {
                "candidate": candidate.name,
                "kind": candidate.kind,
                "complete_surface_huber": float(huber.mean()),
                "mean_selected_action_regret_bps": float(regret.mean()),
                "p90_selected_action_regret_bps": float(np.quantile(regret, 0.90)),
                "sequential_total_log_return_21bps": sequential_log,
                "mean_selected_net_bps": float(realized.mean()),
                "maximum_action_share": float(
                    pd.Series(selected).value_counts(normalize=True).max()
                ),
                "epoch_metrics": json.dumps(candidate.epoch_metrics, sort_keys=True),
            }
        )
    frame = pd.DataFrame(rows).sort_values(
        [
            "complete_surface_huber",
            "p90_selected_action_regret_bps",
            "sequential_total_log_return_21bps",
            "candidate",
        ],
        ascending=[True, True, False, True],
        kind="stable",
    )
    selected_name = str(frame.iloc[0]["candidate"])
    selected = next(value for value in candidates if value.name == selected_name)
    frame["selected"] = frame["candidate"] == selected_name
    return selected, frame


def _select_constant_action(surfaces: np.ndarray) -> int:
    values = np.asarray(surfaces, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 30 or len(values) < 1:
        raise ValueError("constant action selection requires a non-empty [rows,30] surface")
    factors = 1.0 + values / 10_000.0
    valid = (factors > 0.0).all(axis=0)
    objective = np.full(30, -np.inf, dtype=np.float64)
    objective[valid] = np.log(factors[:, valid]).sum(axis=0)
    if not bool(np.isfinite(objective).any()):
        raise ValueError("constant action surface has no positive equity path")
    return int(objective.argmax())


def _fit_named_sell_candidate(
    name: str,
    episodes: EpisodeSet,
    config: Mapping[str, Any],
    *,
    smoke: bool,
    device: torch.device,
) -> SellCandidate:
    sampling = _mapping(config["sampling"], "sampling")
    cap = 512 if smoke else int(sampling["maximum_sell_fit_episodes"])
    rows = _bounded_indices(np.arange(len(episodes.frame), dtype=np.int64), cap)
    if len(rows) < 1:
        raise ValueError("final sell fit requires at least one frozen episode")
    contexts = episodes.contexts[rows]
    surfaces = episodes.surfaces[rows]
    scaler = SellFeatureScaler.fit(contexts)
    if name == "ridge":
        model = Ridge(alpha=1.0, fit_intercept=True)
        model.fit(scaler.transform(contexts), surfaces)
        return SellCandidate(name, "ridge", model, scaler, ())
    candidates = {
        str(_mapping(value, "sell candidate")["name"]): _mapping(
            value, "sell candidate"
        )
        for value in _sequence(
            _mapping(config["sell_policy"], "sell policy")["hidden_candidates"],
            "sell candidates",
        )
    }
    if name not in candidates or name == "ridge":
        raise ValueError("selected sell candidate is outside the frozen grid")
    raw = candidates[name]
    return _fit_sell_mlp(
        name,
        tuple(int(value) for value in raw["hidden"]),
        float(raw["dropout"]),
        contexts,
        surfaces,
        config,
        scaler,
        device,
    )


def _trade_frame_from_actions(
    data: base.CampaignData,
    episodes: EpisodeSet,
    action_indices: np.ndarray,
    *,
    model_name: str,
    sequential_replay: bool = True,
) -> pd.DataFrame:
    actions = default_duration_stop_actions()
    selected = np.asarray(action_indices, dtype=np.int64)
    if selected.shape != (len(episodes.frame),) or bool(
        ((selected < 0) | (selected >= len(actions))).any()
    ):
        raise ValueError("sell action indices do not align with frozen episodes")
    timestamps = np.asarray(data.store.timestamps, dtype=np.int64)
    rows: list[dict[str, object]] = []
    next_available_decision = -1
    for position, (episode, action_index) in enumerate(
        zip(episodes.frame.itertuples(index=False), selected, strict=True)
    ):
        decision_index = int(episode.decision_index)
        if sequential_replay and decision_index < next_available_decision:
            continue
        action = actions[int(action_index)]
        outcome = simulate_duration_stop_action(
            data.prices.open_prices,
            data.low_prices,
            pair_id=int(episode.pair_id),
            decision_index=decision_index,
            action=action,
            cost_bps=21.0,
        )
        next_available_decision = outcome.exit_open_index
        entry_open = decision_index + 1
        rows.append(
            {
                "trade_id": len(rows),
                "candidate_episode_position": position,
                "model": model_name,
                "fold": str(episode.fold),
                "decision_index": decision_index,
                "pair_id": int(episode.pair_id),
                "symbol": str(episode.symbol),
                "buy_probability": float(episode.buy_probability),
                "entry_open_index": entry_open,
                "exit_open_index": outcome.exit_open_index,
                "entry_time": pd.to_datetime(
                    int(timestamps[entry_open]), unit="ns", utc=True
                ),
                "exit_time": pd.to_datetime(
                    int(timestamps[outcome.exit_open_index]), unit="ns", utc=True
                ),
                "entry_price": float(data.prices.open_prices[entry_open, int(episode.pair_id)]),
                "exit_price": outcome.exit_price,
                "gross_bps": outcome.gross_bps,
                "net_bps_21": outcome.net_bps,
                "holding_minutes": outcome.holding_minutes,
                "timeout_minutes": action.hold_minutes,
                "stop_bps": action.stop_bps,
                "action_index": int(action_index),
                "action_name": (
                    f"hold_{action.hold_minutes}_stop_"
                    f"{'none' if action.stop_bps is None else int(action.stop_bps)}"
                ),
                "exit_reason": outcome.reason,
                "predicted_net_bps": float("nan"),
            }
        )
    columns = [
        "trade_id",
        "candidate_episode_position",
        "model",
        "fold",
        "decision_index",
        "pair_id",
        "symbol",
        "buy_probability",
        "entry_open_index",
        "exit_open_index",
        "entry_time",
        "exit_time",
        "entry_price",
        "exit_price",
        "gross_bps",
        "net_bps_21",
        "holding_minutes",
        "timeout_minutes",
        "stop_bps",
        "action_index",
        "action_name",
        "exit_reason",
        "predicted_net_bps",
    ]
    return pd.DataFrame(rows, columns=columns)


def _replay_sell_candidate(
    data: base.CampaignData,
    episodes: EpisodeSet,
    candidate: SellCandidate,
    config: Mapping[str, Any],
    device: torch.device,
) -> pd.DataFrame:
    prediction = _predict_sell(candidate, episodes.contexts, config, device)
    action_indices = prediction.argmax(axis=1).astype(np.int64)
    frame = _trade_frame_from_actions(
        data, episodes, action_indices, model_name=candidate.name
    )
    if len(frame):
        positions = frame["candidate_episode_position"].to_numpy(dtype=np.int64)
        frame["predicted_net_bps"] = prediction[positions, action_indices[positions]]
    return frame


def _empty_performance(
    cost_bps: float,
    starting_cash: float,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
) -> dict[str, object]:
    elapsed_days = (end_time - start_time).total_seconds() / 86_400.0
    return {
        "cost_bps": cost_bps,
        "trades": 0,
        "trades_per_day": 0.0,
        "gross_mean_bps": 0.0,
        "gross_median_bps": 0.0,
        "net_mean_bps": 0.0,
        "net_median_bps": 0.0,
        "break_even_round_trip_cost_bps": 0.0,
        "wins": 0,
        "losses": 0,
        "win_rate": 0.0,
        "profit_factor": None,
        "total_log_return": 0.0,
        "compounded_return_bps": 0.0,
        "final_equity": starting_cash,
        "maximum_closed_trade_drawdown_bps": 0.0,
        "maximum_intratrade_drawdown_bps": 0.0,
        "daily_cvar_10_log_return": 0.0,
        "positive_months": 0,
        "scored_months": 0,
        "average_holding_minutes": 0.0,
        "median_holding_minutes": 0.0,
        "timeout_share": 0.0,
        "maximum_symbol_trade_share": 0.0,
        "maximum_symbol_exposure_share": 0.0,
        "maximum_sell_action_share": 0.0,
        "fee_drag_sum_bps": 0.0,
        "exposure_fraction": 0.0,
        "valid_idle_minutes": int(round(elapsed_days * 1_440.0)),
        "monthly_log_returns": {},
        "timeout_share_by_minutes": {},
        "holding_share_by_minutes": {},
        "exit_reason_share": {},
        "symbol_trade_share": {},
        "symbol_exposure_share": {},
        "sell_action_share": {},
        "daily_log_returns": {},
    }


def _performance(
    data: base.CampaignData,
    trades: pd.DataFrame,
    *,
    cost_bps: float,
    starting_cash: float,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
) -> dict[str, object]:
    if trades.empty:
        return _empty_performance(cost_bps, starting_cash, start_time, end_time)
    metrics = base._performance(
        trades,
        cost_bps=cost_bps,
        starting_cash=starting_cash,
        start_time=start_time,
        end_time=end_time,
    )
    metrics["maximum_intratrade_drawdown_bps"] = (
        base._conservative_intratrade_drawdown_bps(data, trades, cost_bps)
    )
    elapsed_minutes = (end_time - start_time).total_seconds() / 60.0
    held = float(trades["holding_minutes"].sum())
    metrics["exposure_fraction"] = held / elapsed_minutes
    metrics["valid_idle_minutes"] = max(0, int(round(elapsed_minutes - held)))
    action_share = trades["action_name"].value_counts(normalize=True)
    metrics["maximum_sell_action_share"] = float(action_share.max())
    metrics["sell_action_share"] = {
        str(key): float(value) for key, value in action_share.items()
    }
    return metrics


def _scenario_metrics(
    data: base.CampaignData,
    trades: pd.DataFrame,
    *,
    scenario: str,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
    starting_cash: float,
) -> tuple[list[dict[str, object]], dict[str, dict[str, object]]]:
    rows: list[dict[str, object]] = []
    diagnostics: dict[str, dict[str, object]] = {}
    for cost in (21.0, 31.0, 41.0):
        metrics = _performance(
            data,
            trades,
            cost_bps=cost,
            starting_cash=starting_cash,
            start_time=start_time,
            end_time=end_time,
        )
        key = f"{scenario}@{int(cost)}bps"
        diagnostics[key] = metrics
        rows.append(
            {
                "scenario": scenario,
                **{
                    name: value
                    for name, value in metrics.items()
                    if not isinstance(value, dict)
                },
            }
        )
    return rows, diagnostics


def _gate_window(
    learned: Mapping[str, Mapping[str, object]],
    constant: Mapping[str, Mapping[str, object]],
    *,
    minimum_trades: int,
) -> dict[str, bool]:
    primary = learned["21"]
    stress = learned["31"]
    constant_primary = constant["21"]
    profit_factor = primary.get("profit_factor")
    trades = int(cast(int, primary["trades"]))
    wins = int(cast(int, primary["wins"]))
    losses = int(cast(int, primary["losses"]))
    profit_factor_pass = (
        float(cast(float, profit_factor)) > 1.0
        if profit_factor is not None
        else trades > 0 and wins > 0 and losses == 0
    )
    return {
        "positive_total_log_return_21bps": float(
            cast(float, primary["total_log_return"])
        )
        > 0.0,
        "positive_total_log_return_31bps": float(
            cast(float, stress["total_log_return"])
        )
        > 0.0,
        "positive_mean_trade_21bps": float(cast(float, primary["net_mean_bps"]))
        > 0.0,
        "positive_mean_trade_31bps": float(cast(float, stress["net_mean_bps"]))
        > 0.0,
        "profit_factor_above_one_21bps": profit_factor_pass,
        "minimum_trade_support": trades >= minimum_trades,
        "minimum_symbol_support": len(
            cast(Mapping[str, object], primary["symbol_trade_share"])
        )
        >= 2,
        "maximum_drawdown_at_most_25pct": float(
            cast(float, primary["maximum_intratrade_drawdown_bps"])
        )
        >= -2_500.0,
        "maximum_symbol_exposure_at_most_35pct": float(
            cast(float, primary["maximum_symbol_exposure_share"])
        )
        <= 0.35,
        "maximum_sell_action_share_at_most_70pct": float(
            cast(float, primary["maximum_sell_action_share"])
        )
        <= 0.70,
        "beats_fit_only_constant_action": float(
            cast(float, primary["total_log_return"])
        )
        > float(cast(float, constant_primary["total_log_return"])),
    }


def _save_sell_checkpoint(path: Path, candidate: SellCandidate) -> dict[str, object]:
    if candidate.kind == "mlp":
        model = cast(SellSurfaceModel, candidate.model)
        torch.save(
            {
                "kind": "mlp",
                "name": candidate.name,
                "config": asdict(model.config),
                "state_dict": model.state_dict(),
                "scaler": candidate.scaler.to_dict(),
            },
            path,
        )
        return model.metadata()
    ridge = cast(Ridge, candidate.model)
    torch.save(
        {
            "kind": "ridge",
            "name": candidate.name,
            "coef": torch.from_numpy(np.asarray(ridge.coef_, dtype=np.float32)),
            "intercept": torch.from_numpy(
                np.asarray(ridge.intercept_, dtype=np.float32)
            ),
            "scaler": candidate.scaler.to_dict(),
        },
        path,
    )
    return {
        "family": "multioutput_ridge_duration_stop_surface",
        "name": candidate.name,
        "input_size": int(ridge.n_features_in_),
        "output_count": int(np.asarray(ridge.coef_).shape[0]),
        "actions": [asdict(value) for value in default_duration_stop_actions()],
    }


def _source_and_data_hashes(
    config_path: Path,
    inherited_path: Path,
    data: base.CampaignData,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    sources, data_hashes, archives = base._source_and_data_hashes(inherited_path, data)
    extra = (
        config_path,
        Path(__file__),
        Path("src/quantbot/ml/overwiner_after_min_policy.py"),
        Path("src/quantbot/ml/overwiner_buy_refiner.py"),
        Path("docs/exec-plans/active/0060-overwiner-after-min-buy-sell-policy.md"),
    )
    for path in extra:
        sources[str(path)] = _sha256_file(path)
    return dict(sorted(sources.items())), data_hashes, archives


def _write_artifact_manifest(out: Path) -> None:
    material = sorted(
        path
        for path in out.iterdir()
        if path.is_file() and path.name != ARTIFACT_MANIFEST_NAME
    )
    _write_json(
        out / ARTIFACT_MANIFEST_NAME,
        {path.name: _sha256_file(path) for path in material},
    )


def _write_failure(
    out: Path,
    config_path: Path,
    inherited_path: Path,
    config: Mapping[str, Any],
    data: base.CampaignData,
    *,
    status: str,
    reason: str,
    smoke: bool,
    buy_rounds: pd.DataFrame | None = None,
    frontier: pd.DataFrame | None = None,
    episodes: pd.DataFrame | None = None,
) -> dict[str, object]:
    (buy_rounds if buy_rounds is not None else pd.DataFrame()).to_csv(
        out / BUY_ROUNDS_NAME, index=False
    )
    (frontier if frontier is not None else pd.DataFrame()).to_csv(
        out / THRESHOLD_FRONTIER_NAME, index=False
    )
    (episodes if episodes is not None else pd.DataFrame()).to_csv(
        out / EPISODES_NAME, index=False
    )
    if not (out / SELL_SELECTION_NAME).exists():
        pd.DataFrame().to_csv(out / SELL_SELECTION_NAME, index=False)
    if not (out / SCENARIOS_NAME).exists():
        pd.DataFrame().to_csv(out / SCENARIOS_NAME, index=False)
    for name in TRADE_NAMES.values():
        if not (out / name).exists():
            pd.DataFrame().to_csv(out / name, index=False)
    sources, data_hashes, archives = _source_and_data_hashes(
        config_path, inherited_path, data
    )
    summary: dict[str, object] = {
        "schema_version": "overwiner-after-min-buy-sell-result.v1",
        "campaign_id": config["campaign_id"],
        "status": status,
        "reason": reason,
        "smoke": smoke,
        "research_only": True,
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "deployment_ready": False,
        "centered_future_values_are_targets_only": True,
        "source_sha256": sources,
        "data_sha256": data_hashes,
        "archive_sha256": archives,
    }
    _write_json(out / SUMMARY_NAME, summary)
    _write_artifact_manifest(out)
    return summary


def _window_time(
    start: str,
    terminal_decision: str | None = None,
    end: str | None = None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    start_time = pd.Timestamp(start)
    if terminal_decision is not None:
        end_time = pd.Timestamp(terminal_decision) + pd.Timedelta(minutes=62)
    elif end is not None:
        end_time = pd.Timestamp(end)
    else:
        raise ValueError("window requires a terminal decision or end-exclusive time")
    return start_time, end_time


def _metrics_by_cost(
    data: base.CampaignData,
    trades: pd.DataFrame,
    *,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
    starting_cash: float,
) -> dict[str, dict[str, object]]:
    return {
        str(int(cost)): _performance(
            data,
            trades,
            cost_bps=cost,
            starting_cash=starting_cash,
            start_time=start_time,
            end_time=end_time,
        )
        for cost in (21.0, 31.0, 41.0)
    }


def _run_campaign(
    config_path: Path,
    inherited_path: Path,
    config: dict[str, Any],
    data: base.CampaignData,
    out: Path,
    *,
    smoke: bool,
) -> dict[str, object]:
    started = time.monotonic()
    training = _mapping(config["training"], "training")
    splits = _mapping(config["splits"], "splits")
    sell_raw = _mapping(config["sell_policy"], "sell policy")
    reporting = _mapping(config["reporting"], "reporting")
    device = torch.device(str(training["device"]))
    torch.set_num_threads(int(training["torch_threads"]))
    seed = int(_mapping(config["sampling"], "sampling")["deterministic_seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)

    all_audits: list[pd.DataFrame] = []
    all_frontiers: list[pd.DataFrame] = []
    episode_sets: dict[str, EpisodeSet] = {}
    policies: dict[str, FrozenBuyPolicy] = {}
    selected_round: int | None = None
    fold_specs = [
        _mapping(value, "fold") for value in _sequence(splits["folds"], "folds")
    ]
    try:
        for fold_spec in fold_specs:
            fold = str(fold_spec["name"])
            fit_indices = _decision_range(
                data,
                str(fold_spec["buy_fit_start"]),
                str(fold_spec["buy_fit_end_exclusive"]),
            )
            calibration_fit, calibration_threshold = _calibration_parts(
                data,
                str(fold_spec["calibration_start"]),
                str(fold_spec["calibration_end_exclusive"]),
                smoke=smoke,
            )
            policy, audit, frontier, chosen_round = _round_training(
                data,
                config,
                fit_indices,
                calibration_fit,
                calibration_threshold,
                selected_round=selected_round,
                fold=fold,
                smoke=smoke,
                device=device,
            )
            if selected_round is None:
                selected_round = chosen_round
            elif chosen_round != selected_round:
                raise RuntimeError("post-June buy refinement round changed")
            policies[fold] = policy
            all_audits.append(audit)
            all_frontiers.append(frontier)
            episode_indices = _decision_range(
                data,
                str(fold_spec["episode_start"]),
                str(fold_spec["episode_end_exclusive"]),
            )
            episode_sets[fold] = _build_episode_set(
                data,
                config,
                policy,
                episode_indices,
                fold=fold,
                smoke=smoke,
                device=device,
            )
            print(
                f"{fold}: round={selected_round} threshold={policy.threshold:.3f} "
                f"episodes={len(episode_sets[fold].frame):,}",
                flush=True,
            )
    except ValueError as error:
        if "support" not in str(error) and "episodes" not in str(error):
            raise
        audit = pd.concat(all_audits, ignore_index=True) if all_audits else pd.DataFrame()
        frontier = (
            pd.concat(all_frontiers, ignore_index=True)
            if all_frontiers
            else pd.DataFrame()
        )
        episode_frame = (
            pd.concat([value.frame for value in episode_sets.values()], ignore_index=True)
            if episode_sets
            else pd.DataFrame()
        )
        return _write_failure(
            out,
            config_path,
            inherited_path,
            config,
            data,
            status="INSUFFICIENT_BUY_THRESHOLD_SUPPORT_NO_TRADE",
            reason=str(error),
            smoke=smoke,
            buy_rounds=audit,
            frontier=frontier,
            episodes=episode_frame,
        )

    if selected_round is None:
        raise RuntimeError("June did not freeze a refinement round")
    buy_rounds = pd.concat(all_audits, ignore_index=True)
    threshold_frontier = pd.concat(all_frontiers, ignore_index=True)
    oof_episodes = _concat_episode_sets(
        [episode_sets["jul_2025"], episode_sets["sep_2025"], episode_sets["nov_2025"]]
    )
    buy_rounds.to_csv(out / BUY_ROUNDS_NAME, index=False)
    threshold_frontier.to_csv(out / THRESHOLD_FRONTIER_NAME, index=False)
    oof_episodes.frame.to_csv(out / EPISODES_NAME, index=False)

    minimum_fit = 1 if smoke else int(sell_raw["minimum_fit_episodes"])
    minimum_validation = 1 if smoke else int(sell_raw["minimum_validation_episodes"])
    july = episode_sets["jul_2025"]
    september = episode_sets["sep_2025"]
    september_symbols = int(september.frame["symbol"].nunique()) if len(september.frame) else 0
    minimum_selection_symbols = 1 if smoke else 2
    if (
        len(july.frame) < minimum_fit
        or len(september.frame) < minimum_validation
        or september_symbols < minimum_selection_symbols
    ):
        return _write_failure(
            out,
            config_path,
            inherited_path,
            config,
            data,
            status="INSUFFICIENT_BUY_SELECTED_EPISODES",
            reason=(
                f"July sell-fit episodes={len(july.frame)} (required {minimum_fit}); "
                f"September selection episodes={len(september.frame)} "
                f"(required {minimum_validation}); symbols={september_symbols} "
                f"(required {minimum_selection_symbols})"
            ),
            smoke=smoke,
            buy_rounds=buy_rounds,
            frontier=threshold_frontier,
            episodes=oof_episodes.frame,
        )

    candidates = _fit_sell_candidates(july, config, smoke=smoke, device=device)
    selected_sell, sell_selection = _sell_selection(
        candidates, september, config, device
    )
    sell_selection.to_csv(out / SELL_SELECTION_NAME, index=False)
    november_constant_action = _select_constant_action(july.surfaces)
    november_spec = fold_specs[2]
    november_evidence = _build_episode_set(
        data,
        config,
        policies["nov_2025"],
        _decision_range(
            data,
            str(november_spec["episode_start"]),
            str(november_spec["episode_end_exclusive"]),
        ),
        fold="nov_2025_evidence_candidates",
        smoke=smoke,
        device=device,
        reservation_minutes=0,
    )
    november_learned = _replay_sell_candidate(
        data, november_evidence, selected_sell, config, device
    )
    november_constant = _trade_frame_from_actions(
        data,
        november_evidence,
        np.full(
            len(november_evidence.frame), november_constant_action, dtype=np.int64
        ),
        model_name="july_fit_constant_action",
    )
    november_start, november_end = _window_time(
        "2025-11-01T00:00:00Z", end="2025-12-01T00:00:00Z"
    )
    starting_cash = float(reporting["starting_cash_usdt"])
    november_learned_metrics = _metrics_by_cost(
        data,
        november_learned,
        start_time=november_start,
        end_time=november_end,
        starting_cash=starting_cash,
    )
    november_constant_metrics = _metrics_by_cost(
        data,
        november_constant,
        start_time=november_start,
        end_time=november_end,
        starting_cash=starting_cash,
    )
    november_gates = _gate_window(
        november_learned_metrics,
        november_constant_metrics,
        minimum_trades=minimum_validation,
    )
    november_learned.to_csv(out / TRADE_NAMES["nov_2025"], index=False)
    november_constant.to_csv(out / NOVEMBER_CONSTANT_NAME, index=False)
    _write_json(
        out / NOVEMBER_METRICS_NAME,
        {
            "learned": november_learned_metrics,
            "july_fit_constant": november_constant_metrics,
            "gates": november_gates,
        },
    )

    final_fit_indices = _decision_range(
        data,
        "2025-04-01T00:00:00Z",
        str(splits["final_buy_fit_end_exclusive"]),
    )
    final_calibration_fit, final_calibration_threshold = _final_calibration_parts(
        data, config, smoke=smoke
    )
    try:
        final_buy, final_audit, final_frontier, final_round = _round_training(
            data,
            config,
            final_fit_indices,
            final_calibration_fit,
            final_calibration_threshold,
            selected_round=selected_round,
            fold="final_apr_nov",
            smoke=smoke,
            device=device,
            minimum_active_days_override=6,
        )
    except ValueError as error:
        if "support" not in str(error):
            raise
        return _write_failure(
            out,
            config_path,
            inherited_path,
            config,
            data,
            status="BUY_LABEL_OR_CALIBRATION_UNSUPPORTED",
            reason=str(error),
            smoke=smoke,
            buy_rounds=buy_rounds,
            frontier=threshold_frontier,
            episodes=oof_episodes.frame,
        )
    if final_round != selected_round:
        raise RuntimeError("final refit changed the June-frozen refinement round")
    buy_rounds = pd.concat((buy_rounds, final_audit), ignore_index=True)
    threshold_frontier = pd.concat(
        (threshold_frontier, final_frontier), ignore_index=True
    )
    buy_rounds.to_csv(out / BUY_ROUNDS_NAME, index=False)
    threshold_frontier.to_csv(out / THRESHOLD_FRONTIER_NAME, index=False)
    final_sell = _fit_named_sell_candidate(
        selected_sell.name,
        oof_episodes,
        config,
        smoke=smoke,
        device=device,
    )
    final_constant_action = _select_constant_action(oof_episodes.surfaces)
    torch.save(
        {
            "model_metadata": final_buy.fit.model.metadata(),
            "state_dict": final_buy.fit.model.state_dict(),
            "feature_scaler": final_buy.fit.feature_scaler.to_dict(),
            "ohlcv_scaler": final_buy.fit.ohlcv_scaler.to_dict(),
            "calibrator": asdict(final_buy.calibrator),
            "threshold": final_buy.threshold,
            "round": final_buy.fit.round_number,
        },
        out / BUY_CHECKPOINT_NAME,
    )
    sell_metadata = _save_sell_checkpoint(out / SELL_CHECKPOINT_NAME, final_sell)
    sources, data_hashes, archives = _source_and_data_hashes(
        config_path, inherited_path, data
    )
    selection: dict[str, object] = {
        "schema_version": "overwiner-after-min-buy-sell-selection.v1",
        "campaign_id": config["campaign_id"],
        "status": "SELECTION_FROZEN_BEFORE_FINAL_AND_CONSUMED_EVIDENCE",
        "smoke": smoke,
        "research_only": True,
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "deployment_ready": False,
        "selected_buy_round": selected_round,
        "fold_buy_thresholds": {
            name: value.threshold for name, value in policies.items()
        },
        "final_buy_threshold": final_buy.threshold,
        "final_buy_calibrator": asdict(final_buy.calibrator),
        "selected_sell_candidate": final_sell.name,
        "sell_model_metadata": sell_metadata,
        "november_constant_action_index": november_constant_action,
        "november_constant_action": asdict(
            default_duration_stop_actions()[november_constant_action]
        ),
        "final_constant_action_index": final_constant_action,
        "final_constant_action": asdict(
            default_duration_stop_actions()[final_constant_action]
        ),
        "oof_episode_counts": {
            name: len(value.frame) for name, value in episode_sets.items()
        },
        "november_gates_recorded_before_final_evidence": november_gates,
        "partial_oof_mining": {
            "coverage": "last_20_percent_of_each_deterministic_fit_sample",
            "rows_outside_block_receive_no_mined_multiplier": True,
            "claim": "partial_oof_not_all_row_oof",
        },
        "source_sha256": sources,
        "data_sha256": data_hashes,
        "archive_sha256": archives,
        "buy_rounds_sha256": _sha256_file(out / BUY_ROUNDS_NAME),
        "threshold_frontier_sha256": _sha256_file(out / THRESHOLD_FRONTIER_NAME),
        "sell_selection_sha256": _sha256_file(out / SELL_SELECTION_NAME),
        "oof_episodes_sha256": _sha256_file(out / EPISODES_NAME),
        "november_learned_trades_sha256": _sha256_file(
            out / TRADE_NAMES["nov_2025"]
        ),
        "november_constant_trades_sha256": _sha256_file(
            out / NOVEMBER_CONSTANT_NAME
        ),
        "november_metrics_sha256": _sha256_file(out / NOVEMBER_METRICS_NAME),
        "oof_contexts_sha256": _sha256_array(oof_episodes.contexts),
        "oof_surfaces_sha256": _sha256_array(oof_episodes.surfaces),
        "buy_checkpoint_sha256": _sha256_file(out / BUY_CHECKPOINT_NAME),
        "sell_checkpoint_sha256": _sha256_file(out / SELL_CHECKPOINT_NAME),
    }
    _write_json(out / SELECTION_NAME, selection)
    _write_json_exclusive(
        out / SELECTION_SEAL_NAME,
        {
            "schema_version": "overwiner-after-min-buy-sell-seal.v1",
            "campaign_id": config["campaign_id"],
            "selection_manifest_sha256": _sha256_file(out / SELECTION_NAME),
            "sealed_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "status": "SELECTION_IMMUTABLY_FROZEN",
        },
    )

    december_indices = _decision_through(
        data,
        str(splits["final_joint_start"]),
        str(splits["final_joint_terminal_decision"]),
    )
    december = _build_episode_set(
        data,
        config,
        final_buy,
        december_indices,
        fold="dec_2025",
        smoke=smoke,
        device=device,
        reservation_minutes=0,
    )
    december_learned = _replay_sell_candidate(
        data, december, final_sell, config, device
    )
    december_constant = _trade_frame_from_actions(
        data,
        december,
        np.full(len(december.frame), final_constant_action, dtype=np.int64),
        model_name="oof_fit_constant_action",
    )
    december_start, december_end = _window_time(
        str(splits["final_joint_start"]),
        terminal_decision=str(splits["final_joint_terminal_decision"]),
    )
    december_learned_metrics = _metrics_by_cost(
        data,
        december_learned,
        start_time=december_start,
        end_time=december_end,
        starting_cash=starting_cash,
    )
    december_constant_metrics = _metrics_by_cost(
        data,
        december_constant,
        start_time=december_start,
        end_time=december_end,
        starting_cash=starting_cash,
    )
    december_gates = _gate_window(
        december_learned_metrics,
        december_constant_metrics,
        minimum_trades=minimum_validation,
    )
    december_learned.to_csv(out / TRADE_NAMES["dec_2025"], index=False)

    _write_json_exclusive(
        out / CONSUMED_OPENED_NAME,
        {
            "schema_version": "overwiner-after-min-consumed-opened.v1",
            "campaign_id": config["campaign_id"],
            "selection_manifest_sha256": _sha256_file(out / SELECTION_NAME),
            "selection_seal_sha256": _sha256_file(out / SELECTION_SEAL_NAME),
            "opened_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "status": "POSTHOC_CONSUMED_DIAGNOSTIC_OPENED_IRREVERSIBLY",
            "may_tune": False,
        },
    )
    consumed_indices = _decision_through(
        data,
        str(splits["consumed_score_start"]),
        str(splits["consumed_score_terminal_decision"]),
    )
    consumed = _build_episode_set(
        data,
        config,
        final_buy,
        consumed_indices,
        fold="consumed_2026h1",
        smoke=smoke,
        device=device,
        reservation_minutes=0,
    )
    consumed_learned = _replay_sell_candidate(
        data, consumed, final_sell, config, device
    )
    consumed_constant = _trade_frame_from_actions(
        data,
        consumed,
        np.full(len(consumed.frame), final_constant_action, dtype=np.int64),
        model_name="oof_fit_constant_action",
    )
    consumed_start, consumed_end = _window_time(
        str(splits["consumed_score_start"]),
        terminal_decision=str(splits["consumed_score_terminal_decision"]),
    )
    consumed_learned.to_csv(out / TRADE_NAMES["consumed_2026h1"], index=False)

    scenario_rows: list[dict[str, object]] = []
    diagnostics: dict[str, object] = {}
    windows = (
        (
            "november_validation_learned",
            november_learned,
            november_start,
            november_end,
        ),
        (
            "november_validation_constant",
            november_constant,
            november_start,
            november_end,
        ),
        (
            "december_final_learned",
            december_learned,
            december_start,
            december_end,
        ),
        (
            "december_final_constant",
            december_constant,
            december_start,
            december_end,
        ),
        (
            "consumed_2026h1_learned",
            consumed_learned,
            consumed_start,
            consumed_end,
        ),
        (
            "consumed_2026h1_constant",
            consumed_constant,
            consumed_start,
            consumed_end,
        ),
    )
    for name, trades, window_start, window_end in windows:
        rows, values = _scenario_metrics(
            data,
            trades,
            scenario=name,
            start_time=window_start,
            end_time=window_end,
            starting_cash=starting_cash,
        )
        scenario_rows.extend(rows)
        diagnostics.update(values)
    pd.DataFrame(scenario_rows).to_csv(out / SCENARIOS_NAME, index=False)
    historical_gates_pass = all(november_gates.values()) and all(
        december_gates.values()
    )
    if smoke:
        status = "SMOKE_PROTOCOL_COMPLETE_NO_TRADING_AUTHORITY"
    elif historical_gates_pass:
        status = "HISTORICAL_CANDIDATE_NOT_DEPLOYABLE"
    else:
        status = "HISTORICAL_GATES_FAILED_NO_TRADE"
    summary: dict[str, object] = {
        "schema_version": "overwiner-after-min-buy-sell-result.v1",
        "campaign_id": config["campaign_id"],
        "status": status,
        "smoke": smoke,
        "research_only": True,
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "deployment_ready": False,
        "post_hoc_consumed_evidence": True,
        "centered_future_values_are_targets_only": True,
        "selected_buy_round": selected_round,
        "fold_buy_thresholds": {
            name: value.threshold for name, value in policies.items()
        },
        "final_buy_threshold": final_buy.threshold,
        "selected_sell_candidate": final_sell.name,
        "november_constant_action": asdict(
            default_duration_stop_actions()[november_constant_action]
        ),
        "final_constant_action": asdict(
            default_duration_stop_actions()[final_constant_action]
        ),
        "episode_counts": {
            **{name: len(value.frame) for name, value in episode_sets.items()},
            "nov_2025_evidence_candidates": len(november_evidence.frame),
            "dec_2025": len(december.frame),
            "consumed_2026h1": len(consumed.frame),
        },
        "november_historical_gates": november_gates,
        "december_historical_gates": december_gates,
        "historical_gates_pass": historical_gates_pass,
        "consumed_diagnostic_may_tune": False,
        "scenario_diagnostics": diagnostics,
        "selection_manifest_sha256": _sha256_file(out / SELECTION_NAME),
        "selection_seal_sha256": _sha256_file(out / SELECTION_SEAL_NAME),
        "consumed_opened_sha256": _sha256_file(out / CONSUMED_OPENED_NAME),
        "elapsed_seconds": time.monotonic() - started,
        "limitations": [
            "The centered two-hour minimum and best future return are hindsight targets only.",
            "Threshold selection uses support and label precision, not oracle target return.",
            "Hard-negative mining is partial OOF on the held-out last 20% block only.",
            "Candle replay omits spread, slippage, impact, latency, and missed fills.",
            "All evidence is consumed project history and cannot authorize deployment.",
            "No paper, testnet, or mainnet order path exists in this campaign.",
        ],
    }
    _write_json(out / SUMMARY_NAME, summary)
    _write_artifact_manifest(out)
    return summary


def main() -> int:
    args = _parser().parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    config = _load_config(args.config)
    reporting = _mapping(config["reporting"], "reporting")
    canonical_out = Path(str(reporting["output_dir"]))
    if args.smoke and (args.out is None or args.out == canonical_out):
        raise SystemExit("smoke mode requires an explicit noncanonical --out directory")
    inherited_path = Path(str(_mapping(config["data"], "data")["inherited_config"]))
    inherited = base._load_config(inherited_path)
    if tuple(_mapping(inherited["data"], "inherited data")["symbols"]) != FROZEN_SYMBOLS:
        raise ValueError("inherited loader universe differs from the frozen campaign")
    data = base._load_campaign_data(inherited, args.workers)
    validation = _validate_data_contract(config, data)
    if args.validate_only:
        print(
            json.dumps(
                {
                    "status": "VALID_AFTER_MIN_RESEARCH_INPUTS_NO_TRAINING",
                    "campaign_id": config["campaign_id"],
                    "operational_action": "NO_TRADE",
                    "validation": validation,
                },
                indent=2,
                sort_keys=True,
                default=str,
            ),
            flush=True,
        )
        return 0
    out = args.out or canonical_out
    out.mkdir(parents=True, exist_ok=False)
    result = _run_campaign(
        args.config,
        inherited_path,
        config,
        data,
        out,
        smoke=args.smoke,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "campaign_id": result["campaign_id"],
                "operational_action": result["operational_action"],
                "output_dir": str(out),
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
