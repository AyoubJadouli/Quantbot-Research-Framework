#!/usr/bin/env python3
"""Evaluate six frozen forced-30-minute policies before December.

This is a bounded, post-hoc research runner.  It replays already-frozen small-GRU
checkpoints and has no broker, order, credential, or live-exchange dependency.
"""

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
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantbot.ml.overwiner import TrainOnlyRobustScaler
from quantbot.ml.overwiner_cadence30 import (
    BOOTSTRAP_CONFIDENCE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    POLICY_NAMES,
    Cadence30ActionSpace,
    Cadence30FoldArrays,
    Cadence30PolicyResult,
    evaluate_all_policies,
    interpretation_oracle_summary,
    terminal_status,
)
from quantbot.ml.overwiner_small_gru import (
    SmallGRUConfig,
    SmallGRUExpectedNet,
    trainable_parameter_count,
)
from scripts import screen_overwiner_architectures as base

HARD_PREFIX_CEILING = 351_360
DECISION_INTERVAL_MINUTES = 30
MAXIMUM_EXIT_OFFSET_MINUTES = 29
FIT_SAMPLES_PER_FOLD = 4_096
FIT_SEED = 20_260_760
RETURN15_FEATURE_INDEX = 2
RETURN60_FEATURE_INDEX = 4
EXPECTED_PARAMETER_COUNT = 13_696
EXPECTED_ELIGIBLE_ACTIONS = 76
REFERENCE_SUMMARY_SHA256 = (
    "4cac08a0e5daa96b0e4ab111073164b292e2ace78cbdab6c6220584fdbca22a2"
)
EXPECTED_CHECKPOINT_HASHES = {
    "july": "376dea355888a668a3d790fe2a4b8f028b05065ffcaa8e6561b311a6b573870c",
    "september": "becfaff2e4c81c35ab402629f664556a7c136b4aea11ab6e1471f8831aa1e34d",
    "november": "0130f8a870468b1e73aa4c8d45352cfda582b7ae31af903b60cf897e08365107",
}
SOURCE_PATHS = (
    Path(__file__),
    Path("src/quantbot/ml/overwiner_cadence30.py"),
    Path("src/quantbot/ml/overwiner_small_gru.py"),
    Path("scripts/screen_overwiner_small_gru.py"),
    Path("scripts/screen_overwiner_architectures.py"),
    Path("src/quantbot/ml/overwiner_architecture_screen.py"),
    Path("src/quantbot/ml/overwiner_architecture_stats.py"),
    Path("src/quantbot/ml/overwiner.py"),
    Path("src/quantbot/ml/overwiner_action_utility.py"),
    Path("src/quantbot/ml/overwiner_model.py"),
)


@dataclass(frozen=True)
class Cadence30FoldSpec:
    fold_id: str
    fit_start: int
    fit_stop: int
    validation_start: int
    validation_stop: int
    expected_slots: int
    expected_days: int

    def positions(self) -> np.ndarray:
        values = np.arange(
            self.validation_start,
            self.validation_stop,
            DECISION_INTERVAL_MINUTES,
            dtype=np.int64,
        )
        if len(values) != self.expected_slots:
            raise RuntimeError(f"{self.fold_id} slot count changed")
        return values

    def checkpoint_fold(self) -> dict[str, object]:
        # Plan 0051 withheld the final 68 minutes from surface-loss validation.
        validation_stop = {
            "july": 175_612,
            "september": 263_452,
            "november": 351_292,
        }[self.fold_id]
        return {
            "fold_id": self.fold_id,
            "fit_start": self.fit_start,
            "fit_stop": self.fit_stop,
            "validation_start": self.validation_start,
            "validation_stop": validation_stop,
        }


FROZEN_FOLDS = (
    Cadence30FoldSpec("july", 0, 130_972, 131_040, 175_680, 1_488, 31),
    Cadence30FoldSpec("september", 0, 220_252, 220_320, 263_520, 1_440, 30),
    Cadence30FoldSpec("november", 0, 308_092, 308_160, 351_360, 1_440, 30),
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Replay six post-hoc forced-30-minute policies before December. "
            "Research only; operational output is always NO_TRADE."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/overwiner-cadence30.research.yaml"),
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-folds", type=int)
    parser.add_argument("--max-slots", type=int)
    parser.add_argument("--validate-only", action="store_true")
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
        raise ValueError(f"cadence30 {name} contract changed")


def _load_config(path: Path) -> dict[str, Any]:
    config = _mapping(yaml.safe_load(path.read_text(encoding="utf-8")), "config")
    _expect_exact(
        config.get("campaign_id"),
        "overwiner_forced_30minute_cadence_posthoc_v1",
        "campaign",
    )
    _expect_exact(config.get("mode"), "research_only_no_orders", "mode")
    _expect_exact(
        config.get("base_dataset_dir"),
        "data/processed/overwiner-15m-1m",
        "base dataset",
    )
    _expect_exact(
        config.get("action_price_store_dir"),
        "data/processed/overwiner-15m-1m-set-v1",
        "action store",
    )
    _expect_exact(
        config.get("results_dir"),
        "labs/results/overwiner-cadence30",
        "results directory",
    )
    _expect_exact(
        _mapping(config.get("post_hoc"), "post_hoc"),
        {
            "requested_after_plan0051_results": True,
            "exploratory_only": True,
            "prospective_confirmation_required": True,
        },
        "post-hoc",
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
            "december_access_forbidden": True,
            "january_access_forbidden": True,
            "target_arrays_never_become_features": True,
        },
        "safety",
    )
    _expect_exact(
        _mapping(config.get("prefix"), "prefix"),
        {
            "row_ceiling_exclusive": HARD_PREFIX_CEILING,
            "expected_first_timestamp": "2025-04-01T00:00:00",
            "expected_last_timestamp": "2025-11-30T23:59:00",
        },
        "prefix",
    )
    inputs = _mapping(config.get("inputs"), "inputs")
    _expect_exact(
        inputs.get("small_gru_run"),
        "labs/results/overwiner-small-gru-screen/full-20260703-v1",
        "reference run path",
    )
    _expect_exact(
        inputs.get("small_gru_summary"),
        "labs/results/overwiner-small-gru-screen/full-20260703-v1/summary.json",
        "reference summary path",
    )
    _expect_exact(
        inputs.get("small_gru_summary_sha256"),
        REFERENCE_SUMMARY_SHA256,
        "reference summary hash",
    )
    checkpoint_rows = _mapping(inputs.get("checkpoints"), "checkpoints")
    for fold_id, expected_hash in EXPECTED_CHECKPOINT_HASHES.items():
        row = _mapping(checkpoint_rows.get(fold_id), f"checkpoint {fold_id}")
        _expect_exact(row.get("sha256"), expected_hash, f"{fold_id} checkpoint hash")
        expected_path = (
            "labs/results/overwiner-small-gru-screen/full-20260703-v1/"
            f"checkpoint-{fold_id}-small_gru.pt"
        )
        _expect_exact(row.get("path"), expected_path, f"{fold_id} checkpoint path")
    parsed_folds = tuple(
        Cadence30FoldSpec(
            fold_id=str(_mapping(row, "fold")["fold_id"]),
            fit_start=int(_mapping(row, "fold")["fit_start"]),
            fit_stop=int(_mapping(row, "fold")["fit_stop"]),
            validation_start=int(_mapping(row, "fold")["validation_start"]),
            validation_stop=int(_mapping(row, "fold")["validation_stop"]),
            expected_slots=int(_mapping(row, "fold")["expected_slots"]),
            expected_days=int(_mapping(row, "fold")["expected_days"]),
        )
        for row in _sequence(config.get("folds"), "folds")
    )
    _expect_exact(parsed_folds, FROZEN_FOLDS, "fold")
    _expect_exact(
        _mapping(config.get("data"), "data"),
        {
            "pair_count": 10,
            "feature_count": 44,
            "action_count": 140,
            "lookback_rows": 128,
            "base_round_trip_cost_bps": 21.0,
            "additional_stress_bps": 10.0,
            "fit_target_clip_bps": 500.0,
            "fit_samples_per_fold": FIT_SAMPLES_PER_FOLD,
            "fit_seed": FIT_SEED,
            "return15_feature_index": RETURN15_FEATURE_INDEX,
            "return15_feature_name": "return_15_bps",
            "return60_feature_index": RETURN60_FEATURE_INDEX,
            "return60_feature_name": "return_60_bps",
        },
        "data",
    )
    _expect_exact(
        _mapping(config.get("policy"), "policy"),
        {
            "names": list(POLICY_NAMES),
            "decision_interval_minutes": DECISION_INTERVAL_MINUTES,
            "maximum_exit_offset_minutes": MAXIMUM_EXIT_OFFSET_MINUTES,
            "one_fully_funded_slot": True,
            "force_one_reservation_per_slot": True,
            "tie_break": "lowest_pair_then_lowest_action_id",
        },
        "policy",
    )
    _expect_exact(
        _mapping(config.get("gate"), "gate"),
        {
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "one_sided_confidence": BOOTSTRAP_CONFIDENCE,
            "minimum_stressed_mean_net_bps": 0.0,
            "minimum_fold_stressed_mean_net_bps": 0.0,
            "minimum_fold_stressed_compounded_return_bps": 0.0,
            "maximum_fold_drawdown_bps": 1000.0,
            "maximum_symbol_trade_share": 0.35,
            "exact_trades_per_complete_utc_day": 48,
        },
        "gate",
    )
    _expect_exact(
        _mapping(config.get("runtime"), "runtime"),
        {
            "prediction_batch_size": 256,
            "fit_target_batch_size": 256,
            "torch_threads": 8,
            "device": "cpu",
        },
        "runtime",
    )
    _expect_exact(
        _mapping(config.get("reporting"), "reporting"),
        {
            "persist_trade_csv": True,
            "persist_predictions": False,
            "persist_training_windows": False,
            "persist_full_action_cube": False,
        },
        "reporting",
    )
    return config


def _timestamp_ns(text: str) -> int:
    return int(np.datetime64(text, "ns").astype(np.int64))


def _validation_positions(fold: Cadence30FoldSpec) -> np.ndarray:
    positions = fold.positions()
    if int(positions[0]) != fold.validation_start:
        raise RuntimeError("cadence grid start changed")
    if int(positions[-1]) + MAXIMUM_EXIT_OFFSET_MINUTES >= fold.validation_stop:
        raise RuntimeError("cadence grid target crosses its complete month")
    if np.any(np.diff(positions) != DECISION_INTERVAL_MINUTES):
        raise RuntimeError("cadence grid must remain exactly 30 minutes")
    return positions


def _validate_data(
    data: base.ScreenData,
    action_space: Cadence30ActionSpace,
) -> dict[str, object]:
    timestamps = np.asarray(data.timestamps, dtype=np.int64)
    if len(timestamps) != HARD_PREFIX_CEILING:
        raise ValueError("bounded data must stop at the hard pre-December ceiling")
    if int(timestamps[0]) != _timestamp_ns("2025-04-01T00:00:00"):
        raise ValueError("bounded data starts at an unexpected timestamp")
    if int(timestamps[-1]) != _timestamp_ns("2025-11-30T23:59:00"):
        raise ValueError("bounded data must end before December")
    if not bool(np.all(np.diff(timestamps) == base.ONE_MINUTE_NS)):
        raise ValueError("bounded timestamps must be a contiguous one-minute grid")
    if not bool(np.isfinite(np.asarray(data.features)).all()):
        raise ValueError("bounded causal features contain non-finite values")
    if not bool(np.asarray(data.availability, dtype=bool).all()):
        raise ValueError("forced cadence requires every pair and feature window")
    if data.feature_names[RETURN15_FEATURE_INDEX] != "return_15_bps":
        raise ValueError("return15 feature index/name changed")
    if data.feature_names[RETURN60_FEATURE_INDEX] != "return_60_bps":
        raise ValueError("return60 feature index/name changed")
    eligible = np.asarray(action_space.eligible_action_indices, dtype=np.int64)
    if eligible.shape != (EXPECTED_ELIGIBLE_ACTIONS,):
        raise ValueError("eligible <=29-minute action count changed")
    if not np.array_equal(eligible, np.sort(eligible)):
        raise ValueError("eligible action indices must remain sorted")
    exits = data.coordinates.exit_offset_minutes.astype(np.int64, copy=False)
    if np.any(exits[eligible] > MAXIMUM_EXIT_OFFSET_MINUTES):
        raise ValueError("ineligible action entered the cadence action space")
    excluded = np.setdiff1d(np.arange(len(exits), dtype=np.int64), eligible)
    if len(excluded) and np.any(exits[excluded] <= MAXIMUM_EXIT_OFFSET_MINUTES):
        raise ValueError("eligible action was omitted from the cadence action space")
    fold_rows: list[dict[str, object]] = []
    for fold in FROZEN_FOLDS:
        positions = _validation_positions(fold)
        maximum_target_row = int(positions[-1] + int(exits[eligible].max()))
        if maximum_target_row >= HARD_PREFIX_CEILING:
            raise ValueError("eligible cadence target crosses the numeric ceiling")
        fold_rows.append(
            {
                "fold_id": fold.fold_id,
                "slots": len(positions),
                "complete_utc_days": fold.expected_days,
                "first_decision_row": int(positions[0]),
                "last_decision_row": int(positions[-1]),
                "maximum_target_row": maximum_target_row,
            }
        )
    return {
        "rows": len(timestamps),
        "hard_prefix_ceiling_exclusive": HARD_PREFIX_CEILING,
        "december_opened": False,
        "january_opened": False,
        "return15_feature": {"index": 2, "name": data.feature_names[2]},
        "return60_feature": {"index": 4, "name": data.feature_names[4]},
        "eligible_actions": len(eligible),
        "folds": fold_rows,
    }


def _array_digest(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for values in arrays:
        contiguous = np.ascontiguousarray(values)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(json.dumps(list(contiguous.shape)).encode("ascii"))
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _source_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in SOURCE_PATHS:
        resolved = path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"cadence30 source is missing: {resolved}")
        hashes[str(resolved)] = base._sha256_file(resolved)
    return hashes


def _manifest_hashes(config: Mapping[str, object]) -> dict[str, str]:
    paths = (
        Path(str(config["base_dataset_dir"])) / "array-manifest.json",
        Path(str(config["action_price_store_dir"])) / "manifest.json",
    )
    return {str(path.resolve()): base._sha256_file(path.resolve()) for path in paths}


def _reference_summary(config: Mapping[str, object]) -> dict[str, Any]:
    inputs = _mapping(config.get("inputs"), "inputs")
    path = Path(str(inputs["small_gru_summary"]))
    observed = base._sha256_file(path)
    if observed != REFERENCE_SUMMARY_SHA256:
        raise ValueError("frozen Plan0051 summary SHA-256 mismatch")
    payload = base._read_json(path, "Plan0051 summary")
    if payload.get("status") != "EXPLORATORY_SMALL_GRU_REJECTED":
        raise ValueError("Plan0051 reference status changed")
    if payload.get("smoke") is not False:
        raise ValueError("Plan0051 checkpoints must come from a full run")
    if payload.get("operational_action") != "NO_TRADE":
        raise ValueError("Plan0051 reference lost its NO_TRADE boundary")
    if payload.get("december_opened") is not False or payload.get("january_opened") is not False:
        raise ValueError("Plan0051 reference opened a forbidden period")
    checkpoint_hashes = _mapping(payload.get("checkpoint_sha256"), "checkpoint hashes")
    for fold_id, expected in EXPECTED_CHECKPOINT_HASHES.items():
        if checkpoint_hashes.get(f"checkpoint-{fold_id}-small_gru.pt") != expected:
            raise ValueError("Plan0051 checkpoint hash list changed")
    return payload


def _reference_summary_hash(config: Mapping[str, object]) -> str:
    inputs = _mapping(config.get("inputs"), "inputs")
    path = Path(str(inputs["small_gru_summary"]))
    observed = base._sha256_file(path)
    if observed != REFERENCE_SUMMARY_SHA256:
        raise ValueError("frozen Plan0051 summary SHA-256 mismatch")
    return observed


def _checkpoint_row(config: Mapping[str, object], fold_id: str) -> dict[str, Any]:
    inputs = _mapping(config.get("inputs"), "inputs")
    rows = _mapping(inputs.get("checkpoints"), "checkpoints")
    return _mapping(rows.get(fold_id), f"checkpoint {fold_id}")


def _checkpoint_hashes(config: Mapping[str, object]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for fold_id, expected in EXPECTED_CHECKPOINT_HASHES.items():
        path = Path(str(_checkpoint_row(config, fold_id)["path"]))
        observed = base._sha256_file(path)
        if observed != expected:
            raise ValueError(f"{fold_id} frozen checkpoint SHA-256 mismatch")
        hashes[str(path.resolve())] = observed
    return hashes


def _verify_recorded_file_hashes(recorded: object, name: str) -> None:
    rows = _mapping(recorded, name)
    for raw_path, expected in rows.items():
        path = Path(raw_path)
        if not path.is_file() or base._sha256_file(path) != str(expected):
            raise ValueError(f"checkpoint {name} provenance mismatch: {path}")


def _load_checkpoint(
    config: Mapping[str, object],
    fold: Cadence30FoldSpec,
    data: base.ScreenData,
    current_prefix_hashes: Mapping[str, str],
) -> tuple[SmallGRUExpectedNet, TrainOnlyRobustScaler, dict[str, object]]:
    row = _checkpoint_row(config, fold.fold_id)
    path = Path(str(row["path"]))
    expected_hash = str(row["sha256"])
    if base._sha256_file(path) != expected_hash:
        raise ValueError(f"{fold.fold_id} frozen checkpoint SHA-256 mismatch")
    payload = cast(dict[str, Any], torch.load(path, map_location="cpu", weights_only=False))
    if payload.get("model_name") != "small_gru":
        raise ValueError("checkpoint model family changed")
    if payload.get("fold") != fold.checkpoint_fold():
        raise ValueError("checkpoint fold geometry changed")
    required = {
        "hard_prefix_ceiling_exclusive": HARD_PREFIX_CEILING,
        "parameter_count": EXPECTED_PARAMETER_COUNT,
        "fit_samples": FIT_SAMPLES_PER_FOLD,
        "seed": FIT_SEED,
        "research_only": True,
        "post_hoc_exploratory_only": True,
        "trade_authorized": False,
        "operational_action": "NO_TRADE",
        "december_opened": False,
        "january_opened": False,
    }
    for key, expected in required.items():
        if payload.get(key) != expected:
            raise ValueError(f"unsafe or changed checkpoint field: {key}")
    if payload.get("symbols") != list(data.symbols) or payload.get(
        "feature_names"
    ) != list(data.feature_names):
        raise ValueError("checkpoint schema differs from bounded data")
    if _mapping(payload.get("prefix_hashes"), "checkpoint prefix hashes") != dict(
        current_prefix_hashes
    ):
        raise ValueError("checkpoint prefix hashes differ from current bounded arrays")
    _verify_recorded_file_hashes(payload.get("source_hashes"), "source hashes")
    _verify_recorded_file_hashes(payload.get("configuration_hashes"), "configuration hashes")
    _verify_recorded_file_hashes(payload.get("dataset_manifest_hashes"), "manifest hashes")

    fit_positions = base._fit_positions(
        base.FoldSpec(
            fold.fold_id,
            fold.fit_start,
            fold.fit_stop,
            fold.validation_start,
            cast(int, fold.checkpoint_fold()["validation_stop"]),
        ),
        sample_count=FIT_SAMPLES_PER_FOLD,
        seed=FIT_SEED,
    )
    fit_hash = _array_digest(fit_positions)
    if payload.get("fit_position_sha256") != fit_hash:
        raise ValueError("checkpoint fit positions cannot be reproduced")
    median = cast(torch.Tensor, payload["scaler_median"]).detach().cpu().numpy()
    scale = cast(torch.Tensor, payload["scaler_scale"]).detach().cpu().numpy()
    if median.shape != (10, 44) or scale.shape != (10, 44):
        raise ValueError("checkpoint scaler shape changed")
    if not bool(np.isfinite(median).all() and np.isfinite(scale).all() and np.all(scale > 0.0)):
        raise ValueError("checkpoint scaler is non-finite or non-positive")
    if payload.get("scaler_sha256") != _array_digest(median, scale):
        raise ValueError("checkpoint scaler digest mismatch")
    scaler = TrainOnlyRobustScaler(
        median=np.array(median, dtype=np.float32, copy=True),
        scale=np.array(scale, dtype=np.float32, copy=True),
        clip=float(payload["scaler_clip"]),
    )
    model_config = SmallGRUConfig(
        seed=FIT_SEED,
        context_dropout=0.10,
        target_scale_bps=100.0,
    )
    model = SmallGRUExpectedNet(model_config, data.coordinates)
    model.load_state_dict(cast(dict[str, torch.Tensor], payload["state_dict"]), strict=True)
    model.eval()
    if trainable_parameter_count(model) != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError("checkpoint replay parameter count changed")
    for name, value in model.state_dict().items():
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError(f"checkpoint tensor is non-finite: {name}")
    provenance = {
        "path": str(path),
        "sha256": expected_hash,
        "fit_position_sha256": fit_hash,
        "scaler_sha256": str(payload["scaler_sha256"]),
        "source_hashes": payload["source_hashes"],
        "configuration_hashes": payload["configuration_hashes"],
        "dataset_manifest_hashes": payload["dataset_manifest_hashes"],
    }
    return model, scaler, provenance


def _eligible_target_surfaces(
    data: base.ScreenData,
    positions: np.ndarray,
    action_space: Cadence30ActionSpace,
) -> np.ndarray:
    """Compute only <=29-minute targets; never materialize the 68-minute cube."""

    rows = np.asarray(positions, dtype=np.int64)
    if rows.ndim != 1 or len(rows) == 0:
        raise ValueError("target positions must be a non-empty one-dimensional array")
    eligible = np.asarray(action_space.eligible_action_indices, dtype=np.int64)
    delays = data.coordinates.entry_delay_minutes[eligible].astype(np.int64, copy=False)
    exits = data.coordinates.exit_offset_minutes[eligible].astype(np.int64, copy=False)
    entry_rows = rows[:, None] + delays[None, :] + 1
    exit_rows = rows[:, None] + exits[None, :]
    if int(rows.min()) < 0:
        raise IndexError("target decision precedes the bounded prefix")
    if np.any(exits > MAXIMUM_EXIT_OFFSET_MINUTES):
        raise ValueError("target helper received an ineligible action")
    if np.any(entry_rows > exit_rows):
        raise ValueError("delayed entry occurs after the declared exit")
    if int(entry_rows.max()) >= HARD_PREFIX_CEILING or int(exit_rows.max()) >= HARD_PREFIX_CEILING:
        raise IndexError("eligible target crosses the pre-December ceiling")
    entry = np.asarray(data.open_prices[entry_rows], dtype=np.float64).transpose(0, 2, 1)
    close = np.asarray(data.close_prices[exit_rows], dtype=np.float64).transpose(0, 2, 1)
    if not bool(
        np.isfinite(entry).all()
        and np.isfinite(close).all()
        and np.all(entry > 0.0)
        and np.all(close > 0.0)
    ):
        raise ValueError("eligible cadence prices must be positive and finite")
    targets = (close / entry - 1.0) * 10_000.0 - 21.0
    if not bool(np.isfinite(targets).all()):
        raise FloatingPointError("eligible cadence target is non-finite")
    return targets.astype(np.float32)


def _fit_constant(
    data: base.ScreenData,
    fold: Cadence30FoldSpec,
    action_space: Cadence30ActionSpace,
    *,
    batch_size: int,
) -> tuple[np.ndarray, str]:
    base_fold = base.FoldSpec(
        fold.fold_id,
        fold.fit_start,
        fold.fit_stop,
        fold.validation_start,
        cast(int, fold.checkpoint_fold()["validation_stop"]),
    )
    positions = base._fit_positions(
        base_fold,
        sample_count=FIT_SAMPLES_PER_FOLD,
        seed=FIT_SEED,
    )
    eligible_count = len(action_space.eligible_action_indices)
    sums = np.zeros((10, eligible_count), dtype=np.float64)
    consumed = 0
    for start in range(0, len(positions), batch_size):
        target = _eligible_target_surfaces(
            data,
            positions[start : start + batch_size],
            action_space,
        )
        sums += np.clip(target, -500.0, 500.0).sum(axis=0)
        consumed += len(target)
    if consumed != FIT_SAMPLES_PER_FOLD:
        raise RuntimeError("fit constant did not consume the frozen 4,096 positions")
    values = (sums / consumed).astype(np.float32)
    if not bool(np.isfinite(values).all()):
        raise FloatingPointError("fit constant is non-finite")
    return values, _array_digest(positions)


def _predict_eligible(
    model: SmallGRUExpectedNet,
    data: base.ScreenData,
    scaler: TrainOnlyRobustScaler,
    positions: np.ndarray,
    action_space: Cadence30ActionSpace,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    # The frozen predictor emits its fixed 140-action head.  Only the <=29-minute
    # columns are retained in memory and no prediction artifact is persisted.
    predicted = base._predict(
        model,
        data,
        scaler,
        positions,
        batch_size=batch_size,
        device=device,
    )
    eligible = np.asarray(action_space.eligible_action_indices, dtype=np.int64)
    values = np.array(predicted[:, :, eligible], dtype=np.float32, copy=True)
    del predicted
    if values.shape != (len(positions), 10, len(eligible)):
        raise RuntimeError("eligible GRU prediction shape changed")
    if not bool(np.isfinite(values).all()):
        raise FloatingPointError("eligible GRU predictions are non-finite")
    return values


def _build_fold_arrays(
    data: base.ScreenData,
    fold: Cadence30FoldSpec,
    action_space: Cadence30ActionSpace,
    model: SmallGRUExpectedNet,
    scaler: TrainOnlyRobustScaler,
    *,
    positions: np.ndarray,
    prediction_batch_size: int,
    fit_batch_size: int,
    device: torch.device,
) -> tuple[Cadence30FoldArrays, dict[str, object]]:
    lookback_rows = np.arange(128, dtype=np.int64)
    window_rows = positions[:, None] - (127 - lookback_rows)[None, :]
    available = np.asarray(data.availability[window_rows], dtype=bool)
    if int(window_rows.min()) < 0 or not bool(available.all()):
        raise ValueError("cadence decision has a missing or out-of-prefix feature window")
    predicted = _predict_eligible(
        model,
        data,
        scaler,
        positions,
        action_space,
        batch_size=prediction_batch_size,
        device=device,
    )
    constant, fit_position_hash = _fit_constant(
        data,
        fold,
        action_space,
        batch_size=fit_batch_size,
    )
    realized = _eligible_target_surfaces(data, positions, action_space)
    current_features = np.asarray(data.features[positions], dtype=np.float32)
    return15 = np.array(
        current_features[:, :, RETURN15_FEATURE_INDEX],
        dtype=np.float64,
        copy=True,
    )
    return60 = np.array(
        current_features[:, :, RETURN60_FEATURE_INDEX],
        dtype=np.float64,
        copy=True,
    )
    timestamps = np.array(data.timestamps[positions], dtype=np.int64, copy=True)
    arrays = Cadence30FoldArrays(
        fold_id=fold.fold_id,
        timestamps_ns=timestamps,
        small_gru_expected_net_bps=predicted,
        fit_constant_net_bps=constant,
        return15=return15,
        return60=return60,
        realized_net_bps=realized,
    )
    evidence = {
        "fold_id": fold.fold_id,
        "slots": len(positions),
        "first_decision_row": int(positions[0]),
        "last_decision_row": int(positions[-1]),
        "maximum_target_row": int(
            positions[-1]
            + np.max(data.coordinates.exit_offset_minutes[action_space.eligible_action_indices])
        ),
        "position_sha256": _array_digest(positions),
        "fit_position_sha256": fit_position_hash,
        "fit_constant_sha256": _array_digest(constant),
    }
    return arrays, evidence


def _json_safe(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _json_safe(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        # Result summaries must never accidentally persist model surfaces.
        if value.ndim != 1 or len(value) > 100:
            raise ValueError("large arrays cannot be serialized into cadence30 summary JSON")
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("summary contains a non-finite number")
    return value


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        raise ValueError("trade CSV cannot be empty")
    fieldnames = sorted({str(key) for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _trade_rows(
    results: Sequence[Cadence30PolicyResult],
    data: base.ScreenData,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for result in results:
        for fold in result.folds:
            for slot, trade in enumerate(fold.trades):
                delay = int(data.coordinates.entry_delay_minutes[trade.action_index])
                entry_timestamp = trade.decision_time_ns + (delay + 1) * base.ONE_MINUTE_NS
                rows.append(
                    {
                        "policy": result.policy_name,
                        "fold_id": fold.fold_id,
                        "slot_index": slot,
                        "decision_timestamp_ns": trade.decision_time_ns,
                        "entry_timestamp_ns": entry_timestamp,
                        "exit_timestamp_ns": trade.exit_time_ns,
                        "pair_index": trade.pair_index,
                        "symbol": data.symbols[trade.pair_index],
                        "eligible_action_position": trade.eligible_action_position,
                        "action_index": trade.action_index,
                        "action_id": trade.action_id,
                        "entry_delay_minutes": delay,
                        "actual_exit_offset_minutes": trade.exit_offset_minutes,
                        "realized_net_bps_after_21bps": trade.realized_net_bps,
                        "stressed_net_bps_after_21plus10bps": trade.stressed_net_bps,
                    }
                )
    return rows


def _compact_policy_result(result: Cadence30PolicyResult) -> dict[str, object]:
    return {
        "policy_name": result.policy_name,
        "folds": [
            {
                "fold_id": fold.fold_id,
                "trades": len(fold.trades),
                "base_performance": asdict(fold.base_performance),
                "stressed_performance": asdict(fold.stressed_performance),
                "complete_30minute_cadence": fold.complete_30minute_cadence,
                "non_overlapping": fold.non_overlapping,
            }
            for fold in result.folds
        ],
        "pooled_base_performance": asdict(result.pooled_base_performance),
        "pooled_stressed_performance": asdict(result.pooled_stressed_performance),
        "stressed_daily_bootstrap": asdict(result.stressed_daily_bootstrap),
        "gate": asdict(result.gate),
        "research_only": result.research_only,
        "trade_authorized": result.trade_authorized,
        "operational_action": result.operational_action,
    }


def _terminal_status(*, smoke: bool, results: Sequence[Cadence30PolicyResult]) -> str:
    if smoke:
        return "SMOKE_COMPLETED_NO_INTERPRETATION"
    return terminal_status(results)


def _validate_smoke_slots(
    active_folds: Sequence[Cadence30FoldSpec],
    max_slots: int | None,
) -> None:
    if max_slots is not None and (
        max_slots < 48
        or max_slots % 48 != 0
        or any(max_slots > fold.expected_slots for fold in active_folds)
    ):
        raise ValueError(
            "max-slots must be a positive multiple of 48 no larger than every active fold"
        )


def main() -> int:
    args = _parser().parse_args()
    started = datetime.now(UTC)
    monotonic_start = time.monotonic()
    config = _load_config(args.config)
    configuration_hashes = {
        str(args.config.resolve()): base._sha256_file(args.config.resolve())
    }
    source_hashes = _source_hashes()
    manifest_hashes = _manifest_hashes(config)
    checkpoint_hashes = _checkpoint_hashes(config)
    reference_summary_hash = _reference_summary_hash(config)
    reference = _reference_summary(config)
    data = base._load_data(config)
    action_space = Cadence30ActionSpace.from_exit_offsets(
        data.coordinates.exit_offset_minutes
    )
    validation = _validate_data(data, action_space)
    prefix_hashes = base._prefix_hashes(data)
    if _mapping(reference.get("prefix_hashes"), "reference prefix hashes") != prefix_hashes:
        raise ValueError("Plan0051 prefix hashes differ from current bounded arrays")

    checkpoint_provenance: dict[str, object] = {}
    replayed: dict[str, tuple[SmallGRUExpectedNet, TrainOnlyRobustScaler]] = {}
    for fold in FROZEN_FOLDS:
        model, scaler, provenance = _load_checkpoint(
            config,
            fold,
            data,
            prefix_hashes,
        )
        # Validate-only still performs a strict one-window causal replay but does
        # not construct any realized return or policy metric.
        first_position = np.asarray([fold.validation_start], dtype=np.int64)
        probe = _predict_eligible(
            model,
            data,
            scaler,
            first_position,
            action_space,
            batch_size=1,
            device=torch.device("cpu"),
        )
        provenance["replay_probe_sha256"] = _array_digest(probe)
        checkpoint_provenance[fold.fold_id] = provenance
        replayed[fold.fold_id] = (model, scaler)

    if args.validate_only:
        print(
            json.dumps(
                {
                    "status": "VALID_CADENCE30_PREDECEMBER_PREFIX_NO_EVIDENCE",
                    "operational_action": "NO_TRADE",
                    "validation": validation,
                    "checkpoint_sha256": EXPECTED_CHECKPOINT_HASHES,
                    "eligible_actions": len(action_space.eligible_action_indices),
                    "december_opened": False,
                    "january_opened": False,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    max_folds = len(FROZEN_FOLDS) if args.max_folds is None else args.max_folds
    if not 1 <= max_folds <= len(FROZEN_FOLDS):
        raise ValueError("max-folds must be between one and three")
    active_specs = FROZEN_FOLDS[:max_folds]
    max_slots = None if args.max_slots is None else args.max_slots
    _validate_smoke_slots(active_specs, max_slots)
    smoke = max_folds != len(FROZEN_FOLDS) or max_slots is not None
    runtime = _mapping(config.get("runtime"), "runtime")
    torch.set_num_threads(int(runtime["torch_threads"]))
    device = torch.device(str(runtime["device"]))
    if device.type != "cpu":
        raise ValueError("cadence30 runner is CPU-only")

    output = args.out or Path(str(config["results_dir"])) / started.strftime(
        "run-%Y%m%dT%H%M%SZ"
    )
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "resolved-config.json", config)
    resolved_configuration_hash = base._sha256_file(output / "resolved-config.json")
    configuration_hashes[str((output / "resolved-config.json").resolve())] = (
        resolved_configuration_hash
    )
    _write_json(output / "configuration-hashes.json", configuration_hashes)
    _write_json(output / "validation.json", validation)
    _write_json(output / "source-hashes.json", source_hashes)
    _write_json(output / "manifest-hashes.json", manifest_hashes)
    _write_json(output / "prefix-hashes.json", prefix_hashes)
    _write_json(output / "checkpoint-provenance.json", checkpoint_provenance)
    _write_json(output / "checkpoint-hashes.json", checkpoint_hashes)

    fold_arrays: list[Cadence30FoldArrays] = []
    fold_evidence: list[dict[str, object]] = []
    for fold in active_specs:
        positions = _validation_positions(fold)
        if max_slots is not None:
            positions = positions[: min(max_slots, len(positions))]
        model, scaler = replayed[fold.fold_id]
        arrays, evidence = _build_fold_arrays(
            data,
            fold,
            action_space,
            model,
            scaler,
            positions=positions,
            prediction_batch_size=int(runtime["prediction_batch_size"]),
            fit_batch_size=int(runtime["fit_target_batch_size"]),
            device=device,
        )
        fold_arrays.append(arrays)
        fold_evidence.append(evidence)
        del model, scaler

    results = evaluate_all_policies(tuple(fold_arrays), action_space)
    if tuple(result.policy_name for result in results) != POLICY_NAMES:
        raise RuntimeError("policy evaluator changed the frozen policy order")
    status = _terminal_status(smoke=smoke, results=results)
    trade_rows = _trade_rows(results, data)
    expected_trade_rows = sum(len(fold.timestamps_ns) for fold in fold_arrays) * len(
        POLICY_NAMES
    )
    if len(trade_rows) != expected_trade_rows:
        raise RuntimeError("trade CSV does not contain exactly one row per policy/slot")
    trades_path = output / "trades.csv"
    _write_csv(trades_path, trade_rows)
    artifacts = {"trades.csv": base._sha256_file(trades_path)}

    if _source_hashes() != source_hashes:
        raise RuntimeError("cadence30 source changed during evaluation")
    if _manifest_hashes(config) != manifest_hashes:
        raise RuntimeError("cadence30 manifests changed during evaluation")
    if _checkpoint_hashes(config) != checkpoint_hashes:
        raise RuntimeError("cadence30 checkpoints changed during evaluation")
    if _reference_summary_hash(config) != reference_summary_hash:
        raise RuntimeError("cadence30 Plan0051 reference changed during evaluation")
    if base._prefix_hashes(data) != prefix_hashes:
        raise RuntimeError("cadence30 bounded data changed during evaluation")
    if base._sha256_file(args.config.resolve()) != configuration_hashes[
        str(args.config.resolve())
    ]:
        raise RuntimeError("cadence30 YAML changed during evaluation")
    if base._sha256_file(output / "resolved-config.json") != resolved_configuration_hash:
        raise RuntimeError("cadence30 resolved configuration changed during evaluation")

    oracle: list[dict[str, object]] = []
    for fold_array in fold_arrays:
        item = interpretation_oracle_summary(fold_array, action_space)
        oracle.append(
            {
                "fold_id": item.fold_id,
                "slots": item.slots,
                "positive_net21_slots": item.positive_net21_slots,
                "fraction_any_positive_net21": item.fraction_any_positive_net21,
                "mean_best_realized_net_bps": item.mean_best_realized_net_bps,
                "median_best_realized_net_bps": item.median_best_realized_net_bps,
                "candidate_or_gate_input": False,
            }
        )

    summary = {
        "campaign_id": config["campaign_id"],
        "status": status,
        "research_only": True,
        "post_hoc_exploratory_only": True,
        "prospective_confirmation_required": True,
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "deployment_ready": False,
        "smoke": smoke,
        "evidence_eligible": not smoke,
        "hard_prefix_ceiling_exclusive": HARD_PREFIX_CEILING,
        "december_opened": False,
        "january_opened": False,
        "policies": [_compact_policy_result(result) for result in results],
        "interpretation_only_hindsight_oracle": oracle,
        "fold_evidence": fold_evidence,
        "trade_rows": len(trade_rows),
        "eligible_action_count": len(action_space.eligible_action_indices),
        "checkpoint_provenance": checkpoint_provenance,
        "checkpoint_hashes": checkpoint_hashes,
        "reference_summary": {
            "path": str(_mapping(config.get("inputs"), "inputs")["small_gru_summary"]),
            "sha256": REFERENCE_SUMMARY_SHA256,
            "status": reference["status"],
        },
        "source_hashes": source_hashes,
        "configuration_hashes": configuration_hashes,
        "manifest_hashes": manifest_hashes,
        "prefix_hashes": prefix_hashes,
        "artifact_sha256": artifacts,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
        "started_at": started.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "elapsed_seconds": time.monotonic() - monotonic_start,
        "limitations": [
            "The six policies were requested after Plan0051 and are post-hoc exploratory.",
            "Exactly one reservation is forced in every tested 30-minute slot.",
            "Only <=29-minute actions are eligible, so one capital slot never overlaps.",
            "No result grants paper, testnet, mainnet, or broker authority.",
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
