#!/usr/bin/env python3
"""Run the research-only, pre-December OverWiner architecture futility screen."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import yaml
from torch import nn

from quantbot.ml.overwiner import TrainOnlyRobustScaler
from quantbot.ml.overwiner_action_utility import ActionCoordinateTable
from quantbot.ml.overwiner_architecture_screen import (
    ACTION_COUNT,
    ARCHITECTURES,
    LOOKBACK_MINUTES,
    ArchitectureScreenConfig,
    build_architecture,
    cash_aware_regret_bps,
    complete_surface_loss,
    deterministic_fit_positions,
    surface_metrics_numpy,
    trainable_parameter_count,
    validation_lattice_positions,
)
from quantbot.ml.overwiner_architecture_stats import (
    ArchitectureFoldStatistics,
    ArchitectureFutilityDecision,
    evaluate_architecture_futility,
)
from quantbot.ml.overwiner_model import FEATURE_COUNT, PAIR_COUNT

HARD_PREFIX_CEILING = 351_360
TOTAL_DATASET_ROWS = 656_640
ONE_MINUTE_NS = 60_000_000_000
SOURCE_PATHS = (
    Path(__file__),
    Path("src/quantbot/ml/overwiner_architecture_screen.py"),
    Path("src/quantbot/ml/overwiner_architecture_stats.py"),
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Screen three frozen OverWiner architectures before December. "
            "This command has no broker or order path."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/overwiner-architecture-screen.research.yaml"),
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-fit-samples", type=int)
    parser.add_argument("--max-folds", type=int)
    parser.add_argument("--max-epochs", type=int)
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


def _load_config(path: Path) -> dict[str, Any]:
    config = _mapping(yaml.safe_load(path.read_text(encoding="utf-8")), "config")
    if config.get("mode") != "research_only_no_orders":
        raise ValueError("architecture screen must remain research-only")
    safety = _mapping(config.get("safety"), "safety")
    required = {
        "research_only": True,
        "paper_only": True,
        "deployment_ready": False,
        "trade_authorized": False,
        "default_action": "NO_TRADE",
        "no_mainnet_order_path": True,
        "target_arrays_never_become_features": True,
        "december_access_forbidden": True,
        "january_access_forbidden": True,
    }
    for key, expected in required.items():
        if safety.get(key) != expected:
            raise ValueError(f"unsafe architecture-screen setting: {key}")
    prefix = _mapping(config.get("prefix"), "prefix")
    if int(prefix.get("row_ceiling_exclusive", -1)) != HARD_PREFIX_CEILING:
        raise ValueError(f"hard ceiling must remain {HARD_PREFIX_CEILING}")
    reporting = _mapping(config.get("reporting"), "reporting")
    for key in (
        "persist_predictions",
        "persist_training_windows",
        "persist_full_action_cube",
    ):
        if reporting.get(key) is not False:
            raise ValueError(f"{key} must remain false")
    data = _mapping(config.get("data"), "data")
    expected_data: dict[str, object] = {
        "pair_count": 10,
        "feature_count": 44,
        "action_count": 140,
        "lookback_rows": 128,
        "maximum_lookahead_minutes": 68,
        "base_round_trip_cost_bps": 21.0,
        "additional_friction_bps": 10.0,
        "target_clip_bps": 500.0,
        "target_scale_bps": 100.0,
    }
    if data != expected_data:
        raise ValueError(f"data contract must remain frozen: {expected_data}")
    training = _mapping(config.get("training"), "training")
    expected_training: dict[str, object] = {
        "fit_samples_per_fold": 4096,
        "epochs": 2,
        "batch_size": 32,
        "learning_rate": 0.0003,
        "weight_decay": 0.0001,
        "gradient_clip": 1.0,
        "dropout": 0.10,
        "seed": 20260760,
        "torch_threads": 8,
        "device": "cpu",
    }
    if training != expected_training:
        raise ValueError(f"training contract must remain frozen: {expected_training}")
    loss = _mapping(config.get("loss"), "loss")
    expected_loss = {
        "absolute_weight": 0.25,
        "pair_centered_weight": 0.375,
        "action_centered_weight": 0.375,
    }
    if loss != expected_loss:
        raise ValueError(f"loss contract must remain frozen: {expected_loss}")
    architectures = _mapping(config.get("architectures"), "architectures")
    expected_architectures: dict[str, object] = {
        "parameter_cap": 200000,
        "patch_mixer": {
            "dimension": 64,
            "mixer_blocks": 2,
            "token_hidden": 32,
            "channel_hidden": 128,
        },
        "tcn_graph": {
            "dimension": 64,
            "kernel_size": 5,
            "dilations": [1, 2, 4, 8, 16],
            "graph_layers": 3,
        },
        "axial_attention": {
            "dimension": 64,
            "heads": 4,
            "temporal_layers": 2,
            "set_layers": 2,
            "feedforward_dimension": 128,
        },
    }
    if architectures != expected_architectures:
        raise ValueError("architecture capacity contract changed")
    validation = _mapping(config.get("validation"), "validation")
    expected_validation: dict[str, object] = {
        "lattice_minutes": 69,
        "bootstrap_resamples": 10000,
        "bootstrap_seed": 20260762,
        "one_sided_confidence": 0.9833333333333333,
        "maximum_pooled_loss_ratio": 0.995,
        "minimum_favorable_loss_folds": 2,
        "maximum_single_fold_loss_ratio": 1.02,
        "minimum_favorable_regret_folds": 2,
    }
    if validation != expected_validation:
        raise ValueError("validation gate contract changed")
    return config


def _read_json(path: Path, name: str) -> dict[str, Any]:
    return _mapping(json.loads(path.read_text(encoding="utf-8")), name)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = sorted({str(key) for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_array(values: np.ndarray, *, chunk_rows: int = 4096) -> str:
    digest = hashlib.sha256()
    for start in range(0, len(values), chunk_rows):
        stop = min(start + chunk_rows, len(values))
        digest.update(np.ascontiguousarray(values[start:stop]).tobytes())
    return digest.hexdigest()


def _source_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in SOURCE_PATHS:
        resolved = path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"screen source file is missing: {resolved}")
        hashes[str(resolved)] = _sha256_file(resolved)
    return hashes


def _bounded_array(
    path: Path,
    *,
    shape: Sequence[int],
    dtype: str,
) -> np.ndarray:
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if tuple(values.shape) != tuple(shape) or str(values.dtype) != dtype:
        raise ValueError(f"array contract mismatch: {path}")
    if len(values) < HARD_PREFIX_CEILING:
        raise ValueError(f"array is shorter than the frozen prefix: {path}")
    return cast(np.ndarray, values[:HARD_PREFIX_CEILING])


@dataclass(frozen=True)
class ScreenData:
    features: np.ndarray
    timestamps: np.ndarray
    availability: np.ndarray
    open_prices: np.ndarray
    close_prices: np.ndarray
    target_valid: np.ndarray
    symbols: tuple[str, ...]
    feature_names: tuple[str, ...]
    coordinates: ActionCoordinateTable


def _manifest_array(
    manifest: Mapping[str, object], name: str
) -> tuple[tuple[int, ...], str, str]:
    arrays = _mapping(manifest.get("arrays"), "action arrays")
    item = _mapping(arrays.get(name), f"array {name}")
    return (
        tuple(int(value) for value in _sequence(item.get("shape"), f"{name} shape")),
        str(item.get("dtype")),
        str(item.get("path")),
    )


def _load_data(config: Mapping[str, object]) -> ScreenData:
    base_root = Path(str(config["base_dataset_dir"]))
    action_root = Path(str(config["action_price_store_dir"]))
    base = _read_json(base_root / "array-manifest.json", "base manifest")
    action = _read_json(action_root / "manifest.json", "action manifest")
    if (
        int(base.get("time_rows", -1)) != TOTAL_DATASET_ROWS
        or int(base.get("pair_count", -1)) != PAIR_COUNT
        or int(base.get("feature_count", -1)) != FEATURE_COUNT
    ):
        raise ValueError("base dataset schema does not match the frozen screen")
    if int(action.get("time_rows", -1)) != TOTAL_DATASET_ROWS:
        raise ValueError("action-price store row count mismatch")
    if action.get("paper_research_only") is not True:
        raise ValueError("action-price store must be paper research only")
    surface = _mapping(action.get("surface_schema"), "surface schema")
    if (
        int(surface.get("maximum_lookahead_minutes", -1)) != 68
        or int(surface.get("purge_minutes", -1)) != 68
        or float(surface.get("base_round_trip_cost_bps", -1.0)) != 21.0
    ):
        raise ValueError("action store must retain the 68-minute/21-bps contract")
    symbols = tuple(str(value) for value in _sequence(base.get("symbols"), "symbols"))
    action_symbols = tuple(
        str(value) for value in _sequence(action.get("symbols"), "action symbols")
    )
    if symbols != action_symbols or len(symbols) != PAIR_COUNT:
        raise ValueError("symbol schemas do not match")
    feature_names = tuple(
        str(value) for value in _sequence(base.get("feature_names"), "features")
    )
    if len(feature_names) != FEATURE_COUNT:
        raise ValueError("feature schema does not contain 44 features")
    vocabulary = _mapping(action.get("vocabulary"), "vocabulary")
    actions = tuple(
        _mapping(item, "action")
        for item in _sequence(vocabulary.get("actions"), "actions")
    )
    coordinates = ActionCoordinateTable.from_manifest_actions(
        actions,
        maximum_lookahead_minutes=68,
    )
    if coordinates.action_count != ACTION_COUNT:
        raise ValueError("architecture screen requires 140 actions")
    arrays: dict[str, np.ndarray] = {}
    for name in ("open_prices", "close_prices", "target_valid"):
        shape, dtype, relative = _manifest_array(action, name)
        arrays[name] = _bounded_array(action_root / relative, shape=shape, dtype=dtype)
    return ScreenData(
        features=_bounded_array(
            base_root / "features.npy",
            shape=(TOTAL_DATASET_ROWS, PAIR_COUNT, FEATURE_COUNT),
            dtype="float32",
        ),
        timestamps=_bounded_array(
            base_root / "timestamps.npy",
            shape=(TOTAL_DATASET_ROWS,),
            dtype="int64",
        ),
        availability=_bounded_array(
            base_root / "availability.npy",
            shape=(TOTAL_DATASET_ROWS, PAIR_COUNT),
            dtype="bool",
        ),
        open_prices=arrays["open_prices"],
        close_prices=arrays["close_prices"],
        target_valid=arrays["target_valid"],
        symbols=symbols,
        feature_names=feature_names,
        coordinates=coordinates,
    )


@dataclass(frozen=True)
class FoldSpec:
    fold_id: str
    fit_start: int
    fit_stop: int
    validation_start: int
    validation_stop: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


FROZEN_FOLDS = (
    FoldSpec("july", 0, 130_972, 131_040, 175_612),
    FoldSpec("september", 0, 220_252, 220_320, 263_452),
    FoldSpec("november", 0, 308_092, 308_160, 351_292),
)


def _folds(config: Mapping[str, object]) -> tuple[FoldSpec, ...]:
    rows = _sequence(config.get("folds"), "folds")
    parsed = tuple(
        FoldSpec(
            fold_id=str(_mapping(row, "fold")["fold_id"]),
            fit_start=int(_mapping(row, "fold")["fit_start"]),
            fit_stop=int(_mapping(row, "fold")["fit_stop"]),
            validation_start=int(_mapping(row, "fold")["validation_start"]),
            validation_stop=int(_mapping(row, "fold")["validation_stop"]),
        )
        for row in rows
    )
    if parsed != FROZEN_FOLDS:
        raise ValueError(f"folds must equal the frozen geometry: {FROZEN_FOLDS}")
    for fold in parsed:
        if fold.validation_start - fold.fit_stop != 68:
            raise ValueError("every architecture fold requires a 68-minute purge")
        if fold.validation_stop + 68 > HARD_PREFIX_CEILING:
            raise ValueError("fold target lookahead crosses the hard ceiling")
    return parsed


def _timestamp_ns(text: str) -> int:
    return int(np.datetime64(text, "ns").astype(np.int64))


def _validate_data(
    data: ScreenData,
    config: Mapping[str, object],
    folds: Sequence[FoldSpec],
) -> dict[str, object]:
    prefix = _mapping(config.get("prefix"), "prefix")
    expected_first = _timestamp_ns(str(prefix["expected_first_timestamp"]))
    expected_last = _timestamp_ns(str(prefix["expected_last_timestamp"]))
    timestamps = np.asarray(data.timestamps, dtype=np.int64)
    if int(timestamps[0]) != expected_first or int(timestamps[-1]) != expected_last:
        raise ValueError("bounded timestamp endpoints differ from configuration")
    if not bool(np.all(np.diff(timestamps) == ONE_MINUTE_NS)):
        raise ValueError("bounded prefix must be a contiguous one-minute grid")
    if int(timestamps[-1]) >= _timestamp_ns("2025-12-01T00:00:00"):
        raise ValueError("December data entered the architecture screen")
    if not bool(np.isfinite(np.asarray(data.features)).all()):
        raise ValueError("bounded causal feature prefix contains non-finite values")
    if not bool(np.asarray(data.availability, dtype=bool).all()):
        raise ValueError("architecture screen requires complete pair availability")
    for fold in folds:
        lattice = validation_lattice_positions(
            fold.validation_start,
            fold.validation_stop,
        )
        if not bool(np.asarray(data.target_valid[lattice], dtype=bool).all()):
            raise ValueError(f"fold {fold.fold_id} lattice has incomplete targets")
    return {
        "rows": len(timestamps),
        "first_timestamp_ns": int(timestamps[0]),
        "last_timestamp_ns": int(timestamps[-1]),
        "hard_ceiling_exclusive": HARD_PREFIX_CEILING,
        "december_opened": False,
        "january_opened": False,
        "symbols": list(data.symbols),
        "feature_count": len(data.feature_names),
        "action_count": data.coordinates.action_count,
        "folds": [fold.to_dict() for fold in folds],
    }


def _prefix_hashes(data: ScreenData) -> dict[str, str]:
    return {
        "features": _sha256_array(data.features),
        "timestamps": _sha256_array(data.timestamps),
        "availability": _sha256_array(data.availability),
        "open_prices": _sha256_array(data.open_prices),
        "close_prices": _sha256_array(data.close_prices),
        "target_valid": _sha256_array(data.target_valid),
    }


def _fit_positions(
    fold: FoldSpec,
    *,
    sample_count: int,
    seed: int,
) -> np.ndarray:
    if sample_count < 2:
        raise ValueError("fit sample count must be at least two")
    return deterministic_fit_positions(
        fold.fit_start,
        fold.fit_stop,
        seed=seed,
        sample_count=sample_count,
        pass_index=0,
    )


def _window_batch(
    data: ScreenData,
    scaler: TrainOnlyRobustScaler,
    positions: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    offsets = np.arange(LOOKBACK_MINUTES - 1, -1, -1, dtype=np.int64)
    rows = positions[:, None] - offsets[None, :]
    if int(rows.min()) < 0 or int(rows.max()) >= HARD_PREFIX_CEILING:
        raise IndexError("feature window crosses the bounded prefix")
    raw = np.asarray(data.features[rows], dtype=np.float32)
    availability = np.asarray(data.availability[rows], dtype=bool)
    normalized = scaler.transform(raw, availability=availability)
    return torch.from_numpy(np.array(normalized, copy=True)).to(device)


def _target_surfaces(data: ScreenData, positions: np.ndarray) -> np.ndarray:
    delays = data.coordinates.entry_delay_minutes.astype(np.int64, copy=False)
    exits = data.coordinates.exit_offset_minutes.astype(np.int64, copy=False)
    entries = positions[:, None] + delays[None, :] + 1
    exit_rows = positions[:, None] + exits[None, :]
    if int(entries.max()) >= HARD_PREFIX_CEILING or int(exit_rows.max()) >= HARD_PREFIX_CEILING:
        raise IndexError("target surface crosses the pre-December ceiling")
    validity = np.asarray(data.target_valid[positions], dtype=bool)
    if not bool(validity.all()):
        raise ValueError("architecture loss requires complete ten-pair surfaces")
    entry = np.asarray(data.open_prices[entries], dtype=np.float64).transpose(0, 2, 1)
    close = np.asarray(data.close_prices[exit_rows], dtype=np.float64).transpose(0, 2, 1)
    if not bool(
        np.isfinite(entry).all()
        and np.isfinite(close).all()
        and np.all(entry > 0.0)
        and np.all(close > 0.0)
    ):
        raise ValueError("complete target surfaces require positive finite prices")
    return ((close / entry - 1.0) * 10_000.0 - 21.0).astype(np.float32)


def _surface_metrics(
    predicted_bps: np.ndarray,
    target_bps: np.ndarray,
    config: ArchitectureScreenConfig,
) -> dict[str, float]:
    metrics = surface_metrics_numpy(predicted_bps, target_bps, config=config)
    return {
        "total": metrics["total_mse_bps2"],
        "absolute_mse": metrics["absolute_mse_bps2"],
        "pair_centered_mse": metrics["pair_centered_mse_bps2"],
        "action_centered_mse": metrics["action_centered_mse_bps2"],
        "surfaces": metrics["complete_surfaces"],
    }


def _constant_baseline(
    data: ScreenData,
    positions: np.ndarray,
    *,
    batch_size: int,
    target_clip_bps: float,
) -> np.ndarray:
    sums = np.zeros((PAIR_COUNT, ACTION_COUNT), dtype=np.float64)
    count = 0
    for start in range(0, len(positions), batch_size):
        target = _target_surfaces(data, positions[start : start + batch_size])
        sums += np.clip(target, -target_clip_bps, target_clip_bps).sum(axis=0)
        count += len(target)
    if count != len(positions):
        raise RuntimeError("constant baseline did not consume the full fit sample")
    return (sums / count).astype(np.float32)


def _build_model(
    name: str,
    coordinates: ActionCoordinateTable,
    *,
    config: ArchitectureScreenConfig,
) -> nn.Module:
    return build_architecture(name, config, coordinates)


def _train_model(
    model: nn.Module,
    data: ScreenData,
    scaler: TrainOnlyRobustScaler,
    positions: np.ndarray,
    *,
    architecture: str,
    fold_id: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    gradient_clip: float,
    seed: int,
    loss_config: ArchitectureScreenConfig,
    device: torch.device,
) -> list[dict[str, object]]:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    history: list[dict[str, object]] = []
    for epoch in range(epochs):
        order = np.array(positions, dtype=np.int64, copy=True)
        generator = np.random.default_rng(np.random.SeedSequence((seed, epoch)))
        generator.shuffle(order)
        weighted = {
            "total": 0.0,
            "absolute_mse": 0.0,
            "pair_centered_mse": 0.0,
            "action_centered_mse": 0.0,
        }
        seen = 0
        model.train()
        for start in range(0, len(order), batch_size):
            batch_positions = order[start : start + batch_size]
            features = _window_batch(data, scaler, batch_positions, device)
            target = torch.from_numpy(_target_surfaces(data, batch_positions)).to(device)
            optimizer.zero_grad(set_to_none=True)
            predicted = model(features)
            loss, parts = complete_surface_loss(
                predicted,
                target,
                config=loss_config,
            )
            loss.backward()  # type: ignore[no-untyped-call]
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            if not bool(torch.isfinite(norm)):
                raise FloatingPointError("architecture gradient became non-finite")
            optimizer.step()
            weight = len(batch_positions)
            for key in weighted:
                weighted[key] += float(parts[key]) * weight
            seen += weight
        row: dict[str, object] = {
            "architecture": architecture,
            "fold_id": fold_id,
            "epoch": epoch + 1,
            "fit_surfaces": seen,
        }
        row.update({key: value / seen for key, value in weighted.items()})
        history.append(row)
        print(
            f"fold={fold_id} architecture={architecture} epoch={epoch + 1}/{epochs} "
            f"loss={weighted['total'] / seen:.6f}",
            flush=True,
        )
    model.eval()
    return history


def _predict(
    model: nn.Module,
    data: ScreenData,
    scaler: TrainOnlyRobustScaler,
    positions: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    parts: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(positions), batch_size):
            batch_positions = positions[start : start + batch_size]
            features = _window_batch(data, scaler, batch_positions, device)
            predicted = model(features)
            if predicted.shape != (len(batch_positions), PAIR_COUNT, ACTION_COUNT):
                raise RuntimeError("architecture emitted an invalid action surface")
            values = predicted.detach().cpu().numpy().astype(np.float32, copy=False)
            if not bool(np.isfinite(values).all()):
                raise FloatingPointError("architecture prediction became non-finite")
            parts.append(np.array(values, copy=True))
    return np.concatenate(parts, axis=0)


def _decision_payload(decision: ArchitectureFutilityDecision) -> dict[str, object]:
    return asdict(decision)


def _select_survivor(
    decisions: Mapping[str, ArchitectureFutilityDecision],
    parameter_counts: Mapping[str, int],
) -> str | None:
    eligible = [name for name in ARCHITECTURES if decisions[name].passed]
    if not eligible:
        return None
    best_regret = min(
        decisions[name].regret_bootstrap.observed_mean_delta_bps for name in eligible
    )
    near = [
        name
        for name in eligible
        if decisions[name].regret_bootstrap.observed_mean_delta_bps
        <= best_regret + decisions[name].regret_bootstrap.bootstrap_standard_error_bps
    ]
    return min(near, key=lambda name: (parameter_counts[name], ARCHITECTURES.index(name)))


def main() -> int:
    args = _parser().parse_args()
    started = datetime.now(UTC)
    monotonic_start = time.monotonic()
    config = _load_config(args.config)
    folds = _folds(config)
    data = _load_data(config)
    validation = _validate_data(data, config, folds)
    hashes = _prefix_hashes(data)
    if args.validate_only:
        print(
            json.dumps(
                {
                    "status": "VALID_PREDECEMBER_PREFIX",
                    "validation": validation,
                    "prefix_hashes": hashes,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    training = _mapping(config.get("training"), "training")
    configured_samples = int(training["fit_samples_per_fold"])
    configured_epochs = int(training["epochs"])
    fit_samples = (
        configured_samples
        if args.max_fit_samples is None
        else min(configured_samples, args.max_fit_samples)
    )
    epochs = (
        configured_epochs
        if args.max_epochs is None
        else min(configured_epochs, args.max_epochs)
    )
    fold_count = len(folds) if args.max_folds is None else min(len(folds), args.max_folds)
    if fit_samples < 2 or epochs < 1 or fold_count < 1:
        raise ValueError("smoke overrides must preserve positive work")
    active_folds = folds[:fold_count]
    smoke = (
        fit_samples != configured_samples
        or epochs != configured_epochs
        or fold_count != len(folds)
    )
    torch.set_num_threads(int(training["torch_threads"]))
    device = torch.device(str(training["device"]))
    if device.type != "cpu":
        raise ValueError("architecture futility screen is CPU-only")
    output = args.out or Path(str(config["results_dir"])) / started.strftime(
        "run-%Y%m%dT%H%M%SZ"
    )
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "resolved-config.json", config)
    _write_json(output / "prefix-hashes.json", hashes)
    _write_json(output / "validation.json", validation)
    initial_source_hashes = _source_hashes()
    _write_json(output / "source-hashes.json", initial_source_hashes)

    loss_raw = _mapping(config.get("loss"), "loss")
    data_raw = _mapping(config.get("data"), "data")
    loss_config = ArchitectureScreenConfig(
        seed=int(training["seed"]),
        dropout=float(training["dropout"]),
        target_scale_bps=float(data_raw["target_scale_bps"]),
        target_clip_bps=float(data_raw["target_clip_bps"]),
        absolute_weight=float(loss_raw["absolute_weight"]),
        pair_centered_weight=float(loss_raw["pair_centered_weight"]),
        action_centered_weight=float(loss_raw["action_centered_weight"]),
    )
    seed = int(training["seed"])
    batch_size = int(training["batch_size"])
    parameter_cap = int(
        _mapping(config.get("architectures"), "architectures")["parameter_cap"]
    )
    histories: list[dict[str, object]] = []
    fold_stats: dict[str, list[ArchitectureFoldStatistics]] = {
        name: [] for name in ARCHITECTURES
    }
    fold_payloads: dict[str, list[dict[str, object]]] = {
        name: [] for name in ARCHITECTURES
    }
    parameter_counts: dict[str, int] = {}
    checkpoint_hashes: dict[str, str] = {}
    for fold in active_folds:
        scaler = TrainOnlyRobustScaler.fit(
            data.features,
            np.arange(fold.fit_start, fold.fit_stop, dtype=np.int64),
            availability=data.availability,
        )
        positions = _fit_positions(fold, sample_count=fit_samples, seed=seed)
        baseline = _constant_baseline(
            data,
            positions,
            batch_size=batch_size,
            target_clip_bps=loss_config.target_clip_bps,
        )
        validation_positions = validation_lattice_positions(
            fold.validation_start,
            fold.validation_stop,
        )
        validation_targets = _target_surfaces(data, validation_positions)
        baseline_predictions = np.broadcast_to(
            baseline[None], validation_targets.shape
        ).astype(np.float32, copy=False)
        baseline_metrics = _surface_metrics(
            baseline_predictions,
            validation_targets,
            loss_config,
        )
        baseline_regret = cash_aware_regret_bps(
            baseline_predictions,
            validation_targets,
            additional_friction_bps=float(data_raw["additional_friction_bps"]),
        )
        for architecture in ARCHITECTURES:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = _build_model(
                architecture,
                data.coordinates,
                config=loss_config,
            ).to(device)
            parameters = trainable_parameter_count(model)
            if parameters > parameter_cap:
                raise RuntimeError(f"{architecture} exceeds the frozen parameter cap")
            previous = parameter_counts.setdefault(architecture, parameters)
            if previous != parameters:
                raise RuntimeError("architecture parameter count changed across folds")
            history = _train_model(
                model,
                data,
                scaler,
                positions,
                architecture=architecture,
                fold_id=fold.fold_id,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=float(training["learning_rate"]),
                weight_decay=float(training["weight_decay"]),
                gradient_clip=float(training["gradient_clip"]),
                seed=seed,
                loss_config=loss_config,
                device=device,
            )
            histories.extend(history)
            predictions = _predict(
                model,
                data,
                scaler,
                validation_positions,
                batch_size=batch_size,
                device=device,
            )
            candidate_metrics = _surface_metrics(
                predictions,
                validation_targets,
                loss_config,
            )
            candidate_regret = cash_aware_regret_bps(
                predictions,
                validation_targets,
                additional_friction_bps=float(data_raw["additional_friction_bps"]),
            )
            timestamps = np.asarray(data.timestamps[validation_positions], dtype=np.int64)
            fold_stats[architecture].append(
                ArchitectureFoldStatistics(
                    fold_id=fold.fold_id,
                    candidate_total_loss=candidate_metrics["total"],
                    baseline_total_loss=baseline_metrics["total"],
                    candidate_pair_centered_mse=candidate_metrics[
                        "pair_centered_mse"
                    ],
                    baseline_pair_centered_mse=baseline_metrics[
                        "pair_centered_mse"
                    ],
                    candidate_action_centered_mse=candidate_metrics[
                        "action_centered_mse"
                    ],
                    baseline_action_centered_mse=baseline_metrics[
                        "action_centered_mse"
                    ],
                    timestamps_ns=timestamps,
                    candidate_cash_aware_regret_bps=candidate_regret,
                    baseline_cash_aware_regret_bps=baseline_regret,
                )
            )
            fold_payloads[architecture].append(
                {
                    "fold": fold.to_dict(),
                    "fit_samples": len(positions),
                    "validation_lattice_decisions": len(validation_positions),
                    "candidate_metrics": candidate_metrics,
                    "baseline_metrics": baseline_metrics,
                    "candidate_mean_cash_aware_regret_bps": float(
                        candidate_regret.mean()
                    ),
                    "baseline_mean_cash_aware_regret_bps": float(
                        baseline_regret.mean()
                    ),
                    "candidate_cash_rate": float(
                        np.mean(np.max(predictions.reshape(len(predictions), -1), axis=1) <= 10.0)
                    ),
                }
            )
            checkpoint = {
                "architecture": architecture,
                "fold": fold.to_dict(),
                "state_dict": {
                    key: value.detach().cpu() for key, value in model.state_dict().items()
                },
                "scaler_median": torch.from_numpy(np.array(scaler.median, copy=True)),
                "scaler_scale": torch.from_numpy(np.array(scaler.scale, copy=True)),
                "scaler_clip": scaler.clip,
                "fit_samples": len(positions),
                "epochs": epochs,
                "parameter_count": parameters,
                "hard_prefix_ceiling_exclusive": HARD_PREFIX_CEILING,
                "source_hashes": initial_source_hashes,
                "research_only": True,
                "trade_authorized": False,
            }
            checkpoint_path = output / f"checkpoint-{fold.fold_id}-{architecture}.pt"
            torch.save(checkpoint, checkpoint_path)
            checkpoint_hashes[checkpoint_path.name] = _sha256_file(checkpoint_path)
            del model, predictions
    _write_csv(output / "training-history.csv", histories)

    final_source_hashes = _source_hashes()
    if final_source_hashes != initial_source_hashes:
        raise RuntimeError("screen source changed while the campaign was running")

    decisions: dict[str, ArchitectureFutilityDecision] = {}
    if not smoke:
        decisions = {
            name: evaluate_architecture_futility(fold_stats[name])
            for name in ARCHITECTURES
        }
    survivor = None if smoke else _select_survivor(decisions, parameter_counts)
    status = (
        "SMOKE_COMPLETED_NO_INTERPRETATION"
        if smoke
        else (
            "ARCHITECTURE_SURVIVED_FUTILITY_CONFIRMATION_REQUIRED"
            if survivor is not None
            else "NO_SUPPORTED_ARCHITECTURE"
        )
    )
    summary = {
        "campaign_id": config.get("campaign_id"),
        "status": status,
        "research_only": True,
        "trade_authorized": False,
        "deployment_ready": False,
        "operational_action": "NO_TRADE",
        "hard_prefix_ceiling_exclusive": HARD_PREFIX_CEILING,
        "december_opened": False,
        "january_opened": False,
        "smoke": smoke,
        "active_fit_samples_per_fold": fit_samples,
        "active_epochs": epochs,
        "active_fold_count": fold_count,
        "architectures": list(ARCHITECTURES),
        "parameter_counts": parameter_counts,
        "fold_results": fold_payloads,
        "futility_decisions": {
            name: _decision_payload(decision) for name, decision in decisions.items()
        },
        "survivor": survivor,
        "checkpoint_sha256": checkpoint_hashes,
        "source_hashes": initial_source_hashes,
        "prefix_hashes": hashes,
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
            "This is a one-seed three-fold futility screen, not promotion evidence.",
            "A survivor requires a separate six-fold three-seed confirmation.",
            "No result grants paper, testnet, or mainnet authority.",
        ],
    }
    _write_json(output / "summary.json", summary)
    print(
        f"status={status} survivor={survivor} operational_action=NO_TRADE output={output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
