#!/usr/bin/env python3
"""Train the research-only OverWiner action-coordinate utility surface.

The loader in this command is intentionally independent of the general OverWiner
store readers: those readers validate the complete fifteen-month arrays, while
this campaign is forbidden from touching any row on or after February 2026.
"""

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

from quantbot.ml.overwiner import TrainOnlyRobustScaler
from quantbot.ml.overwiner_action_policy import (
    ActionExecutionData,
    CompactActionPredictions,
    SelectionCorrection,
    calibrate_action_utility_cadences,
    calibrate_selection_correction,
    evaluate_action_utility_gate,
    prepare_action_utility_count_data,
    replay_action_utility,
    replay_action_utility_count,
)
from quantbot.ml.overwiner_action_utility import (
    ACTION_QUANTILE_LEVELS,
    ActionCoordinateExpectedNetHead,
    ActionCoordinateQuantileHead,
    ActionCoordinateTable,
    ActionUtilityHeadConfig,
    ActionUtilityLossConfig,
    ExpectedNetLossConfig,
    PairActionConstantMeanBaseline,
    PairActionConstantQuantileBaseline,
    SelectionAwareExpectedNetLossConfig,
    action_quantile_loss,
    action_quantiles_to_bps,
    build_action_return_chunk_from_arrays,
    compute_action_quantile_metrics,
    deterministic_action_shard,
    deterministic_action_shards,
    expected_net_loss,
    expected_net_to_bps,
    selection_aware_expected_net_loss,
)
from quantbot.ml.overwiner_cadence import (
    TimingActionVocabulary,
    action_vocabulary_from_manifest,
)
from quantbot.ml.overwiner_model import (
    OverWinerLossConfig,
    OverWinerModelConfig,
    OverWinerSequenceModel,
)
from quantbot.ml.overwiner_training import (
    StatefulTrainingConfig,
    build_optimizer,
    seed_everything,
    state_dict_to_cpu,
    train_stateful_epoch,
)

HARD_PREFIX_CEILING = 440_640
PAIR_COUNT = 10
FEATURE_COUNT = 44
ACTION_COUNT = 140
ONE_MINUTE_NS = 60_000_000_000


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train the research-only OverWiner action-utility surface. "
            "This command has no broker or order path."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/overwiner-action-utility.research.yaml"),
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-encoder-epochs", type=int)
    parser.add_argument("--max-head-epochs", type=int)
    parser.add_argument(
        "--max-rows-per-stage",
        type=int,
        help="Smoke-only cap: train-range tail and score-range head.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the bounded configuration and data prefix without training.",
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


def _load_config(path: Path) -> dict[str, Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = _mapping(loaded, "configuration")
    if config.get("mode") != "research_only_no_orders":
        raise ValueError("action-utility campaign must use research_only_no_orders mode")
    safety = _mapping(config.get("safety"), "safety")
    required = {
        "research_only": True,
        "paper_only": True,
        "deployment_ready": False,
        "trade_authorized": False,
        "default_action": "NO_TRADE",
        "no_mainnet_order_path": True,
        "target_arrays_never_become_features": True,
        "january_may_not_repair_december_selection": True,
        "february_june_access_forbidden": True,
        "count_only_cadence_calibration": True,
    }
    for key, expected in required.items():
        if safety.get(key) != expected:
            raise ValueError(f"unsafe action-utility configuration: {key} must be {expected!r}")
    prefix = _mapping(config.get("prefix"), "prefix")
    if int(prefix.get("row_ceiling_exclusive", -1)) != HARD_PREFIX_CEILING:
        raise ValueError(f"row_ceiling_exclusive must be exactly {HARD_PREFIX_CEILING}")
    reporting = _mapping(config.get("reporting"), "reporting")
    if reporting.get("persist_full_action_cube") is not False:
        raise ValueError("full action-cube persistence is forbidden")
    if reporting.get("persist_representations") is not False:
        raise ValueError("representation persistence is forbidden")
    return config


def _read_json(path: Path, name: str) -> dict[str, Any]:
    return _mapping(json.loads(path.read_text(encoding="utf-8")), name)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_array(values: np.ndarray, *, chunk_rows: int = 8192) -> str:
    """Hash only the already-bounded view passed by the prefix loader."""

    digest = hashlib.sha256()
    for start in range(0, len(values), chunk_rows):
        stop = min(start + chunk_rows, len(values))
        digest.update(np.ascontiguousarray(values[start:stop]).tobytes())
    return digest.hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({str(key) for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _load_bounded_array(
    path: Path,
    *,
    expected_shape: Sequence[int],
    expected_dtype: str,
    ceiling: int,
) -> np.ndarray:
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if list(values.shape) != list(expected_shape) or str(values.dtype) != expected_dtype:
        raise ValueError(f"bounded array contract mismatch: {path}")
    if values.shape[0] < ceiling:
        raise ValueError(f"bounded array is shorter than the hard prefix: {path}")
    # Every downstream helper receives this shorter view, making a later-row
    # indexing mistake fail with IndexError before the forbidden page is read.
    return cast(np.ndarray, values[:ceiling])


@dataclass(frozen=True)
class PrefixArrays:
    base_root: Path
    action_root: Path
    features: np.ndarray
    timestamps: np.ndarray
    availability: np.ndarray
    terminal_net_bps: np.ndarray
    label_mask: np.ndarray
    open_prices: np.ndarray
    close_prices: np.ndarray
    target_valid: np.ndarray
    symbols: tuple[str, ...]
    feature_names: tuple[str, ...]
    vocabulary: tuple[Mapping[str, object], ...]
    base_manifest: Mapping[str, object]
    action_manifest: Mapping[str, object]


def _manifest_target(
    manifest: Mapping[str, object], name: str
) -> tuple[list[int], str, str]:
    targets = _mapping(manifest.get("targets"), "base targets")
    metadata = _mapping(targets.get(name), f"target {name}")
    return (
        [int(value) for value in _sequence(metadata.get("shape"), f"{name} shape")],
        str(metadata.get("dtype")),
        str(metadata.get("path")),
    )


def _manifest_array(
    manifest: Mapping[str, object], name: str
) -> tuple[list[int], str, str]:
    arrays = _mapping(manifest.get("arrays"), "action-price arrays")
    metadata = _mapping(arrays.get(name), f"action-price array {name}")
    return (
        [int(value) for value in _sequence(metadata.get("shape"), f"{name} shape")],
        str(metadata.get("dtype")),
        str(metadata.get("path")),
    )


def _load_prefix(config: Mapping[str, object]) -> PrefixArrays:
    base_root = Path(str(config["base_dataset_dir"]))
    action_root = Path(str(config["action_price_store_dir"]))
    base_manifest = _read_json(base_root / "array-manifest.json", "base manifest")
    action_manifest = _read_json(action_root / "manifest.json", "action manifest")
    if int(base_manifest.get("time_rows", -1)) != 656_640:
        raise ValueError("unexpected base-store row count")
    if int(base_manifest.get("pair_count", -1)) != PAIR_COUNT:
        raise ValueError("base store must contain ten pairs")
    if int(base_manifest.get("feature_count", -1)) != FEATURE_COUNT:
        raise ValueError("base store must contain 44 causal features")
    if int(action_manifest.get("time_rows", -1)) != int(base_manifest["time_rows"]):
        raise ValueError("base and action-price manifests have different row counts")
    if action_manifest.get("paper_research_only") is not True:
        raise ValueError("action-price store must be research-only")
    surface = _mapping(action_manifest.get("surface_schema"), "surface schema")
    if (
        int(surface.get("maximum_lookahead_minutes", -1)) != 68
        or int(surface.get("purge_minutes", -1)) != 68
        or float(surface.get("base_round_trip_cost_bps", -1.0)) != 21.0
    ):
        raise ValueError("action-price store does not have the frozen 68-minute/21-bps contract")

    symbols = tuple(str(item) for item in _sequence(base_manifest.get("symbols"), "symbols"))
    action_symbols = tuple(
        str(item) for item in _sequence(action_manifest.get("symbols"), "action symbols")
    )
    if len(symbols) != PAIR_COUNT or symbols != action_symbols:
        raise ValueError("base and action-price symbol schemas differ")
    feature_names = tuple(
        str(item) for item in _sequence(base_manifest.get("feature_names"), "feature names")
    )
    if len(feature_names) != FEATURE_COUNT:
        raise ValueError("base manifest has the wrong feature schema")

    vocabulary_raw = _mapping(action_manifest.get("vocabulary"), "vocabulary")
    vocabulary = tuple(
        _mapping(item, "vocabulary action")
        for item in _sequence(vocabulary_raw.get("actions"), "vocabulary actions")
    )
    if len(vocabulary) != ACTION_COUNT:
        raise ValueError("action vocabulary must contain exactly 140 actions")

    total_rows = int(base_manifest["time_rows"])
    features = _load_bounded_array(
        base_root / "features.npy",
        expected_shape=(total_rows, PAIR_COUNT, FEATURE_COUNT),
        expected_dtype="float32",
        ceiling=HARD_PREFIX_CEILING,
    )
    timestamps = _load_bounded_array(
        base_root / "timestamps.npy",
        expected_shape=(total_rows,),
        expected_dtype="int64",
        ceiling=HARD_PREFIX_CEILING,
    )
    availability = _load_bounded_array(
        base_root / "availability.npy",
        expected_shape=(total_rows, PAIR_COUNT),
        expected_dtype="bool",
        ceiling=HARD_PREFIX_CEILING,
    )
    terminal_shape, terminal_dtype, terminal_path = _manifest_target(
        base_manifest, "terminal_net_bps"
    )
    mask_shape, mask_dtype, mask_path = _manifest_target(base_manifest, "label_mask")
    terminal = _load_bounded_array(
        base_root / terminal_path,
        expected_shape=terminal_shape,
        expected_dtype=terminal_dtype,
        ceiling=HARD_PREFIX_CEILING,
    )
    label_mask = _load_bounded_array(
        base_root / mask_path,
        expected_shape=mask_shape,
        expected_dtype=mask_dtype,
        ceiling=HARD_PREFIX_CEILING,
    )

    loaded_action: dict[str, np.ndarray] = {}
    for name in ("open_prices", "close_prices", "target_valid"):
        shape, dtype, relative = _manifest_array(action_manifest, name)
        loaded_action[name] = _load_bounded_array(
            action_root / relative,
            expected_shape=shape,
            expected_dtype=dtype,
            ceiling=HARD_PREFIX_CEILING,
        )
    return PrefixArrays(
        base_root=base_root,
        action_root=action_root,
        features=features,
        timestamps=timestamps,
        availability=availability,
        terminal_net_bps=terminal,
        label_mask=label_mask,
        open_prices=loaded_action["open_prices"],
        close_prices=loaded_action["close_prices"],
        target_valid=loaded_action["target_valid"],
        symbols=symbols,
        feature_names=feature_names,
        vocabulary=vocabulary,
        base_manifest=base_manifest,
        action_manifest=action_manifest,
    )


@dataclass(frozen=True)
class IndexRange:
    start: int
    stop: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.stop <= self.start or self.stop > HARD_PREFIX_CEILING:
            raise ValueError("invalid bounded index range")

    @property
    def rows(self) -> int:
        return self.stop - self.start

    def to_dict(self) -> dict[str, int]:
        return {"start": self.start, "stop": self.stop, "rows": self.rows}


@dataclass(frozen=True)
class CampaignRanges:
    train: IndexRange
    december: IndexRange
    january: IndexRange
    purge_minutes: int


def _campaign_ranges(config: Mapping[str, object]) -> CampaignRanges:
    split = _mapping(config.get("splits"), "splits")
    actual = {
        "inner_train_start": int(split.get("inner_train_start", -1)),
        "inner_train_stop": int(split.get("inner_train_stop", -1)),
        "december_start": int(split.get("december_start", -1)),
        "december_stop": int(split.get("december_stop", -1)),
        "january_start": int(split.get("january_start", -1)),
        "january_stop": int(split.get("january_stop", -1)),
        "purge_minutes": int(split.get("purge_minutes", -1)),
    }
    expected = {
        "inner_train_start": 0,
        "inner_train_stop": 351_292,
        "december_start": 351_360,
        "december_stop": 395_932,
        "january_start": 396_000,
        "january_stop": 440_572,
        "purge_minutes": 68,
    }
    if actual != expected:
        raise ValueError(f"action-utility splits must equal the frozen ranges: {expected}")
    if actual["january_stop"] + actual["purge_minutes"] != HARD_PREFIX_CEILING:
        raise ValueError("January labels must end exactly at the hard prefix ceiling")
    return CampaignRanges(
        train=IndexRange(actual["inner_train_start"], actual["inner_train_stop"]),
        december=IndexRange(actual["december_start"], actual["december_stop"]),
        january=IndexRange(actual["january_start"], actual["january_stop"]),
        purge_minutes=actual["purge_minutes"],
    )


def _stage_range(item: IndexRange, cap: int | None, *, training: bool) -> IndexRange:
    if cap is None or item.rows <= cap:
        return item
    if cap < 1:
        raise ValueError("max-rows-per-stage must be positive")
    if training:
        return IndexRange(item.stop - cap, item.stop)
    return IndexRange(item.start, item.start + cap)


def _timestamp_ns(text: str) -> int:
    value = np.datetime64(text, "ns")
    return int(value.astype(np.int64))


def _validate_prefix(
    data: PrefixArrays,
    config: Mapping[str, object],
    ranges: CampaignRanges,
) -> dict[str, object]:
    prefix = _mapping(config.get("prefix"), "prefix")
    expected_first = _timestamp_ns(str(prefix["expected_first_timestamp"]))
    expected_last = _timestamp_ns(str(prefix["expected_last_timestamp"]))
    if int(data.timestamps[0]) != expected_first:
        raise ValueError("bounded prefix starts at the wrong timestamp")
    if int(data.timestamps[HARD_PREFIX_CEILING - 1]) != expected_last:
        raise ValueError("bounded prefix does not end at January 31 23:59 UTC")
    timestamps = np.asarray(data.timestamps, dtype=np.int64)
    if not bool(np.all(np.diff(timestamps) == ONE_MINUTE_NS)):
        raise ValueError("bounded timestamps must be a contiguous one-minute grid")

    required_ranges = (ranges.train, ranges.december, ranges.january)
    for item in required_ranges:
        valid = np.asarray(data.target_valid[item.start : item.stop], dtype=bool)
        available = np.asarray(data.availability[item.start : item.stop], dtype=bool)
        if valid.shape != available.shape or not bool((valid & available).all()):
            raise ValueError("every training/scoring pair row must have complete action evidence")

    for start in range(0, HARD_PREFIX_CEILING, 8192):
        stop = min(start + 8192, HARD_PREFIX_CEILING)
        available = np.asarray(data.availability[start:stop], dtype=bool)
        features = np.asarray(data.features[start:stop], dtype=np.float32)
        if bool(np.any(available[..., None] & ~np.isfinite(features))):
            raise ValueError("available bounded-prefix features must be finite")
        opens = np.asarray(data.open_prices[start:stop], dtype=np.float32)
        closes = np.asarray(data.close_prices[start:stop], dtype=np.float32)
        finite = np.isfinite(opens) & np.isfinite(closes)
        if not bool(finite.all()) or bool(np.any(opens <= 0.0)) or bool(
            np.any(closes <= 0.0)
        ):
            raise ValueError("bounded-prefix prices must be finite and positive")

    expected_ids = list(range(1, ACTION_COUNT + 1))
    action_ids = [int(cast(int, item.get("action_id", -1))) for item in data.vocabulary]
    if action_ids != expected_ids:
        raise ValueError("action vocabulary IDs must be the canonical range 1..140")
    delays = [
        int(cast(int, item.get("entry_delay_minutes", -1))) for item in data.vocabulary
    ]
    exits = [
        int(cast(int, item.get("actual_exit_offset_minutes", -1)))
        for item in data.vocabulary
    ]
    if min(delays) < 0 or max(delays) > 5 or min(exits) < 1 or max(exits) != 68:
        raise ValueError("action coordinates violate the frozen timing surface")
    if any(exit_offset <= delay for delay, exit_offset in zip(delays, exits, strict=True)):
        raise ValueError("every action must exit after its delayed entry")
    return {
        "hard_prefix_ceiling_exclusive": HARD_PREFIX_CEILING,
        "first_timestamp_ns": int(data.timestamps[0]),
        "last_timestamp_ns": int(data.timestamps[-1]),
        "symbols": list(data.symbols),
        "feature_count": len(data.feature_names),
        "action_count": len(data.vocabulary),
        "ranges": {
            "train": ranges.train.to_dict(),
            "december": ranges.december.to_dict(),
            "january": ranges.january.to_dict(),
            "purge_minutes": ranges.purge_minutes,
        },
    }


def _prefix_hashes(data: PrefixArrays, ranges: CampaignRanges) -> dict[str, object]:
    return {
        "scope": "bounded_raw_array_prefix_only_no_rows_at_or_after_440640",
        "base_manifest_sha256": _sha256_file(data.base_root / "array-manifest.json"),
        "action_manifest_sha256": _sha256_file(data.action_root / "manifest.json"),
        "features_rows_0_440640_sha256": _sha256_array(data.features),
        "timestamps_rows_0_440640_sha256": _sha256_array(data.timestamps),
        "availability_rows_0_440640_sha256": _sha256_array(data.availability),
        "terminal_net_bps_train_prefix_sha256": _sha256_array(
            data.terminal_net_bps[: ranges.train.stop]
        ),
        "label_mask_train_prefix_sha256": _sha256_array(data.label_mask[: ranges.train.stop]),
        "open_prices_rows_0_440640_sha256": _sha256_array(data.open_prices),
        "close_prices_rows_0_440640_sha256": _sha256_array(data.close_prices),
        "target_valid_rows_0_440572_sha256": _sha256_array(
            data.target_valid[: ranges.january.stop]
        ),
    }


def _train_encoder(
    data: PrefixArrays,
    train_range: IndexRange,
    config: Mapping[str, object],
    *,
    maximum_epochs: int | None,
    device: torch.device,
) -> tuple[
    OverWinerSequenceModel,
    TrainOnlyRobustScaler,
    list[dict[str, object]],
    int,
]:
    encoder_raw = _mapping(config.get("encoder"), "encoder")
    fixed_epochs = int(encoder_raw["fixed_epochs"])
    epochs = fixed_epochs if maximum_epochs is None else min(fixed_epochs, maximum_epochs)
    if epochs < 1:
        raise ValueError("max-encoder-epochs must permit at least one epoch")
    seed = int(encoder_raw["seed"])
    seed_everything(seed)
    scaler = TrainOnlyRobustScaler.fit(
        data.features,
        np.arange(train_range.start, train_range.stop, dtype=np.int64),
        availability=data.availability,
    )
    model_config = OverWinerModelConfig(
        architecture=cast(Any, str(encoder_raw["architecture"])),
        feature_count=int(encoder_raw["feature_count"]),
        pair_count=int(encoder_raw["pair_count"]),
        pair_embedding_size=int(encoder_raw["pair_embedding_size"]),
        hidden_size=int(encoder_raw["hidden_size"]),
        recurrent_layers=int(encoder_raw["recurrent_layers"]),
        head_size=int(encoder_raw["head_size"]),
        dropout=float(encoder_raw["dropout"]),
        seed=seed,
    )
    model = OverWinerSequenceModel(model_config).to(device)
    training_raw = _mapping(config.get("training"), "training")
    training_config = StatefulTrainingConfig(
        chunk_length=int(training_raw["chunk_length"]),
        learning_rate=float(encoder_raw["learning_rate"]),
        weight_decay=float(encoder_raw["weight_decay"]),
        gradient_clip=float(encoder_raw["gradient_clip"]),
        seed=seed,
    )
    loss_raw = _mapping(encoder_raw.get("loss"), "encoder loss")
    loss_config = OverWinerLossConfig(
        mean_weight=float(loss_raw["mean_weight"]),
        quantile_weight=float(loss_raw["quantile_weight"]),
        positive_weight=float(loss_raw["positive_weight"]),
        goal_weight=float(loss_raw["goal_weight"]),
        target_clip_bps=float(encoder_raw["target_clip_bps"]),
    )
    optimizer = build_optimizer(model, training_config)
    history: list[dict[str, object]] = []
    for epoch in range(1, epochs + 1):
        metrics = train_stateful_epoch(
            model,
            optimizer,
            features=data.features,
            availability=data.availability,
            terminal_net_bps=data.terminal_net_bps,
            label_mask=data.label_mask,
            scaler=scaler,
            start=train_range.start,
            stop=train_range.stop,
            training_config=training_config,
            loss_config=loss_config,
            device=device,
        )
        row = {"epoch": epoch, **asdict(metrics)}
        history.append(row)
        print(f"encoder epoch={epoch}/{epochs} loss={metrics.total:.6f}", flush=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, scaler, history, epochs


def _normalized_tensor(
    data: PrefixArrays,
    scaler: TrainOnlyRobustScaler,
    start: int,
    stop: int,
    device: torch.device,
) -> torch.Tensor:
    raw = np.asarray(data.features[start:stop], dtype=np.float32)
    available = np.asarray(data.availability[start:stop], dtype=bool)
    normalized = scaler.transform(raw, availability=available)
    return torch.from_numpy(normalized[None]).to(device)


def _encode_ranges(
    model: OverWinerSequenceModel,
    data: PrefixArrays,
    scaler: TrainOnlyRobustScaler,
    ranges: Mapping[str, IndexRange],
    *,
    chunk_length: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Causally replay once and retain only requested representations in RAM."""

    maximum_stop = max(item.stop for item in ranges.values())
    collected: dict[str, list[np.ndarray]] = {name: [] for name in ranges}
    state: Any = None
    model.eval()
    with torch.no_grad():
        for start in range(0, maximum_stop, chunk_length):
            stop = min(start + chunk_length, maximum_stop)
            x = _normalized_tensor(data, scaler, start, stop, device)
            representation, state = model.pair_representation(x, state)
            state = model.detach_state(state)
            values = representation[0].cpu().numpy().astype(np.float32, copy=False)
            for name, item in ranges.items():
                overlap_start = max(start, item.start)
                overlap_stop = min(stop, item.stop)
                if overlap_stop > overlap_start:
                    collected[name].append(
                        np.array(
                            values[overlap_start - start : overlap_stop - start],
                            dtype=np.float32,
                            copy=True,
                        )
                    )
    result: dict[str, np.ndarray] = {}
    for name, item in ranges.items():
        parts = collected[name]
        result[name] = (
            np.concatenate(parts, axis=0)
            if parts
            else np.empty((0, PAIR_COUNT, model.config.head_size), dtype=np.float32)
        )
        if result[name].shape != (item.rows, PAIR_COUNT, model.config.head_size):
            raise RuntimeError(f"representation collection failed for {name}")
    return result


@dataclass(frozen=True)
class CompactColumns:
    timestamps: np.ndarray
    pair_indices: np.ndarray
    action_ids: np.ndarray
    raw_lower_quantile_bps: np.ndarray


@dataclass(frozen=True)
class ScoreResult:
    candidate_metrics: Mapping[str, object]
    baseline_metrics: Mapping[str, object]
    compact_by_level: Mapping[float, CompactColumns]


@dataclass(frozen=True)
class ExpectedCompactColumns:
    timestamps: np.ndarray
    pair_indices: np.ndarray
    action_ids: np.ndarray
    predicted_mean_net_bps: np.ndarray
    predicted_q10_net_bps: np.ndarray
    model_eligible: np.ndarray


@dataclass(frozen=True)
class ExpectedScoreResult:
    candidate_metrics: Mapping[str, object]
    baseline_metrics: Mapping[str, object]
    paired_day_mse_delta_bps2: Mapping[int, float]
    paired_day_complete_absolute_mse_delta_bps2: Mapping[int, float]
    paired_day_centered_mse_delta_bps2: Mapping[int, float]
    paired_day_best_pair_regret_delta_bps: Mapping[int, float]
    compact: ExpectedCompactColumns


def _utility_configs(
    config: Mapping[str, object], representation_size: int
) -> tuple[ActionUtilityHeadConfig, ActionUtilityLossConfig, dict[str, Any]]:
    raw = _mapping(config.get("action_utility"), "action_utility")
    levels = tuple(float(value) for value in _sequence(raw["quantile_levels"], "quantiles"))
    if levels != ACTION_QUANTILE_LEVELS:
        raise ValueError(f"action quantiles must equal the frozen levels {ACTION_QUANTILE_LEVELS}")
    if int(raw["action_count"]) != ACTION_COUNT:
        raise ValueError("action utility must contain exactly 140 actions")
    if float(raw["base_round_trip_cost_bps"]) != 21.0:
        raise ValueError("action targets must include exactly 21 bps once")
    head_config = ActionUtilityHeadConfig(
        representation_size=representation_size,
        pair_count=PAIR_COUNT,
        factor_rank=int(raw["factor_rank"]),
        coordinate_hidden_size=int(raw["coordinate_hidden_size"]),
        quantile_levels=levels,
        target_scale_bps=float(raw["target_scale_bps"]),
        seed=int(raw["seed"]),
    )
    loss_config = ActionUtilityLossConfig(
        quantile_levels=levels,
        target_scale_bps=float(raw["target_scale_bps"]),
        target_clip_bps=float(raw["target_clip_bps"]),
    )
    return head_config, loss_config, raw


def _expected_net_configs(
    config: Mapping[str, object], representation_size: int
) -> tuple[ActionUtilityHeadConfig, ExpectedNetLossConfig, dict[str, Any]]:
    raw = _mapping(config.get("expected_net"), "expected_net")
    if raw.get("enabled") is not True:
        raise ValueError("expected-net iteration must remain enabled")
    head_config = ActionUtilityHeadConfig(
        representation_size=representation_size,
        pair_count=PAIR_COUNT,
        factor_rank=int(raw["factor_rank"]),
        coordinate_hidden_size=int(raw["coordinate_hidden_size"]),
        quantile_levels=ACTION_QUANTILE_LEVELS,
        target_scale_bps=float(raw["target_scale_bps"]),
        seed=int(raw["seed"]),
    )
    loss_config = ExpectedNetLossConfig(
        target_scale_bps=float(raw["target_scale_bps"]),
        target_clip_bps=float(raw["target_clip_bps"]),
    )
    return head_config, loss_config, raw


def _selection_aware_expected_net_configs(
    config: Mapping[str, object], representation_size: int
) -> tuple[
    ActionUtilityHeadConfig,
    SelectionAwareExpectedNetLossConfig,
    dict[str, Any],
]:
    raw = _mapping(
        config.get("selection_aware_expected_net"),
        "selection_aware_expected_net",
    )
    if raw.get("enabled") is not True:
        raise ValueError("selection-aware expected-net iteration must remain enabled")
    if int(raw["seed"]) != 20260751:
        raise ValueError("selection-aware expected-net seed must remain 20260751")
    head_config = ActionUtilityHeadConfig(
        representation_size=representation_size,
        pair_count=PAIR_COUNT,
        factor_rank=int(raw["factor_rank"]),
        coordinate_hidden_size=int(raw["coordinate_hidden_size"]),
        quantile_levels=ACTION_QUANTILE_LEVELS,
        target_scale_bps=float(raw["target_scale_bps"]),
        seed=int(raw["seed"]),
    )
    loss_config = SelectionAwareExpectedNetLossConfig(
        target_scale_bps=float(raw["target_scale_bps"]),
        target_clip_bps=float(raw["target_clip_bps"]),
        absolute_weight=float(raw["absolute_loss_weight"]),
        relative_weight=float(raw["relative_loss_weight"]),
    )
    return head_config, loss_config, raw


def _action_target_tensors(
    data: PrefixArrays,
    coordinates: ActionCoordinateTable,
    *,
    start: int,
    stop: int,
    positions: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    chunk = build_action_return_chunk_from_arrays(
        open_prices=data.open_prices,
        close_prices=data.close_prices,
        target_valid=data.target_valid,
        coordinates=coordinates,
        start=start,
        stop=stop,
        action_positions=positions,
        round_trip_cost_bps=21.0,
    )
    target = torch.from_numpy(np.array(chunk.net_bps, copy=True)[None]).to(device)
    valid = torch.from_numpy(np.array(chunk.valid, copy=True)[None]).to(device)
    return target, valid


def _train_action_models(
    representations: np.ndarray,
    data: PrefixArrays,
    coordinates: ActionCoordinateTable,
    train_range: IndexRange,
    config: Mapping[str, object],
    *,
    maximum_epochs: int | None,
    device: torch.device,
) -> tuple[
    ActionCoordinateQuantileHead,
    PairActionConstantQuantileBaseline,
    ActionCoordinateExpectedNetHead,
    PairActionConstantMeanBaseline,
    ActionCoordinateExpectedNetHead,
    PairActionConstantMeanBaseline,
    list[dict[str, object]],
    int,
]:
    head_config, loss_config, raw = _utility_configs(config, representations.shape[-1])
    expected_config, expected_loss_config, expected_raw = _expected_net_configs(
        config, representations.shape[-1]
    )
    (
        selection_aware_config,
        selection_aware_loss_config,
        selection_aware_raw,
    ) = _selection_aware_expected_net_configs(config, representations.shape[-1])
    fixed_epochs = int(raw["fixed_cycle_epochs"])
    shard_count = int(raw["complete_action_shards"])
    shards = deterministic_action_shards(
        action_count=ACTION_COUNT,
        shard_count=shard_count,
        seed=int(raw["seed"]),
    )
    if fixed_epochs != len(shards):
        raise ValueError("fixed_cycle_epochs must equal the complete action-shard count")
    if (
        int(expected_raw["fixed_cycle_epochs"]) != fixed_epochs
        or int(expected_raw["complete_action_shards"]) != shard_count
    ):
        raise ValueError("expected-net and quantile heads must share one complete action cycle")
    if (
        int(selection_aware_raw["fixed_cycle_epochs"]) != fixed_epochs
        or int(selection_aware_raw["complete_action_shards"]) != shard_count
    ):
        raise ValueError(
            "selection-aware and direct heads must share the identical complete action cycle"
        )
    epochs = fixed_epochs if maximum_epochs is None else min(fixed_epochs, maximum_epochs)
    if epochs < 1:
        raise ValueError("max-head-epochs must permit at least one epoch")
    head = ActionCoordinateQuantileHead(head_config, coordinates).to(device)
    baseline = PairActionConstantQuantileBaseline(
        ACTION_COUNT,
        quantile_levels=head_config.quantile_levels,
        target_scale_bps=head_config.target_scale_bps,
    ).to(device)
    expected_head = ActionCoordinateExpectedNetHead(expected_config, coordinates).to(device)
    expected_baseline = PairActionConstantMeanBaseline(
        ACTION_COUNT,
        target_scale_bps=expected_config.target_scale_bps,
    ).to(device)
    selection_aware_head = ActionCoordinateExpectedNetHead(
        selection_aware_config, coordinates
    ).to(device)
    selection_aware_baseline = PairActionConstantMeanBaseline(
        ACTION_COUNT,
        target_scale_bps=selection_aware_config.target_scale_bps,
    ).to(device)
    head_optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=float(raw["learning_rate"]),
        weight_decay=float(raw["weight_decay"]),
    )
    baseline_optimizer = torch.optim.AdamW(
        baseline.parameters(),
        lr=float(raw["learning_rate"]),
        weight_decay=float(raw["weight_decay"]),
    )
    expected_optimizer = torch.optim.AdamW(
        expected_head.parameters(),
        lr=float(expected_raw["learning_rate"]),
        weight_decay=float(expected_raw["weight_decay"]),
    )
    expected_baseline_optimizer = torch.optim.AdamW(
        expected_baseline.parameters(),
        lr=float(expected_raw["learning_rate"]),
        weight_decay=float(expected_raw["weight_decay"]),
    )
    selection_aware_optimizer = torch.optim.AdamW(
        selection_aware_head.parameters(),
        lr=float(selection_aware_raw["learning_rate"]),
        weight_decay=float(selection_aware_raw["weight_decay"]),
    )
    selection_aware_baseline_optimizer = torch.optim.AdamW(
        selection_aware_baseline.parameters(),
        lr=float(selection_aware_raw["learning_rate"]),
        weight_decay=float(selection_aware_raw["weight_decay"]),
    )
    gradient_clip = float(raw["gradient_clip"])
    expected_gradient_clip = float(expected_raw["gradient_clip"])
    selection_aware_gradient_clip = float(selection_aware_raw["gradient_clip"])
    chunk_length = int(_mapping(config.get("training"), "training")["chunk_length"])
    history: list[dict[str, object]] = []
    for epoch in range(1, epochs + 1):
        positions = deterministic_action_shard(
            epoch,
            action_count=ACTION_COUNT,
            shard_count=shard_count,
            seed=int(raw["seed"]),
        )
        positions_tensor = torch.from_numpy(np.array(positions, copy=True)).to(device)
        candidate_sum = 0.0
        baseline_sum = 0.0
        expected_sum = 0.0
        expected_baseline_sum = 0.0
        selection_aware_sum = 0.0
        selection_aware_baseline_sum = 0.0
        selection_aware_absolute_sum = 0.0
        selection_aware_baseline_absolute_sum = 0.0
        selection_aware_relative_sum = 0.0
        selection_aware_baseline_relative_sum = 0.0
        quantile_cells = 0
        expected_cells = 0
        selection_aware_cells = 0
        chunks = 0
        head.train()
        baseline.train()
        expected_head.train()
        expected_baseline.train()
        selection_aware_head.train()
        selection_aware_baseline.train()
        for local_start in range(0, train_range.rows, chunk_length):
            local_stop = min(local_start + chunk_length, train_range.rows)
            global_start = train_range.start + local_start
            global_stop = train_range.start + local_stop
            representation = torch.from_numpy(
                np.asarray(representations[local_start:local_stop], dtype=np.float32)[None]
            ).to(device)
            target, valid = _action_target_tensors(
                data,
                coordinates,
                start=global_start,
                stop=global_stop,
                positions=positions,
                device=device,
            )

            head_optimizer.zero_grad(set_to_none=True)
            candidate_outputs = head(representation, positions_tensor)
            candidate_loss, candidate_parts = action_quantile_loss(
                candidate_outputs,
                target,
                valid,
                config=loss_config,
            )
            candidate_loss.backward()  # type: ignore[no-untyped-call]
            candidate_norm = torch.nn.utils.clip_grad_norm_(head.parameters(), gradient_clip)
            if not bool(torch.isfinite(candidate_norm)):
                raise FloatingPointError("action-head gradient became non-finite")
            head_optimizer.step()

            baseline_optimizer.zero_grad(set_to_none=True)
            baseline_outputs = baseline(representation, positions_tensor)
            baseline_loss, baseline_parts = action_quantile_loss(
                baseline_outputs,
                target,
                valid,
                config=loss_config,
            )
            baseline_loss.backward()  # type: ignore[no-untyped-call]
            baseline_norm = torch.nn.utils.clip_grad_norm_(
                baseline.parameters(), gradient_clip
            )
            if not bool(torch.isfinite(baseline_norm)):
                raise FloatingPointError("action-baseline gradient became non-finite")
            baseline_optimizer.step()

            expected_optimizer.zero_grad(set_to_none=True)
            expected_outputs = expected_head(representation, positions_tensor)
            expected_loss, expected_parts = expected_net_loss(
                expected_outputs,
                target,
                valid,
                config=expected_loss_config,
            )
            expected_loss.backward()  # type: ignore[no-untyped-call]
            expected_norm = torch.nn.utils.clip_grad_norm_(
                expected_head.parameters(), expected_gradient_clip
            )
            if not bool(torch.isfinite(expected_norm)):
                raise FloatingPointError("expected-net gradient became non-finite")
            expected_optimizer.step()

            expected_baseline_optimizer.zero_grad(set_to_none=True)
            expected_baseline_outputs = expected_baseline(representation, positions_tensor)
            expected_baseline_loss, expected_baseline_parts = expected_net_loss(
                expected_baseline_outputs,
                target,
                valid,
                config=expected_loss_config,
            )
            expected_baseline_loss.backward()  # type: ignore[no-untyped-call]
            expected_baseline_norm = torch.nn.utils.clip_grad_norm_(
                expected_baseline.parameters(), expected_gradient_clip
            )
            if not bool(torch.isfinite(expected_baseline_norm)):
                raise FloatingPointError("expected-net baseline gradient became non-finite")
            expected_baseline_optimizer.step()

            selection_aware_optimizer.zero_grad(set_to_none=True)
            selection_aware_outputs = selection_aware_head(
                representation, positions_tensor
            )
            selection_aware_loss, selection_aware_parts = (
                selection_aware_expected_net_loss(
                    selection_aware_outputs,
                    target,
                    valid,
                    config=selection_aware_loss_config,
                )
            )
            selection_aware_loss.backward()  # type: ignore[no-untyped-call]
            selection_aware_norm = torch.nn.utils.clip_grad_norm_(
                selection_aware_head.parameters(), selection_aware_gradient_clip
            )
            if not bool(torch.isfinite(selection_aware_norm)):
                raise FloatingPointError(
                    "selection-aware expected-net gradient became non-finite"
                )
            selection_aware_optimizer.step()

            selection_aware_baseline_optimizer.zero_grad(set_to_none=True)
            selection_aware_baseline_outputs = selection_aware_baseline(
                representation, positions_tensor
            )
            selection_aware_baseline_loss, selection_aware_baseline_parts = (
                selection_aware_expected_net_loss(
                    selection_aware_baseline_outputs,
                    target,
                    valid,
                    config=selection_aware_loss_config,
                )
            )
            selection_aware_baseline_loss.backward()  # type: ignore[no-untyped-call]
            selection_aware_baseline_norm = torch.nn.utils.clip_grad_norm_(
                selection_aware_baseline.parameters(), selection_aware_gradient_clip
            )
            if not bool(torch.isfinite(selection_aware_baseline_norm)):
                raise FloatingPointError(
                    "selection-aware expected-net baseline gradient became non-finite"
                )
            selection_aware_baseline_optimizer.step()

            weight = int(candidate_parts["valid_quantile_cells"])
            if int(baseline_parts["valid_quantile_cells"]) != weight:
                raise RuntimeError("candidate and baseline saw different target cells")
            candidate_sum += float(candidate_parts["pinball"]) * weight
            baseline_sum += float(baseline_parts["pinball"]) * weight
            quantile_cells += weight
            expected_weight = int(expected_parts["valid_action_cells"])
            if int(expected_baseline_parts["valid_action_cells"]) != expected_weight:
                raise RuntimeError("expected-net candidate and baseline saw different cells")
            expected_sum += float(expected_parts["mse"]) * expected_weight
            expected_baseline_sum += (
                float(expected_baseline_parts["mse"]) * expected_weight
            )
            expected_cells += expected_weight
            selection_aware_weight = int(
                selection_aware_parts["complete_pair_action_cells"]
            )
            if (
                int(selection_aware_baseline_parts["complete_pair_action_cells"])
                != selection_aware_weight
            ):
                raise RuntimeError(
                    "selection-aware candidate and baseline saw different complete cells"
                )
            selection_aware_sum += (
                float(selection_aware_parts["total"]) * selection_aware_weight
            )
            selection_aware_baseline_sum += (
                float(selection_aware_baseline_parts["total"])
                * selection_aware_weight
            )
            selection_aware_absolute_sum += (
                float(selection_aware_parts["absolute_mse"])
                * selection_aware_weight
            )
            selection_aware_baseline_absolute_sum += (
                float(selection_aware_baseline_parts["absolute_mse"])
                * selection_aware_weight
            )
            selection_aware_relative_sum += (
                float(selection_aware_parts["relative_centered_mse"])
                * selection_aware_weight
            )
            selection_aware_baseline_relative_sum += (
                float(selection_aware_baseline_parts["relative_centered_mse"])
                * selection_aware_weight
            )
            selection_aware_cells += selection_aware_weight
            chunks += 1
        if quantile_cells < 1 or expected_cells < 1 or selection_aware_cells < 1:
            raise ValueError("action-utility epoch contains no valid targets")
        row = {
            "epoch": epoch,
            "action_positions": ",".join(str(int(value)) for value in positions),
            "action_count": len(positions),
            "candidate_pinball_scaled": candidate_sum / quantile_cells,
            "baseline_pinball_scaled": baseline_sum / quantile_cells,
            "expected_candidate_mse_scaled": expected_sum / expected_cells,
            "expected_baseline_mse_scaled": expected_baseline_sum / expected_cells,
            "valid_quantile_cells": quantile_cells,
            "valid_expected_cells": expected_cells,
            "selection_aware_candidate_total_scaled": (
                selection_aware_sum / selection_aware_cells
            ),
            "selection_aware_baseline_total_scaled": (
                selection_aware_baseline_sum / selection_aware_cells
            ),
            "selection_aware_candidate_absolute_mse_scaled": (
                selection_aware_absolute_sum / selection_aware_cells
            ),
            "selection_aware_baseline_absolute_mse_scaled": (
                selection_aware_baseline_absolute_sum / selection_aware_cells
            ),
            "selection_aware_candidate_relative_mse_scaled": (
                selection_aware_relative_sum / selection_aware_cells
            ),
            "selection_aware_baseline_relative_mse_scaled": (
                selection_aware_baseline_relative_sum / selection_aware_cells
            ),
            "valid_selection_aware_complete_pair_action_cells": selection_aware_cells,
            "chunks": chunks,
            "complete_cycle_endpoint": epoch == fixed_epochs,
        }
        history.append(row)
        print(
            f"action epoch={epoch}/{epochs} candidate={candidate_sum / quantile_cells:.6f} "
            f"baseline={baseline_sum / quantile_cells:.6f}",
            f" expected={expected_sum / expected_cells:.6f} "
            f"expected_baseline={expected_baseline_sum / expected_cells:.6f}",
            f" selection_aware={selection_aware_sum / selection_aware_cells:.6f} "
            f"selection_aware_baseline="
            f"{selection_aware_baseline_sum / selection_aware_cells:.6f}",
            flush=True,
        )
    head.eval()
    baseline.eval()
    expected_head.eval()
    expected_baseline.eval()
    selection_aware_head.eval()
    selection_aware_baseline.eval()
    return (
        head,
        baseline,
        expected_head,
        expected_baseline,
        selection_aware_head,
        selection_aware_baseline,
        history,
        epochs,
    )


class _MetricAccumulator:
    def __init__(self, levels: Sequence[float]) -> None:
        self.levels = tuple(float(level) for level in levels)
        self.cells = 0
        self.pinball_sums = np.zeros(len(self.levels), dtype=np.float64)
        self.coverage_sums = np.zeros(len(self.levels), dtype=np.float64)

    def add(self, predicted: np.ndarray, target: np.ndarray, valid: np.ndarray) -> None:
        metrics = compute_action_quantile_metrics(
            predicted,
            target,
            valid,
            quantile_levels=self.levels,
        )
        weight = metrics.valid_action_cells
        self.cells += weight
        self.pinball_sums += np.asarray(metrics.pinball_by_level_bps) * weight
        self.coverage_sums += np.asarray(metrics.empirical_coverage) * weight

    def result(self) -> dict[str, object]:
        if self.cells < 1:
            raise ValueError("metric accumulator is empty")
        pinball = self.pinball_sums / self.cells
        coverage = self.coverage_sums / self.cells
        result: dict[str, object] = {
            "valid_action_cells": self.cells,
            "mean_pinball_bps": float(pinball.mean()),
            "mean_absolute_coverage_error": float(
                np.mean(np.abs(coverage - np.asarray(self.levels)))
            ),
            "maximum_absolute_coverage_error": float(
                np.max(np.abs(coverage - np.asarray(self.levels)))
            ),
        }
        for level, pinball_value, coverage_value in zip(
            self.levels, pinball, coverage, strict=True
        ):
            suffix = f"q{int(round(level * 100)):02d}"
            result[f"pinball_{suffix}_bps"] = float(pinball_value)
            result[f"coverage_{suffix}"] = float(coverage_value)
        return result


class _ExpectedMetricAccumulator:
    def __init__(self, *, target_clip_bps: float) -> None:
        self.target_clip_bps = float(target_clip_bps)
        self.cells = 0
        self.squared_error_sum = 0.0
        self.absolute_error_sum = 0.0
        self.error_sum = 0.0

    def add(self, predicted_bps: np.ndarray, target_bps: np.ndarray, valid: np.ndarray) -> None:
        predicted = np.asarray(predicted_bps, dtype=np.float64)
        target = np.asarray(target_bps, dtype=np.float64)
        mask = np.asarray(valid, dtype=bool)
        if predicted.shape != target.shape or mask.shape != target.shape or not bool(mask.any()):
            raise ValueError("expected-net metrics require aligned non-empty action cells")
        winsorized = np.clip(target[mask], -self.target_clip_bps, self.target_clip_bps)
        error = predicted[mask] - winsorized
        if not bool(np.isfinite(error).all()):
            raise ValueError("expected-net metric errors must be finite")
        self.cells += len(error)
        self.squared_error_sum += float(np.square(error).sum())
        self.absolute_error_sum += float(np.abs(error).sum())
        self.error_sum += float(error.sum())

    def result(self) -> dict[str, object]:
        if self.cells < 1:
            raise ValueError("expected-net metric accumulator is empty")
        mse = self.squared_error_sum / self.cells
        return {
            "valid_action_cells": self.cells,
            "target_clip_bps": self.target_clip_bps,
            "winsorized_mse_bps2": mse,
            "winsorized_rmse_bps": float(np.sqrt(mse)),
            "winsorized_mae_bps": self.absolute_error_sum / self.cells,
            "winsorized_mean_error_bps": self.error_sum / self.cells,
        }


class _CompleteCrossSectionMetricAccumulator:
    """Evaluate absolute and cross-pair selection skill on identical 10-pair cells."""

    def __init__(
        self,
        *,
        target_clip_bps: float,
        absolute_weight: float = 0.25,
        relative_weight: float = 0.75,
    ) -> None:
        self.target_clip_bps = float(target_clip_bps)
        self.absolute_weight = float(absolute_weight)
        self.relative_weight = float(relative_weight)
        self.complete_time_action_cells = 0
        self.complete_pair_action_cells = 0
        self.dropped_incomplete_time_action_cells = 0
        self.absolute_squared_error_sum = 0.0
        self.centered_squared_error_sum = 0.0
        self.error_sum = 0.0
        self.best_pair_regret_sum = 0.0

    def add(
        self,
        predicted_bps: np.ndarray,
        target_bps: np.ndarray,
        valid: np.ndarray,
    ) -> None:
        predicted = np.asarray(predicted_bps, dtype=np.float64)
        target = np.asarray(target_bps, dtype=np.float64)
        mask = np.asarray(valid, dtype=bool)
        if (
            predicted.ndim != 3
            or predicted.shape[1] != PAIR_COUNT
            or predicted.shape != target.shape
            or mask.shape != target.shape
        ):
            raise ValueError(
                "complete cross-section metrics require aligned [time, 10, action] arrays"
            )
        complete = np.asarray(mask.all(axis=1), dtype=bool)
        incomplete = mask.any(axis=1) & ~complete
        self.dropped_incomplete_time_action_cells += int(incomplete.sum())
        if not bool(complete.any()):
            return
        complete_pairs = np.broadcast_to(complete[:, None, :], predicted.shape)
        safe_target = np.where(mask, target, 0.0)
        winsorized = np.clip(
            safe_target,
            -self.target_clip_bps,
            self.target_clip_bps,
        )
        residual = predicted - winsorized
        centered_prediction = predicted - predicted.mean(axis=1, keepdims=True)
        centered_target = winsorized - winsorized.mean(axis=1, keepdims=True)
        centered_residual = centered_prediction - centered_target
        selected_residual = residual[complete_pairs]
        selected_centered = centered_residual[complete_pairs]
        if not bool(
            np.isfinite(selected_residual).all()
            and np.isfinite(selected_centered).all()
        ):
            raise ValueError("complete cross-section metric errors must be finite")

        predicted_best_pair = np.argmax(predicted, axis=1)
        predicted_best_target = np.take_along_axis(
            winsorized,
            predicted_best_pair[:, None, :],
            axis=1,
        )[:, 0, :]
        realized_best_target = winsorized.max(axis=1)
        regrets = (realized_best_target - predicted_best_target)[complete]
        self.complete_time_action_cells += int(complete.sum())
        self.complete_pair_action_cells += int(complete_pairs.sum())
        self.absolute_squared_error_sum += float(np.square(selected_residual).sum())
        self.centered_squared_error_sum += float(np.square(selected_centered).sum())
        self.error_sum += float(selected_residual.sum())
        self.best_pair_regret_sum += float(regrets.sum())

    def result(self) -> dict[str, object]:
        if self.complete_pair_action_cells < 1 or self.complete_time_action_cells < 1:
            raise ValueError("complete cross-section metric accumulator is empty")
        absolute_mse = (
            self.absolute_squared_error_sum / self.complete_pair_action_cells
        )
        centered_mse = (
            self.centered_squared_error_sum / self.complete_pair_action_cells
        )
        return {
            "complete_time_action_cells": self.complete_time_action_cells,
            "complete_pair_action_cells": self.complete_pair_action_cells,
            "dropped_incomplete_time_action_cells": (
                self.dropped_incomplete_time_action_cells
            ),
            "complete_absolute_mse_bps2": absolute_mse,
            "complete_centered_mse_bps2": centered_mse,
            "complete_weighted_selection_loss_bps2": (
                self.absolute_weight * absolute_mse
                + self.relative_weight * centered_mse
            ),
            "complete_mean_error_bps": self.error_sum
            / self.complete_pair_action_cells,
            "complete_best_pair_regret_bps": self.best_pair_regret_sum
            / self.complete_time_action_cells,
            "absolute_weight": self.absolute_weight,
            "relative_weight": self.relative_weight,
            "target_clip_bps": self.target_clip_bps,
        }


def _row_best(
    values: np.ndarray,
    coordinates: ActionCoordinateTable,
    *,
    penalty_bps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if values.ndim != 3 or values.shape[1:] != (PAIR_COUNT, ACTION_COUNT):
        raise ValueError("row-best input must have shape [time, 10, 140]")
    pairs = np.repeat(np.arange(PAIR_COUNT, dtype=np.int64), ACTION_COUNT)
    positions = np.tile(np.arange(ACTION_COUNT, dtype=np.int64), PAIR_COUNT)
    durations = np.tile(
        coordinates.reservation_minutes.astype(np.int64, copy=False), PAIR_COUNT
    )
    action_ids = positions + 1
    preference = np.lexsort((action_ids, pairs, durations))
    flat = values.reshape(len(values), -1)
    rates = (flat - float(penalty_bps)) / durations[None, :]
    ordered = rates[:, preference]
    selected_preference = np.argmax(ordered, axis=1)
    selected_flat = preference[selected_preference]
    row = np.arange(len(values), dtype=np.int64)
    return (
        (selected_flat // ACTION_COUNT).astype(np.int16),
        (selected_flat % ACTION_COUNT + 1).astype(np.int16),
        flat[row, selected_flat].astype(np.float32),
    )


def _row_best_expected(
    predicted_mean_bps: np.ndarray,
    predicted_q10_bps: np.ndarray,
    coordinates: ActionCoordinateTable,
    *,
    mean_correction_bps: float,
    q10_correction_bps: float,
    extra_friction_bps: float,
    downside_floor_bps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    expected_shape = (predicted_mean_bps.shape[0], PAIR_COUNT, ACTION_COUNT)
    if predicted_mean_bps.shape != expected_shape or predicted_q10_bps.shape != expected_shape:
        raise ValueError("expected-net row-best inputs must have shape [time, 10, 140]")
    pairs = np.repeat(np.arange(PAIR_COUNT, dtype=np.int64), ACTION_COUNT)
    positions = np.tile(np.arange(ACTION_COUNT, dtype=np.int64), PAIR_COUNT)
    durations = np.tile(
        coordinates.reservation_minutes.astype(np.int64, copy=False), PAIR_COUNT
    )
    preference = np.lexsort((positions + 1, pairs, durations))
    mean_flat = predicted_mean_bps.reshape(len(predicted_mean_bps), -1)
    q10_flat = predicted_q10_bps.reshape(len(predicted_q10_bps), -1)
    safe_expected = mean_flat - mean_correction_bps - extra_friction_bps
    downside = q10_flat - q10_correction_bps - extra_friction_bps
    eligible = (safe_expected > 0.0) & (downside >= downside_floor_bps)
    rates = safe_expected / durations[None, :]
    eligible_rates = np.where(eligible, rates, -np.inf)
    selected_preference = np.argmax(eligible_rates[:, preference], axis=1)
    selected_flat = preference[selected_preference]
    row = np.arange(len(mean_flat), dtype=np.int64)
    row_eligible = eligible[row, selected_flat]
    return (
        (selected_flat // ACTION_COUNT).astype(np.int16),
        (selected_flat % ACTION_COUNT + 1).astype(np.int16),
        mean_flat[row, selected_flat].astype(np.float32),
        q10_flat[row, selected_flat].astype(np.float32),
        row_eligible.astype(bool),
    )


def _score_action_models(
    head: ActionCoordinateQuantileHead,
    baseline: PairActionConstantQuantileBaseline,
    representations: np.ndarray,
    data: PrefixArrays,
    coordinates: ActionCoordinateTable,
    score_range: IndexRange,
    config: Mapping[str, object],
    *,
    selection_penalties_bps: Mapping[float, float] | None = None,
    device: torch.device,
) -> ScoreResult:
    head_config, _, _ = _utility_configs(config, representations.shape[-1])
    selection_raw = _mapping(config.get("selection"), "selection")
    selected_levels = tuple(
        float(value)
        for value in _sequence(selection_raw["lower_quantile_levels"], "lower levels")
    )
    level_positions = {level: head_config.quantile_levels.index(level) for level in selected_levels}
    penalties = {
        level: (
            0.0
            if selection_penalties_bps is None
            else float(selection_penalties_bps[level])
        )
        for level in selected_levels
    }
    candidate_metrics = _MetricAccumulator(head_config.quantile_levels)
    baseline_metrics = _MetricAccumulator(head_config.quantile_levels)
    compact_parts: dict[float, dict[str, list[np.ndarray]]] = {
        level: {"timestamps": [], "pairs": [], "actions": [], "values": []}
        for level in selected_levels
    }
    chunk_length = int(_mapping(config.get("training"), "training")["scoring_chunk_length"])
    all_positions = np.arange(ACTION_COUNT, dtype=np.int64)
    head.eval()
    baseline.eval()
    with torch.no_grad():
        for local_start in range(0, score_range.rows, chunk_length):
            local_stop = min(local_start + chunk_length, score_range.rows)
            global_start = score_range.start + local_start
            global_stop = score_range.start + local_stop
            representation = torch.from_numpy(
                np.asarray(representations[local_start:local_stop], dtype=np.float32)[None]
            ).to(device)
            target_chunk = build_action_return_chunk_from_arrays(
                open_prices=data.open_prices,
                close_prices=data.close_prices,
                target_valid=data.target_valid,
                coordinates=coordinates,
                start=global_start,
                stop=global_stop,
                action_positions=all_positions,
                round_trip_cost_bps=21.0,
            )
            candidate = action_quantiles_to_bps(
                head(representation), target_scale_bps=head_config.target_scale_bps
            )[0]
            constant = action_quantiles_to_bps(
                baseline(representation), target_scale_bps=head_config.target_scale_bps
            )[0]
            candidate_metrics.add(candidate, target_chunk.net_bps, target_chunk.valid)
            baseline_metrics.add(constant, target_chunk.net_bps, target_chunk.valid)
            timestamps = np.array(data.timestamps[global_start:global_stop], copy=True)
            for level, quantile_position in level_positions.items():
                pairs, actions, values = _row_best(
                    candidate[..., quantile_position],
                    coordinates,
                    penalty_bps=penalties[level],
                )
                compact_parts[level]["timestamps"].append(timestamps)
                compact_parts[level]["pairs"].append(pairs)
                compact_parts[level]["actions"].append(actions)
                compact_parts[level]["values"].append(values)
    compact: dict[float, CompactColumns] = {}
    for level, parts in compact_parts.items():
        compact[level] = CompactColumns(
            timestamps=np.concatenate(parts["timestamps"]).astype(np.int64, copy=False),
            pair_indices=np.concatenate(parts["pairs"]).astype(np.int16, copy=False),
            action_ids=np.concatenate(parts["actions"]).astype(np.int16, copy=False),
            raw_lower_quantile_bps=np.concatenate(parts["values"]).astype(
                np.float32, copy=False
            ),
        )
    return ScoreResult(
        candidate_metrics=candidate_metrics.result(),
        baseline_metrics=baseline_metrics.result(),
        compact_by_level=compact,
    )


def _score_expected_models(
    expected_head: ActionCoordinateExpectedNetHead,
    expected_baseline: PairActionConstantMeanBaseline,
    quantile_head: ActionCoordinateQuantileHead,
    representations: np.ndarray,
    data: PrefixArrays,
    coordinates: ActionCoordinateTable,
    score_range: IndexRange,
    config: Mapping[str, object],
    *,
    model_config_name: str = "expected_net",
    mean_correction_bps: float,
    q10_correction_bps: float,
    device: torch.device,
) -> ExpectedScoreResult:
    if model_config_name == "expected_net":
        expected_config, direct_loss_config, _ = _expected_net_configs(
            config, representations.shape[-1]
        )
        target_clip_bps = direct_loss_config.target_clip_bps
        absolute_weight = 0.25
        relative_weight = 0.75
    elif model_config_name == "selection_aware_expected_net":
        (
            expected_config,
            selection_aware_loss_config,
            _,
        ) = _selection_aware_expected_net_configs(config, representations.shape[-1])
        target_clip_bps = selection_aware_loss_config.target_clip_bps
        absolute_weight = selection_aware_loss_config.absolute_weight
        relative_weight = selection_aware_loss_config.relative_weight
    else:
        raise ValueError(f"unsupported expected-net model config: {model_config_name}")
    quantile_config, _, _ = _utility_configs(config, representations.shape[-1])
    policy = _mapping(config.get("expected_policy"), "expected_policy")
    if float(policy["downside_quantile_level"]) != 0.10:
        raise ValueError("expected-utility downside forecast must remain q10")
    extra_friction = float(policy["additional_friction_bps"])
    downside_floor = float(policy["downside_floor_bps"])
    candidate_metrics = _ExpectedMetricAccumulator(
        target_clip_bps=target_clip_bps
    )
    baseline_metrics = _ExpectedMetricAccumulator(
        target_clip_bps=target_clip_bps
    )
    candidate_complete_metrics = _CompleteCrossSectionMetricAccumulator(
        target_clip_bps=target_clip_bps,
        absolute_weight=absolute_weight,
        relative_weight=relative_weight,
    )
    baseline_complete_metrics = _CompleteCrossSectionMetricAccumulator(
        target_clip_bps=target_clip_bps,
        absolute_weight=absolute_weight,
        relative_weight=relative_weight,
    )
    parts: dict[str, list[np.ndarray]] = {
        "timestamps": [],
        "pairs": [],
        "actions": [],
        "means": [],
        "q10": [],
        "eligible": [],
    }
    day_delta_sum: dict[int, float] = {}
    day_cell_count: dict[int, int] = {}
    day_complete_absolute_delta_sum: dict[int, float] = {}
    day_complete_centered_delta_sum: dict[int, float] = {}
    day_complete_pair_count: dict[int, int] = {}
    day_best_pair_regret_delta_sum: dict[int, float] = {}
    day_complete_time_action_count: dict[int, int] = {}
    chunk_length = int(_mapping(config.get("training"), "training")["scoring_chunk_length"])
    all_positions = np.arange(ACTION_COUNT, dtype=np.int64)
    expected_head.eval()
    expected_baseline.eval()
    quantile_head.eval()
    with torch.no_grad():
        for local_start in range(0, score_range.rows, chunk_length):
            local_stop = min(local_start + chunk_length, score_range.rows)
            global_start = score_range.start + local_start
            global_stop = score_range.start + local_stop
            representation = torch.from_numpy(
                np.asarray(representations[local_start:local_stop], dtype=np.float32)[None]
            ).to(device)
            target_chunk = build_action_return_chunk_from_arrays(
                open_prices=data.open_prices,
                close_prices=data.close_prices,
                target_valid=data.target_valid,
                coordinates=coordinates,
                start=global_start,
                stop=global_stop,
                action_positions=all_positions,
                round_trip_cost_bps=21.0,
            )
            candidate = expected_net_to_bps(
                expected_head(representation),
                target_scale_bps=expected_config.target_scale_bps,
            )[0]
            constant = expected_net_to_bps(
                expected_baseline(representation),
                target_scale_bps=expected_config.target_scale_bps,
            )[0]
            quantiles = action_quantiles_to_bps(
                quantile_head(representation),
                target_scale_bps=quantile_config.target_scale_bps,
            )[0]
            q10 = quantiles[..., 0]
            candidate_metrics.add(candidate, target_chunk.net_bps, target_chunk.valid)
            baseline_metrics.add(constant, target_chunk.net_bps, target_chunk.valid)
            candidate_complete_metrics.add(
                candidate, target_chunk.net_bps, target_chunk.valid
            )
            baseline_complete_metrics.add(
                constant, target_chunk.net_bps, target_chunk.valid
            )
            winsorized = np.clip(
                np.where(
                    np.asarray(target_chunk.valid, dtype=bool),
                    target_chunk.net_bps.astype(np.float64),
                    0.0,
                ),
                -target_clip_bps,
                target_clip_bps,
            )
            valid = np.asarray(target_chunk.valid, dtype=bool)
            squared_delta = np.where(
                valid,
                np.square(candidate.astype(np.float64) - winsorized)
                - np.square(constant.astype(np.float64) - winsorized),
                0.0,
            )
            row_delta = squared_delta.sum(axis=(1, 2))
            row_cells = valid.sum(axis=(1, 2))
            complete = np.asarray(valid.all(axis=1), dtype=bool)
            complete_pairs = np.broadcast_to(complete[:, None, :], valid.shape)
            candidate_float = candidate.astype(np.float64)
            constant_float = constant.astype(np.float64)
            candidate_residual = candidate_float - winsorized
            constant_residual = constant_float - winsorized
            complete_absolute_delta = np.where(
                complete_pairs,
                np.square(candidate_residual) - np.square(constant_residual),
                0.0,
            )
            centered_target = winsorized - winsorized.mean(axis=1, keepdims=True)
            centered_candidate = candidate_float - candidate_float.mean(
                axis=1, keepdims=True
            )
            centered_constant = constant_float - constant_float.mean(
                axis=1, keepdims=True
            )
            complete_centered_delta = np.where(
                complete_pairs,
                np.square(centered_candidate - centered_target)
                - np.square(centered_constant - centered_target),
                0.0,
            )
            candidate_best_pair = np.argmax(candidate_float, axis=1)
            baseline_best_pair = np.argmax(constant_float, axis=1)
            realized_best = winsorized.max(axis=1)
            candidate_best_realized = np.take_along_axis(
                winsorized, candidate_best_pair[:, None, :], axis=1
            )[:, 0, :]
            baseline_best_realized = np.take_along_axis(
                winsorized, baseline_best_pair[:, None, :], axis=1
            )[:, 0, :]
            best_pair_regret_delta = np.where(
                complete,
                (realized_best - candidate_best_realized)
                - (realized_best - baseline_best_realized),
                0.0,
            )
            row_complete_absolute_delta = complete_absolute_delta.sum(axis=(1, 2))
            row_complete_centered_delta = complete_centered_delta.sum(axis=(1, 2))
            row_complete_pairs = complete_pairs.sum(axis=(1, 2))
            row_best_pair_regret_delta = best_pair_regret_delta.sum(axis=1)
            row_complete_time_actions = complete.sum(axis=1)
            chunk_timestamps = np.asarray(
                data.timestamps[global_start:global_stop], dtype=np.int64
            )
            day_ids = chunk_timestamps // (1440 * ONE_MINUTE_NS)
            for day in np.unique(day_ids):
                selected = day_ids == day
                day_key = int(day)
                day_delta_sum[day_key] = day_delta_sum.get(day_key, 0.0) + float(
                    row_delta[selected].sum()
                )
                day_cell_count[day_key] = day_cell_count.get(day_key, 0) + int(
                    row_cells[selected].sum()
                )
                day_complete_absolute_delta_sum[day_key] = (
                    day_complete_absolute_delta_sum.get(day_key, 0.0)
                    + float(row_complete_absolute_delta[selected].sum())
                )
                day_complete_centered_delta_sum[day_key] = (
                    day_complete_centered_delta_sum.get(day_key, 0.0)
                    + float(row_complete_centered_delta[selected].sum())
                )
                day_complete_pair_count[day_key] = day_complete_pair_count.get(
                    day_key, 0
                ) + int(row_complete_pairs[selected].sum())
                day_best_pair_regret_delta_sum[day_key] = (
                    day_best_pair_regret_delta_sum.get(day_key, 0.0)
                    + float(row_best_pair_regret_delta[selected].sum())
                )
                day_complete_time_action_count[day_key] = (
                    day_complete_time_action_count.get(day_key, 0)
                    + int(row_complete_time_actions[selected].sum())
                )
            pairs, actions, means, selected_q10, eligible = _row_best_expected(
                candidate,
                q10,
                coordinates,
                mean_correction_bps=mean_correction_bps,
                q10_correction_bps=q10_correction_bps,
                extra_friction_bps=extra_friction,
                downside_floor_bps=downside_floor,
            )
            parts["timestamps"].append(
                np.array(data.timestamps[global_start:global_stop], dtype=np.int64, copy=True)
            )
            parts["pairs"].append(pairs)
            parts["actions"].append(actions)
            parts["means"].append(means)
            parts["q10"].append(selected_q10)
            parts["eligible"].append(eligible)
    candidate_metric_payload = candidate_metrics.result()
    candidate_metric_payload.update(candidate_complete_metrics.result())
    baseline_metric_payload = baseline_metrics.result()
    baseline_metric_payload.update(baseline_complete_metrics.result())
    return ExpectedScoreResult(
        candidate_metrics=candidate_metric_payload,
        baseline_metrics=baseline_metric_payload,
        paired_day_mse_delta_bps2={
            day: day_delta_sum[day] / day_cell_count[day]
            for day in sorted(day_delta_sum)
            if day_cell_count[day] > 0
        },
        paired_day_complete_absolute_mse_delta_bps2={
            day: day_complete_absolute_delta_sum[day] / day_complete_pair_count[day]
            for day in sorted(day_complete_absolute_delta_sum)
            if day_complete_pair_count[day] > 0
        },
        paired_day_centered_mse_delta_bps2={
            day: day_complete_centered_delta_sum[day] / day_complete_pair_count[day]
            for day in sorted(day_complete_centered_delta_sum)
            if day_complete_pair_count[day] > 0
        },
        paired_day_best_pair_regret_delta_bps={
            day: day_best_pair_regret_delta_sum[day]
            / day_complete_time_action_count[day]
            for day in sorted(day_best_pair_regret_delta_sum)
            if day_complete_time_action_count[day] > 0
        },
        compact=ExpectedCompactColumns(
            timestamps=np.concatenate(parts["timestamps"]).astype(np.int64, copy=False),
            pair_indices=np.concatenate(parts["pairs"]).astype(np.int16, copy=False),
            action_ids=np.concatenate(parts["actions"]).astype(np.int16, copy=False),
            predicted_mean_net_bps=np.concatenate(parts["means"]).astype(
                np.float32, copy=False
            ),
            predicted_q10_net_bps=np.concatenate(parts["q10"]).astype(
                np.float32, copy=False
            ),
            model_eligible=np.concatenate(parts["eligible"]).astype(bool, copy=False),
        ),
    )


def _compact_prediction(columns: CompactColumns) -> CompactActionPredictions:
    return CompactActionPredictions(
        timestamps=np.array(columns.timestamps, dtype=np.int64, copy=True),
        pair_indices=np.array(columns.pair_indices, dtype=np.int16, copy=True),
        action_ids=np.array(columns.action_ids, dtype=np.int16, copy=True),
        raw_lower_quantile_bps=np.array(
            columns.raw_lower_quantile_bps, dtype=np.float32, copy=True
        ),
    )


def _execution_data(
    predictions: CompactActionPredictions,
    data: PrefixArrays,
    score_range: IndexRange,
    vocabulary: TimingActionVocabulary,
) -> ActionExecutionData:
    rows = np.arange(score_range.start, score_range.stop, dtype=np.int64)
    pairs = np.asarray(predictions.pair_indices, dtype=np.int64)
    valid = np.asarray(data.target_valid[score_range.start : score_range.stop], dtype=bool)
    candidate_valid = valid[np.arange(score_range.rows, dtype=np.int64), pairs]
    return ActionExecutionData(
        store_row_indices=rows,
        candidate_valid=np.asarray(candidate_valid, dtype=bool),
        open_prices=data.open_prices,
        close_prices=data.close_prices,
        symbols=data.symbols,
        vocabulary=vocabulary,
    )


def _save_compact_predictions(path: Path, result: ScoreResult) -> None:
    payload: dict[str, np.ndarray] = {}
    for level, columns in sorted(result.compact_by_level.items()):
        suffix = f"q{int(round(level * 100)):02d}"
        payload[f"{suffix}_timestamps"] = np.asarray(columns.timestamps, dtype=np.int64)
        payload[f"{suffix}_pair_indices"] = np.asarray(columns.pair_indices, dtype=np.int16)
        payload[f"{suffix}_action_ids"] = np.asarray(columns.action_ids, dtype=np.int16)
        payload[f"{suffix}_raw_lower_quantile_bps"] = np.asarray(
            columns.raw_lower_quantile_bps, dtype=np.float32
        )
    np.savez_compressed(path, **payload)  # type: ignore[arg-type]


def _trade_rows(result_payload: Mapping[str, object]) -> list[dict[str, object]]:
    raw = _sequence(result_payload.get("trades", []), "serialized replay trades")
    return [
        {str(key): value for key, value in _mapping(item, "serialized trade").items()}
        for item in raw
    ]


def _run_policies(
    december: ScoreResult,
    january: ScoreResult,
    corrections: Mapping[float, SelectionCorrection],
    data: PrefixArrays,
    ranges: Mapping[str, IndexRange],
    vocabulary: TimingActionVocabulary,
    config: Mapping[str, object],
    output: Path,
    *,
    candidate_pinball_improved: bool,
) -> dict[str, object]:
    selection = _mapping(config.get("selection"), "selection")
    gates = _mapping(config.get("gates"), "gates")
    reporting = _mapping(config.get("reporting"), "reporting")
    correction_quantile = float(selection["selection_correction_quantile"])
    coverage_floor = float(gates["minimum_selected_lower_bound_coverage"])
    if not np.isclose(correction_quantile, 0.90) or not np.isclose(
        coverage_floor, correction_quantile
    ):
        raise ValueError("selection correction and selected-coverage gate must both be 0.90")
    if gates.get("require_positive_stressed_compounded_return") is not True:
        raise ValueError("the +10-bps stressed compounded-return gate must remain enabled")
    extra_safety = float(selection["additional_friction_bps"])
    cooldown = int(selection["cooldown_minutes"])
    maximum_entries = int(selection["maximum_entries_per_utc_day"])
    cadence_targets = tuple(
        float(value)
        for value in _sequence(selection["cadence_targets_per_day"], "cadence targets")
    )
    stress_levels = tuple(
        float(value)
        for value in _sequence(reporting["extra_friction_bps"], "stress levels")
    )
    results: dict[str, object] = {}
    for level in sorted(december.compact_by_level):
        suffix = f"q{int(round(level * 100)):02d}"
        december_prediction = _compact_prediction(december.compact_by_level[level])
        january_prediction = _compact_prediction(january.compact_by_level[level])
        december_execution = _execution_data(
            december_prediction, data, ranges["december"], vocabulary
        )
        january_execution = _execution_data(
            january_prediction, data, ranges["january"], vocabulary
        )
        correction = corrections[level]
        count_data = prepare_action_utility_count_data(
            december_prediction,
            vocabulary,
            correction,
            extra_safety_bps=extra_safety,
        )
        calibrations = calibrate_action_utility_cadences(
            count_data,
            target_trades_per_utc_day=cadence_targets,
            cooldown_minutes=cooldown,
            max_entries_per_utc_day=maximum_entries,
        )
        policy_rows: list[dict[str, object]] = []
        for calibration in calibrations:
            december_replay = replay_action_utility(
                december_prediction,
                december_execution,
                correction,
                calibration.threshold,
                target_trades_per_utc_day=calibration.target_trades_per_utc_day,
                nominal_lower_bound_coverage=coverage_floor,
                extra_safety_bps=extra_safety,
                extra_stress_bps=stress_levels,
                cooldown_minutes=cooldown,
                max_entries_per_utc_day=maximum_entries,
            )
            january_replay = replay_action_utility(
                january_prediction,
                january_execution,
                correction,
                calibration.threshold,
                target_trades_per_utc_day=calibration.target_trades_per_utc_day,
                nominal_lower_bound_coverage=coverage_floor,
                extra_safety_bps=extra_safety,
                extra_stress_bps=stress_levels,
                cooldown_minutes=cooldown,
                max_entries_per_utc_day=maximum_entries,
            )
            gate = evaluate_action_utility_gate(
                january_replay,
                candidate_pinball_improved=candidate_pinball_improved,
                minimum_trades=int(gates["minimum_january_trades"]),
                minimum_contributing_symbols=int(gates["minimum_contributing_symbols"]),
                minimum_distinct_actions=int(gates["minimum_distinct_actions"]),
                maximum_symbol_trade_share=float(gates["maximum_symbol_share"]),
                maximum_action_trade_share=float(gates["maximum_action_share"]),
                maximum_drawdown_bps=float(gates["maximum_drawdown_bps"]),
                required_extra_stress_bps=extra_safety,
            )
            target_suffix = str(calibration.target_trades_per_utc_day).replace(".", "p")
            december_payload = asdict(december_replay)
            january_payload = asdict(january_replay)
            _write_csv(
                output / f"trades-december-{suffix}-target-{target_suffix}.csv",
                _trade_rows(december_payload),
            )
            _write_csv(
                output / f"trades-january-{suffix}-target-{target_suffix}.csv",
                _trade_rows(january_payload),
            )
            policy_rows.append(
                {
                    "calibration": asdict(calibration),
                    "december": december_payload,
                    "january": january_payload,
                    "gate": asdict(gate),
                }
            )
        results[suffix] = {
            "forecast_quantile_level": level,
            "selection_correction": asdict(correction),
            "policies": policy_rows,
        }
    return results


def _calibrate_preliminary_corrections(
    preliminary_december: ScoreResult,
    data: PrefixArrays,
    december_range: IndexRange,
    vocabulary: TimingActionVocabulary,
    config: Mapping[str, object],
) -> dict[float, SelectionCorrection]:
    selection = _mapping(config.get("selection"), "selection")
    correction_quantile = float(selection["selection_correction_quantile"])
    corrections: dict[float, SelectionCorrection] = {}
    for level, columns in preliminary_december.compact_by_level.items():
        predictions = _compact_prediction(columns)
        execution = _execution_data(predictions, data, december_range, vocabulary)
        corrections[level] = calibrate_selection_correction(
            predictions,
            execution,
            q=correction_quantile,
        )
    return corrections


@dataclass(frozen=True)
class ExpectedCorrectionResult:
    passed: bool
    reasons: tuple[str, ...]
    optimism_correction_bps: float | None
    q10_correction_bps: float | None
    preliminary_calibration: Mapping[str, object] | None
    preliminary_trades: int
    preliminary_active_days: int
    bootstrap_evidence: Mapping[str, object] | None
    q10_evidence: Mapping[str, object] | None


def _expected_generic_predictions(
    columns: ExpectedCompactColumns,
    *,
    mean_correction_bps: float,
    extra_friction_bps: float,
) -> CompactActionPredictions:
    raw_mean = np.array(columns.predicted_mean_net_bps, dtype=np.float32, copy=True)
    # Preserve the compact row while making a downside-vetoed candidate fail
    # the generic cash gate deterministically.
    ineligible_value = float(mean_correction_bps + extra_friction_bps - 1.0)
    raw_mean[~np.asarray(columns.model_eligible, dtype=bool)] = ineligible_value
    return CompactActionPredictions(
        timestamps=np.array(columns.timestamps, dtype=np.int64, copy=True),
        pair_indices=np.array(columns.pair_indices, dtype=np.int16, copy=True),
        action_ids=np.array(columns.action_ids, dtype=np.int16, copy=True),
        raw_lower_quantile_bps=raw_mean,
    )


def _expected_realized_net(
    columns: ExpectedCompactColumns,
    data: PrefixArrays,
    score_range: IndexRange,
    vocabulary: TimingActionVocabulary,
) -> tuple[np.ndarray, np.ndarray]:
    rows = np.arange(score_range.start, score_range.stop, dtype=np.int64)
    pairs = np.asarray(columns.pair_indices, dtype=np.int64)
    actions = np.asarray(columns.action_ids, dtype=np.int64)
    delays = np.asarray(
        [vocabulary.action(int(action)).entry_delay_minutes for action in actions],
        dtype=np.int64,
    )
    exits = np.asarray(
        [vocabulary.action(int(action)).actual_exit_offset_minutes for action in actions],
        dtype=np.int64,
    )
    entries = rows + delays + 1
    exit_rows = rows + exits
    valid = (
        np.asarray(data.target_valid[score_range.start : score_range.stop], dtype=bool)[
            np.arange(score_range.rows), pairs
        ]
        & np.asarray(columns.model_eligible, dtype=bool)
        & (entries < HARD_PREFIX_CEILING)
        & (exit_rows < HARD_PREFIX_CEILING)
    )
    realized = np.full(score_range.rows, np.nan, dtype=np.float64)
    selected = np.flatnonzero(valid)
    if len(selected):
        entry = np.asarray(data.open_prices[entries[selected], pairs[selected]], dtype=np.float64)
        exit_price = np.asarray(
            data.close_prices[exit_rows[selected], pairs[selected]], dtype=np.float64
        )
        usable = (
            np.isfinite(entry)
            & np.isfinite(exit_price)
            & (entry > 0.0)
            & (exit_price > 0.0)
        )
        valid[selected[~usable]] = False
        usable_rows = selected[usable]
        realized[usable_rows] = (
            exit_price[usable] / entry[usable] - 1.0
        ) * 10_000.0 - 21.0
    return realized, valid


def _cluster_bootstrap_mean_evidence(
    values: np.ndarray,
    selected_timestamps: np.ndarray,
    all_timestamps: np.ndarray,
    *,
    resamples: int,
    confidence_level: float,
    seed: int,
) -> dict[str, object]:
    if resamples < 1 or not 0.0 < confidence_level < 1.0:
        raise ValueError("invalid cluster-bootstrap configuration")
    observed = np.asarray(values, dtype=np.float64)
    selected = np.asarray(selected_timestamps, dtype=np.int64)
    all_values = np.asarray(all_timestamps, dtype=np.int64)
    if observed.shape != selected.shape or not len(observed):
        raise ValueError("cluster bootstrap requires aligned non-empty observations")
    day_ns = 1440 * ONE_MINUTE_NS
    calendar_days = np.unique(all_values // day_ns)
    selected_days = selected // day_ns
    day_sums = np.asarray(
        [observed[selected_days == day].sum() for day in calendar_days], dtype=np.float64
    )
    day_counts = np.asarray(
        [np.sum(selected_days == day) for day in calendar_days], dtype=np.int64
    )
    generator = np.random.default_rng(seed)
    samples = generator.integers(
        0,
        len(calendar_days),
        size=(resamples, len(calendar_days)),
        endpoint=False,
    )
    sampled_counts = day_counts[samples].sum(axis=1)
    # With the declared 15-active-day floor this event is effectively absent,
    # but filter deterministically rather than inventing a mean for an empty draw.
    usable = sampled_counts > 0
    means = day_sums[samples].sum(axis=1)[usable] / sampled_counts[usable]
    if len(means) < max(100, int(0.99 * resamples)):
        raise ValueError("too many empty UTC-day bootstrap resamples")
    alpha = 1.0 - confidence_level
    return {
        "calendar_days": int(len(calendar_days)),
        "active_days": int(np.sum(day_counts > 0)),
        "observations": int(len(observed)),
        "requested_resamples": resamples,
        "usable_resamples": int(len(means)),
        "confidence_level": confidence_level,
        "observed_mean_bps": float(observed.mean()),
        "lower_mean_bps": float(np.quantile(means, alpha, method="lower")),
        "median_mean_bps": float(np.quantile(means, 0.50)),
        "upper_mean_bps": float(np.quantile(means, confidence_level, method="higher")),
        "seed": seed,
    }


def _calibrate_expected_corrections(
    preliminary: ExpectedScoreResult,
    data: PrefixArrays,
    december_range: IndexRange,
    vocabulary: TimingActionVocabulary,
    config: Mapping[str, object],
) -> ExpectedCorrectionResult:
    policy = _mapping(config.get("expected_policy"), "expected_policy")
    selection = _mapping(config.get("selection"), "selection")
    extra_friction = float(policy["additional_friction_bps"])
    if extra_friction != float(selection["additional_friction_bps"]):
        raise ValueError("mean and quantile policies must use the same +10-bps stress")
    predictions = _expected_generic_predictions(
        preliminary.compact,
        mean_correction_bps=0.0,
        extra_friction_bps=extra_friction,
    )
    count_data = prepare_action_utility_count_data(
        predictions,
        vocabulary,
        0.0,
        extra_safety_bps=extra_friction,
    )
    target = float(policy["preliminary_cadence_target_per_day"])
    calibrations = calibrate_action_utility_cadences(
        count_data,
        target_trades_per_utc_day=(target,),
        cooldown_minutes=int(selection["cooldown_minutes"]),
        max_entries_per_utc_day=int(selection["maximum_entries_per_utc_day"]),
    )
    calibration = calibrations[0]
    count_result = replay_action_utility_count(
        count_data,
        calibration.threshold,
        cooldown_minutes=int(selection["cooldown_minutes"]),
        max_entries_per_utc_day=int(selection["maximum_entries_per_utc_day"]),
    )
    selected = np.asarray(count_result.selected_indices, dtype=np.int64)
    realized, valid = _expected_realized_net(
        preliminary.compact, data, december_range, vocabulary
    )
    selected = selected[valid[selected]]
    day_ns = 1440 * ONE_MINUTE_NS
    active_days = len(
        np.unique(np.asarray(preliminary.compact.timestamps)[selected] // day_ns)
    )
    minimum_trades = int(policy["minimum_preliminary_trades"])
    minimum_days = int(policy["minimum_preliminary_active_days"])
    reasons: list[str] = []
    if len(selected) < minimum_trades:
        reasons.append("insufficient_preliminary_trades")
    if active_days < minimum_days:
        reasons.append("insufficient_preliminary_active_days")
    if len(selected) == 0:
        reasons.append("no_executable_preliminary_candidates")
    if reasons:
        return ExpectedCorrectionResult(
            passed=False,
            reasons=tuple(reasons),
            optimism_correction_bps=None,
            q10_correction_bps=None,
            preliminary_calibration=asdict(calibration),
            preliminary_trades=int(len(selected)),
            preliminary_active_days=active_days,
            bootstrap_evidence=None,
            q10_evidence=None,
        )

    means = np.asarray(preliminary.compact.predicted_mean_net_bps, dtype=np.float64)[selected]
    q10 = np.asarray(preliminary.compact.predicted_q10_net_bps, dtype=np.float64)[selected]
    actual = realized[selected]
    mean_residual = means - actual
    q10_residual = q10 - actual
    bootstrap = _cluster_bootstrap_mean_evidence(
        mean_residual,
        np.asarray(preliminary.compact.timestamps, dtype=np.int64)[selected],
        np.asarray(preliminary.compact.timestamps, dtype=np.int64),
        resamples=int(policy["optimism_bootstrap_resamples"]),
        confidence_level=float(policy["optimism_confidence_level"]),
        seed=int(policy["optimism_bootstrap_seed"]),
    )
    optimism = max(0.0, float(cast(float, bootstrap["upper_mean_bps"])))
    q10_quantile = float(policy["q10_selection_correction_quantile"])
    q10_correction = max(
        0.0,
        float(np.quantile(q10_residual, q10_quantile, method="higher")),
    )
    corrected_q10 = q10 - q10_correction
    q10_evidence = {
        "quantile": q10_quantile,
        "correction_bps": q10_correction,
        "raw_coverage": float(np.mean(actual >= q10)),
        "corrected_coverage": float(np.mean(actual >= corrected_q10)),
        "selected_trades": int(len(selected)),
    }
    return ExpectedCorrectionResult(
        passed=True,
        reasons=(),
        optimism_correction_bps=optimism,
        q10_correction_bps=q10_correction,
        preliminary_calibration=asdict(calibration),
        preliminary_trades=int(len(selected)),
        preliminary_active_days=active_days,
        bootstrap_evidence=bootstrap,
        q10_evidence=q10_evidence,
    )


def _save_expected_predictions(path: Path, result: ExpectedScoreResult) -> None:
    columns = result.compact
    np.savez_compressed(
        path,
        timestamps=np.asarray(columns.timestamps, dtype=np.int64),
        pair_indices=np.asarray(columns.pair_indices, dtype=np.int16),
        action_ids=np.asarray(columns.action_ids, dtype=np.int16),
        predicted_mean_net_bps=np.asarray(columns.predicted_mean_net_bps, dtype=np.float32),
        predicted_q10_net_bps=np.asarray(columns.predicted_q10_net_bps, dtype=np.float32),
        model_eligible=np.asarray(columns.model_eligible, dtype=bool),
    )


def _paired_day_mse_interval(
    day_delta: Mapping[int, float],
    *,
    resamples: int,
    confidence_level: float,
    seed: int,
) -> dict[str, object]:
    values = np.asarray([day_delta[day] for day in sorted(day_delta)], dtype=np.float64)
    if len(values) < 2 or resamples < 1 or not 0.0 < confidence_level < 1.0:
        raise ValueError("paired-day MSE interval requires at least two days")
    generator = np.random.default_rng(seed)
    samples = generator.choice(values, size=(resamples, len(values)), replace=True).mean(axis=1)
    alpha = (1.0 - confidence_level) / 2.0
    return {
        "days": int(len(values)),
        "resamples": resamples,
        "confidence_level": confidence_level,
        "observed_mean_delta_bps2": float(values.mean()),
        "lower_delta_bps2": float(np.quantile(samples, alpha, method="lower")),
        "upper_delta_bps2": float(
            np.quantile(samples, 1.0 - alpha, method="higher")
        ),
        "seed": seed,
    }


def _paired_day_diagnostic(
    day_delta: Mapping[int, float],
    *,
    resamples: int,
    confidence_level: float,
    seed: int,
) -> dict[str, object]:
    values = np.asarray([day_delta[day] for day in sorted(day_delta)], dtype=np.float64)
    if len(values) < 2:
        return {
            "available": False,
            "reason": "requires_at_least_two_utc_days",
            "days": int(len(values)),
            "resamples": resamples,
            "confidence_level": confidence_level,
            "seed": seed,
        }
    if resamples < 1 or not 0.0 < confidence_level < 1.0:
        raise ValueError("invalid paired-day diagnostic configuration")
    generator = np.random.default_rng(seed)
    samples = generator.choice(values, size=(resamples, len(values)), replace=True).mean(axis=1)
    alpha = 1.0 - confidence_level
    return {
        "available": True,
        "days": int(len(values)),
        "resamples": resamples,
        "confidence_level": confidence_level,
        "observed_mean_delta": float(values.mean()),
        "one_sided_lower_delta": float(np.quantile(samples, alpha, method="lower")),
        "one_sided_upper_delta": float(
            np.quantile(samples, confidence_level, method="higher")
        ),
        "seed": seed,
    }


def _expected_december_model_gate(
    result: ExpectedScoreResult,
    correction: ExpectedCorrectionResult,
    config: Mapping[str, object],
) -> dict[str, object]:
    """Apply only the frozen Iteration-3 gate; retain stronger checks as diagnostics."""

    selection = _mapping(
        config.get("expected_model_selection"), "expected_model_selection"
    )
    if selection.get("advancing_branch") != "selection_aware":
        raise ValueError("selection-aware must remain the sole advancing expected branch")
    if selection.get("direct_branch_role") != "evidence_only":
        raise ValueError("direct expected-net branch must remain evidence-only")
    maximum_ratio = float(selection["maximum_absolute_mse_ratio_to_baseline"])
    if maximum_ratio != 1.02:
        raise ValueError("absolute-MSE gate ratio must remain exactly 1.02")
    if selection.get("require_centered_mse_improvement") is not True:
        raise ValueError("centered-MSE improvement gate must remain enabled")

    candidate = result.candidate_metrics
    baseline = result.baseline_metrics
    candidate_absolute = float(cast(float, candidate["complete_absolute_mse_bps2"]))
    baseline_absolute = float(cast(float, baseline["complete_absolute_mse_bps2"]))
    candidate_centered = float(cast(float, candidate["complete_centered_mse_bps2"]))
    baseline_centered = float(cast(float, baseline["complete_centered_mse_bps2"]))
    absolute_ratio = (
        candidate_absolute / baseline_absolute
        if baseline_absolute > 0.0
        else (0.0 if candidate_absolute <= 0.0 else float("inf"))
    )
    correction_supply_passed = bool(
        correction.passed
        and correction.optimism_correction_bps is not None
        and correction.q10_correction_bps is not None
        and np.isfinite(correction.optimism_correction_bps)
        and np.isfinite(correction.q10_correction_bps)
    )
    absolute_passed = bool(
        np.isfinite(absolute_ratio) and absolute_ratio <= maximum_ratio
    )
    centered_passed = bool(
        np.isfinite(candidate_centered)
        and np.isfinite(baseline_centered)
        and candidate_centered < baseline_centered
    )
    reasons: list[str] = []
    if not correction_supply_passed:
        reasons.append("december_correction_supply_failed")
    if not absolute_passed:
        reasons.append("complete_absolute_mse_exceeds_1p02_baseline")
    if not centered_passed:
        reasons.append("complete_centered_mse_not_improved")

    resamples = int(selection["diagnostic_paired_day_bootstrap_resamples"])
    confidence = float(selection["diagnostic_confidence_level"])
    seed = int(selection["diagnostic_bootstrap_seed"])
    candidate_total = float(
        cast(float, candidate["complete_weighted_selection_loss_bps2"])
    )
    baseline_total = float(
        cast(float, baseline["complete_weighted_selection_loss_bps2"])
    )
    candidate_bias = float(cast(float, candidate["complete_mean_error_bps"]))
    baseline_bias = float(cast(float, baseline["complete_mean_error_bps"]))
    candidate_regret = float(
        cast(float, candidate["complete_best_pair_regret_bps"])
    )
    baseline_regret = float(
        cast(float, baseline["complete_best_pair_regret_bps"])
    )
    return {
        "passed": not reasons,
        "reasons": reasons,
        "declared_vetoes_only": True,
        "criteria": {
            "correction_supply": {
                "passed": correction_supply_passed,
                "minimum_preliminary_trades": 30,
                "minimum_preliminary_active_days": 15,
                "observed_trades": correction.preliminary_trades,
                "observed_active_days": correction.preliminary_active_days,
            },
            "absolute_mse_ratio": {
                "passed": absolute_passed,
                "candidate_bps2": candidate_absolute,
                "baseline_bps2": baseline_absolute,
                "ratio": absolute_ratio,
                "maximum_ratio": maximum_ratio,
            },
            "centered_mse_improvement": {
                "passed": centered_passed,
                "candidate_bps2": candidate_centered,
                "baseline_bps2": baseline_centered,
                "delta_bps2": candidate_centered - baseline_centered,
            },
        },
        "non_veto_diagnostics": {
            "weighted_selection_objective": {
                "candidate_bps2": candidate_total,
                "baseline_bps2": baseline_total,
                "delta_bps2": candidate_total - baseline_total,
                "improved": candidate_total < baseline_total,
            },
            "global_mean_bias": {
                "candidate_bps": candidate_bias,
                "candidate_absolute_bps": abs(candidate_bias),
                "baseline_bps": baseline_bias,
                "candidate_within_2bps": abs(candidate_bias) <= 2.0,
            },
            "predicted_best_pair_regret": {
                "candidate_bps": candidate_regret,
                "baseline_bps": baseline_regret,
                "delta_bps": candidate_regret - baseline_regret,
                "improved": candidate_regret < baseline_regret,
            },
            "paired_day_complete_absolute_mse_delta": _paired_day_diagnostic(
                result.paired_day_complete_absolute_mse_delta_bps2,
                resamples=resamples,
                confidence_level=confidence,
                seed=seed,
            ),
            "paired_day_centered_mse_delta": _paired_day_diagnostic(
                result.paired_day_centered_mse_delta_bps2,
                resamples=resamples,
                confidence_level=confidence,
                seed=seed,
            ),
            "paired_day_best_pair_regret_delta": _paired_day_diagnostic(
                result.paired_day_best_pair_regret_delta_bps,
                resamples=resamples,
                confidence_level=confidence,
                seed=seed,
            ),
        },
    }


def _expected_selected_q10_coverage(
    replay_payload: Mapping[str, object],
    columns: ExpectedCompactColumns,
    correction_bps: float,
) -> float | None:
    raw_trades = _sequence(replay_payload.get("trades", []), "expected replay trades")
    if not raw_trades:
        return None
    covered: list[bool] = []
    q10 = np.asarray(columns.predicted_q10_net_bps, dtype=np.float64)
    for raw_trade in raw_trades:
        trade = _mapping(raw_trade, "expected replay trade")
        index = int(cast(int, trade["signal_index"]))
        realized = float(cast(float, trade["realized_net_bps"]))
        covered.append(realized >= float(q10[index] - correction_bps))
    return float(np.mean(covered))


def _expected_stressed_bootstrap(
    replay_payload: Mapping[str, object],
    all_timestamps: np.ndarray,
    *,
    extra_friction_bps: float,
    resamples: int,
    confidence_level: float,
    seed: int,
) -> dict[str, object] | None:
    raw_trades = _sequence(replay_payload.get("trades", []), "expected replay trades")
    if not raw_trades:
        return None
    timestamps = np.asarray(
        [int(cast(int, _mapping(item, "trade")["signal_time_ns"])) for item in raw_trades],
        dtype=np.int64,
    )
    stressed = np.asarray(
        [
            float(cast(float, _mapping(item, "trade")["realized_net_bps"]))
            - extra_friction_bps
            for item in raw_trades
        ],
        dtype=np.float64,
    )
    try:
        return _cluster_bootstrap_mean_evidence(
            stressed,
            timestamps,
            all_timestamps,
            resamples=resamples,
            confidence_level=confidence_level,
            seed=seed,
        )
    except ValueError as error:
        # This bootstrap is descriptive after the declared December model gate.
        # A sparse/degenerate diagnostic must not become an implicit policy veto.
        return {
            "available": False,
            "reason": str(error),
            "observations": int(len(stressed)),
            "requested_resamples": resamples,
            "confidence_level": confidence_level,
            "seed": seed,
        }


def _expected_gate(
    replay_payload: Mapping[str, object],
    *,
    calibration_target: float,
    december_model_gate_passed: bool,
    non_veto_model_diagnostics: Mapping[str, object],
    q10_coverage: float | None,
    stressed_bootstrap: Mapping[str, object] | None,
    config: Mapping[str, object],
) -> dict[str, object]:
    policy = _mapping(config.get("expected_policy"), "expected_policy")
    gates = _mapping(config.get("gates"), "gates")
    model_selection = _mapping(
        config.get("expected_model_selection"), "expected_model_selection"
    )
    diagnostic_veto_flags = (
        "final_policy_december_global_mse_veto",
        "final_policy_december_paired_day_veto",
        "final_policy_january_global_mse_veto",
        "final_policy_stressed_mean_bootstrap_veto",
    )
    for flag in diagnostic_veto_flags:
        if model_selection.get(flag) is not False:
            raise ValueError(
                f"selection-aware final policy requires {flag}=false"
            )
    primary_target = float(policy["primary_cadence_target_per_day"])
    if not np.isclose(calibration_target, primary_target):
        return {
            "evaluated": False,
            "passed": False,
            "reasons": ["diagnostic_cadence_not_primary"],
            "primary_target_trades_per_day": primary_target,
            "non_veto_model_diagnostics": dict(non_veto_model_diagnostics),
            "non_veto_stressed_mean_bootstrap": (
                None if stressed_bootstrap is None else dict(stressed_bootstrap)
            ),
        }
    reasons: list[str] = []
    if not december_model_gate_passed:
        reasons.append("declared_december_model_gate_failed")
    trades_per_day = float(cast(float, replay_payload["trades_per_utc_day"]))
    if not 1.0 <= trades_per_day < 2.0:
        reasons.append("cadence_outside_moderate_band")
    if float(cast(float, replay_payload["active_day_fraction"])) < 0.60:
        reasons.append("active_day_fraction_below_moderate_floor")
    if int(cast(int, replay_payload["trade_count"])) < int(gates["minimum_january_trades"]):
        reasons.append("insufficient_trades")
    if int(cast(int, replay_payload["contributing_symbol_count"])) < int(
        gates["minimum_contributing_symbols"]
    ):
        reasons.append("insufficient_contributing_symbols")
    if int(cast(int, replay_payload["distinct_action_count"])) < int(
        gates["minimum_distinct_actions"]
    ):
        reasons.append("insufficient_action_diversity")
    if float(cast(float, replay_payload["maximum_symbol_trade_share"])) > float(
        gates["maximum_symbol_share"]
    ):
        reasons.append("maximum_symbol_share_exceeded")
    if float(cast(float, replay_payload["maximum_action_trade_share"])) > float(
        gates["maximum_action_share"]
    ):
        reasons.append("maximum_action_share_exceeded")
    if int(cast(int, replay_payload["invalid_execution_abstentions"])) != 0:
        reasons.append("invalid_execution_abstentions")
    if q10_coverage is None or q10_coverage < 0.90:
        reasons.append("selected_q10_undercoverage")
    stresses = _sequence(replay_payload.get("stresses", []), "expected stresses")
    required_stress = float(policy["additional_friction_bps"])
    stress = next(
        (
            _mapping(item, "expected stress")
            for item in stresses
            if np.isclose(
                float(cast(float, _mapping(item, "expected stress")["extra_round_trip_bps"])),
                required_stress,
            )
        ),
        None,
    )
    if stress is None:
        raise ValueError("expected replay lacks the required +10-bps stress")
    if float(cast(float, stress["compounded_return_bps"])) <= 0.0:
        reasons.append("non_positive_required_stress_return")
    if float(cast(float, stress["maximum_drawdown_bps"])) > float(
        gates["maximum_drawdown_bps"]
    ):
        reasons.append("required_stress_drawdown_exceeded")
    return {
        "evaluated": True,
        "passed": not reasons,
        "reasons": reasons,
        "primary_target_trades_per_day": primary_target,
        "cadence_band": "moderate_[1,2)",
        "active_day_fraction_floor": 0.60,
        "non_veto_model_diagnostics": dict(non_veto_model_diagnostics),
        "non_veto_stressed_mean_bootstrap": (
            None if stressed_bootstrap is None else dict(stressed_bootstrap)
        ),
    }


def _run_expected_policies(
    december: ExpectedScoreResult,
    january: ExpectedScoreResult,
    correction: ExpectedCorrectionResult,
    data: PrefixArrays,
    ranges: Mapping[str, IndexRange],
    vocabulary: TimingActionVocabulary,
    config: Mapping[str, object],
    output: Path,
    *,
    artifact_stem: str = "expected",
    december_model_gate_passed: bool,
) -> dict[str, object]:
    if not artifact_stem or any(
        character not in "abcdefghijklmnopqrstuvwxyz-" for character in artifact_stem
    ):
        raise ValueError("expected-policy artifact stem must use lowercase letters and hyphens")
    if (
        not correction.passed
        or correction.optimism_correction_bps is None
        or correction.q10_correction_bps is None
    ):
        raise ValueError("expected policy cannot run without frozen corrections")
    if not december_model_gate_passed:
        raise ValueError(
            "selection-aware expected policy cannot run before its declared December gate"
        )
    policy = _mapping(config.get("expected_policy"), "expected_policy")
    selection = _mapping(config.get("selection"), "selection")
    reporting = _mapping(config.get("reporting"), "reporting")
    extra = float(policy["additional_friction_bps"])
    december_prediction = _expected_generic_predictions(
        december.compact,
        mean_correction_bps=correction.optimism_correction_bps,
        extra_friction_bps=extra,
    )
    january_prediction = _expected_generic_predictions(
        january.compact,
        mean_correction_bps=correction.optimism_correction_bps,
        extra_friction_bps=extra,
    )
    december_execution = _execution_data(
        december_prediction, data, ranges["december"], vocabulary
    )
    january_execution = _execution_data(
        january_prediction, data, ranges["january"], vocabulary
    )
    count_data = prepare_action_utility_count_data(
        december_prediction,
        vocabulary,
        correction.optimism_correction_bps,
        extra_safety_bps=extra,
    )
    targets = tuple(
        float(value)
        for value in _sequence(selection["cadence_targets_per_day"], "cadence targets")
    )
    calibrations = calibrate_action_utility_cadences(
        count_data,
        target_trades_per_utc_day=targets,
        cooldown_minutes=int(selection["cooldown_minutes"]),
        max_entries_per_utc_day=int(selection["maximum_entries_per_utc_day"]),
    )
    bootstrap_resamples = int(policy["optimism_bootstrap_resamples"])
    bootstrap_confidence = float(policy["optimism_confidence_level"])
    bootstrap_seed = int(policy["optimism_bootstrap_seed"])
    paired_interval = _paired_day_diagnostic(
        december.paired_day_mse_delta_bps2,
        resamples=bootstrap_resamples,
        confidence_level=bootstrap_confidence,
        seed=bootstrap_seed,
    )
    december_global_mse_improved = float(
        cast(float, december.candidate_metrics["winsorized_mse_bps2"])
    ) < float(cast(float, december.baseline_metrics["winsorized_mse_bps2"]))
    january_global_mse_improved = float(
        cast(float, january.candidate_metrics["winsorized_mse_bps2"])
    ) < float(cast(float, january.baseline_metrics["winsorized_mse_bps2"]))
    non_veto_model_diagnostics: dict[str, object] = {
        "legacy_december_global_mse_improved": december_global_mse_improved,
        "legacy_december_paired_day_mse_interval": paired_interval,
        "january_global_mse_improved": january_global_mse_improved,
        "declared_as_veto": False,
        "reason": (
            "the selection-aware model already passed its frozen December absolute-ratio, "
            "centered-MSE, and correction-supply gate"
        ),
    }
    stress_levels = tuple(
        float(value)
        for value in _sequence(reporting["extra_friction_bps"], "stress levels")
    )
    rows: list[dict[str, object]] = []
    for calibration in calibrations:
        december_replay = replay_action_utility(
            december_prediction,
            december_execution,
            correction.optimism_correction_bps,
            calibration.threshold,
            target_trades_per_utc_day=calibration.target_trades_per_utc_day,
            nominal_lower_bound_coverage=0.50,
            extra_safety_bps=extra,
            extra_stress_bps=stress_levels,
            cooldown_minutes=int(selection["cooldown_minutes"]),
            max_entries_per_utc_day=int(selection["maximum_entries_per_utc_day"]),
        )
        january_replay = replay_action_utility(
            january_prediction,
            january_execution,
            correction.optimism_correction_bps,
            calibration.threshold,
            target_trades_per_utc_day=calibration.target_trades_per_utc_day,
            nominal_lower_bound_coverage=0.50,
            extra_safety_bps=extra,
            extra_stress_bps=stress_levels,
            cooldown_minutes=int(selection["cooldown_minutes"]),
            max_entries_per_utc_day=int(selection["maximum_entries_per_utc_day"]),
        )
        december_payload = asdict(december_replay)
        january_payload = asdict(january_replay)
        q10_coverage = _expected_selected_q10_coverage(
            january_payload,
            january.compact,
            correction.q10_correction_bps,
        )
        stressed_bootstrap = _expected_stressed_bootstrap(
            january_payload,
            np.asarray(january.compact.timestamps, dtype=np.int64),
            extra_friction_bps=extra,
            resamples=bootstrap_resamples,
            confidence_level=bootstrap_confidence,
            seed=bootstrap_seed,
        )
        gate = _expected_gate(
            january_payload,
            calibration_target=calibration.target_trades_per_utc_day,
            december_model_gate_passed=december_model_gate_passed,
            non_veto_model_diagnostics=non_veto_model_diagnostics,
            q10_coverage=q10_coverage,
            stressed_bootstrap=stressed_bootstrap,
            config=config,
        )
        target_suffix = str(calibration.target_trades_per_utc_day).replace(".", "p")
        _write_csv(
            output / f"trades-{artifact_stem}-december-target-{target_suffix}.csv",
            _trade_rows(december_payload),
        )
        _write_csv(
            output / f"trades-{artifact_stem}-january-target-{target_suffix}.csv",
            _trade_rows(january_payload),
        )
        rows.append(
            {
                "calibration": asdict(calibration),
                "december": december_payload,
                "january": january_payload,
                "january_selected_corrected_q10_coverage": q10_coverage,
                "january_stressed_mean_bootstrap": stressed_bootstrap,
                "gate": gate,
            }
        )
    return {
        "status": "EXPECTED_POLICY_SCORED",
        "correction": asdict(correction),
        "december_candidate_metrics": dict(december.candidate_metrics),
        "december_baseline_metrics": dict(december.baseline_metrics),
        "december_paired_day_mse_interval": paired_interval,
        "january_candidate_metrics": dict(january.candidate_metrics),
        "january_baseline_metrics": dict(january.baseline_metrics),
        "non_veto_model_diagnostics": non_veto_model_diagnostics,
        "policies": rows,
    }


def _any_policy_passed(policy_results: Mapping[str, object]) -> bool:
    for raw_level in policy_results.values():
        level = _mapping(raw_level, "policy level")
        for raw_policy in _sequence(level.get("policies"), "policies"):
            policy = _mapping(raw_policy, "policy")
            gate = _mapping(policy.get("gate"), "policy gate")
            if gate.get("passed") is True:
                return True
    return False


def _any_expected_policy_passed(expected_results: Mapping[str, object]) -> bool:
    for raw_policy in _sequence(expected_results.get("policies", []), "expected policies"):
        policy = _mapping(raw_policy, "expected policy")
        gate = _mapping(policy.get("gate"), "expected policy gate")
        if gate.get("passed") is True:
            return True
    return False


def main() -> int:
    args = _parser().parse_args()
    started_at = datetime.now(UTC)
    monotonic_start = time.monotonic()
    config = _load_config(args.config)
    ranges = _campaign_ranges(config)
    data = _load_prefix(config)
    validation = _validate_prefix(data, config, ranges)
    hashes = _prefix_hashes(data, ranges)
    if args.validate_only:
        print(
            json.dumps(
                {"status": "VALID_BOUNDED_PREFIX", "validation": validation, "hashes": hashes},
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.max_rows_per_stage is not None and args.max_rows_per_stage < 1:
        raise ValueError("max-rows-per-stage must be positive")
    active_ranges = {
        "train": _stage_range(ranges.train, args.max_rows_per_stage, training=True),
        "december": _stage_range(ranges.december, args.max_rows_per_stage, training=False),
        "january": _stage_range(ranges.january, args.max_rows_per_stage, training=False),
    }
    output_root = Path(str(config["results_dir"]))
    run_name = datetime.now(UTC).strftime("run-%Y%m%dT%H%M%SZ")
    output = args.out or output_root / run_name
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "resolved-config.json", config)
    _write_json(output / "dataset-prefix-hashes.json", hashes)
    _write_json(
        output / "splits.json",
        {
            "frozen": validation["ranges"],
            "active": {name: item.to_dict() for name, item in active_ranges.items()},
            "maximum_rows_per_stage": args.max_rows_per_stage,
        },
    )

    training_raw = _mapping(config.get("training"), "training")
    torch.set_num_threads(int(training_raw["torch_threads"]))
    device = torch.device(str(training_raw["device"]))
    if device.type != "cpu":
        raise ValueError("action-utility campaign is CPU-only")

    encoder, scaler, encoder_history, encoder_epochs = _train_encoder(
        data,
        active_ranges["train"],
        config,
        maximum_epochs=args.max_encoder_epochs,
        device=device,
    )
    _write_csv(output / "encoder-history.csv", encoder_history)
    coordinates = ActionCoordinateTable.from_manifest_actions(
        data.vocabulary,
        maximum_lookahead_minutes=ranges.purge_minutes,
    )
    vocabulary = action_vocabulary_from_manifest(data.action_manifest)

    # January is deliberately absent from this first causal replay. Model
    # comparison and all three corrections are frozen before January features
    # are encoded or January predictions are produced.
    pre_january_representations = _encode_ranges(
        encoder,
        data,
        scaler,
        {
            "train": active_ranges["train"],
            "december": active_ranges["december"],
        },
        chunk_length=int(training_raw["chunk_length"]),
        device=device,
    )
    (
        head,
        baseline,
        expected_head,
        expected_baseline,
        selection_aware_expected_head,
        selection_aware_expected_baseline,
        action_history,
        head_epochs,
    ) = _train_action_models(
        pre_january_representations["train"],
        data,
        coordinates,
        active_ranges["train"],
        config,
        maximum_epochs=args.max_head_epochs,
        device=device,
    )
    _write_csv(output / "action-history.csv", action_history)
    _write_csv(
        output / "selection-aware-expected-history.csv",
        [
            {
                key: value
                for key, value in row.items()
                if key
                in {
                    "epoch",
                    "action_positions",
                    "action_count",
                    "chunks",
                    "complete_cycle_endpoint",
                }
                or key.startswith("selection_aware_")
                or key == "valid_selection_aware_complete_pair_action_cells"
            }
            for row in action_history
        ],
    )

    preliminary_december = _score_action_models(
        head,
        baseline,
        pre_january_representations["december"],
        data,
        coordinates,
        active_ranges["december"],
        config,
        selection_penalties_bps=None,
        device=device,
    )
    corrections = _calibrate_preliminary_corrections(
        preliminary_december,
        data,
        active_ranges["december"],
        vocabulary,
        config,
    )
    preliminary_expected = _score_expected_models(
        expected_head,
        expected_baseline,
        head,
        pre_january_representations["december"],
        data,
        coordinates,
        active_ranges["december"],
        config,
        mean_correction_bps=0.0,
        q10_correction_bps=0.0,
        device=device,
    )
    expected_correction = _calibrate_expected_corrections(
        preliminary_expected,
        data,
        active_ranges["december"],
        vocabulary,
        config,
    )
    preliminary_expected_summary = {
        "december_candidate_metrics": dict(preliminary_expected.candidate_metrics),
        "december_baseline_metrics": dict(preliminary_expected.baseline_metrics),
        "december_paired_day_mse_delta_bps2": {
            str(day): value
            for day, value in preliminary_expected.paired_day_mse_delta_bps2.items()
        },
        "december_model_gate_diagnostics": _expected_december_model_gate(
            preliminary_expected, expected_correction, config
        ),
        "role": "evidence_only",
        "january_scored": False,
    }
    _save_expected_predictions(
        output / "predictions-direct-expected-preliminary-december.npz",
        preliminary_expected,
    )
    preliminary_selection_aware_expected = _score_expected_models(
        selection_aware_expected_head,
        selection_aware_expected_baseline,
        head,
        pre_january_representations["december"],
        data,
        coordinates,
        active_ranges["december"],
        config,
        model_config_name="selection_aware_expected_net",
        mean_correction_bps=0.0,
        q10_correction_bps=0.0,
        device=device,
    )
    selection_aware_expected_correction = _calibrate_expected_corrections(
        preliminary_selection_aware_expected,
        data,
        active_ranges["december"],
        vocabulary,
        config,
    )
    selection_aware_december_gate = _expected_december_model_gate(
        preliminary_selection_aware_expected,
        selection_aware_expected_correction,
        config,
    )
    preliminary_selection_aware_expected_summary = {
        "december_candidate_metrics": dict(
            preliminary_selection_aware_expected.candidate_metrics
        ),
        "december_baseline_metrics": dict(
            preliminary_selection_aware_expected.baseline_metrics
        ),
        "december_paired_day_complete_absolute_mse_delta_bps2": {
            str(day): value
            for day, value in (
                preliminary_selection_aware_expected
                .paired_day_complete_absolute_mse_delta_bps2.items()
            )
        },
        "december_paired_day_centered_mse_delta_bps2": {
            str(day): value
            for day, value in (
                preliminary_selection_aware_expected
                .paired_day_centered_mse_delta_bps2.items()
            )
        },
        "december_paired_day_best_pair_regret_delta_bps": {
            str(day): value
            for day, value in (
                preliminary_selection_aware_expected
                .paired_day_best_pair_regret_delta_bps.items()
            )
        },
    }
    _save_expected_predictions(
        output / "predictions-selection-aware-expected-preliminary-december.npz",
        preliminary_selection_aware_expected,
    )
    extra_safety = float(_mapping(config.get("selection"), "selection")["additional_friction_bps"])
    final_penalties = {
        level: correction.correction_bps + extra_safety
        for level, correction in corrections.items()
    }
    # Re-rank all 1,400 pair/actions exactly under each frozen corrected and
    # stressed utility rate. The compact frame retains the raw quantile of that
    # winner so the policy layer can reproduce the cash gate independently.
    december = _score_action_models(
        head,
        baseline,
        pre_january_representations["december"],
        data,
        coordinates,
        active_ranges["december"],
        config,
        selection_penalties_bps=final_penalties,
        device=device,
    )
    selection_aware_expected_december: ExpectedScoreResult | None = None
    if selection_aware_december_gate["passed"] is True:
        selection_aware_expected_december = _score_expected_models(
            selection_aware_expected_head,
            selection_aware_expected_baseline,
            head,
            pre_january_representations["december"],
            data,
            coordinates,
            active_ranges["december"],
            config,
            model_config_name="selection_aware_expected_net",
            mean_correction_bps=cast(
                float,
                selection_aware_expected_correction.optimism_correction_bps,
            ),
            q10_correction_bps=cast(
                float,
                selection_aware_expected_correction.q10_correction_bps,
            ),
            device=device,
        )
        _save_expected_predictions(
            output / "predictions-selection-aware-expected-december.npz",
            selection_aware_expected_december,
        )
    del preliminary_december, preliminary_expected
    del preliminary_selection_aware_expected, pre_january_representations

    january_representations = _encode_ranges(
        encoder,
        data,
        scaler,
        {"january": active_ranges["january"]},
        chunk_length=int(training_raw["chunk_length"]),
        device=device,
    )
    january = _score_action_models(
        head,
        baseline,
        january_representations["january"],
        data,
        coordinates,
        active_ranges["january"],
        config,
        selection_penalties_bps=final_penalties,
        device=device,
    )
    selection_aware_expected_results: dict[str, object]
    if selection_aware_expected_december is not None:
        selection_aware_expected_january = _score_expected_models(
            selection_aware_expected_head,
            selection_aware_expected_baseline,
            head,
            january_representations["january"],
            data,
            coordinates,
            active_ranges["january"],
            config,
            model_config_name="selection_aware_expected_net",
            mean_correction_bps=cast(
                float,
                selection_aware_expected_correction.optimism_correction_bps,
            ),
            q10_correction_bps=cast(
                float,
                selection_aware_expected_correction.q10_correction_bps,
            ),
            device=device,
        )
        _save_expected_predictions(
            output / "predictions-selection-aware-expected-january.npz",
            selection_aware_expected_january,
        )
        selection_aware_expected_results = _run_expected_policies(
            selection_aware_expected_december,
            selection_aware_expected_january,
            selection_aware_expected_correction,
            data,
            active_ranges,
            vocabulary,
            config,
            output,
            artifact_stem="selection-aware-expected",
            december_model_gate_passed=(
                selection_aware_december_gate["passed"] is True
            ),
        )
        selection_aware_expected_results["december_model_gate"] = (
            selection_aware_december_gate
        )
        selection_aware_expected_results["january_scored"] = True
    else:
        selection_aware_expected_results = {
            "status": "SELECTION_AWARE_EXPECTED_POLICY_SKIPPED_FAIL_CLOSED",
            "correction": asdict(selection_aware_expected_correction),
            **preliminary_selection_aware_expected_summary,
            "december_model_gate": selection_aware_december_gate,
            "january_scored": False,
            "policies": [],
        }
    del january_representations
    _save_compact_predictions(output / "predictions-december.npz", december)
    _save_compact_predictions(output / "predictions-january.npz", january)

    december_pinball_improved = float(
        cast(float, december.candidate_metrics["mean_pinball_bps"])
    ) < float(
        cast(float, december.baseline_metrics["mean_pinball_bps"])
    )
    january_pinball_improved = float(
        cast(float, january.candidate_metrics["mean_pinball_bps"])
    ) < float(
        cast(float, january.baseline_metrics["mean_pinball_bps"])
    )
    complete_cycle = head_epochs == int(
        _mapping(config.get("action_utility"), "action_utility")["fixed_cycle_epochs"]
    )
    model_gate_passed = complete_cycle and december_pinball_improved and january_pinball_improved
    policy_results = _run_policies(
        december,
        january,
        corrections,
        data,
        active_ranges,
        vocabulary,
        config,
        output,
        candidate_pinball_improved=model_gate_passed,
    )
    direct_expected_results: dict[str, object] = {
        "status": "DIRECT_EXPECTED_DECEMBER_EVIDENCE_ONLY",
        "correction": asdict(expected_correction),
        **preliminary_expected_summary,
        "policies": [],
    }

    checkpoint = {
        "encoder_state_dict": state_dict_to_cpu(encoder),
        "action_head_state_dict": state_dict_to_cpu(head),
        "baseline_state_dict": state_dict_to_cpu(baseline),
        "expected_head_state_dict": state_dict_to_cpu(expected_head),
        "expected_baseline_state_dict": state_dict_to_cpu(expected_baseline),
        "scaler_median": torch.from_numpy(np.array(scaler.median, copy=True)),
        "scaler_scale": torch.from_numpy(np.array(scaler.scale, copy=True)),
        "scaler_clip": scaler.clip,
        "encoder_metadata": encoder.metadata(),
        "action_head_metadata": head.metadata(),
        "baseline_metadata": baseline.metadata(),
        "expected_head_metadata": expected_head.metadata(),
        "expected_baseline_metadata": expected_baseline.metadata(),
        "action_ids": torch.from_numpy(np.array(coordinates.action_ids, copy=True)),
        "entry_delay_minutes": torch.from_numpy(
            np.array(coordinates.entry_delay_minutes, copy=True)
        ),
        "exit_offset_minutes": torch.from_numpy(
            np.array(coordinates.exit_offset_minutes, copy=True)
        ),
        "model_fit_range": active_ranges["train"].to_dict(),
        "evaluation_ranges": {
            name: active_ranges[name].to_dict()
            for name in ("december", "january")
        },
        "encoder_epochs": encoder_epochs,
        "action_head_epochs": head_epochs,
        "complete_action_cycle": complete_cycle,
        "dataset_prefix_hashes": hashes,
        "research_only": True,
        "trade_authorized": False,
        "default_action": "NO_TRADE",
    }
    checkpoint_path = output / "action-utility-checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)
    checkpoint_hash = _sha256_file(checkpoint_path)
    _, selection_aware_loss_config, _ = _selection_aware_expected_net_configs(
        config, encoder.config.head_size
    )
    selection_aware_checkpoint = {
        "selection_aware_expected_head_state_dict": state_dict_to_cpu(
            selection_aware_expected_head
        ),
        "selection_aware_expected_baseline_state_dict": state_dict_to_cpu(
            selection_aware_expected_baseline
        ),
        "selection_aware_expected_head_metadata": (
            selection_aware_expected_head.metadata()
        ),
        "selection_aware_expected_baseline_metadata": (
            selection_aware_expected_baseline.metadata()
        ),
        "selection_aware_loss_config": asdict(selection_aware_loss_config),
        "shared_encoder_checkpoint": checkpoint_path.name,
        "shared_encoder_checkpoint_sha256": checkpoint_hash,
        "model_fit_range": active_ranges["train"].to_dict(),
        "evaluation_ranges": {
            name: active_ranges[name].to_dict()
            for name in ("december", "january")
        },
        "action_head_epochs": head_epochs,
        "complete_action_cycle": complete_cycle,
        "dataset_prefix_hashes": hashes,
        "research_only": True,
        "trade_authorized": False,
        "default_action": "NO_TRADE",
    }
    selection_aware_checkpoint_path = (
        output / "selection-aware-expected-checkpoint.pt"
    )
    torch.save(selection_aware_checkpoint, selection_aware_checkpoint_path)
    selection_aware_checkpoint_hash = _sha256_file(selection_aware_checkpoint_path)

    smoke_overrides = {
        "max_encoder_epochs": args.max_encoder_epochs,
        "max_head_epochs": args.max_head_epochs,
        "max_rows_per_stage": args.max_rows_per_stage,
    }
    smoke = any(value is not None for value in smoke_overrides.values())
    historical_gate_passed = _any_policy_passed(policy_results)
    expected_historical_pass = _any_expected_policy_passed(
        selection_aware_expected_results
    )
    eligible_interpretation = (
        (historical_gate_passed and model_gate_passed) or expected_historical_pass
    ) and not smoke
    summary = {
        "campaign_id": config.get("campaign_id"),
        "status": (
            "HISTORICAL_GATES_PASSED_PROSPECTIVE_REQUIRED"
            if eligible_interpretation
            else "NO_SUPPORTED_ACTION_UTILITY_POLICY"
        ),
        "mode": config.get("mode"),
        "research_only": True,
        "trade_authorized": False,
        "deployment_ready": False,
        "operational_action": "NO_TRADE",
        "hard_prefix_ceiling_exclusive": HARD_PREFIX_CEILING,
        "february_june_opened": False,
        "encoder_epochs": encoder_epochs,
        "action_head_epochs": head_epochs,
        "complete_action_cycle": complete_cycle,
        "december_candidate_metrics": dict(december.candidate_metrics),
        "december_baseline_metrics": dict(december.baseline_metrics),
        "january_candidate_metrics": dict(january.candidate_metrics),
        "january_baseline_metrics": dict(january.baseline_metrics),
        "december_pinball_improved": december_pinball_improved,
        "january_pinball_improved": january_pinball_improved,
        "model_gate_passed": model_gate_passed,
        "selection_corrections": {
            f"q{int(round(level * 100)):02d}": asdict(correction)
            for level, correction in sorted(corrections.items())
        },
        "policy_results": policy_results,
        "expected_net_results": direct_expected_results,
        "selection_aware_expected_net_results": (
            selection_aware_expected_results
        ),
        "historical_policy_gate_passed": historical_gate_passed,
        "expected_historical_policy_gate_passed": expected_historical_pass,
        "eligible_for_historical_interpretation": eligible_interpretation,
        "smoke_overrides": smoke_overrides,
        "artifacts": {
            "checkpoint": checkpoint_path.name,
            "checkpoint_sha256": checkpoint_hash,
            "selection_aware_expected_checkpoint": (
                selection_aware_checkpoint_path.name
            ),
            "selection_aware_expected_checkpoint_sha256": (
                selection_aware_checkpoint_hash
            ),
            "december_predictions": "predictions-december.npz",
            "january_predictions": "predictions-january.npz",
            "direct_expected_preliminary_december_predictions": (
                "predictions-direct-expected-preliminary-december.npz"
            ),
            "selection_aware_expected_preliminary_december_predictions": (
                "predictions-selection-aware-expected-preliminary-december.npz"
            ),
            "selection_aware_expected_december_predictions": (
                "predictions-selection-aware-expected-december.npz"
                if selection_aware_expected_december is not None
                else None
            ),
            "selection_aware_expected_january_predictions": (
                "predictions-selection-aware-expected-january.npz"
                if selection_aware_expected_december is not None
                else None
            ),
            "dataset_prefix_hashes": "dataset-prefix-hashes.json",
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "elapsed_seconds": time.monotonic() - monotonic_start,
        "important_limitations": [
            "January and all earlier rows are consumed development evidence.",
            "No historical pass grants paper, testnet, or mainnet authority.",
            "A new prospective shadow period of at least 60 full UTC days is required.",
            (
                "Compact action candidates are exact safe-rate winners only after each "
                "correction is frozen."
            ),
        ],
    }
    _write_json(output / "summary.json", summary)
    print(
        f"status={summary['status']} historical_pass={historical_gate_passed} "
        f"operational_action=NO_TRADE output={output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
