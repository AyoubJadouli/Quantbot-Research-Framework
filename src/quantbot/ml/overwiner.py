from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

PAIR_COUNT = 10
MIN_PURGE_MINUTES = 60
ONE_MINUTE_NS = 60_000_000_000
STORE_SCHEMA_VERSION = 1

QUANTILE_LEVELS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
PROFIT_LEVELS_BPS = (0.0, 30.0, 45.0, 60.0, 80.0, 120.0)
LOSS_LEVELS_BPS = (-80.0, -50.0, -30.0)

_TARGET_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
MmapMode = Literal["r+", "r", "w+", "c"]


def _write_npy(path: Path, values: np.ndarray, dtype: np.dtype[Any]) -> None:
    array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=values.shape)
    array[...] = values.astype(dtype, copy=False)
    array.flush()
    del array


def _validate_timestamps(timestamps: np.ndarray, expected_rows: int | None = None) -> None:
    if timestamps.ndim != 1:
        raise ValueError("timestamps must be one-dimensional")
    if timestamps.dtype != np.dtype("int64"):
        raise ValueError("timestamps must use int64 UTC nanoseconds")
    if expected_rows is not None and len(timestamps) != expected_rows:
        raise ValueError("timestamps length does not match feature rows")
    if len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0):
        raise ValueError("timestamps must be strictly increasing")


def _validate_panel(
    features: np.ndarray,
    timestamps: np.ndarray,
    availability: np.ndarray,
) -> tuple[int, int]:
    if features.ndim != 3 or features.shape[1] != PAIR_COUNT:
        raise ValueError(f"features must have shape [T, {PAIR_COUNT}, F]")
    if features.dtype != np.dtype("float32"):
        raise ValueError("features must use float32 dtype")
    if features.shape[2] < 1:
        raise ValueError("features must contain at least one feature")
    rows, _, feature_count = features.shape
    _validate_timestamps(timestamps, rows)
    if availability.shape != (rows, PAIR_COUNT):
        raise ValueError(f"availability must have shape [T, {PAIR_COUNT}]")
    if availability.dtype != np.dtype("bool"):
        raise ValueError("availability must use bool dtype")
    # Validate in bounded chunks so opening a multi-month memory map remains
    # memory-safe instead of allocating a second tensor-sized boolean array.
    for start in range(0, rows, 65_536):
        stop = min(start + 65_536, rows)
        invalid_available = availability[start:stop, :, None] & ~np.isfinite(
            features[start:stop]
        )
        if bool(invalid_available.any()):
            raise ValueError("available feature rows must contain only finite values")
    return rows, feature_count


def _validate_names(values: Sequence[str], expected: int, kind: str) -> tuple[str, ...]:
    names = tuple(str(value) for value in values)
    if len(names) != expected:
        raise ValueError(f"{kind} must contain exactly {expected} names")
    if len(set(names)) != len(names):
        raise ValueError(f"{kind} names must be unique")
    if any(not name for name in names):
        raise ValueError(f"{kind} names cannot be empty")
    return names


@dataclass(frozen=True)
class OverWinerArrayStore:
    """Disk-backed synchronized panel with targets physically separated from inputs."""

    root: Path
    features: np.ndarray
    timestamps: np.ndarray
    availability: np.ndarray
    targets: Mapping[str, np.ndarray]
    symbols: tuple[str, ...]
    feature_names: tuple[str, ...]

    @classmethod
    def create(
        cls,
        root: str | Path,
        *,
        features: np.ndarray,
        timestamps: np.ndarray,
        availability: np.ndarray,
        targets: Mapping[str, np.ndarray],
        symbols: Sequence[str],
        feature_names: Sequence[str],
        overwrite: bool = False,
    ) -> OverWinerArrayStore:
        directory = Path(root)
        manifest_path = directory / "array-manifest.json"
        if manifest_path.exists() and not overwrite:
            raise FileExistsError(f"OverWiner store already exists: {directory}")

        feature_values = np.asarray(features, dtype=np.float32)
        timestamp_values = np.asarray(timestamps, dtype=np.int64)
        availability_values = np.asarray(availability, dtype=bool)
        rows, feature_count = _validate_panel(
            feature_values, timestamp_values, availability_values
        )
        symbol_names = _validate_names(symbols, PAIR_COUNT, "symbols")
        column_names = _validate_names(feature_names, feature_count, "feature_names")

        target_values: dict[str, np.ndarray] = {}
        target_metadata: dict[str, dict[str, object]] = {}
        for raw_name, raw_values in sorted(targets.items()):
            name = str(raw_name)
            if not _TARGET_NAME.fullmatch(name):
                raise ValueError(f"invalid target name: {name!r}")
            values = np.asarray(raw_values)
            if values.ndim < 1 or values.shape[0] != rows:
                raise ValueError(f"target {name!r} must have first dimension T={rows}")
            if values.dtype == np.dtype("O"):
                raise ValueError(f"target {name!r} cannot use object dtype")
            target_values[name] = values
            target_metadata[name] = {
                "dtype": str(values.dtype),
                "shape": list(values.shape),
                "path": f"targets/{name}.npy",
            }

        directory.mkdir(parents=True, exist_ok=True)
        target_directory = directory / "targets"
        target_directory.mkdir(parents=True, exist_ok=True)
        _write_npy(directory / "features.npy", feature_values, np.dtype("float32"))
        _write_npy(directory / "timestamps.npy", timestamp_values, np.dtype("int64"))
        _write_npy(directory / "availability.npy", availability_values, np.dtype("bool"))
        for name, values in target_values.items():
            _write_npy(target_directory / f"{name}.npy", values, values.dtype)

        manifest = {
            "schema_version": STORE_SCHEMA_VERSION,
            "timestamp_unit": "UTC nanoseconds since Unix epoch",
            "time_rows": rows,
            "pair_count": PAIR_COUNT,
            "feature_count": feature_count,
            "features_dtype": "float32",
            "symbols": list(symbol_names),
            "feature_names": list(column_names),
            "targets": target_metadata,
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return cls.open(directory)

    @classmethod
    def open(cls, root: str | Path, mode: MmapMode = "r") -> OverWinerArrayStore:
        directory = Path(root)
        manifest = json.loads((directory / "array-manifest.json").read_text(encoding="utf-8"))
        if int(manifest.get("schema_version", -1)) != STORE_SCHEMA_VERSION:
            raise ValueError("unsupported OverWiner array-store schema")
        if int(manifest.get("pair_count", -1)) != PAIR_COUNT:
            raise ValueError(f"OverWiner stores require exactly {PAIR_COUNT} pairs")

        features = np.load(directory / "features.npy", mmap_mode=mode, allow_pickle=False)
        timestamps = np.load(directory / "timestamps.npy", mmap_mode=mode, allow_pickle=False)
        availability = np.load(
            directory / "availability.npy", mmap_mode=mode, allow_pickle=False
        )
        _validate_panel(features, timestamps, availability)
        symbols = _validate_names(manifest["symbols"], PAIR_COUNT, "symbols")
        feature_names = _validate_names(
            manifest["feature_names"], features.shape[2], "feature_names"
        )

        targets: dict[str, np.ndarray] = {}
        target_manifest = manifest.get("targets", {})
        if not isinstance(target_manifest, dict):
            raise ValueError("target manifest must be an object")
        for name, metadata in sorted(target_manifest.items()):
            if not _TARGET_NAME.fullmatch(name) or not isinstance(metadata, dict):
                raise ValueError(f"invalid target manifest entry: {name!r}")
            relative_path = metadata.get("path")
            expected_path = f"targets/{name}.npy"
            if relative_path != expected_path:
                raise ValueError(f"target {name!r} must remain separate under targets/")
            values = np.load(directory / expected_path, mmap_mode=mode, allow_pickle=False)
            if values.ndim < 1 or values.shape[0] != features.shape[0]:
                raise ValueError(f"target {name!r} row count does not match features")
            if list(values.shape) != metadata.get("shape") or str(values.dtype) != metadata.get(
                "dtype"
            ):
                raise ValueError(f"target {name!r} does not match its manifest")
            targets[name] = values
        return cls(
            root=directory,
            features=features,
            timestamps=timestamps,
            availability=availability,
            targets=targets,
            symbols=symbols,
            feature_names=feature_names,
        )

    @property
    def time_rows(self) -> int:
        return int(self.features.shape[0])

    @property
    def feature_count(self) -> int:
        return int(self.features.shape[2])


def _contiguous_segment_starts(
    timestamps: np.ndarray, expected_step_ns: int = ONE_MINUTE_NS
) -> np.ndarray:
    if expected_step_ns <= 0:
        raise ValueError("expected_step_ns must be positive")
    _validate_timestamps(timestamps)
    starts = np.zeros(len(timestamps), dtype=np.int64)
    segment_start = 0
    for index in range(1, len(timestamps)):
        if int(timestamps[index] - timestamps[index - 1]) != expected_step_ns:
            segment_start = index
        starts[index] = segment_start
    return starts


class OverWinerHistoryDataset:
    """Lazy fixed-window or expanding-history access without copying the full panel."""

    def __init__(
        self,
        store: OverWinerArrayStore,
        *,
        history_length: int | None,
        end_indices: Iterable[int] | None = None,
        include_targets: bool = True,
        expected_step_ns: int = ONE_MINUTE_NS,
    ) -> None:
        if history_length is not None and history_length < 1:
            raise ValueError("history_length must be positive or None for expanding history")
        self.store = store
        self.history_length = history_length
        self.include_targets = include_targets
        self.segment_starts = _contiguous_segment_starts(store.timestamps, expected_step_ns)

        if end_indices is None:
            candidates = np.arange(store.time_rows, dtype=np.int64)
            if history_length is not None:
                candidates = candidates[
                    candidates - self.segment_starts[candidates] + 1 >= history_length
                ]
        else:
            candidates = np.asarray(list(end_indices), dtype=np.int64)
            if candidates.ndim != 1:
                raise ValueError("end_indices must be one-dimensional")
            if len(candidates) and (
                int(candidates.min()) < 0 or int(candidates.max()) >= store.time_rows
            ):
                raise IndexError("end_indices contain an out-of-range row")
            if history_length is not None and len(candidates):
                available = candidates - self.segment_starts[candidates] + 1
                if np.any(available < history_length):
                    raise ValueError("a requested sample crosses a timestamp gap or lacks history")
        self.end_indices = candidates

    def __len__(self) -> int:
        return len(self.end_indices)

    def __getitem__(self, item: int) -> dict[str, object]:
        end = int(self.end_indices[item])
        segment_start = int(self.segment_starts[end])
        start = (
            segment_start
            if self.history_length is None
            else end - int(self.history_length) + 1
        )
        result: dict[str, object] = {
            "features": self.store.features[start : end + 1],
            "timestamps": self.store.timestamps[start : end + 1],
            "availability": self.store.availability[start : end + 1],
            "history_start_index": start,
            "history_end_index": end,
            "all_pairs_available": bool(self.store.availability[end].all()),
        }
        if self.include_targets:
            result["targets"] = {name: values[end] for name, values in self.store.targets.items()}
        return result


class OverWinerChunkDataset:
    """Chronological chunks suitable for carrying and resetting recurrent state."""

    def __init__(
        self,
        store: OverWinerArrayStore,
        *,
        chunk_length: int,
        start_index: int = 0,
        end_index_exclusive: int | None = None,
        drop_last: bool = False,
        include_targets: bool = True,
        expected_step_ns: int = ONE_MINUTE_NS,
    ) -> None:
        if chunk_length < 1:
            raise ValueError("chunk_length must be positive")
        stop = store.time_rows if end_index_exclusive is None else int(end_index_exclusive)
        if start_index < 0 or stop < start_index or stop > store.time_rows:
            raise IndexError("invalid chunk index range")
        self.store = store
        self.include_targets = include_targets
        self.ranges: list[tuple[int, int, bool]] = []
        if start_index == stop:
            return

        timestamps = store.timestamps
        boundaries = [int(start_index)]
        for index in range(start_index + 1, stop):
            if int(timestamps[index] - timestamps[index - 1]) != expected_step_ns:
                boundaries.append(index)
        boundaries.append(stop)
        for segment_start, segment_end in zip(boundaries[:-1], boundaries[1:], strict=True):
            cursor = segment_start
            first = True
            while cursor < segment_end:
                chunk_end = min(cursor + chunk_length, segment_end)
                if not drop_last or chunk_end - cursor == chunk_length:
                    self.ranges.append((cursor, chunk_end, first))
                first = False
                cursor = chunk_end

    def __len__(self) -> int:
        return len(self.ranges)

    def __getitem__(self, item: int) -> dict[str, object]:
        start, stop, reset_state = self.ranges[item]
        result: dict[str, object] = {
            "features": self.store.features[start:stop],
            "timestamps": self.store.timestamps[start:stop],
            "availability": self.store.availability[start:stop],
            "chunk_start_index": start,
            "chunk_end_index_exclusive": stop,
            "reset_state": reset_state,
        }
        if self.include_targets:
            result["targets"] = {
                name: values[start:stop] for name, values in self.store.targets.items()
            }
        return result


@dataclass(frozen=True)
class PurgedChronologicalSplit:
    train_idx: np.ndarray
    test_idx: np.ndarray
    purged_idx: np.ndarray
    purge_minutes: int


@dataclass(frozen=True)
class PurgedTrainCalibrationTestSplit:
    train_idx: np.ndarray
    calibration_idx: np.ndarray
    test_idx: np.ndarray
    purged_idx: np.ndarray
    purge_minutes: int


def _timestamp_ns(value: int | np.integer[Any] | np.datetime64 | datetime) -> int:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError("datetime boundaries must be timezone-aware")
        utc_value = value.astimezone(UTC)
        return int(utc_value.timestamp() * 1_000_000_000)
    if isinstance(value, np.datetime64):
        return int(value.astype("datetime64[ns]").astype(np.int64))
    return int(value)


def purged_chronological_split(
    timestamps: np.ndarray,
    *,
    test_start: int | np.integer[Any] | np.datetime64 | datetime,
    test_end: int | np.integer[Any] | np.datetime64 | datetime | None = None,
    purge_minutes: int = MIN_PURGE_MINUTES,
) -> PurgedChronologicalSplit:
    values = np.asarray(timestamps, dtype=np.int64)
    _validate_timestamps(values)
    if purge_minutes < MIN_PURGE_MINUTES:
        raise ValueError(f"purge_minutes must be at least {MIN_PURGE_MINUTES}")
    start_ns = _timestamp_ns(test_start)
    end_ns = _timestamp_ns(test_end) if test_end is not None else None
    if end_ns is not None and end_ns <= start_ns:
        raise ValueError("test_end must be after test_start")
    purge_start = start_ns - purge_minutes * ONE_MINUTE_NS
    train_idx = np.flatnonzero(values < purge_start)
    test_mask = values >= start_ns
    if end_ns is not None:
        test_mask &= values < end_ns
    test_idx = np.flatnonzero(test_mask)
    purged_idx = np.flatnonzero((values >= purge_start) & (values < start_ns))
    return PurgedChronologicalSplit(train_idx, test_idx, purged_idx, purge_minutes)


def purged_train_calibration_test_split(
    timestamps: np.ndarray,
    *,
    calibration_start: int | np.integer[Any] | np.datetime64 | datetime,
    test_start: int | np.integer[Any] | np.datetime64 | datetime,
    test_end: int | np.integer[Any] | np.datetime64 | datetime | None = None,
    purge_minutes: int = MIN_PURGE_MINUTES,
) -> PurgedTrainCalibrationTestSplit:
    values = np.asarray(timestamps, dtype=np.int64)
    _validate_timestamps(values)
    if purge_minutes < MIN_PURGE_MINUTES:
        raise ValueError(f"purge_minutes must be at least {MIN_PURGE_MINUTES}")
    calibration_ns = _timestamp_ns(calibration_start)
    test_ns = _timestamp_ns(test_start)
    end_ns = _timestamp_ns(test_end) if test_end is not None else None
    if test_ns <= calibration_ns or (end_ns is not None and end_ns <= test_ns):
        raise ValueError("split boundaries must be strictly chronological")
    purge_ns = purge_minutes * ONE_MINUTE_NS
    train_end = calibration_ns - purge_ns
    calibration_end = test_ns - purge_ns
    train_idx = np.flatnonzero(values < train_end)
    calibration_idx = np.flatnonzero(
        (values >= calibration_ns) & (values < calibration_end)
    )
    test_mask = values >= test_ns
    if end_ns is not None:
        test_mask &= values < end_ns
    test_idx = np.flatnonzero(test_mask)
    purged_idx = np.flatnonzero(
        ((values >= train_end) & (values < calibration_ns))
        | ((values >= calibration_end) & (values < test_ns))
    )
    return PurgedTrainCalibrationTestSplit(
        train_idx, calibration_idx, test_idx, purged_idx, purge_minutes
    )


@dataclass(frozen=True)
class TrainOnlyRobustScaler:
    median: np.ndarray
    scale: np.ndarray
    clip: float = 12.0

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        train_indices: Sequence[int] | np.ndarray,
        *,
        availability: np.ndarray | None = None,
        clip: float = 12.0,
    ) -> TrainOnlyRobustScaler:
        values = np.asarray(features)
        if values.ndim != 3 or values.shape[1] != PAIR_COUNT:
            raise ValueError(f"features must have shape [T, {PAIR_COUNT}, F]")
        indices = np.asarray(train_indices, dtype=np.int64)
        if indices.ndim != 1 or len(indices) == 0:
            raise ValueError("train_indices must be a non-empty one-dimensional array")
        if int(indices.min()) < 0 or int(indices.max()) >= len(values):
            raise IndexError("train_indices contain an out-of-range row")
        if clip <= 0:
            raise ValueError("clip must be positive")
        if availability is None:
            available = np.ones(values.shape[:2], dtype=bool)
        else:
            available = np.asarray(availability, dtype=bool)
            if available.shape != values.shape[:2]:
                raise ValueError("availability shape does not match features")

        # Pull one pair/feature vector at a time so fitting a memory-mapped
        # multi-month panel does not materialize the full training tensor.
        selected_available = available[indices]
        feature_count = values.shape[2]
        median = np.zeros((PAIR_COUNT, feature_count), dtype=np.float32)
        scale = np.ones((PAIR_COUNT, feature_count), dtype=np.float32)
        for pair in range(PAIR_COUNT):
            pair_available = selected_available[:, pair]
            for feature in range(feature_count):
                usable = values[indices, pair, feature][pair_available]
                usable = usable[np.isfinite(usable)]
                if len(usable) == 0:
                    continue
                midpoint = float(np.median(usable))
                spread = float(np.quantile(usable, 0.75) - np.quantile(usable, 0.25))
                median[pair, feature] = midpoint
                scale[pair, feature] = spread if spread >= 1e-6 else 1.0
        return cls(median=median, scale=scale, clip=float(clip))

    def transform(
        self, features: np.ndarray, *, availability: np.ndarray | None = None
    ) -> np.ndarray:
        values = np.asarray(features)
        if values.ndim < 3 or values.shape[-2:] != self.median.shape:
            raise ValueError("features must end with [10, feature_count]")
        normalized = (values - self.median) / self.scale
        normalized = np.clip(normalized, -self.clip, self.clip)
        normalized = np.where(np.isfinite(normalized), normalized, 0.0)
        if availability is not None:
            available = np.asarray(availability, dtype=bool)
            if available.shape != values.shape[:-1]:
                raise ValueError("availability shape does not match features")
            normalized = np.where(available[..., None], normalized, 0.0)
        return normalized.astype(np.float32, copy=False)

    def to_dict(self) -> dict[str, object]:
        return {
            "median": self.median.tolist(),
            "scale": self.scale.tolist(),
            "clip": self.clip,
            "fit_scope": "training_indices_only",
        }


def fit_train_only_robust_scaler(
    features: np.ndarray,
    train_indices: Sequence[int] | np.ndarray,
    *,
    availability: np.ndarray | None = None,
    clip: float = 12.0,
) -> TrainOnlyRobustScaler:
    return TrainOnlyRobustScaler.fit(
        features, train_indices, availability=availability, clip=clip
    )


@dataclass(frozen=True)
class OverWinerModelOutput:
    net_quantiles_bps: np.ndarray
    probability_net_ge: np.ndarray
    probability_net_le: np.ndarray
    expected_net_bps: np.ndarray
    cvar_05_bps: np.ndarray
    cvar_10_bps: np.ndarray
    lower_confidence_bound_bps: np.ndarray
    uncertainty_bps: np.ndarray
    data_valid: np.ndarray
    selected_symbol_id: np.ndarray

    def validate(self, atol: float = 1e-6) -> None:
        quantiles = np.asarray(self.net_quantiles_bps)
        probability_ge = np.asarray(self.probability_net_ge)
        probability_le = np.asarray(self.probability_net_le)
        if quantiles.ndim != 3 or quantiles.shape[1:] != (
            PAIR_COUNT,
            len(QUANTILE_LEVELS),
        ):
            raise ValueError("net_quantiles_bps has an invalid shape")
        batch = quantiles.shape[0]
        if probability_ge.shape != (batch, PAIR_COUNT, len(PROFIT_LEVELS_BPS)):
            raise ValueError("probability_net_ge has an invalid shape")
        if probability_le.shape != (batch, PAIR_COUNT, len(LOSS_LEVELS_BPS)):
            raise ValueError("probability_net_le has an invalid shape")
        pair_shape = (batch, PAIR_COUNT)
        pair_arrays = {
            "expected_net_bps": self.expected_net_bps,
            "cvar_05_bps": self.cvar_05_bps,
            "cvar_10_bps": self.cvar_10_bps,
            "lower_confidence_bound_bps": self.lower_confidence_bound_bps,
            "uncertainty_bps": self.uncertainty_bps,
        }
        for name, raw_values in pair_arrays.items():
            values = np.asarray(raw_values)
            if values.shape != pair_shape or not bool(np.isfinite(values).all()):
                raise ValueError(f"{name} must be finite with shape [batch, 10]")
        if not bool(np.isfinite(quantiles).all()):
            raise ValueError("net quantiles must be finite")
        if np.any(np.diff(quantiles, axis=-1) < -atol):
            raise ValueError("net quantiles must be monotone non-decreasing")
        for name, probabilities in (
            ("probability_net_ge", probability_ge),
            ("probability_net_le", probability_le),
        ):
            outside_range = np.any(probabilities < -atol) or np.any(
                probabilities > 1.0 + atol
            )
            if not bool(np.isfinite(probabilities).all()) or outside_range:
                raise ValueError(f"{name} must contain probabilities in [0, 1]")
        if np.any(np.diff(probability_ge, axis=-1) > atol):
            raise ValueError("P(net >= level) must not increase at higher profit levels")
        if np.any(np.diff(probability_le, axis=-1) < -atol):
            raise ValueError("P(net <= level) must not decrease at higher loss thresholds")

        expected = np.asarray(self.expected_net_bps)
        cvar_05 = np.asarray(self.cvar_05_bps)
        cvar_10 = np.asarray(self.cvar_10_bps)
        lower = np.asarray(self.lower_confidence_bound_bps)
        uncertainty = np.asarray(self.uncertainty_bps)
        if np.any(cvar_05 > cvar_10 + atol) or np.any(cvar_10 > expected + atol):
            raise ValueError("lower-tail CVaR values must be ordered below expected net")
        if np.any(cvar_05 > quantiles[:, :, 0] + atol) or np.any(
            cvar_10 > quantiles[:, :, 1] + atol
        ):
            raise ValueError("lower-tail CVaR cannot exceed its matching return quantile")
        if np.any(lower > expected + atol):
            raise ValueError("lower confidence bound cannot exceed expected net")
        if np.any(uncertainty < -atol):
            raise ValueError("uncertainty must be non-negative")

        valid = np.asarray(self.data_valid)
        if valid.shape != pair_shape or valid.dtype != np.dtype("bool"):
            raise ValueError("data_valid must be bool with shape [batch, 10]")
        selected = np.asarray(self.selected_symbol_id)
        if selected.shape != (batch,) or not np.issubdtype(selected.dtype, np.integer):
            raise ValueError("selected_symbol_id must be integer with shape [batch]")
        if np.any((selected < -1) | (selected >= PAIR_COUNT)):
            raise ValueError("selected_symbol_id must be -1 (NO_TRADE) or a valid pair id")
        active_rows = np.flatnonzero(selected >= 0)
        if len(active_rows) and np.any(~valid[active_rows, selected[active_rows]]):
            raise ValueError("selected_symbol_id cannot select an unavailable pair")
        incomplete_rows = np.flatnonzero(~valid.all(axis=1))
        if len(incomplete_rows) and np.any(selected[incomplete_rows] >= 0):
            raise ValueError("an incomplete ten-pair panel must select NO_TRADE")


def validate_overwiner_output(output: OverWinerModelOutput, atol: float = 1e-6) -> None:
    output.validate(atol=atol)


def overwiner_output_schema() -> dict[str, object]:
    return {
        "pair_count": PAIR_COUNT,
        "no_trade_symbol_id": -1,
        "quantile_levels": list(QUANTILE_LEVELS),
        "profit_levels_bps": list(PROFIT_LEVELS_BPS),
        "loss_levels_bps": list(LOSS_LEVELS_BPS),
        "requirements": {
            "quantiles": "monotone_non_decreasing",
            "probability_net_ge": "monotone_non_increasing_by_level",
            "probability_net_le": "monotone_non_decreasing_by_level",
            "selection": "NO_TRADE or an available pair",
        },
    }


__all__ = [
    "LOSS_LEVELS_BPS",
    "MIN_PURGE_MINUTES",
    "ONE_MINUTE_NS",
    "OverWinerArrayStore",
    "OverWinerChunkDataset",
    "OverWinerHistoryDataset",
    "OverWinerModelOutput",
    "PAIR_COUNT",
    "PROFIT_LEVELS_BPS",
    "PurgedChronologicalSplit",
    "PurgedTrainCalibrationTestSplit",
    "QUANTILE_LEVELS",
    "TrainOnlyRobustScaler",
    "fit_train_only_robust_scaler",
    "overwiner_output_schema",
    "purged_chronological_split",
    "purged_train_calibration_test_split",
    "validate_overwiner_output",
]
