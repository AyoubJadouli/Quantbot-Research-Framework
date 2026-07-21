from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from quantbot.ml.overwiner import ONE_MINUTE_NS, PAIR_COUNT
from quantbot.ml.overwiner_opportunity_surface import (
    NearOptimalPointConfig,
    OpportunitySurfaceSchema,
)
from quantbot.ml.overwiner_set_valued import OpportunityActionVocabulary

COMPACT_SET_TARGET_STORE_SCHEMA_VERSION = "overwiner.compact-set-target-store.v1"
DIRECT_SET_TARGET_SCHEMA_VERSION = "overwiner.direct-set-targets.v1"
ACTION_INDEX_SENTINEL = np.uint8(255)
ACTION_CAPACITY = 6
UNIQUE_ACTION_COUNT = 140

MmapMode = Literal["r+", "r", "w+", "c"]


def _frozen_surface_schema() -> OpportunitySurfaceSchema:
    return OpportunitySurfaceSchema()


def _frozen_point_config() -> NearOptimalPointConfig:
    return NearOptimalPointConfig(
        maximum_additional_points=5,
        minimum_net_bps=30.0,
        maximum_regret_bps=20.0,
        nearby_entry_minutes=1,
        nearby_exit_minutes=3,
    )


def _validate_frozen_contract(
    schema: OpportunitySurfaceSchema,
    point_config: NearOptimalPointConfig,
) -> OpportunityActionVocabulary:
    if schema != _frozen_surface_schema():
        raise ValueError("compact set targets require the frozen default opportunity schema")
    if point_config != _frozen_point_config():
        raise ValueError("compact set targets require the frozen 30-bps anchor-plus-five rules")
    vocabulary = OpportunityActionVocabulary.from_schema(schema)
    if len(vocabulary.action_points) != UNIQUE_ACTION_COUNT:
        raise ValueError(f"compact set targets require exactly {UNIQUE_ACTION_COUNT} actions")
    if vocabulary.action_count > int(ACTION_INDEX_SENTINEL):
        raise ValueError("action vocabulary cannot be represented by the uint8 store")
    return vocabulary


def _timestamps_to_ns(timestamps: np.ndarray, expected_rows: int) -> np.ndarray:
    values = np.asarray(timestamps)
    if values.ndim != 1 or len(values) != expected_rows:
        raise ValueError("timestamps must be one-dimensional and match price rows")
    if np.issubdtype(values.dtype, np.datetime64):
        normalized = values.astype("datetime64[ns]").astype(np.int64)
    elif values.dtype == np.dtype("int64"):
        normalized = values
    else:
        raise ValueError("timestamps must be datetime64 or int64 UTC nanoseconds")
    if len(normalized) and np.any(normalized == np.iinfo(np.int64).min):
        raise ValueError("timestamps cannot contain NaT")
    if len(normalized) > 1 and np.any(np.diff(normalized) <= 0):
        raise ValueError("timestamps must be strictly increasing")
    return np.asarray(normalized, dtype=np.int64)


@dataclass(frozen=True)
class _PreparedDirectInputs:
    opens: np.ndarray
    closes: np.ndarray
    timestamps_ns: np.ndarray
    unavailable_prefix: np.ndarray
    broken_edge_prefix: np.ndarray

    @property
    def row_count(self) -> int:
        return len(self.opens)


def _prepare_direct_inputs(
    *,
    open_prices: np.ndarray,
    close_prices: np.ndarray,
    availability: np.ndarray,
    timestamps: np.ndarray,
) -> _PreparedDirectInputs:
    opens = np.asarray(open_prices)
    closes = np.asarray(close_prices)
    available = np.asarray(availability)
    if opens.ndim != 2 or opens.shape[1] != PAIR_COUNT:
        raise ValueError(f"open_prices must have shape [time, {PAIR_COUNT}]")
    if closes.shape != opens.shape:
        raise ValueError("close_prices must match open_prices shape")
    if opens.dtype.kind not in "fiu" or closes.dtype.kind not in "fiu":
        raise TypeError("open_prices and close_prices must use numeric dtypes")
    if available.shape != opens.shape or available.dtype != np.dtype("bool"):
        raise ValueError("availability must be bool and match price shape")
    if bool(np.isinf(opens).any()) or bool(np.isinf(closes).any()):
        raise ValueError("prices cannot contain infinity")
    invalid_available = available & (
        ~np.isfinite(opens) | ~np.isfinite(closes) | (opens <= 0.0) | (closes <= 0.0)
    )
    if bool(invalid_available.any()):
        raise ValueError("available price rows must contain finite positive opens and closes")

    timestamps_ns = _timestamps_to_ns(timestamps, len(opens))
    unavailable_prefix = np.zeros((len(opens) + 1, PAIR_COUNT), dtype=np.int32)
    np.cumsum(~available, axis=0, dtype=np.int32, out=unavailable_prefix[1:])
    broken_edges = np.zeros(len(opens), dtype=bool)
    if len(opens) > 1:
        broken_edges[1:] = np.diff(timestamps_ns) != ONE_MINUTE_NS
    broken_edge_prefix = np.zeros(len(opens) + 1, dtype=np.int32)
    np.cumsum(broken_edges, dtype=np.int32, out=broken_edge_prefix[1:])
    return _PreparedDirectInputs(
        opens=opens,
        closes=closes,
        timestamps_ns=timestamps_ns,
        unavailable_prefix=unavailable_prefix,
        broken_edge_prefix=broken_edge_prefix,
    )


def _validate_action_indices(
    acceptable_action_indices: np.ndarray,
    target_valid: np.ndarray,
) -> None:
    indices = np.asarray(acceptable_action_indices)
    valid = np.asarray(target_valid)
    if indices.ndim != 3 or indices.shape[1:] != (PAIR_COUNT, ACTION_CAPACITY):
        raise ValueError(
            "acceptable_action_indices must have shape "
            f"[time, {PAIR_COUNT}, {ACTION_CAPACITY}]"
        )
    if indices.dtype != np.dtype("uint8"):
        raise ValueError("acceptable_action_indices must use uint8")
    if valid.shape != indices.shape[:2] or valid.dtype != np.dtype("bool"):
        raise ValueError("target_valid must be bool and match the target row/pair shape")
    recognized = ((indices >= 1) & (indices <= UNIQUE_ACTION_COUNT)) | (
        indices == ACTION_INDEX_SENTINEL
    )
    if not bool(recognized.all()):
        raise ValueError("action IDs must be in 1..140 or use sentinel 255")
    populated = indices != ACTION_INDEX_SENTINEL
    if bool(np.any(~valid[..., None] & populated)):
        raise ValueError("invalid targets cannot contain acceptable action IDs")
    sentinel_seen = np.maximum.accumulate(~populated, axis=-1)
    if bool(np.any(sentinel_seen & populated)):
        raise ValueError("action sentinels must form a suffix")
    for position in range(1, ACTION_CAPACITY):
        pair_populated = populated[..., position - 1] & populated[..., position]
        if bool(
            np.any(
                pair_populated
                & (indices[..., position] <= indices[..., position - 1])
            )
        ):
            raise ValueError("stored action IDs must be unique and strictly ascending")


@dataclass(frozen=True)
class DirectSetTargetChunk:
    """Compact target-only IDs for a contiguous decision range.

    ``target_valid`` distinguishes a complete empty opportunity set from an
    incomplete future path. Both use all-255 IDs, but only the former is a
    genuine ``NO_OPPORTUNITY`` training label.
    """

    decision_indices: np.ndarray
    decision_timestamps_ns: np.ndarray
    acceptable_action_indices: np.ndarray
    target_valid: np.ndarray

    def __post_init__(self) -> None:
        decisions = np.asarray(self.decision_indices)
        timestamps = np.asarray(self.decision_timestamps_ns)
        if decisions.ndim != 1 or decisions.dtype != np.dtype("int64"):
            raise ValueError("decision_indices must be one-dimensional int64")
        if len(decisions) > 1 and np.any(np.diff(decisions) != 1):
            raise ValueError("decision_indices must be strictly contiguous")
        if timestamps.shape != decisions.shape or timestamps.dtype != np.dtype("int64"):
            raise ValueError("decision_timestamps_ns must be int64 and match decisions")
        if self.acceptable_action_indices.shape[0] != len(decisions):
            raise ValueError("acceptable_action_indices must match decision rows")
        _validate_action_indices(self.acceptable_action_indices, self.target_valid)

    @property
    def retained_counts(self) -> np.ndarray:
        return np.asarray(
            (self.acceptable_action_indices != ACTION_INDEX_SENTINEL).sum(axis=-1),
            dtype=np.uint8,
        )


def _build_prepared_direct_chunk(
    prepared: _PreparedDirectInputs,
    *,
    start: int,
    stop: int,
    schema: OpportunitySurfaceSchema,
    point_config: NearOptimalPointConfig,
) -> DirectSetTargetChunk:
    if start < 0 or stop < start or stop > prepared.row_count:
        raise IndexError("invalid decision index range")
    vocabulary = _validate_frozen_contract(schema, point_config)
    decisions = np.arange(start, stop, dtype=np.int64)
    rows = len(decisions)
    points = np.asarray(vocabulary.action_points, dtype=np.int64)
    entry_delays = points[:, 0]
    exit_offsets = points[:, 1]

    target_valid = np.zeros((rows, PAIR_COUNT), dtype=bool)
    maximum_exit = schema.maximum_lookahead_minutes
    in_bounds = decisions + maximum_exit < prepared.row_count
    if bool(in_bounds.any()):
        local = np.flatnonzero(in_bounds)
        bounded_decisions = decisions[local]
        final_rows = bounded_decisions + maximum_exit
        unavailable_count = (
            prepared.unavailable_prefix[final_rows + 1]
            - prepared.unavailable_prefix[bounded_decisions]
        )
        contiguous = (
            prepared.broken_edge_prefix[final_rows + 1]
            - prepared.broken_edge_prefix[bounded_decisions + 1]
        ) == 0
        target_valid[local] = (unavailable_count == 0) & contiguous[:, None]

    net_returns = np.full((rows, PAIR_COUNT, UNIQUE_ACTION_COUNT), np.nan, dtype=np.float32)
    for action_axis, (entry_delay, exit_offset) in enumerate(vocabulary.action_points):
        action_in_bounds = decisions + exit_offset < prepared.row_count
        if not bool(action_in_bounds.any()):
            continue
        local = np.flatnonzero(action_in_bounds)
        action_decisions = decisions[local]
        entries = action_decisions + entry_delay + 1
        exits = action_decisions + exit_offset
        with np.errstate(divide="ignore", invalid="ignore"):
            gross_bps = (
                prepared.closes[exits].astype(np.float64, copy=False)
                / prepared.opens[entries].astype(np.float64, copy=False)
                - 1.0
            ) * 10_000.0
        net_returns[local, :, action_axis] = (
            gross_bps - schema.base_round_trip_cost_bps
        ).astype(np.float32)

    sortable_returns = np.where(target_valid[..., None], net_returns, -np.inf)
    # Stable ascending action order, reversed after sorting, implements the
    # exact dense-oracle tie-break: higher net, then later entry, then later exit.
    ranked_actions = np.argsort(sortable_returns, axis=-1, kind="stable")[..., ::-1]
    anchor_actions = ranked_actions[..., 0]
    anchor_returns = np.take_along_axis(
        net_returns, anchor_actions[..., None], axis=-1
    )[..., 0]
    nonempty = target_valid & (anchor_returns > point_config.minimum_net_bps)

    selected = np.full(
        (rows, PAIR_COUNT, ACTION_CAPACITY), ACTION_INDEX_SENTINEL, dtype=np.uint8
    )
    selected[..., 0] = np.where(
        nonempty,
        anchor_actions + 1,
        int(ACTION_INDEX_SENTINEL),
    ).astype(np.uint8)
    counts = nonempty.astype(np.uint8)
    anchor_entries = entry_delays[anchor_actions]
    anchor_exits = exit_offsets[anchor_actions]
    row_axis, pair_axis = np.indices((rows, PAIR_COUNT))

    for rank in range(1, UNIQUE_ACTION_COUNT):
        candidate_actions = ranked_actions[..., rank]
        candidate_returns = np.take_along_axis(
            net_returns, candidate_actions[..., None], axis=-1
        )[..., 0]
        candidate_entries = entry_delays[candidate_actions]
        candidate_exits = exit_offsets[candidate_actions]
        nearby = (
            np.abs(candidate_entries - anchor_entries)
            <= point_config.nearby_entry_minutes
        ) & (
            np.abs(candidate_exits - anchor_exits) <= point_config.nearby_exit_minutes
        )
        no_earlier = (candidate_entries >= anchor_entries) & (
            candidate_exits >= anchor_exits
        )
        regret = anchor_returns.astype(np.float64) - candidate_returns.astype(np.float64)
        retain = (
            nonempty
            & (counts < ACTION_CAPACITY)
            & (candidate_returns > point_config.minimum_net_bps)
            & (regret <= point_config.maximum_regret_bps)
            & (nearby | no_earlier)
        )
        if bool(retain.any()):
            selected[
                row_axis[retain], pair_axis[retain], counts[retain].astype(np.intp)
            ] = (candidate_actions[retain] + 1).astype(np.uint8)
            counts[retain] += 1

    # Rank and anchor identity are deliberately erased from the training store.
    selected.sort(axis=-1)
    return DirectSetTargetChunk(
        decision_indices=decisions,
        decision_timestamps_ns=np.array(
            prepared.timestamps_ns[start:stop], dtype=np.int64, copy=True
        ),
        acceptable_action_indices=selected,
        target_valid=target_valid,
    )


def build_direct_set_target_chunk(
    *,
    open_prices: np.ndarray,
    close_prices: np.ndarray,
    availability: np.ndarray,
    timestamps: np.ndarray,
    decision_start: int = 0,
    decision_stop: int | None = None,
    schema: OpportunitySurfaceSchema | None = None,
    point_config: NearOptimalPointConfig | None = None,
) -> DirectSetTargetChunk:
    """Generate one direct 140-action chunk without a dense friction cube."""

    active_schema = schema or _frozen_surface_schema()
    active_config = point_config or _frozen_point_config()
    _validate_frozen_contract(active_schema, active_config)
    prepared = _prepare_direct_inputs(
        open_prices=open_prices,
        close_prices=close_prices,
        availability=availability,
        timestamps=timestamps,
    )
    stop = prepared.row_count if decision_stop is None else int(decision_stop)
    return _build_prepared_direct_chunk(
        prepared,
        start=int(decision_start),
        stop=stop,
        schema=active_schema,
        point_config=active_config,
    )


def iter_direct_set_target_chunks(
    *,
    open_prices: np.ndarray,
    close_prices: np.ndarray,
    availability: np.ndarray,
    timestamps: np.ndarray,
    chunk_size: int,
    decision_count: int | None = None,
    schema: OpportunitySurfaceSchema | None = None,
    point_config: NearOptimalPointConfig | None = None,
) -> Iterator[DirectSetTargetChunk]:
    """Yield direct targets while retaining future price rows for the final decisions."""

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    active_schema = schema or _frozen_surface_schema()
    active_config = point_config or _frozen_point_config()
    _validate_frozen_contract(active_schema, active_config)
    prepared = _prepare_direct_inputs(
        open_prices=open_prices,
        close_prices=close_prices,
        availability=availability,
        timestamps=timestamps,
    )
    decisions = prepared.row_count if decision_count is None else int(decision_count)
    if decisions < 0 or decisions > prepared.row_count:
        raise ValueError("decision_count must be within the supplied price rows")
    for start in range(0, decisions, chunk_size):
        yield _build_prepared_direct_chunk(
            prepared,
            start=start,
            stop=min(start + chunk_size, decisions),
            schema=active_schema,
            point_config=active_config,
        )


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_array_bytes(values: np.ndarray) -> str:
    digest = sha256()
    array = np.asarray(values)
    for start in range(0, len(array), 65_536):
        digest.update(np.ascontiguousarray(array[start : start + 65_536]).tobytes())
    return digest.hexdigest()


def _write_npy(path: Path, values: np.ndarray, dtype: np.dtype[Any]) -> None:
    output = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=values.shape)
    output[...] = values.astype(dtype, copy=False)
    output.flush()
    del output


def _validate_symbols(symbols: Sequence[str]) -> tuple[str, ...]:
    names = tuple(str(symbol).strip().upper() for symbol in symbols)
    if len(names) != PAIR_COUNT or len(set(names)) != PAIR_COUNT or any(not x for x in names):
        raise ValueError(f"symbols must contain exactly {PAIR_COUNT} unique non-empty names")
    return names


def _normalize_json(value: object) -> object:
    try:
        return json.loads(json.dumps(value, sort_keys=True, allow_nan=False, default=str))
    except (TypeError, ValueError) as error:
        raise ValueError("provenance must be finite JSON-compatible data") from error


def _target_histograms(
    indices: np.ndarray,
    valid: np.ndarray,
    symbols: tuple[str, ...],
) -> dict[str, object]:
    counts = (indices != ACTION_INDEX_SENTINEL).sum(axis=-1)
    valid_counts = counts[valid].astype(np.intp, copy=False)
    global_count_bins = np.bincount(valid_counts, minlength=ACTION_CAPACITY + 1)
    count_histogram = {
        str(count): int(global_count_bins[count])
        for count in range(ACTION_CAPACITY + 1)
    }
    per_symbol: dict[str, dict[str, int]] = {}
    for pair, symbol in enumerate(symbols):
        pair_bins = np.bincount(
            counts[:, pair][valid[:, pair]].astype(np.intp, copy=False),
            minlength=ACTION_CAPACITY + 1,
        )
        per_symbol[symbol] = {
            str(count): int(pair_bins[count]) for count in range(ACTION_CAPACITY + 1)
        }
    # One scan over all six slots. Sentinel 255 is intentionally retained in
    # the bins and then omitted from the action-ID portion of the manifest.
    action_bins = np.bincount(
        indices.reshape(-1).astype(np.intp, copy=False),
        minlength=int(ACTION_INDEX_SENTINEL) + 1,
    )
    action_histogram = {
        str(action): int(action_bins[action])
        for action in range(1, UNIQUE_ACTION_COUNT + 1)
    }
    return {
        "valid_pair_rows": int(valid.sum()),
        "invalid_pair_rows": int(valid.size - valid.sum()),
        "valid_empty_pair_rows": int(np.count_nonzero(valid & (counts == 0))),
        "retained_count_histogram_on_valid_targets": count_histogram,
        "retained_count_histogram_by_symbol": per_symbol,
        "retained_action_id_histogram": action_histogram,
    }


def _vocabulary_manifest(
    vocabulary: OpportunityActionVocabulary,
) -> dict[str, object]:
    vocabulary_rows = [
        {
            "action_id": action_id,
            "entry_delay_minutes": entry,
            "actual_exit_offset_minutes": exit_offset,
        }
        for action_id, (entry, exit_offset) in enumerate(vocabulary.action_points, start=1)
    ]
    return {
        **vocabulary.metadata(),
        "stored_action_id_range": [1, UNIQUE_ACTION_COUNT],
        "no_opportunity_storage": "empty_all_sentinel_with_target_valid_true",
        "actions": vocabulary_rows,
        "actions_sha256": sha256(
            json.dumps(vocabulary_rows, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }


def _validate_aligned_prices(opens: np.ndarray, closes: np.ndarray, rows: int) -> None:
    if opens.shape != (rows, PAIR_COUNT) or closes.shape != opens.shape:
        raise ValueError(f"aligned open/close prices must have shape [{rows}, {PAIR_COUNT}]")
    if opens.dtype != np.dtype("float32") or closes.dtype != np.dtype("float32"):
        raise ValueError("aligned open/close prices must use float32")
    if bool(np.isinf(opens).any()) or bool(np.isinf(closes).any()):
        raise ValueError("aligned prices cannot contain infinity")
    finite_pair = np.isfinite(opens) & np.isfinite(closes)
    if bool(np.any(finite_pair & ((opens <= 0.0) | (closes <= 0.0)))):
        raise ValueError("finite aligned prices must be positive")
    if bool(np.any(np.isfinite(opens) != np.isfinite(closes))):
        raise ValueError("aligned open and close availability must match")


@dataclass(frozen=True)
class OverWinerSetTargetStore:
    """Immutable sibling store for compact set targets and aligned prices."""

    root: Path
    acceptable_action_indices: np.ndarray
    target_valid: np.ndarray
    open_prices: np.ndarray
    close_prices: np.ndarray
    symbols: tuple[str, ...]
    manifest: Mapping[str, object]

    @classmethod
    def create(
        cls,
        root: str | Path,
        *,
        acceptable_action_indices: np.ndarray,
        target_valid: np.ndarray,
        open_prices: np.ndarray,
        close_prices: np.ndarray,
        timestamps: np.ndarray,
        symbols: Sequence[str],
        provenance: Mapping[str, object],
        overwrite: bool = False,
    ) -> OverWinerSetTargetStore:
        directory = Path(root)
        if directory.exists():
            if not overwrite:
                raise FileExistsError(f"OverWiner set-target store already exists: {directory}")
            raise ValueError("immutable set-target stores cannot be overwritten in place")

        indices = np.asarray(acceptable_action_indices)
        valid = np.asarray(target_valid)
        opens = np.asarray(open_prices)
        closes = np.asarray(close_prices)
        _validate_action_indices(indices, valid)
        rows = indices.shape[0]
        _validate_aligned_prices(opens, closes, rows)
        timestamp_values = _timestamps_to_ns(np.asarray(timestamps), rows)
        names = _validate_symbols(symbols)
        normalized_provenance = _normalize_json(dict(provenance))
        schema = _frozen_surface_schema()
        point_config = _frozen_point_config()
        vocabulary = _validate_frozen_contract(schema, point_config)

        directory.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(
            tempfile.mkdtemp(prefix=f".{directory.name}.tmp-", dir=directory.parent)
        )
        try:
            arrays = {
                "acceptable_action_indices": (
                    indices,
                    np.dtype("uint8"),
                    "acceptable_action_indices.npy",
                ),
                "target_valid": (valid, np.dtype("bool"), "target_valid.npy"),
                "open_prices": (opens, np.dtype("float32"), "open_prices.npy"),
                "close_prices": (closes, np.dtype("float32"), "close_prices.npy"),
            }
            array_metadata: dict[str, dict[str, object]] = {}
            for name, (values, dtype, filename) in arrays.items():
                path = temporary / filename
                _write_npy(path, values, dtype)
                array_metadata[name] = {
                    "path": filename,
                    "dtype": str(dtype),
                    "shape": list(values.shape),
                    "sha256": _sha256_file(path),
                }

            manifest: dict[str, object] = {
                "schema_version": COMPACT_SET_TARGET_STORE_SCHEMA_VERSION,
                "authority": "target_only_no_pair_selection_no_runtime_action",
                "paper_research_only": True,
                "immutable": True,
                "time_rows": rows,
                "pair_count": PAIR_COUNT,
                "point_capacity": ACTION_CAPACITY,
                "action_index_sentinel": int(ACTION_INDEX_SENTINEL),
                "symbols": list(names),
                "timestamps": {
                    "unit": "UTC nanoseconds since Unix epoch",
                    "first": int(timestamp_values[0]) if rows else None,
                    "last": int(timestamp_values[-1]) if rows else None,
                    "sha256_raw_int64": _sha256_array_bytes(timestamp_values),
                },
                "arrays": array_metadata,
                "surface_schema": schema.metadata(),
                "point_config": point_config.metadata(),
                "vocabulary": _vocabulary_manifest(vocabulary),
                "histograms": _target_histograms(indices, valid, names),
                "provenance": normalized_provenance,
            }
            (temporary / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            os.rename(temporary, directory)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        return cls.open(directory, verify_hashes=True)

    @classmethod
    def open(
        cls,
        root: str | Path,
        mode: MmapMode = "r",
        *,
        verify_hashes: bool = True,
    ) -> OverWinerSetTargetStore:
        directory = Path(root)
        raw_manifest = json.loads(
            (directory / "manifest.json").read_text(encoding="utf-8")
        )
        if not isinstance(raw_manifest, dict):
            raise ValueError("set-target manifest must be a JSON object")
        manifest = cast(dict[str, object], raw_manifest)
        if manifest.get("schema_version") != COMPACT_SET_TARGET_STORE_SCHEMA_VERSION:
            raise ValueError("unsupported OverWiner set-target store schema")
        if manifest.get("paper_research_only") is not True:
            raise ValueError("set-target manifest must declare paper_research_only=true")
        if manifest.get("authority") != "target_only_no_pair_selection_no_runtime_action":
            raise ValueError("set-target manifest has invalid authority")
        if manifest.get("immutable") is not True:
            raise ValueError("set-target manifest must declare immutable=true")
        if int(cast(int, manifest.get("pair_count", -1))) != PAIR_COUNT:
            raise ValueError(f"OverWiner set-target stores require {PAIR_COUNT} pairs")
        if int(cast(int, manifest.get("point_capacity", -1))) != ACTION_CAPACITY:
            raise ValueError("set-target manifest has invalid point_capacity")
        if int(cast(int, manifest.get("action_index_sentinel", -1))) != int(
            ACTION_INDEX_SENTINEL
        ):
            raise ValueError("set-target manifest has invalid action_index_sentinel")
        names = _validate_symbols(cast(Sequence[str], manifest.get("symbols", [])))
        schema = _frozen_surface_schema()
        point_config = _frozen_point_config()
        vocabulary = _validate_frozen_contract(schema, point_config)
        if manifest.get("surface_schema") != schema.metadata():
            raise ValueError("set-target manifest does not match the frozen surface schema")
        if manifest.get("point_config") != point_config.metadata():
            raise ValueError("set-target manifest does not match the frozen point config")
        if manifest.get("vocabulary") != _vocabulary_manifest(vocabulary):
            raise ValueError("set-target manifest does not match the frozen action vocabulary")
        timestamp_manifest = manifest.get("timestamps")
        if not isinstance(timestamp_manifest, dict):
            raise ValueError("set-target timestamp manifest must be an object")
        timestamp_hash = timestamp_manifest.get("sha256_raw_int64")
        if (
            timestamp_manifest.get("unit") != "UTC nanoseconds since Unix epoch"
            or not isinstance(timestamp_hash, str)
            or len(timestamp_hash) != 64
        ):
            raise ValueError("set-target timestamp manifest is malformed")
        if not isinstance(manifest.get("provenance"), dict):
            raise ValueError("set-target provenance must be an object")
        array_manifest = manifest.get("arrays")
        if not isinstance(array_manifest, dict):
            raise ValueError("set-target array manifest must be an object")
        expected = {
            "acceptable_action_indices": ("acceptable_action_indices.npy", "uint8"),
            "target_valid": ("target_valid.npy", "bool"),
            "open_prices": ("open_prices.npy", "float32"),
            "close_prices": ("close_prices.npy", "float32"),
        }
        if set(array_manifest) != set(expected):
            raise ValueError("set-target array manifest contains missing or unexpected arrays")
        loaded: dict[str, np.ndarray] = {}
        for name, (filename, dtype) in expected.items():
            metadata = array_manifest.get(name)
            if not isinstance(metadata, dict):
                raise ValueError(f"missing array manifest for {name}")
            if metadata.get("path") != filename or metadata.get("dtype") != dtype:
                raise ValueError(f"array manifest contract mismatch for {name}")
            path = directory / filename
            if verify_hashes and _sha256_file(path) != metadata.get("sha256"):
                raise ValueError(f"array hash mismatch for {name}")
            values = np.load(path, mmap_mode=mode, allow_pickle=False)
            if list(values.shape) != metadata.get("shape") or str(values.dtype) != dtype:
                raise ValueError(f"array shape/dtype mismatch for {name}")
            loaded[name] = values

        indices = loaded["acceptable_action_indices"]
        valid = loaded["target_valid"]
        opens = loaded["open_prices"]
        closes = loaded["close_prices"]
        _validate_action_indices(indices, valid)
        rows = indices.shape[0]
        _validate_aligned_prices(opens, closes, rows)
        if int(cast(int, manifest.get("time_rows", -1))) != rows:
            raise ValueError("manifest time_rows does not match arrays")
        if rows:
            first = timestamp_manifest.get("first")
            last = timestamp_manifest.get("last")
            if not isinstance(first, int) or not isinstance(last, int) or last < first:
                raise ValueError("set-target timestamp bounds are malformed")
        elif (
            timestamp_manifest.get("first") is not None
            or timestamp_manifest.get("last") is not None
        ):
            raise ValueError("empty set-target stores require null timestamp bounds")
        if _target_histograms(indices, valid, names) != manifest.get("histograms"):
            raise ValueError("target histograms do not match the immutable manifest")
        return cls(
            root=directory,
            acceptable_action_indices=indices,
            target_valid=valid,
            open_prices=opens,
            close_prices=closes,
            symbols=names,
            manifest=manifest,
        )

    @property
    def time_rows(self) -> int:
        return int(self.acceptable_action_indices.shape[0])


__all__ = [
    "ACTION_CAPACITY",
    "ACTION_INDEX_SENTINEL",
    "COMPACT_SET_TARGET_STORE_SCHEMA_VERSION",
    "DIRECT_SET_TARGET_SCHEMA_VERSION",
    "UNIQUE_ACTION_COUNT",
    "DirectSetTargetChunk",
    "OverWinerSetTargetStore",
    "build_direct_set_target_chunk",
    "iter_direct_set_target_chunks",
]
