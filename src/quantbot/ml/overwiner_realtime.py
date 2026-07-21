from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from quantbot.ml.overwiner import ONE_MINUTE_NS, PAIR_COUNT
from quantbot.research.overwiner import (
    DEFAULT_SYMBOLS,
    FEATURE_COLUMNS,
    RETURN_WINDOWS,
    VOLATILITY_WINDOWS,
    ZSCORE_WINDOWS,
    build_synchronized_panel,
)

REALTIME_SCHEMA_VERSION = 1
ONE_MINUTE_MS = 60_000
FEATURE_COUNT = 44
# The longest return/rolling feature needs 1,440 completed candles before the
# first model row. Keeping this explicit prevents a caller from silently using
# a shorter, partially initialized history.
FEATURE_WARMUP_MINUTES = max((*RETURN_WINDOWS, *VOLATILITY_WINDOWS, *ZSCORE_WINDOWS))


def canonical_schema_sha256(values: Sequence[str]) -> str:
    """Hash an ordered schema exactly as the historical OverWiner runner does."""
    payload = json.dumps(list(values), sort_keys=True, separators=(",", ":"), default=str)
    return sha256(payload.encode()).hexdigest()


FEATURE_SCHEMA_SHA256 = canonical_schema_sha256(FEATURE_COLUMNS)
SYMBOL_SCHEMA_SHA256 = canonical_schema_sha256(DEFAULT_SYMBOLS)


class PublicKlineHistoryClient(Protocol):
    """Narrow public-data dependency; this surface has no account or order methods."""

    def klines_between(
        self,
        symbol: str,
        interval: str,
        start_time_ms: int,
        end_time_ms: int,
        page_limit: int = 1000,
        max_rows: int | None = None,
    ) -> list[list[Any]]: ...


class RealtimePreparationError(ValueError):
    """A validation failure that must result in a fail-closed input."""


@dataclass(frozen=True)
class OverWinerRealtimeConfig:
    history_length: int = 256
    max_staleness_seconds: float = 90.0
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS
    feature_names: tuple[str, ...] = FEATURE_COLUMNS
    expected_symbol_schema_sha256: str = SYMBOL_SCHEMA_SHA256
    expected_feature_schema_sha256: str = FEATURE_SCHEMA_SHA256
    state_after_timestamp_ns: int | None = None

    def __post_init__(self) -> None:
        if self.history_length < 1:
            raise ValueError("history_length must be positive")
        if self.max_staleness_seconds <= 0.0:
            raise ValueError("max_staleness_seconds must be positive")

    @property
    def required_candle_rows(self) -> int:
        return FEATURE_WARMUP_MINUTES + self.history_length


@dataclass(frozen=True)
class OverWinerRealtimeInput:
    """Validated raw causal inputs for shadow inference only.

    ``fixed_features`` and ``stateful_features`` omit the batch axis. Their
    matching ``*_model_input`` properties add it without changing the feature
    contract. A failed preparation contains only empty arrays and always has
    ``operational_action == \"NO_TRADE\"``.
    """

    data_ready: bool
    reason: str
    as_of_timestamp_ns: int
    latest_completed_timestamp_ns: int | None
    fixed_features: np.ndarray
    fixed_timestamps_ns: np.ndarray
    fixed_availability: np.ndarray
    stateful_features: np.ndarray
    stateful_timestamps_ns: np.ndarray
    stateful_availability: np.ndarray
    reset_state: bool
    next_state_after_timestamp_ns: int | None
    symbols: tuple[str, ...]
    feature_names: tuple[str, ...]
    symbol_schema_sha256: str
    feature_schema_sha256: str
    source_rows_sha256: Mapping[str, str]
    input_sha256: str | None
    freshness_seconds: float | None

    @property
    def operational_action(self) -> str:
        # Data readiness never confers trading authority. A validated input is
        # suitable only for the separately gated shadow model.
        return "NO_TRADE"

    @property
    def fixed_model_input(self) -> np.ndarray:
        return self.fixed_features[None, ...]

    @property
    def stateful_model_input(self) -> np.ndarray:
        return self.stateful_features[None, ...]

    @property
    def latest_features(self) -> np.ndarray:
        if not self.data_ready or len(self.fixed_features) == 0:
            return np.empty((PAIR_COUNT, FEATURE_COUNT), dtype=np.float32)
        return np.asarray(self.fixed_features[-1], dtype=np.float32)

    def manifest(self) -> dict[str, object]:
        return {
            "schema_version": REALTIME_SCHEMA_VERSION,
            "source": "Binance public Spot REST klines",
            "interval": "1m",
            "data_ready": self.data_ready,
            "reason": self.reason,
            "operational_action": self.operational_action,
            "trade_authorized": False,
            "paper_research_only": True,
            "timestamp_semantics": "completed candle open time in UTC nanoseconds",
            "as_of_timestamp_ns": self.as_of_timestamp_ns,
            "latest_completed_timestamp_ns": self.latest_completed_timestamp_ns,
            "freshness_seconds": self.freshness_seconds,
            "symbols": list(self.symbols),
            "feature_names": list(self.feature_names),
            "pair_count": PAIR_COUNT,
            "feature_count": FEATURE_COUNT,
            "symbol_schema_sha256": self.symbol_schema_sha256,
            "feature_schema_sha256": self.feature_schema_sha256,
            "source_rows_sha256": dict(self.source_rows_sha256),
            "input_sha256": self.input_sha256,
            "fixed_shape": list(self.fixed_model_input.shape),
            "stateful_shape": list(self.stateful_model_input.shape),
            "reset_state": self.reset_state,
            "next_state_after_timestamp_ns": self.next_state_after_timestamp_ns,
        }


@dataclass(frozen=True)
class _ParsedKlines:
    frame: pd.DataFrame
    source_sha256: str
    latest_close_time_ms: int


def _empty_realtime_input(
    *,
    reason: str,
    config: OverWinerRealtimeConfig,
    as_of_timestamp_ns: int,
) -> OverWinerRealtimeInput:
    return OverWinerRealtimeInput(
        data_ready=False,
        reason=reason,
        as_of_timestamp_ns=as_of_timestamp_ns,
        latest_completed_timestamp_ns=None,
        fixed_features=np.empty((0, PAIR_COUNT, FEATURE_COUNT), dtype=np.float32),
        fixed_timestamps_ns=np.empty(0, dtype=np.int64),
        fixed_availability=np.empty((0, PAIR_COUNT), dtype=bool),
        stateful_features=np.empty((0, PAIR_COUNT, FEATURE_COUNT), dtype=np.float32),
        stateful_timestamps_ns=np.empty(0, dtype=np.int64),
        stateful_availability=np.empty((0, PAIR_COUNT), dtype=bool),
        reset_state=True,
        next_state_after_timestamp_ns=None,
        symbols=tuple(config.symbols),
        feature_names=tuple(config.feature_names),
        symbol_schema_sha256=canonical_schema_sha256(config.symbols),
        feature_schema_sha256=canonical_schema_sha256(config.feature_names),
        source_rows_sha256={},
        input_sha256=None,
        freshness_seconds=None,
    )


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise RealtimePreparationError("as_of must be timezone-aware")
    return value.astimezone(UTC)


def _validate_contract(config: OverWinerRealtimeConfig) -> None:
    if tuple(config.symbols) != DEFAULT_SYMBOLS:
        raise RealtimePreparationError("symbol order does not match the fixed OverWiner universe")
    if len(config.symbols) != PAIR_COUNT:
        raise RealtimePreparationError(f"OverWiner requires exactly {PAIR_COUNT} symbols")
    if tuple(config.feature_names) != FEATURE_COLUMNS:
        raise RealtimePreparationError("feature order does not match the 44-feature contract")
    if len(config.feature_names) != FEATURE_COUNT:
        raise RealtimePreparationError(f"OverWiner requires exactly {FEATURE_COUNT} features")
    if canonical_schema_sha256(config.symbols) != config.expected_symbol_schema_sha256:
        raise RealtimePreparationError("symbol schema hash does not match model metadata")
    if canonical_schema_sha256(config.feature_names) != config.expected_feature_schema_sha256:
        raise RealtimePreparationError("feature schema hash does not match model metadata")


def _int_value(value: object, field: str) -> int:
    if isinstance(value, bool):
        raise RealtimePreparationError(f"{field} cannot be boolean")
    try:
        return int(str(value))
    except (TypeError, ValueError) as exc:
        raise RealtimePreparationError(f"{field} is not an integer") from exc


def _float_value(value: object, field: str) -> float:
    try:
        result = float(str(value))
    except (TypeError, ValueError) as exc:
        raise RealtimePreparationError(f"{field} is not numeric") from exc
    if not np.isfinite(result):
        raise RealtimePreparationError(f"{field} must be finite")
    return result


def _parse_completed_klines(
    symbol: str,
    rows: Sequence[Sequence[object]],
    *,
    expected_open_times_ms: np.ndarray,
    as_of_ms: int,
) -> _ParsedKlines:
    expected_set = {int(value) for value in expected_open_times_ms}
    records: list[dict[str, object]] = []
    canonical_rows: list[list[object]] = []
    for row in rows:
        if len(row) < 11:
            raise RealtimePreparationError(f"{symbol} returned a malformed kline row")
        open_time = _int_value(row[0], "open_time")
        close_time = _int_value(row[6], "close_time")
        if open_time not in expected_set or close_time > as_of_ms:
            continue
        if open_time % ONE_MINUTE_MS != 0:
            raise RealtimePreparationError(f"{symbol} returned a non-aligned one-minute candle")
        if close_time != open_time + ONE_MINUTE_MS - 1:
            raise RealtimePreparationError(f"{symbol} returned invalid candle-close semantics")

        open_price = _float_value(row[1], "open")
        high = _float_value(row[2], "high")
        low = _float_value(row[3], "low")
        close = _float_value(row[4], "close")
        volume = _float_value(row[5], "volume")
        quote_volume = _float_value(row[7], "quote_volume")
        trade_count = _float_value(row[8], "trade_count")
        taker_base = _float_value(row[9], "taker_base")
        if min(open_price, high, low, close) <= 0.0:
            raise RealtimePreparationError(f"{symbol} returned a non-positive price")
        if high < max(open_price, close) or low > min(open_price, close) or high < low:
            raise RealtimePreparationError(f"{symbol} returned inconsistent OHLC values")
        if min(volume, quote_volume, trade_count, taker_base) < 0.0:
            raise RealtimePreparationError(f"{symbol} returned a negative activity value")
        if taker_base > volume + max(1e-12, volume * 1e-9):
            raise RealtimePreparationError(f"{symbol} taker-buy volume exceeds total volume")

        records.append(
            {
                "timestamp": pd.Timestamp(open_time, unit="ms", tz="UTC"),
                "open": open_price,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
                "quote_volume": quote_volume,
                "trade_count": trade_count,
                "taker_base": taker_base,
            }
        )
        canonical_rows.append(
            [
                open_time,
                str(row[1]),
                str(row[2]),
                str(row[3]),
                str(row[4]),
                str(row[5]),
                close_time,
                str(row[7]),
                str(row[8]),
                str(row[9]),
                str(row[10]),
            ]
        )

    if not records:
        raise RealtimePreparationError(f"{symbol} returned no completed one-minute candles")
    frame = pd.DataFrame.from_records(records).sort_values("timestamp").reset_index(drop=True)
    observed_ms = (
        pd.to_datetime(frame["timestamp"], utc=True)
        .to_numpy(dtype="datetime64[ns]")
        .astype(np.int64)
        // 1_000_000
    )
    if frame["timestamp"].duplicated().any():
        raise RealtimePreparationError(f"{symbol} contains duplicate one-minute candles")
    if not np.array_equal(observed_ms, expected_open_times_ms):
        present = int(np.isin(expected_open_times_ms, observed_ms).sum())
        missing = len(expected_open_times_ms) - present
        raise RealtimePreparationError(
            f"{symbol} one-minute history is gapped or incomplete (missing={missing})"
        )
    canonical_rows.sort(key=lambda row: _int_value(row[0], "open_time"))
    source_payload = json.dumps(canonical_rows, separators=(",", ":"), ensure_ascii=True)
    latest_close_time = int(expected_open_times_ms[-1]) + ONE_MINUTE_MS - 1
    return _ParsedKlines(
        frame=frame,
        source_sha256=sha256(source_payload.encode()).hexdigest(),
        latest_close_time_ms=latest_close_time,
    )


def _input_sha256(
    *,
    features: np.ndarray,
    timestamps_ns: np.ndarray,
    availability: np.ndarray,
    symbols: Sequence[str],
    feature_names: Sequence[str],
) -> str:
    digest = sha256()
    contract = {
        "symbols": list(symbols),
        "feature_names": list(feature_names),
        "features_shape": list(features.shape),
        "timestamps_shape": list(timestamps_ns.shape),
    }
    digest.update(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode())
    digest.update(np.ascontiguousarray(timestamps_ns, dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(availability, dtype=np.bool_).tobytes())
    digest.update(np.ascontiguousarray(features, dtype=np.float32).tobytes())
    return digest.hexdigest()


def _stateful_slice(
    timestamps_ns: np.ndarray,
    cursor_ns: int | None,
) -> tuple[slice, bool]:
    if cursor_ns is None:
        return slice(0, len(timestamps_ns)), True
    if cursor_ns % ONE_MINUTE_NS != 0:
        raise RealtimePreparationError("state cursor is not aligned to a one-minute boundary")
    first = int(timestamps_ns[0])
    latest = int(timestamps_ns[-1])
    if cursor_ns < first - ONE_MINUTE_NS:
        raise RealtimePreparationError("state cursor is older than the available model history")
    if cursor_ns >= latest:
        raise RealtimePreparationError("no new completed candle exists after the state cursor")
    if cursor_ns == first - ONE_MINUTE_NS:
        return slice(0, len(timestamps_ns)), False
    position = int(np.searchsorted(timestamps_ns, cursor_ns, side="left"))
    if position >= len(timestamps_ns) or int(timestamps_ns[position]) != cursor_ns:
        raise RealtimePreparationError("state cursor is not present in the contiguous history")
    return slice(position + 1, len(timestamps_ns)), False


def _prepare_or_raise(
    client: PublicKlineHistoryClient,
    *,
    config: OverWinerRealtimeConfig,
    as_of: datetime,
) -> OverWinerRealtimeInput:
    _validate_contract(config)
    utc_now = _as_utc(as_of)
    as_of_ms = int(utc_now.timestamp() * 1000)
    latest_open_ms = (as_of_ms // ONE_MINUTE_MS - 1) * ONE_MINUTE_MS
    if latest_open_ms < 0:
        raise RealtimePreparationError("as_of predates the Unix epoch warmup range")
    required_rows = config.required_candle_rows
    first_open_ms = latest_open_ms - (required_rows - 1) * ONE_MINUTE_MS
    expected_open_times_ms = np.arange(
        first_open_ms,
        latest_open_ms + ONE_MINUTE_MS,
        ONE_MINUTE_MS,
        dtype=np.int64,
    )
    if len(expected_open_times_ms) != required_rows:
        raise RealtimePreparationError("internal required-history calculation is inconsistent")

    candle_frames: dict[str, pd.DataFrame] = {}
    source_hashes: dict[str, str] = {}
    latest_close_times: list[int] = []
    for symbol in config.symbols:
        try:
            rows = client.klines_between(
                symbol=symbol,
                interval="1m",
                start_time_ms=first_open_ms,
                end_time_ms=latest_open_ms + ONE_MINUTE_MS - 1,
                page_limit=1000,
                max_rows=required_rows,
            )
        except Exception as exc:
            raise RealtimePreparationError(
                f"public kline fetch failed for {symbol}: {type(exc).__name__}"
            ) from exc
        parsed = _parse_completed_klines(
            symbol,
            rows,
            expected_open_times_ms=expected_open_times_ms,
            as_of_ms=as_of_ms,
        )
        candle_frames[symbol] = parsed.frame
        source_hashes[symbol] = parsed.source_sha256
        latest_close_times.append(parsed.latest_close_time_ms)

    latest_close_ms = min(latest_close_times)
    freshness_seconds = max(0.0, (as_of_ms - latest_close_ms) / 1000.0)
    if freshness_seconds > config.max_staleness_seconds:
        raise RealtimePreparationError(
            "latest completed candle is stale "
            f"({freshness_seconds:.3f}s > {config.max_staleness_seconds:.3f}s)"
        )

    decision_start_ms = int(expected_open_times_ms[-config.history_length])
    panel = build_synchronized_panel(
        candle_frames,
        config.symbols,
        pd.Timestamp(decision_start_ms, unit="ms", tz="UTC"),
        pd.Timestamp(latest_open_ms + ONE_MINUTE_MS, unit="ms", tz="UTC"),
        require_complete=True,
    )
    if panel.symbols != DEFAULT_SYMBOLS:
        raise RealtimePreparationError("built panel changed the fixed symbol order")
    if panel.feature_columns != FEATURE_COLUMNS:
        raise RealtimePreparationError("built panel changed the feature order")
    features = np.ascontiguousarray(panel.features, dtype=np.float32)
    timestamps_ns = np.ascontiguousarray(
        panel.timestamps.astype("datetime64[ns]").astype(np.int64), dtype=np.int64
    )
    availability = np.ascontiguousarray(panel.availability, dtype=bool)
    expected_shape = (config.history_length, PAIR_COUNT, FEATURE_COUNT)
    if features.shape != expected_shape:
        raise RealtimePreparationError(
            f"model input has shape {features.shape}, expected {expected_shape}"
        )
    if availability.shape != (config.history_length, PAIR_COUNT) or not availability.all():
        raise RealtimePreparationError("latest model history has unavailable pair rows")
    if not np.isfinite(features).all():
        raise RealtimePreparationError("latest model history contains non-finite features")
    if len(timestamps_ns) > 1 and not np.all(np.diff(timestamps_ns) == ONE_MINUTE_NS):
        raise RealtimePreparationError("latest model history crosses a timestamp gap")
    if int(timestamps_ns[-1]) != latest_open_ms * 1_000_000:
        raise RealtimePreparationError("latest panel row is not the latest completed candle")

    state_slice, reset_state = _stateful_slice(
        timestamps_ns, config.state_after_timestamp_ns
    )
    stateful_features = np.ascontiguousarray(features[state_slice], dtype=np.float32)
    stateful_timestamps = np.ascontiguousarray(timestamps_ns[state_slice], dtype=np.int64)
    stateful_availability = np.ascontiguousarray(availability[state_slice], dtype=bool)
    input_hash = _input_sha256(
        features=features,
        timestamps_ns=timestamps_ns,
        availability=availability,
        symbols=panel.symbols,
        feature_names=panel.feature_columns,
    )
    return OverWinerRealtimeInput(
        data_ready=True,
        reason="validated_completed_public_history",
        as_of_timestamp_ns=as_of_ms * 1_000_000,
        latest_completed_timestamp_ns=int(timestamps_ns[-1]),
        fixed_features=features,
        fixed_timestamps_ns=timestamps_ns,
        fixed_availability=availability,
        stateful_features=stateful_features,
        stateful_timestamps_ns=stateful_timestamps,
        stateful_availability=stateful_availability,
        reset_state=reset_state,
        next_state_after_timestamp_ns=int(timestamps_ns[-1]),
        symbols=panel.symbols,
        feature_names=panel.feature_columns,
        symbol_schema_sha256=canonical_schema_sha256(panel.symbols),
        feature_schema_sha256=canonical_schema_sha256(panel.feature_columns),
        source_rows_sha256=source_hashes,
        input_sha256=input_hash,
        freshness_seconds=freshness_seconds,
    )


def prepare_overwiner_realtime_input(
    client: PublicKlineHistoryClient,
    *,
    config: OverWinerRealtimeConfig | None = None,
    as_of: datetime | None = None,
) -> OverWinerRealtimeInput:
    """Fetch and validate the latest public input, returning empty arrays on any failure."""
    active_config = config or OverWinerRealtimeConfig()
    timestamp = as_of or datetime.now(UTC)
    try:
        return _prepare_or_raise(client, config=active_config, as_of=timestamp)
    except RealtimePreparationError as exc:
        try:
            utc_value = _as_utc(timestamp)
            timestamp_ns = int(utc_value.timestamp() * 1_000_000_000)
        except RealtimePreparationError:
            timestamp_ns = 0
        return _empty_realtime_input(
            reason=str(exc), config=active_config, as_of_timestamp_ns=timestamp_ns
        )
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        # Feature-library failures and malformed third-party values are also
        # treated as unavailable data; no partial tensor escapes this boundary.
        return _empty_realtime_input(
            reason=f"realtime preparation failed: {type(exc).__name__}",
            config=active_config,
            as_of_timestamp_ns=0,
        )


def realtime_config_from_model_metadata(
    metadata: Mapping[str, object],
    *,
    history_length: int | None = None,
    max_staleness_seconds: float = 90.0,
    state_after_timestamp_ns: int | None = None,
) -> OverWinerRealtimeConfig:
    """Build a realtime contract from frozen model metadata.

    Model metadata must carry both ordered schemas and both hashes. This makes
    a missing/legacy metadata file fail closed instead of assuming compatibility.
    """
    raw_symbols = metadata.get("symbols")
    raw_features = metadata.get("feature_names", metadata.get("feature_columns"))
    symbol_hash = metadata.get("symbol_schema_sha256")
    feature_hash = metadata.get(
        "feature_schema_sha256", metadata.get("feature_schema_hash")
    )
    if not isinstance(raw_symbols, list) or not all(
        isinstance(value, str) for value in raw_symbols
    ):
        raise RealtimePreparationError("model metadata is missing ordered symbols")
    if not isinstance(raw_features, list) or not all(
        isinstance(value, str) for value in raw_features
    ):
        raise RealtimePreparationError("model metadata is missing ordered feature names")
    if not isinstance(symbol_hash, str) or not isinstance(feature_hash, str):
        raise RealtimePreparationError("model metadata is missing schema hashes")
    metadata_history = metadata.get("history_length")
    selected_history = history_length if history_length is not None else metadata_history
    if not isinstance(selected_history, int) or isinstance(selected_history, bool):
        raise RealtimePreparationError("model metadata is missing an integer history_length")
    metadata_cursor = metadata.get("state_after_timestamp_ns")
    selected_cursor = (
        state_after_timestamp_ns
        if state_after_timestamp_ns is not None
        else metadata_cursor
    )
    if selected_cursor is not None and (
        not isinstance(selected_cursor, int) or isinstance(selected_cursor, bool)
    ):
        raise RealtimePreparationError("model metadata state cursor must be an integer")
    return OverWinerRealtimeConfig(
        history_length=selected_history,
        max_staleness_seconds=max_staleness_seconds,
        symbols=tuple(raw_symbols),
        feature_names=tuple(raw_features),
        expected_symbol_schema_sha256=symbol_hash,
        expected_feature_schema_sha256=feature_hash,
        state_after_timestamp_ns=selected_cursor,
    )


def write_overwiner_realtime_input(
    result: OverWinerRealtimeInput,
    output_directory: str | Path,
) -> tuple[Path, Path]:
    """Atomically replace the latest tensor artifact, then its authority manifest."""
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    tensor_path = directory / "latest-input.npz"
    tensor_temporary = directory / ".latest-input.npz.tmp"
    with tensor_temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            fixed_model_input=result.fixed_model_input,
            fixed_timestamps_ns=result.fixed_timestamps_ns,
            fixed_availability=result.fixed_availability[None, ...],
            stateful_model_input=result.stateful_model_input,
            stateful_timestamps_ns=result.stateful_timestamps_ns,
            stateful_availability=result.stateful_availability[None, ...],
        )
    artifact_sha256 = sha256(tensor_temporary.read_bytes()).hexdigest()
    tensor_temporary.replace(tensor_path)

    manifest = result.manifest()
    manifest["tensor_artifact"] = tensor_path.name
    manifest["tensor_artifact_sha256"] = artifact_sha256
    manifest_path = directory / "latest-manifest.json"
    manifest_temporary = directory / ".latest-manifest.json.tmp"
    manifest_temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest_temporary.replace(manifest_path)
    return tensor_path, manifest_path


__all__ = [
    "FEATURE_COUNT",
    "FEATURE_SCHEMA_SHA256",
    "FEATURE_WARMUP_MINUTES",
    "OverWinerRealtimeConfig",
    "OverWinerRealtimeInput",
    "PublicKlineHistoryClient",
    "REALTIME_SCHEMA_VERSION",
    "RealtimePreparationError",
    "SYMBOL_SCHEMA_SHA256",
    "canonical_schema_sha256",
    "prepare_overwiner_realtime_input",
    "realtime_config_from_model_metadata",
    "write_overwiner_realtime_input",
]
