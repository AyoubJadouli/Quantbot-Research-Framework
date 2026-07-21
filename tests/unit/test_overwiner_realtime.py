from __future__ import annotations

import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from quantbot.ml.overwiner import ONE_MINUTE_NS, PAIR_COUNT
from quantbot.ml.overwiner_realtime import (
    FEATURE_COUNT,
    FEATURE_SCHEMA_SHA256,
    FEATURE_WARMUP_MINUTES,
    SYMBOL_SCHEMA_SHA256,
    OverWinerRealtimeConfig,
    RealtimePreparationError,
    prepare_overwiner_realtime_input,
    realtime_config_from_model_metadata,
    write_overwiner_realtime_input,
)
from quantbot.research.overwiner import DEFAULT_SYMBOLS, FEATURE_COLUMNS

AS_OF = datetime(2026, 7, 2, 12, 0, 30, tzinfo=UTC)


class FakePublicKlineClient:
    def __init__(
        self,
        *,
        gap_symbol: str | None = None,
        append_incomplete: bool = False,
    ) -> None:
        self.gap_symbol = gap_symbol
        self.append_incomplete = append_incomplete
        self.calls: list[tuple[str, str, int, int, int | None]] = []

    def klines_between(
        self,
        symbol: str,
        interval: str,
        start_time_ms: int,
        end_time_ms: int,
        page_limit: int = 1000,
        max_rows: int | None = None,
    ) -> list[list[Any]]:
        self.calls.append((symbol, interval, start_time_ms, end_time_ms, max_rows))
        pair = DEFAULT_SYMBOLS.index(symbol)
        last_open = end_time_ms - 59_999
        open_times = list(range(start_time_ms, last_open + 1, 60_000))
        rows = [self._row(open_time, pair) for open_time in open_times]
        if symbol == self.gap_symbol:
            del rows[len(rows) // 2]
        if self.append_incomplete:
            rows.append(self._row(last_open + 60_000, pair))
        return rows[:max_rows] if max_rows is not None and not self.append_incomplete else rows

    @staticmethod
    def _row(open_time: int, pair: int) -> list[Any]:
        minute = open_time // 60_000
        center = 20.0 + pair * 13.0 + minute * 0.000001
        wave = ((minute + pair * 3) % 29 - 14) * 0.0003
        open_price = center + wave
        close = open_price * (1.0 + ((minute + pair) % 9 - 4) * 0.00001)
        high = max(open_price, close) * 1.0002
        low = min(open_price, close) * 0.9998
        volume = 100.0 + ((minute + pair * 7) % 97)
        quote_volume = volume * close
        trade_count = 40 + ((minute + pair) % 23)
        taker_base = volume * (0.35 + ((minute + pair) % 10) / 100.0)
        return [
            open_time,
            f"{open_price:.12f}",
            f"{high:.12f}",
            f"{low:.12f}",
            f"{close:.12f}",
            f"{volume:.8f}",
            open_time + 59_999,
            f"{quote_volume:.8f}",
            trade_count,
            f"{taker_base:.8f}",
            f"{taker_base * close:.8f}",
            "0",
        ]


def _config(**overrides: object) -> OverWinerRealtimeConfig:
    values: dict[str, object] = {
        "history_length": 4,
        "max_staleness_seconds": 90.0,
    }
    values.update(overrides)
    return OverWinerRealtimeConfig(**values)  # type: ignore[arg-type]


def test_public_history_builds_exact_fixed_and_bootstrap_stateful_input(
    tmp_path: Path,
) -> None:
    client = FakePublicKlineClient(append_incomplete=True)
    result = prepare_overwiner_realtime_input(client, config=_config(), as_of=AS_OF)

    assert result.data_ready is True
    assert result.operational_action == "NO_TRADE"
    assert result.reason == "validated_completed_public_history"
    assert result.symbols == DEFAULT_SYMBOLS
    assert result.feature_names == FEATURE_COLUMNS
    assert result.symbol_schema_sha256 == SYMBOL_SCHEMA_SHA256
    assert result.feature_schema_sha256 == FEATURE_SCHEMA_SHA256
    assert result.fixed_features.shape == (4, PAIR_COUNT, FEATURE_COUNT)
    assert result.fixed_model_input.shape == (1, 4, PAIR_COUNT, FEATURE_COUNT)
    assert result.stateful_model_input.shape == (1, 4, PAIR_COUNT, FEATURE_COUNT)
    assert result.latest_features.shape == (PAIR_COUNT, FEATURE_COUNT)
    assert result.fixed_features.dtype == np.float32
    assert np.isfinite(result.fixed_features).all()
    assert result.fixed_availability.all()
    assert np.all(np.diff(result.fixed_timestamps_ns) == ONE_MINUTE_NS)
    assert result.reset_state is True
    assert result.next_state_after_timestamp_ns == result.fixed_timestamps_ns[-1]
    assert result.freshness_seconds == pytest.approx(30.001)
    assert len(result.source_rows_sha256) == PAIR_COUNT
    assert all(len(value) == 64 for value in result.source_rows_sha256.values())
    assert len(client.calls) == PAIR_COUNT
    assert all(call[1] == "1m" for call in client.calls)
    assert all(call[4] == FEATURE_WARMUP_MINUTES + 4 for call in client.calls)

    tensor_path, manifest_path = write_overwiner_realtime_input(result, tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["data_ready"] is True
    assert manifest["trade_authorized"] is False
    assert manifest["operational_action"] == "NO_TRADE"
    assert manifest["tensor_artifact_sha256"] == sha256(tensor_path.read_bytes()).hexdigest()
    with np.load(tensor_path, allow_pickle=False) as arrays:
        assert arrays["fixed_model_input"].shape == (1, 4, PAIR_COUNT, FEATURE_COUNT)
        assert arrays["stateful_model_input"].shape == (1, 4, PAIR_COUNT, FEATURE_COUNT)


def test_state_cursor_emits_only_new_completed_rows_without_reset() -> None:
    first = prepare_overwiner_realtime_input(
        FakePublicKlineClient(), config=_config(), as_of=AS_OF
    )
    cursor = int(first.fixed_timestamps_ns[-2])
    continued = prepare_overwiner_realtime_input(
        FakePublicKlineClient(),
        config=_config(state_after_timestamp_ns=cursor),
        as_of=AS_OF,
    )

    assert continued.data_ready is True
    assert continued.reset_state is False
    assert continued.stateful_features.shape == (1, PAIR_COUNT, FEATURE_COUNT)
    assert continued.stateful_timestamps_ns.tolist() == [first.fixed_timestamps_ns[-1]]
    np.testing.assert_array_equal(continued.stateful_features[0], first.latest_features)


def test_gap_fails_closed_without_exposing_a_partial_tensor() -> None:
    result = prepare_overwiner_realtime_input(
        FakePublicKlineClient(gap_symbol="BTCUSDT"), config=_config(), as_of=AS_OF
    )

    assert result.data_ready is False
    assert result.operational_action == "NO_TRADE"
    assert "gapped or incomplete" in result.reason
    assert result.fixed_features.shape == (0, PAIR_COUNT, FEATURE_COUNT)
    assert result.stateful_features.shape == (0, PAIR_COUNT, FEATURE_COUNT)
    assert result.input_sha256 is None


def test_stale_completed_history_fails_closed() -> None:
    result = prepare_overwiner_realtime_input(
        FakePublicKlineClient(),
        config=_config(max_staleness_seconds=5.0),
        as_of=AS_OF,
    )

    assert result.data_ready is False
    assert "stale" in result.reason
    assert result.latest_completed_timestamp_ns is None


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"expected_feature_schema_sha256": "0" * 64}, "feature schema hash"),
        ({"symbols": tuple(reversed(DEFAULT_SYMBOLS))}, "symbol order"),
        ({"feature_names": tuple(reversed(FEATURE_COLUMNS))}, "feature order"),
    ],
)
def test_model_contract_mismatch_fails_before_public_fetch(
    override: dict[str, object], message: str
) -> None:
    client = FakePublicKlineClient()
    result = prepare_overwiner_realtime_input(
        client, config=_config(**override), as_of=AS_OF
    )

    assert result.data_ready is False
    assert message in result.reason
    assert client.calls == []


def test_model_metadata_requires_ordered_schemas_hashes_and_history() -> None:
    metadata = {
        "symbols": list(DEFAULT_SYMBOLS),
        "feature_names": list(FEATURE_COLUMNS),
        "symbol_schema_sha256": SYMBOL_SCHEMA_SHA256,
        "feature_schema_sha256": FEATURE_SCHEMA_SHA256,
        "history_length": 32,
    }
    config = realtime_config_from_model_metadata(metadata)

    assert config.history_length == 32
    assert config.required_candle_rows == FEATURE_WARMUP_MINUTES + 32
    with pytest.raises(RealtimePreparationError, match="schema hashes"):
        realtime_config_from_model_metadata(
            {key: value for key, value in metadata.items() if "sha256" not in key}
        )


def test_duplicate_cursor_or_naive_clock_fails_closed() -> None:
    valid = prepare_overwiner_realtime_input(
        FakePublicKlineClient(), config=_config(), as_of=AS_OF
    )
    duplicate = prepare_overwiner_realtime_input(
        FakePublicKlineClient(),
        config=_config(state_after_timestamp_ns=valid.next_state_after_timestamp_ns),
        as_of=AS_OF,
    )
    naive = prepare_overwiner_realtime_input(
        FakePublicKlineClient(), config=_config(), as_of=datetime(2026, 7, 2, 12, 0)
    )

    assert duplicate.data_ready is False
    assert "no new completed candle" in duplicate.reason
    assert naive.data_ready is False
    assert "timezone-aware" in naive.reason
