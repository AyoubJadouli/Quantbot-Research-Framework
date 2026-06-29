from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from typing import Any, Mapping
from uuid import uuid4


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def payload_checksum(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    return sha256(raw).hexdigest()


@dataclass(frozen=True, slots=True)
class EventEnvelope:
    event_id: str
    event_type: str
    symbol: str
    exchange_time: datetime
    local_receive_time: datetime
    monotonic_ns: int
    sequence: int | None
    source: str
    schema_version: int
    trace_id: str
    causation_id: str | None
    correlation_id: str
    payload_checksum: str
    replay: bool
    payload: Mapping[str, Any]

    @classmethod
    def create(
        cls,
        *,
        event_type: str,
        symbol: str,
        exchange_time: datetime,
        local_receive_time: datetime,
        monotonic_ns: int,
        sequence: int | None,
        source: str,
        payload: Mapping[str, Any],
        replay: bool = False,
        schema_version: int = 1,
        trace_id: str | None = None,
        causation_id: str | None = None,
        correlation_id: str | None = None,
        event_id: str | None = None,
    ) -> "EventEnvelope":
        trace = trace_id or str(uuid4())
        return cls(
            event_id=event_id or str(uuid4()),
            event_type=event_type,
            symbol=symbol,
            exchange_time=exchange_time.astimezone(timezone.utc),
            local_receive_time=local_receive_time.astimezone(timezone.utc),
            monotonic_ns=monotonic_ns,
            sequence=sequence,
            source=source,
            schema_version=schema_version,
            trace_id=trace,
            causation_id=causation_id,
            correlation_id=correlation_id or trace,
            payload_checksum=payload_checksum(payload),
            replay=replay,
            payload=dict(payload),
        )

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "symbol": self.symbol,
            "exchange_time": self.exchange_time.isoformat(),
            "local_receive_time": self.local_receive_time.isoformat(),
            "monotonic_ns": self.monotonic_ns,
            "sequence": self.sequence,
            "source": self.source,
            "schema_version": self.schema_version,
            "trace_id": self.trace_id,
            "causation_id": self.causation_id,
            "correlation_id": self.correlation_id,
            "payload_checksum": self.payload_checksum,
            "replay": self.replay,
            "payload": self.payload,
        }

    @classmethod
    def from_json_dict(cls, data: Mapping[str, Any]) -> "EventEnvelope":
        payload = dict(data["payload"])
        checksum = payload_checksum(payload)
        if checksum != data["payload_checksum"]:
            raise ValueError("payload checksum mismatch")
        return cls(
            event_id=str(data["event_id"]),
            event_type=str(data["event_type"]),
            symbol=str(data["symbol"]),
            exchange_time=datetime.fromisoformat(str(data["exchange_time"])).astimezone(timezone.utc),
            local_receive_time=datetime.fromisoformat(str(data["local_receive_time"])).astimezone(timezone.utc),
            monotonic_ns=int(data["monotonic_ns"]),
            sequence=None if data.get("sequence") is None else int(data["sequence"]),
            source=str(data["source"]),
            schema_version=int(data["schema_version"]),
            trace_id=str(data["trace_id"]),
            causation_id=None if data.get("causation_id") is None else str(data["causation_id"]),
            correlation_id=str(data["correlation_id"]),
            payload_checksum=str(data["payload_checksum"]),
            replay=bool(data["replay"]),
            payload=payload,
        )
