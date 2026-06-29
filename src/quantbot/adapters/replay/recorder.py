from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import gzip
import json
import time
from typing import Iterable, Iterator

from quantbot.domain.events import EventEnvelope


@dataclass(frozen=True)
class ReplayReport:
    event_count: int
    duplicate_event_ids: int
    sequence_gaps: int
    first_sequence: int | None
    last_sequence: int | None


def _open_text(path: Path, mode: str):
    return gzip.open(path, mode + "t", encoding="utf-8") if str(path).endswith(".gz") else path.open(mode, encoding="utf-8")


def read_events(path: str | Path, validate: bool = True) -> list[EventEnvelope]:
    p = Path(path)
    events: list[EventEnvelope] = []
    with _open_text(p, "r") as fh:
        for line in fh:
            if not line.strip():
                continue
            event = EventEnvelope.from_json_dict(json.loads(line))
            if validate and event.payload_checksum != EventEnvelope.from_json_dict(event.to_json_dict()).payload_checksum:
                raise ValueError("checksum validation failed")
            events.append(event)
    return sorted(events, key=lambda e: (e.exchange_time, e.sequence if e.sequence is not None else -1, e.event_id))


def write_events(path: str | Path, events: Iterable[EventEnvelope]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with _open_text(p, "w") as fh:
        for event in events:
            fh.write(json.dumps(event.to_json_dict(), sort_keys=True) + "\n")
    return p


def validate_replay(path: str | Path) -> ReplayReport:
    events = read_events(path)
    seen: set[str] = set()
    dup = 0
    gaps = 0
    last: int | None = None
    first: int | None = None
    for event in events:
        if event.event_id in seen:
            dup += 1
        seen.add(event.event_id)
        if event.sequence is not None:
            if first is None:
                first = event.sequence
            if last is not None and event.sequence > last + 1:
                gaps += 1
            last = event.sequence
    return ReplayReport(len(events), dup, gaps, first, last)


class Replayer:
    def __init__(self, path: str | Path, speed: float = 0.0, start: int = 0, end: int | None = None) -> None:
        self.path = Path(path)
        self.speed = speed
        self.start = start
        self.end = end
        self.checkpoint_index = start

    def events(self) -> Iterator[EventEnvelope]:
        selected = read_events(self.path)[self.start:self.end]
        for index, event in enumerate(selected, start=self.start):
            self.checkpoint_index = index
            if self.speed > 0:
                time.sleep(1.0 / self.speed)
            yield EventEnvelope.create(
                event_type=event.event_type,
                symbol=event.symbol,
                exchange_time=event.exchange_time,
                local_receive_time=event.local_receive_time,
                monotonic_ns=event.monotonic_ns,
                sequence=event.sequence,
                source=event.source,
                payload=event.payload,
                replay=True,
                trace_id=event.trace_id,
                causation_id=event.causation_id,
                correlation_id=event.correlation_id,
                event_id=f"{event.event_id}-replay",
            )
