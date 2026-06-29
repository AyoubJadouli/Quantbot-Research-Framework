from __future__ import annotations
from decimal import Decimal
from pathlib import Path
from hashlib import sha256

from quantbot.adapters.replay.recorder import Replayer, read_events, validate_replay
from quantbot.adapters.synthetic.generator import generate_events, write_events
from quantbot.data.orderbook import LocalOrderBook


def test_orderbook_gap_invalidates_book() -> None:
    book = LocalOrderBook()
    book.apply_snapshot(100, [(Decimal("10"), Decimal("1"))], [(Decimal("11"), Decimal("2"))])
    assert book.valid
    ok = book.apply_diff(102, 103, [], [])
    assert not ok
    assert not book.valid
    assert book.gap_count == 1


def test_synthetic_same_seed_identical_hash(tmp_path: Path) -> None:
    p1 = tmp_path / "a.jsonl"
    p2 = tmp_path / "b.jsonl"
    write_events(generate_events(seed=7, n=25), p1)
    write_events(generate_events(seed=7, n=25), p2)
    assert sha256(p1.read_bytes()).hexdigest() == sha256(p2.read_bytes()).hexdigest()


def test_replay_validation_reports_duplicates_and_gaps(tmp_path: Path) -> None:
    p = tmp_path / "events.jsonl"
    write_events(generate_events(seed=42, n=300), p)
    report = validate_replay(p)
    assert report.event_count > 0
    assert report.duplicate_event_ids >= 1
    assert report.sequence_gaps >= 1
    replayed = list(Replayer(p, start=0, end=3).events())
    assert replayed[0].replay is True
    assert replayed[0].event_id.endswith("-replay")
    assert len(read_events(p)) == report.event_count
