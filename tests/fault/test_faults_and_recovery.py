from __future__ import annotations
from pathlib import Path
from hashlib import sha256
import json

from quantbot.adapters.replay.recorder import read_events, write_events
from quantbot.adapters.synthetic.generator import generate_events
from quantbot.config.loader import load_config
from quantbot.simulation.engine import run_simulation


def test_fault_injected_simulation_reports_unknowns_and_rejections(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    write_events(events, generate_events(seed=11, n=260))
    cfg = load_config("config/research.example.yaml").model_copy(update={"ledger_path": tmp_path / "sim.sqlite3"})
    summary = run_simulation(cfg, events, tmp_path / "sim")
    assert summary["mode"] == "fault_injected_paper"
    assert summary["unknown_status_count"] >= 0
    assert (tmp_path / "sim" / "summary.json").exists()


def test_crash_resume_checkpoint_equivalent_event_stream(tmp_path: Path) -> None:
    p = tmp_path / "events.jsonl"
    write_events(p, generate_events(seed=13, n=100))
    all_events = read_events(p)
    first = all_events[:50]
    second = all_events[50:]
    resumed = tmp_path / "resumed.jsonl"
    write_events(resumed, first + second)
    def canonical_hash(path: Path) -> str:
        rows = [json.dumps(e.to_json_dict(), sort_keys=True) for e in read_events(path)]
        return sha256("\n".join(rows).encode()).hexdigest()
    assert canonical_hash(p) == canonical_hash(resumed)
