from __future__ import annotations
from pathlib import Path
import json

from quantbot.adapters.sqlite.ledger import SQLiteLedger
from quantbot.adapters.synthetic.generator import generate_events, write_events
from quantbot.backtest.engine import run_backtest
from quantbot.config.loader import load_config
from quantbot.data.datasets import build_dataset
from quantbot.ml.baseline import load_model, train_baseline
from quantbot.reporting.reports import build_report
from quantbot.simulation.engine import run_simulation


def test_offline_vertical_slice(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl.gz"
    write_events(generate_events(seed=42, n=220), events)
    dataset = build_dataset(events, tmp_path / "dataset")
    artifacts = train_baseline(dataset["dataset_csv"], tmp_path / "model")
    cfg = load_config("config/research.example.yaml")
    cfg = cfg.model_copy(update={"ledger_path": tmp_path / "ledger.sqlite3"})
    rules = run_backtest(cfg, events, tmp_path / "backtest_rules")
    model = load_model(artifacts.model_path)
    ml = run_backtest(cfg, events, tmp_path / "backtest_ml", model=model, mode="ml")
    sim = run_simulation(cfg, events, tmp_path / "simulation")
    report = build_report(tmp_path / "backtest_rules", tmp_path / "report")
    assert rules.summary["fidelity_level"] == cfg.fidelity
    assert ml.summary["mode"] == "ml"
    assert Path(report["html"]).exists()
    assert Path(report["summary_json"]).exists()
    assert sim["fidelity_level"] == cfg.fidelity
    ledger = SQLiteLedger(tmp_path / "ledger.sqlite3")
    ledger.append_json("events", "e1", {"ok": True})
    ledger.append_json("events", "e1", {"ok": True})
    assert ledger.counts()["events"] == 1
    backup = tmp_path / "backup.sqlite3"
    ledger.backup(backup)
    assert backup.exists()
    assert json.loads((tmp_path / "backtest_rules" / "summary.json").read_text())["warning"]
