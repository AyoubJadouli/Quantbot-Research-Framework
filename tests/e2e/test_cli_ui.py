from __future__ import annotations
from pathlib import Path

from typer.testing import CliRunner
from fastapi.testclient import TestClient

from quantbot.cli.main import app
from quantbot.config.loader import load_config
from quantbot.ui.app import create_app


def test_cli_help_health_and_synthetic(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "quantbot" in result.output.lower()
    health = runner.invoke(app, ["system", "health", "--config", "config/base.example.yaml"])
    assert health.exit_code == 0
    artifacts = runner.invoke(app, ["system", "artifacts"])
    assert artifacts.exit_code == 0
    assert "backtest_summary" in artifacts.output
    candidates = runner.invoke(app, ["research", "candidates", "--limit", "3"])
    assert candidates.exit_code == 0
    assert "Research shortlist only" in candidates.output
    portfolio = runner.invoke(app, ["portfolio", "value", "--fallback-fx"])
    assert portfolio.exit_code == 0
    assert "total_mad" in portfolio.output
    out = tmp_path / "events.jsonl.gz"
    gen = runner.invoke(app, ["data", "generate-synthetic", "--out", str(out), "--n", "20"])
    assert gen.exit_code == 0
    assert out.exists()
    validate = runner.invoke(app, ["data", "validate", "--events", str(out)])
    assert validate.exit_code == 0


def test_ui_smoke_and_panic_audit(tmp_path: Path) -> None:
    cfg = load_config("config/base.example.yaml").model_copy(update={"ledger_path": tmp_path / "ui.sqlite3", "panic_token": "token"})
    client = TestClient(create_app(cfg))
    dashboard = client.get("/")
    assert dashboard.status_code == 200
    assert "Quantbot" in dashboard.text
    assert 'class="side-nav"' in dashboard.text
    assert 'data-view="model"' in dashboard.text
    assert 'data-view="backtest"' in dashboard.text
    assert 'data-view="archive"' in dashboard.text
    assert 'backtestRunMeta' in dashboard.text
    assert client.get("/health/live").json()["live"] is True
    assert client.get("/health/ready").json()["ready"] is True
    status = client.get("/api/status").json()
    assert status["live"] is True
    assert "ledger_counts" in status
    artifacts = client.get("/api/artifacts").json()
    assert "artifacts" in artifacts
    candidates = client.get("/api/universe/candidates?limit=2").json()
    assert "not a fatwa" in candidates["note"]
    portfolio = client.get("/api/portfolio?live_fx=false").json()
    assert portfolio["local_currency"] == "MAD"
    assert "total_local" in portfolio
    model = client.get("/api/research/model-summary").json()
    assert model["note"].startswith("Research-only")
    training = client.get("/api/research/training-data?symbol=BTCUSDT&max_points=60").json()
    assert training["symbol"] == "BTCUSDT"
    assert training["candles"]
    predictions = client.get("/api/research/validation-predictions?max_points=60").json()
    assert "points" in predictions
    default_backtest = client.get("/api/research/backtest")
    assert default_backtest.status_code == 200
    assert default_backtest.json()["status"] == "research_only_backtest"
    backtest = client.post(
        "/api/research/backtest",
        json={
            "start": "2026-01-01T00:00:00Z",
            "end": "2026-06-23T23:59:59Z",
            "formation_days": 60,
            "roundtrip_fee_bps": 20,
            "starting_cash_usdt": 100,
        },
    )
    assert backtest.status_code == 200
    assert backtest.json()["status"] == "research_only_backtest"
    changed_backtest = client.post(
        "/api/research/backtest",
        json={
            "start": "2026-01-01T00:00:00Z",
            "end": "2026-06-23T23:59:59Z",
            "formation_days": 15,
            "roundtrip_fee_bps": 20,
            "starting_cash_usdt": 100,
        },
    )
    assert changed_backtest.status_code == 200
    assert changed_backtest.json()["config"]["formation_days"] == 15.0
    assert changed_backtest.json()["summary"] != backtest.json()["summary"]
    live_status = client.get("/api/live-test/status").json()
    assert live_status["safety"]["paper_only"] is True
    forbidden = client.post("/api/panic", json={"token": "bad"})
    assert forbidden.status_code == 403
    ok = client.post("/api/panic", json={"token": "token"})
    assert ok.status_code == 200
    assert ok.json()["status"] == "HALTING"
