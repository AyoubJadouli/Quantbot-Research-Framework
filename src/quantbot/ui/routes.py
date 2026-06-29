from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Body, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates

from quantbot.adapters.sqlite.ledger import SQLiteLedger, TABLES
from quantbot.config.schema import AppConfig
from quantbot.monitoring.metrics import prometheus_text
from quantbot.portfolio.valuation import load_and_value_portfolio
from quantbot.ui.research_dashboard import (
    live_test_status_payload,
    model_summary_payload,
    run_rotation_backtest_payload,
    start_live_test,
    stop_live_test,
    training_data_payload,
    validation_predictions_payload,
)
from quantbot.ui.view_model import (
    ARTIFACTS,
    artifact_statuses,
    dashboard_context,
    health_payload,
    read_json,
    universe_candidates,
)

TEMPLATES = Jinja2Templates(directory=Path(__file__).parent / "templates")


def build_router(config: AppConfig) -> APIRouter:
    router = APIRouter()

    @router.get("/", response_class=HTMLResponse)
    def dashboard(request: Request) -> HTMLResponse:
        context = dashboard_context(config)
        return TEMPLATES.TemplateResponse(request, "dashboard.html", context)

    def _live_response() -> dict[str, bool]:
        return {"live": True}

    @router.get("/health/liveness")
    def liveness() -> dict[str, bool]:
        return _live_response()

    @router.get("/health/live")
    def live_alias() -> dict[str, bool]:
        return _live_response()

    def _ready_response() -> dict[str, object]:
        payload = health_payload(config)
        return {
            "ready": payload["ready"],
            "artifact_ready": payload["artifact_ready"],
            "mode": payload["mode"],
            "fidelity": payload["fidelity"],
            "missing_required_artifacts": payload["missing_required_artifacts"],
        }

    @router.get("/health/readiness")
    def readiness() -> dict[str, object]:
        return _ready_response()

    @router.get("/health/ready")
    def ready_alias() -> dict[str, object]:
        return _ready_response()

    @router.get("/metrics")
    def metrics() -> Response:
        return Response(prometheus_text(), media_type="text/plain")

    @router.get("/api/status")
    def status() -> dict[str, object]:
        return health_payload(config)

    @router.get("/api/dashboard")
    def dashboard_api() -> dict[str, object]:
        return dashboard_context(config)

    @router.get("/api/artifacts")
    def artifacts_api() -> dict[str, object]:
        return {"artifacts": [artifact.__dict__ for artifact in artifact_statuses()]}

    @router.get("/api/results/{name}")
    def result_summary(name: str) -> dict[str, object]:
        key = f"{name}_summary"
        path = ARTIFACTS.get(key)
        if path is None:
            raise HTTPException(status_code=404, detail="unknown result summary")
        return {"name": name, "path": str(path), "summary": read_json(path, {})}

    @router.get("/api/universe/candidates")
    def universe_candidates_api(limit: int = 25) -> dict[str, object]:
        return {
            "note": "Research shortlist only; not a fatwa or approval.",
            "candidates": universe_candidates(limit=limit),
        }

    @router.get("/api/research/model-summary")
    def research_model_summary() -> dict[str, object]:
        return model_summary_payload()

    @router.get("/api/research/training-data")
    def research_training_data(symbol: str = "BTCUSDT", max_points: int = 900) -> dict[str, object]:
        return training_data_payload(symbol=symbol, max_points=max(50, min(max_points, 2000)))

    @router.get("/api/research/validation-predictions")
    def research_validation_predictions(max_points: int = 700) -> dict[str, object]:
        return validation_predictions_payload(max_points=max(50, min(max_points, 2000)))

    def _research_backtest_payload(payload: dict[str, object]) -> dict[str, object]:
        try:
            return run_rotation_backtest_payload(
                start=str(payload.get("start", "2025-06-01T00:00:00Z")),
                end=str(payload.get("end", "2026-06-23T07:45:00Z")),
                formation_days=float(payload.get("formation_days", 60.0)),
                roundtrip_fee_bps=float(payload.get("roundtrip_fee_bps", 20.0)),
                starting_cash_usdt=float(payload.get("starting_cash_usdt", 100.0)),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/research/backtest")
    def research_backtest_summary(
        start: str = "2025-06-01T00:00:00Z",
        end: str = "2026-06-23T07:45:00Z",
        formation_days: float = 60.0,
        roundtrip_fee_bps: float = 20.0,
        starting_cash_usdt: float = 100.0,
    ) -> dict[str, object]:
        return _research_backtest_payload(
            {
                "start": start,
                "end": end,
                "formation_days": formation_days,
                "roundtrip_fee_bps": roundtrip_fee_bps,
                "starting_cash_usdt": starting_cash_usdt,
            }
        )

    @router.post("/api/research/backtest")
    def research_backtest(body: dict[str, object] | None = Body(default=None)) -> dict[str, object]:
        return _research_backtest_payload(body or {})

    @router.get("/api/live-test/status")
    def live_test_status() -> dict[str, object]:
        return live_test_status_payload()

    @router.post("/api/live-test/start")
    def live_test_start() -> dict[str, object]:
        return start_live_test()

    @router.post("/api/live-test/stop")
    def live_test_stop() -> dict[str, object]:
        return stop_live_test()

    @router.get("/api/portfolio")
    def portfolio_api(live_fx: bool = True) -> dict[str, object]:
        return load_and_value_portfolio(use_live_fx=live_fx).to_dict()

    @router.get("/api/ledger")
    def ledger_api() -> dict[str, object]:
        ledger = SQLiteLedger(config.ledger_path)
        return {"path": str(config.ledger_path), "counts": ledger.counts(), "tables": TABLES}

    @router.get("/api/ledger/{table}")
    def ledger_records(table: str, limit: int = 25) -> dict[str, object]:
        if table not in TABLES:
            raise HTTPException(status_code=404, detail="unknown ledger table")
        ledger = SQLiteLedger(config.ledger_path)
        return {"table": table, "records": ledger.latest(table, limit=limit)}

    @router.post("/api/panic")
    def panic(
        body: dict[str, str] | None = Body(default=None),
        x_quantbot_token: str | None = Header(default=None),
    ) -> dict[str, object]:
        supplied = x_quantbot_token or ((body or {}).get("token"))
        if supplied != config.panic_token:
            raise HTTPException(status_code=403, detail="invalid local panic token")
        ledger = SQLiteLedger(config.ledger_path)
        ledger.append_json(
            "kill_switch_events",
            "manual-panic",
            {"action": "PANIC", "idempotent": True},
        )
        return {"status": "HALTING", "idempotent": True}

    @router.post("/panic", response_class=HTMLResponse)
    def panic_form(token: str = Body(default="", embed=True)) -> HTMLResponse:
        if token != config.panic_token:
            raise HTTPException(status_code=403, detail="invalid local panic token")
        payload = panic({"token": token})
        return HTMLResponse(
            "<html><body><h1>Manual Panic Accepted</h1>"
            f"<pre>{json.dumps(payload, indent=2)}</pre>"
            '<p><a href="/">Return to dashboard</a></p></body></html>'
        )

    return router
