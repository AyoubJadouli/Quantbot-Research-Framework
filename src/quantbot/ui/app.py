from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from quantbot.config.loader import load_config
from quantbot.config.schema import AppConfig
from quantbot.ui.routes import build_router


def create_app(config: AppConfig | None = None) -> FastAPI:
    cfg = config or load_config("config/base.example.yaml")
    app = FastAPI(title="Quantbot P0 Local Dashboard")
    static_dir = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")
    app.include_router(build_router(cfg))
    return app
