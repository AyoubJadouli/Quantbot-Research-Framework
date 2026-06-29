from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from quantbot.config.schema import AppConfig


def _load_dotenv(path: str | Path = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _apply_env(data: dict[str, Any]) -> dict[str, Any]:
    token = os.getenv("QUANTBOT_PANIC_TOKEN")
    if token:
        data["panic_token"] = token
    provider = os.getenv("QUANTBOT_LLM_PROVIDER")
    if provider:
        data.setdefault("supervisor", {})["provider"] = provider
    oca_config = os.getenv("QUANTBOT_OCA_CONFIG")
    if oca_config:
        data.setdefault("supervisor", {})["oca_config_path"] = oca_config
    oca_token = os.getenv("QUANTBOT_OCA_TOKEN")
    if oca_token:
        data.setdefault("supervisor", {})["oca_token_path"] = oca_token
    return data


def load_config(path: str | Path) -> AppConfig:
    _load_dotenv()
    p = Path(path)
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("config root must be a mapping")
    return AppConfig.model_validate(_apply_env(data))
