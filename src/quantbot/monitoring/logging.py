from __future__ import annotations
import json
import logging
from typing import Any

class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps({'level': record.levelname, 'message': record.getMessage(), 'logger': record.name}, sort_keys=True)

def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)

def redact(payload: dict[str, Any]) -> dict[str, Any]:
    return {k: ('REDACTED' if any(s in k.lower() for s in ['secret','token','key','password']) else v) for k, v in payload.items()}
