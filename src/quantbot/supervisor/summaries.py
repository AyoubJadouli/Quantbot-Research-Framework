from __future__ import annotations
import json
from typing import Any

SENSITIVE_KEYS = {'api_key','secret','token','password','email','name'}

def sanitized_summary(payload: dict[str, Any], max_chars: int = 2000) -> str:
    def clean(obj):
        if isinstance(obj, dict):
            return {k: ('REDACTED' if k.lower() in SENSITIVE_KEYS else clean(v)) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean(x) for x in obj[:20]]
        return obj
    text = json.dumps(clean(payload), sort_keys=True, default=str)
    return text[:max_chars]
