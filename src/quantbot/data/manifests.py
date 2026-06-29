from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import json
from typing import Any

def write_manifest(path: str | Path, payload: dict[str, Any]) -> Path:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    payload["manifest_hash"] = sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
    p.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return p
