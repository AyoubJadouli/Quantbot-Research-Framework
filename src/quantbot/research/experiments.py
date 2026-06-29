from __future__ import annotations
from pathlib import Path
import json
from datetime import datetime, timezone

def log_experiment(path: str | Path, payload: dict[str, object]) -> None:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"logged_at": datetime.now(timezone.utc).isoformat(), **payload}
    with p.open('a', encoding='utf-8') as fh:
        fh.write(json.dumps(payload, sort_keys=True, default=str) + '\n')
