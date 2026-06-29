from __future__ import annotations
from pathlib import Path
import json

def register_model(registry_path: str | Path, metadata: dict[str, object]) -> Path:
    p = Path(registry_path); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(metadata, indent=2, sort_keys=True, default=str), encoding='utf-8')
    return p
