from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class Health:
    live: bool = True
    ready: bool = True
    reason: str = 'ok'
