from __future__ import annotations
from typing import Protocol
class SupervisorPort(Protocol):
    def review(self, summary: str) -> dict[str, object]: ...
