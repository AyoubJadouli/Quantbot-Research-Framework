from __future__ import annotations
from typing import Protocol, Iterable
from quantbot.domain.events import EventEnvelope

class MarketDataPort(Protocol):
    def events(self) -> Iterable[EventEnvelope]: ...
