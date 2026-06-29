from __future__ import annotations
from typing import Protocol
import pandas as pd
from quantbot.domain.signals import SignalProposal

class Strategy(Protocol):
    strategy_id: str
    def propose(self, row: pd.Series, has_position: bool) -> SignalProposal: ...
