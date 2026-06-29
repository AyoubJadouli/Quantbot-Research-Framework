from __future__ import annotations
from typing import Protocol
import pandas as pd

class ModelPort(Protocol):
    def predict_proba(self, frame: pd.DataFrame) -> list[float]: ...
