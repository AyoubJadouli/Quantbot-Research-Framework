from __future__ import annotations
from dataclasses import dataclass
import pandas as pd

@dataclass(frozen=True)
class DataQualityReport:
    rows: int
    stale_count: int
    gap_count: int
    missing_count: int


def assess(frame: pd.DataFrame) -> DataQualityReport:
    return DataQualityReport(
        rows=int(len(frame)),
        stale_count=int(frame.get("stale_flag", pd.Series(dtype=bool)).sum()),
        gap_count=int(frame.get("gap_flag", pd.Series(dtype=bool)).sum()),
        missing_count=int(frame.isna().sum().sum()),
    )
