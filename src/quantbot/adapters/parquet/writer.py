from __future__ import annotations
from pathlib import Path
import pandas as pd

def write_optional_parquet(df: pd.DataFrame, path: str | Path) -> str:
    p = Path(path)
    try:
        df.to_parquet(p, index=False)
        return 'written'
    except Exception as exc:
        marker = p.with_suffix(p.suffix + '.NOT_WRITTEN')
        marker.write_text(f'NOT_RUN: {exc}', encoding='utf-8')
        return str(marker)
