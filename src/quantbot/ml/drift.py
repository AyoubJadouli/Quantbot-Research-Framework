from __future__ import annotations
import pandas as pd

def feature_drift(frame: pd.DataFrame, reference: dict[str, float], threshold: float = 5.0) -> dict[str, object]:
    diffs = {k: abs(float(frame[k].mean()) - v) for k, v in reference.items() if k in frame}
    return {"breached": any(v > threshold for v in diffs.values()), "diffs": diffs}
