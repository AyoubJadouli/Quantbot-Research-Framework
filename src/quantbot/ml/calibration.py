from __future__ import annotations
import numpy as np

def expected_calibration_error(y_true, y_prob, bins: int = 10) -> float:
    y_true = np.asarray(y_true); y_prob = np.asarray(y_prob)
    edges = np.linspace(0, 1, bins + 1); ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.any():
            ece += float(mask.mean() * abs(y_true[mask].mean() - y_prob[mask].mean()))
    return ece
