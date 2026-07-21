from __future__ import annotations

import pandas as pd

from scripts.refine_all4one_1m_selector import _select


def test_selector_keeps_one_candidate_per_day_and_can_avoid_repeat() -> None:
    base = pd.Timestamp("2026-03-01", tz="UTC")
    rows = []
    for day in range(3):
        for symbol, score in (("SOLUSDT", 0.90 - day * 0.01), ("ETHUSDT", 0.80), ("BTCUSDT", 0.70)):
            rows.append({"timestamp": base + pd.Timedelta(days=day, hours=12), "symbol": symbol, "probability": score, "dist_low_240_bps": 0.0})
    selected = _select(pd.DataFrame(rows), 0.5, "no_repeat", None, None)
    assert len(selected) == 3
    assert selected["timestamp"].dt.floor("D").nunique() == 3
    assert selected["symbol"].tolist() == ["SOLUSDT", "ETHUSDT", "SOLUSDT"]
