from __future__ import annotations

import numpy as np
import pandas as pd


def triple_barrier_labels(df: pd.DataFrame, horizon: int = 12, take_profit_bps: float = 25.0, stop_loss_bps: float = 20.0, friction_bps: float = 30.0) -> pd.DataFrame:
    out = df.copy()
    labels: list[int] = []
    net_returns: list[float] = []
    closes = out["close"].to_numpy(dtype=float)
    for i, close in enumerate(closes):
        end = min(len(closes), i + horizon + 1)
        future = closes[i + 1:end]
        if len(future) == 0:
            labels.append(0); net_returns.append(0.0); continue
        rets_bps = (future / close - 1.0) * 10000.0
        hit_tp = np.where(rets_bps >= take_profit_bps)[0]
        hit_sl = np.where(rets_bps <= -stop_loss_bps)[0]
        if hit_tp.size and (not hit_sl.size or hit_tp[0] <= hit_sl[0]):
            label = 1
            gross = float(rets_bps[hit_tp[0]])
        elif hit_sl.size:
            label = -1
            gross = float(rets_bps[hit_sl[0]])
        else:
            gross = float(rets_bps[-1])
            label = 1 if gross > friction_bps else (-1 if gross < -stop_loss_bps else 0)
        labels.append(label)
        net_returns.append(gross - friction_bps)
    out["triple_barrier_label"] = labels
    out["net_return_label_bps"] = net_returns
    out["meta_label"] = ((out["triple_barrier_label"] == 1) & (out["net_return_label_bps"] > 0)).astype(int)
    out["label_horizon"] = horizon
    return out
