from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Split:
    train_idx: np.ndarray
    test_idx: np.ndarray


def chronological_holdout(n: int, train_fraction: float = 0.7) -> Split:
    cut = int(n * train_fraction)
    return Split(np.arange(0, cut), np.arange(cut, n))


def purged_embargo_split(n: int, test_start: int, test_end: int, horizon: int, embargo: int) -> Split:
    train_mask = np.ones(n, dtype=bool)
    purge_start = max(0, test_start - horizon)
    purge_end = min(n, test_end + embargo)
    train_mask[purge_start:purge_end] = False
    test_idx = np.arange(test_start, test_end)
    return Split(np.where(train_mask)[0], test_idx)


def walk_forward_splits(n: int, train_size: int, test_size: int, step: int, horizon: int = 0, embargo: int = 0) -> list[Split]:
    out: list[Split] = []
    start = train_size
    while start + test_size <= n:
        split = purged_embargo_split(n, start, start + test_size, horizon, embargo)
        split = Split(split.train_idx[split.train_idx < start], split.test_idx)
        out.append(split)
        start += step
    return out
