from __future__ import annotations
import math
import statistics
from typing import Iterable


def probability_backtest_overfitting(in_sample_scores: Iterable[float], out_sample_scores: Iterable[float]) -> float:
    pairs = list(zip(in_sample_scores, out_sample_scores))
    if not pairs:
        return 1.0
    overfit = sum(1 for ins, outs in pairs if ins > 0 and outs <= 0)
    return overfit / len(pairs)


def deflated_sharpe_ratio(sharpe: float, trials: int, skew: float = 0.0, kurtosis: float = 3.0, sample_length: int = 100) -> float:
    if sample_length <= 1:
        return 0.0
    expected_max_noise = math.sqrt(max(1e-12, 1 / (sample_length - 1))) * math.sqrt(2 * math.log(max(trials, 2)))
    denom = math.sqrt(max(1e-12, (1 - skew * expected_max_noise + ((kurtosis - 1) / 4) * expected_max_noise**2) / (sample_length - 1)))
    z = (sharpe - expected_max_noise) / denom
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def bootstrap_ci(values: Iterable[float], alpha: float = 0.05) -> tuple[float, float]:
    vals = list(values)
    if not vals:
        return 0.0, 0.0
    vals = sorted(vals)
    lo = vals[int(len(vals) * alpha / 2)]
    hi = vals[min(len(vals) - 1, int(len(vals) * (1 - alpha / 2)))]
    return float(lo), float(hi)
