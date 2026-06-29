from __future__ import annotations
import math
from typing import Iterable

def sharpe(returns: Iterable[float]) -> float:
    vals = list(returns)
    if len(vals) < 2:
        return 0.0
    mean = sum(vals)/len(vals)
    var = sum((x-mean)**2 for x in vals)/(len(vals)-1)
    return 0.0 if var <= 0 else mean/math.sqrt(var)
