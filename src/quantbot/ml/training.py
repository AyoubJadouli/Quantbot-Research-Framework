from __future__ import annotations
from pathlib import Path
from quantbot.ml.baseline import train_baseline

def train(dataset: str | Path, out: str | Path, seed: int = 42):
    return train_baseline(dataset, out, seed)
