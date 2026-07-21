from __future__ import annotations

import numpy as np

from quantbot.ml.aegis_flow import _chronological_split
from quantbot.ml.aegis_flow_dataset import _depth_features


def test_depth_feature_builder_uses_valid_top_and_depth_levels() -> None:
    record = {
        "received_at_ns": 123,
        "symbol": "BTCUSDT",
        "bids": [["100.00", "2"], ["99.99", "3"]],
        "asks": [["100.02", "1"], ["100.03", "4"]],
    }

    features = _depth_features(record)

    assert features is not None
    assert features["best_bid"] == 100.0
    assert features["best_ask"] == 100.02
    assert features["imbalance_1"] > 0
    assert features["imbalance_20"] == 0


def test_chronological_split_has_five_hour_purge_before_later_folds() -> None:
    hour_ns = 60 * 60 * 1_000_000_000
    times = np.arange(100, dtype=np.int64) * hour_ns

    train, validation, test = _chronological_split(times)

    assert len(train) and len(validation) and len(test)
    assert times[train].max() + 5 * hour_ns < times[validation].min()
    assert times[validation].max() + 5 * hour_ns < times[test].min()
