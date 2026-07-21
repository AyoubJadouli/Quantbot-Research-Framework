from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantbot.data.public_archive import PublicArchiveLoadResult
from quantbot.ml.four_hour_extrema_lstm import FourHourExtremaPredictions
from quantbot.ml.overwiner import OverWinerArrayStore
from quantbot.research.four_hour_extrema import (
    ONE_MINUTE_NS,
    MinuteBars,
    build_extrema_targets,
)
from scripts.run_four_hour_extrema_lstm import (
    EXPECTED_CAMPAIGN_ID,
    EXPECTED_SYMBOLS,
    _aligned_prices,
    _boundary_timestamp_iso,
    _feature_slice,
    _fold_specs,
    _load_config,
    _offline_not_found,
    _paper_predictions,
    _select_fold_event_groups,
    _validate_config,
)

CONFIG = Path("config/four-hour-extrema-lstm.research.yaml")


def test_frozen_config_is_valid_and_fails_closed_on_range_mutation() -> None:
    config = _load_config(CONFIG)

    _validate_config(config)
    assert config["campaign_id"] == EXPECTED_CAMPAIGN_ID
    assert config["safety"]["operational_action"] == "NO_TRADE"
    assert config["safety"]["trade_authorized"] is False

    changed = deepcopy(config)
    changed["labels"]["range_threshold_bps"] = 79.0
    with pytest.raises(ValueError, match="range_threshold_bps"):
        _validate_config(changed)

    changed_clip = deepcopy(config)
    changed_clip["training"]["target_clip_bps"] = 400.0
    with pytest.raises(ValueError, match="target_clip_bps"):
        _validate_config(changed_clip)


def test_offline_loader_response_never_authorizes_network_fallback() -> None:
    response = _offline_not_found("https://example.invalid")

    assert response.status_code == 404
    assert response.headers == {}
    assert response.raise_for_status() is None


def test_aligned_prices_preserve_frozen_pair_order_and_reject_gaps() -> None:
    timestamps = pd.date_range("2026-01-01", periods=3, freq="1min", tz="UTC")
    loads: dict[str, PublicArchiveLoadResult] = {}
    for pair, symbol in enumerate(EXPECTED_SYMBOLS):
        base = 100.0 + pair
        frame = pd.DataFrame(
            {
                "timestamp": timestamps,
                "symbol": symbol,
                "open": [base, base + 1.0, base + 2.0],
                "high": [base + 1.0, base + 2.0, base + 3.0],
                "low": [base - 1.0, base, base + 1.0],
                "close": [base + 0.5, base + 1.5, base + 2.5],
            }
        )
        loads[symbol] = PublicArchiveLoadResult(frame, (), ())

    prices = _aligned_prices(
        loads,
        symbols=EXPECTED_SYMBOLS,
        timestamps_ns=timestamps.as_unit("ns").asi8,
    )

    assert prices["open"].shape == (3, 10)
    assert prices["open"][0].tolist() == pytest.approx(
        [100.0 + pair for pair in range(10)]
    )

    broken = dict(loads)
    broken_frame = broken[EXPECTED_SYMBOLS[0]].candles.drop(index=1)
    broken[EXPECTED_SYMBOLS[0]] = PublicArchiveLoadResult(broken_frame, (), ())
    with pytest.raises(ValueError, match="gaps or invalid"):
        _aligned_prices(
            broken,
            symbols=EXPECTED_SYMBOLS,
            timestamps_ns=timestamps.as_unit("ns").asi8,
        )


def test_feature_slice_requires_an_exact_one_minute_grid() -> None:
    timestamps = pd.date_range("2026-01-01", periods=4, freq="1min", tz="UTC")
    store = OverWinerArrayStore(
        root=Path("unused"),
        features=np.zeros((4, 10, 44), dtype=np.float32),
        timestamps=timestamps.as_unit("ns").asi8,
        availability=np.ones((4, 10), dtype=bool),
        targets={},
        symbols=EXPECTED_SYMBOLS,
        feature_names=tuple(f"feature_{index}" for index in range(44)),
    )

    selected, values = _feature_slice(
        store,
        start=timestamps[1],
        end=timestamps[3],
    )

    assert selected == slice(1, 3)
    np.testing.assert_array_equal(values, timestamps[1:3].as_unit("ns").asi8)

    bad_store = OverWinerArrayStore(
        root=store.root,
        features=store.features,
        timestamps=np.array(
            [timestamps[0].value, timestamps[1].value, timestamps[3].value, timestamps[3].value],
            dtype=np.int64,
        ),
        availability=store.availability,
        targets={},
        symbols=store.symbols,
        feature_names=store.feature_names,
    )
    with pytest.raises(ValueError, match="contiguous"):
        _feature_slice(bad_store, start=timestamps[0], end=timestamps[3])


def test_fold_boundaries_allow_final_exclusive_end_and_preserve_four_hour_embargo() -> None:
    config = _load_config(CONFIG)
    start = pd.Timestamp(config["data"]["load_start"])
    end = pd.Timestamp(config["data"]["load_end_exclusive"])
    timestamps = pd.date_range(start, end, freq="1min", inclusive="left").as_unit("ns").asi8

    folds = _fold_specs(config, timestamps)

    assert folds[-1].score_stop_index == len(timestamps)
    assert folds[-1].score_anchor_stop_index + 240 == len(timestamps)
    assert _boundary_timestamp_iso(timestamps, len(timestamps)) == end.isoformat()


def test_sparse_prediction_adapter_preserves_q10_and_suppresses_other_rows() -> None:
    entry = np.full((2, 10), 0.6, dtype=np.float32)
    exit_probability = np.full((2, 10), 0.7, dtype=np.float32)
    quantiles = np.zeros((2, 10, 3), dtype=np.float32)
    quantiles[..., 0] = np.asarray((11.0, 22.0), dtype=np.float32)[:, None]
    predictions = FourHourExtremaPredictions(
        end_indices=np.asarray((3, 7), dtype=np.int64),
        entry_probability=entry,
        exit_probability=exit_probability,
        net_quantiles_bps=quantiles,
    )

    dense = _paper_predictions(10, predictions)

    assert dense.entry_probability[3, 0] == pytest.approx(0.6)
    assert dense.q10_net_bps[7, 0] == pytest.approx(22.0)
    assert np.count_nonzero(dense.entry_probability[:3]) == 0
    assert np.count_nonzero(dense.q10_net_bps[4:7]) == 0


def test_fold_group_selection_cannot_include_future_events() -> None:
    rows = 700
    prices = np.full((rows, 10), 100.0, dtype=np.float64)
    bars = MinuteBars(
        timestamps_ns=np.arange(rows, dtype=np.int64) * ONE_MINUTE_NS,
        symbols=EXPECTED_SYMBOLS,
        opens=prices,
        highs=np.full_like(prices, 102.0),
        lows=np.full_like(prices, 100.0),
        closes=prices,
    )
    targets = build_extrema_targets(bars)
    candidate = np.zeros_like(targets.event_valid)
    candidate[239, 0] = True
    candidate[240, 1] = True

    selected = _select_fold_event_groups(
        targets,
        candidate,
        maximum_rows=8,
        seed=20260704,
    )

    assert selected.selected_groups == ((239, 0), (240, 1))
    assert selected.selected_supervision_rows == 6
    assert len(selected.end_indices) == 6
    assert not selected.event_mask[500:].any()
