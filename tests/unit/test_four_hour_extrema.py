from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from quantbot.research.four_hour_extrema import (
    PAIR_COUNT,
    PURGE_ROWS,
    SYMBOLS,
    MinuteBars,
    build_causal_features,
    build_extrema_targets,
    purged_train_mask,
)


def _bars(rows: int = 520) -> MinuteBars:
    timestamps = np.arange(rows, dtype=np.int64) * 60_000_000_000
    opens = np.full((rows, PAIR_COUNT), 100.0, dtype=np.float64)
    closes = np.full_like(opens, 100.0)
    highs = np.full_like(opens, 100.4)
    lows = np.full_like(opens, 99.6)
    return MinuteBars(
        timestamps_ns=timestamps,
        symbols=SYMBOLS,
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
    )


def _profitable_event_bars(*, equal_low_cancellation: bool = False) -> MinuteBars:
    bars = _bars()
    opens = bars.opens.copy()
    highs = bars.highs.copy()
    lows = bars.lows.copy()
    closes = bars.closes.copy()
    anchor = 239
    lows[anchor, 0] = 97.0
    opens[anchor, 0] = 97.5
    closes[anchor, 0] = 97.6
    highs[anchor, 0] = 98.0
    for index, price in zip((240, 241, 242), (97.6, 97.7, 97.8), strict=True):
        opens[index, 0] = price
        lows[index, 0] = 97.1
        closes[index, 0] = price + 0.05
        highs[index, 0] = price + 0.1
    if equal_low_cancellation:
        lows[241, 0] = 97.0
    peak = 300
    highs[peak, 0] = 103.0
    for index, price in zip((301, 302, 303), (102.0, 101.8, 101.5), strict=True):
        opens[index, 0] = price
        highs[index, 0] = max(102.5, price)
        lows[index, 0] = min(99.5, price)
        closes[index, 0] = price
    return replace(bars, opens=opens, highs=highs, lows=lows, closes=closes)


def test_four_hour_gate_is_strict_and_future_invariant() -> None:
    bars = _bars()
    exact = build_causal_features(bars)

    assert exact.valid[:239].sum() == 0
    assert exact.range4_bps[239, 0] == pytest.approx(80.0)
    assert not exact.range_gate[239, 0]

    changed_lows = bars.lows.copy()
    changed_lows[239, 0] = 99.59
    changed = build_causal_features(replace(bars, lows=changed_lows))
    assert changed.range4_bps[239, 0] > 80.0
    assert changed.range_gate[239, 0]
    assert changed.low_event[239, 0]

    mutated_highs = bars.highs.copy()
    mutated_highs[300:] *= 2.0
    mutated = build_causal_features(replace(bars, highs=mutated_highs))
    np.testing.assert_allclose(
        exact.range4_bps[:300], mutated.range4_bps[:300], equal_nan=True
    )
    np.testing.assert_array_equal(exact.low_event[:300], mutated.low_event[:300])


def test_latest_equal_low_resets_the_anchor_and_cancels_pending_entries() -> None:
    bars = _profitable_event_bars(equal_low_cancellation=True)
    features = build_causal_features(bars)
    targets = build_extrema_targets(bars, features)

    assert features.latest_low_index[240, 0] == 239
    assert features.latest_low_index[241, 0] == 241
    assert targets.entry_available[239, 0].tolist() == [True, True, False]


def test_three_by_three_targets_use_next_opens_latest_peak_and_per_fill_fees() -> None:
    bars = _profitable_event_bars()
    features = build_causal_features(bars)
    targets = build_extrema_targets(bars, features)
    anchor = 239

    assert targets.event_valid[anchor, 0]
    assert targets.entry_indices[anchor, 0].tolist() == [240, 241, 242]
    assert targets.peak_indices[anchor, 0] == 300
    assert targets.exit_indices[anchor, 0].tolist() == [301, 302, 303]
    expected = (
        bars.opens[301, 0] / bars.opens[240, 0] * (1.0 - 0.00105) ** 2 - 1.0
    ) * 10_000.0
    assert targets.net21_bps[anchor, 0, 0, 0] == pytest.approx(expected)
    assert targets.joint_acceptable[anchor, 0].all()
    assert targets.entry_acceptable[anchor, 0].tolist() == [True, True, True]
    assert targets.exit_acceptable[anchor, 0].tolist() == [True, True, True]
    assert not targets.no_opportunity[anchor, 0]


def test_incomplete_tail_is_masked_instead_of_no_opportunity() -> None:
    bars = _bars(300)
    lows = bars.lows.copy()
    lows[250, 0] = 97.0
    opens = bars.opens.copy()
    opens[250, 0] = 97.5
    closes = bars.closes.copy()
    closes[250, 0] = 97.5
    highs = bars.highs.copy()
    highs[250, 0] = 98.0
    changed = replace(bars, opens=opens, highs=highs, lows=lows, closes=closes)

    targets = build_extrema_targets(changed)

    assert targets.event_mask[250, 0]
    assert not targets.event_valid[250, 0]
    assert not targets.no_opportunity[250, 0]
    assert np.isnan(targets.net21_bps[250, 0]).all()


def test_purged_mask_requires_label_end_strictly_before_boundary() -> None:
    mask = purged_train_mask(1_000, 800, start_index=100, purge_rows=PURGE_ROWS)

    assert np.flatnonzero(mask)[0] == 100
    assert np.flatnonzero(mask)[-1] == 559
    assert 559 + 240 < 800
    assert not mask[560]
