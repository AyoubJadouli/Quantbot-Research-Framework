from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantbot.research.window_extrema import (
    select_extrema_window,
    summarize_extrema_windows,
)


def _minute_frame(rows: int = 240) -> pd.DataFrame:
    close = np.full(rows, 100.0)
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=rows, freq="1min", tz="UTC"),
            "low": close - 1.0,
            "high": close + 1.0,
        }
    )


def test_two_complete_120_bar_windows_report_offsets_and_order() -> None:
    frame = _minute_frame()
    frame.loc[10, "low"] = 90.0
    frame.loc[100, "high"] = 115.0
    frame.loc[140, "high"] = 120.0
    frame.loc[230, "low"] = 80.0

    summary = summarize_extrema_windows(frame, window_bars=120)

    assert len(summary) == 2
    assert summary.loc[0, "minimum_offset_minutes"] == 10
    assert summary.loc[0, "maximum_offset_minutes"] == 100
    assert summary.loc[0, "signed_min_to_max_minutes"] == 90
    assert summary.loc[0, "extrema_order"] == "minimum_then_maximum"
    assert summary.loc[1, "minimum_offset_minutes"] == 110
    assert summary.loc[1, "maximum_offset_minutes"] == 20
    assert summary.loc[1, "extrema_separation_minutes"] == 90
    assert summary.loc[1, "extrema_order"] == "maximum_then_minimum"


def test_ties_use_first_occurrence_and_incomplete_tail_is_ignored() -> None:
    frame = _minute_frame(250)
    frame.loc[[5, 6], "low"] = 90.0
    frame.loc[[100, 101], "high"] = 110.0

    summary = summarize_extrema_windows(frame, window_bars=120)

    assert len(summary) == 2
    assert summary.loc[0, "minimum_row"] == 5
    assert summary.loc[0, "maximum_row"] == 100


def test_non_contiguous_grid_fails_closed() -> None:
    frame = _minute_frame(120).drop(index=20)
    with pytest.raises(ValueError, match="contiguous one-minute grid"):
        summarize_extrema_windows(frame)


def test_selection_defaults_to_largest_range_or_uses_id() -> None:
    frame = _minute_frame()
    frame.loc[10, "low"] = 90.0
    frame.loc[130, "low"] = 80.0
    summary = summarize_extrema_windows(frame)

    assert int(select_extrema_window(summary)["window_id"]) == 1
    assert int(select_extrema_window(summary, 0)["window_id"]) == 0
    with pytest.raises(ValueError, match="not available"):
        select_extrema_window(summary, 9)
