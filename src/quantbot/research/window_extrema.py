"""Hindsight extrema summaries for fixed OHLCV windows.

These helpers are descriptive research tools.  A window's extrema are known
only after the complete window has closed and must not be treated as causal
trade signals.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd

SUMMARY_COLUMNS = (
    "window_id",
    "window_start",
    "window_end",
    "bars",
    "minimum_row",
    "maximum_row",
    "minimum_time",
    "maximum_time",
    "minimum_price",
    "maximum_price",
    "minimum_offset_minutes",
    "maximum_offset_minutes",
    "signed_min_to_max_minutes",
    "extrema_separation_minutes",
    "extrema_order",
    "range_bps",
)


def summarize_extrema_windows(
    frame: pd.DataFrame,
    *,
    window_bars: int = 120,
    stride_bars: int | None = None,
) -> pd.DataFrame:
    """Locate the first lowest low and first highest high in complete windows.

    ``window_bars=120`` on a contiguous one-minute grid means exactly two hours
    of observations.  Offsets are measured from the first bar open, so their
    valid range is 0 through 119 minutes.
    """

    required = {"timestamp", "low", "high"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"missing extrema columns: {missing}")
    if window_bars < 2:
        raise ValueError("window_bars must be at least 2")
    stride = window_bars if stride_bars is None else stride_bars
    if stride <= 0:
        raise ValueError("stride_bars must be positive")

    ordered = frame.sort_values("timestamp").reset_index(drop=True)
    timestamps = pd.DatetimeIndex(pd.to_datetime(ordered["timestamp"], utc=True))
    if timestamps.has_duplicates:
        raise ValueError("timestamps must be unique")
    timestamp_values = timestamps.to_numpy(dtype="datetime64[ns]")
    if len(timestamps) > 1 and not np.all(
        np.diff(timestamp_values) == np.timedelta64(1, "m")
    ):
        raise ValueError("extrema windows require a contiguous one-minute grid")

    lows = pd.to_numeric(ordered["low"], errors="coerce").to_numpy(dtype=float)
    highs = pd.to_numeric(ordered["high"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(lows).all() or not np.isfinite(highs).all():
        raise ValueError("low/high values must be finite")
    if np.any(lows <= 0.0) or np.any(highs <= 0.0) or np.any(highs < lows):
        raise ValueError("OHLC extrema prices are invalid")

    rows: list[dict[str, object]] = []
    for window_id, start in enumerate(range(0, len(ordered) - window_bars + 1, stride)):
        stop = start + window_bars
        minimum_row = start + int(np.argmin(lows[start:stop]))
        maximum_row = start + int(np.argmax(highs[start:stop]))
        minimum_time = timestamps[minimum_row]
        maximum_time = timestamps[maximum_row]
        minimum_offset = int((minimum_time - timestamps[start]).total_seconds() / 60.0)
        maximum_offset = int((maximum_time - timestamps[start]).total_seconds() / 60.0)
        signed_distance = maximum_offset - minimum_offset
        order = "minimum_then_maximum" if signed_distance >= 0 else "maximum_then_minimum"
        rows.append(
            {
                "window_id": window_id,
                "window_start": timestamps[start],
                "window_end": timestamps[stop - 1],
                "bars": window_bars,
                "minimum_row": minimum_row,
                "maximum_row": maximum_row,
                "minimum_time": minimum_time,
                "maximum_time": maximum_time,
                "minimum_price": float(lows[minimum_row]),
                "maximum_price": float(highs[maximum_row]),
                "minimum_offset_minutes": minimum_offset,
                "maximum_offset_minutes": maximum_offset,
                "signed_min_to_max_minutes": signed_distance,
                "extrema_separation_minutes": abs(signed_distance),
                "extrema_order": order,
                "range_bps": (float(highs[maximum_row]) / float(lows[minimum_row]) - 1.0)
                * 10_000.0,
            }
        )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def select_extrema_window(summary: pd.DataFrame, window_id: int | None = None) -> pd.Series:
    """Select an explicit window or, by default, the largest high/low range."""

    if summary.empty:
        raise ValueError("no complete extrema windows are available")
    if window_id is None:
        return cast(pd.Series, summary.loc[summary["range_bps"].idxmax()])
    matches = summary.loc[summary["window_id"] == window_id]
    if len(matches) != 1:
        raise ValueError(f"window_id {window_id} is not available")
    return cast(pd.Series, matches.iloc[0])


__all__ = ["SUMMARY_COLUMNS", "select_extrema_window", "summarize_extrema_windows"]
