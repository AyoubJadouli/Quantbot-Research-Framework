from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from quantbot.research.robust_regime_rotation import GuardedRotationSpec
from scripts.paper_regime_rotation_realtime import (
    RuntimeConfig,
    _config_hash,
    _new_state,
    make_live_decision,
    tick,
)


SYMBOLS = ("AAAUSDT", "BBBUSDT", "CCCUSDT")


def _cfg(tmp_path: Path) -> RuntimeConfig:
    return RuntimeConfig(
        rest_base="https://data-api.binance.vision",
        refresh_seconds=0.0,
        history_limit=1000,
        starting_cash_usdt=100.0,
        round_trip_cost_bps=31.0,
        state_path=tmp_path / "state.json",
        events_path=tmp_path / "events.jsonl",
        pause_file=tmp_path / "pause",
        late_rebalance_allow=True,
        late_rebalance_max_days=7,
        symbols=SYMBOLS,
        spec=GuardedRotationSpec(
            formation_days_values=(30, 60),
            top_k_values=(1,),
            market_threshold_bps_values=(0.0,),
            min_selected_formation_bps_values=(0.0,),
            calibration_windows=3,
            required_history_days=120,
            min_calibration_trades=1,
            selection_round_trip_cost_bps=20.0,
            max_drawdown_weight=0.1,
            bootstrap_samples=16,
        ),
    )


def _frames(*, end: str = "2021-08-10") -> dict[str, pd.DataFrame]:
    timestamps = pd.date_range("2020-01-01", end, freq="D", tz="UTC")
    days = np.arange(len(timestamps), dtype=np.float64)
    out: dict[str, pd.DataFrame] = {}
    for index, symbol in enumerate(SYMBOLS, start=1):
        drift = 0.0003 * index
        close = 100.0 * np.exp(days * drift)
        open_price = np.r_[close[0], close[:-1]]
        out[symbol] = pd.DataFrame(
            {
                "timestamp": timestamps,
                "open": open_price,
                "high": np.maximum(open_price, close) * 1.001,
                "low": np.minimum(open_price, close) * 0.999,
                "close": close,
                "quote_volume": 1_000_000.0 + index,
            }
        )
    return out


def test_live_decision_ignores_future_rows_after_signal_day(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    now = pd.Timestamp("2021-08-06T12:00:00Z")
    baseline = make_live_decision(_frames(), cfg, now=now)

    mutated = _frames()
    for symbol, frame in mutated.items():
        mask = frame["timestamp"] >= pd.Timestamp("2021-08-01T00:00:00Z")
        mutated[symbol] = frame.assign(close=frame["close"].where(~mask, frame["close"] * 99.0))
    changed = make_live_decision(mutated, cfg, now=now)

    assert baseline.max_input_time == pd.Timestamp("2021-07-31T00:00:00Z")
    assert baseline.signal_time < baseline.execution_time
    assert baseline.calibration_last_known_time < baseline.execution_time
    assert baseline.target_weights == changed.target_weights
    assert baseline.chosen_formation_days == changed.chosen_formation_days


def test_tick_after_resume_does_not_duplicate_monthly_rebalance(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    state = _new_state(cfg, config_hash=_config_hash(cfg))
    now = pd.Timestamp("2021-08-06T12:00:00Z")
    closed = _frames()
    observed = _frames()

    first = tick(cfg=cfg, state=state, closed_frames=closed, observed_frames=observed, now=now, paused=False)
    second = tick(cfg=cfg, state=state, closed_frames=closed, observed_frames=observed, now=now, paused=False)

    assert first["event_type"] == "paper_monthly_rebalance"
    assert second["event_type"] == "paper_tick_noop"
    assert state.processed_months == ["2021-08"]
    assert state.rebalance_count == 1


def test_pause_file_mode_suppresses_new_rebalance(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    state = _new_state(cfg, config_hash=_config_hash(cfg))
    event = tick(
        cfg=cfg,
        state=state,
        closed_frames=_frames(),
        observed_frames=_frames(),
        now=pd.Timestamp("2021-08-06T12:00:00Z"),
        paused=True,
    )

    assert event["event_type"] == "paper_tick_paused"
    assert state.processed_months == []
    assert state.holdings == {}
    assert "paused" in state.status
