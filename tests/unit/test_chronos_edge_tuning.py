from __future__ import annotations

import pandas as pd

from scripts.tune_chronos_edge_40 import (
    apply_output_profile,
    feature_variants,
    refine_threshold,
)


def test_feature_variants_are_causal_subsets() -> None:
    variants = feature_variants(["symbol_BTCUSDT"])
    assert set(variants) == {"all", "no_calendar", "short_term", "risk_regime"}
    assert "hour_sin" in variants["all"]
    assert "hour_sin" not in variants["no_calendar"]
    assert "return_48_bps" not in variants["short_term"]
    assert all("future" not in feature for values in variants.values() for feature in values)


def test_output_profile_masks_disallowed_dynamic_predictions() -> None:
    predictions = pd.DataFrame(
        {
            "predicted_tp_bps": [80, 100],
            "predicted_sl_bps": [60, 40],
            "predicted_horizon_minutes": [120, 60],
            "viability_probability": [0.8, 0.9],
        }
    )
    filtered = apply_output_profile(predictions, 80, 60, 120)
    assert filtered.loc[0, "viability_probability"] == 0.8
    assert filtered.loc[1, "viability_probability"] == -1.0


def test_refine_threshold_requires_ten_trades(monkeypatch) -> None:
    def fake_backtest(predictions, candles, threshold, config):
        trades = 9 if threshold < 0.65 else 10
        result = {
            "starting_cash": 100.0,
            "ending_cash": 101.0,
            "total_return_bps": 500.0 if trades == 9 else 100.0,
            "max_drawdown_bps": 10.0,
            "trades": trades,
            "wins_at_least_19bps": trades,
            "win_rate_at_least_19bps": 1.0,
            "average_net_bps": 10.0,
            "threshold": threshold,
        }
        return result, pd.DataFrame({"trade": range(trades)})

    monkeypatch.setattr("scripts.tune_chronos_edge_40.backtest_predictions", fake_backtest)
    profile = {
        "threshold": 0.65,
        "max_tp_bps": 80,
        "max_sl_bps": 60,
        "max_horizon_minutes": 120,
        "variant": "all",
    }
    predictions = pd.DataFrame(
        {
            "predicted_tp_bps": [80],
            "predicted_sl_bps": [60],
            "predicted_horizon_minutes": [120],
            "viability_probability": [0.9],
        }
    )
    _, best, trades = refine_threshold(predictions, {}, object(), profile)
    assert best["threshold"] >= 0.65
    assert len(trades) == 10
