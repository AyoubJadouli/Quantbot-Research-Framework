from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantbot.research.overwiner import (
    FEATURE_COLUMNS,
    OverWinerConfig,
    OverWinerTargets,
    SynchronizedPanel,
    add_causal_features,
    build_outcome_targets,
    optimize_oracle_upper_bound,
)


def _panel(
    opens: np.ndarray,
    highs: np.ndarray | None = None,
    lows: np.ndarray | None = None,
    closes: np.ndarray | None = None,
) -> SynchronizedPanel:
    row_count, pair_count = opens.shape
    close_values = opens.copy() if closes is None else closes
    high_values = np.maximum(opens, close_values) if highs is None else highs
    low_values = np.minimum(opens, close_values) if lows is None else lows
    return SynchronizedPanel(
        timestamps=pd.date_range(
            "2025-04-01", periods=row_count, freq="1min", tz="UTC"
        ).to_numpy(dtype="datetime64[ns]"),
        symbols=tuple(f"PAIR{index}USDT" for index in range(pair_count)),
        features=np.zeros((row_count, pair_count, len(FEATURE_COLUMNS)), dtype="float32"),
        availability=np.ones((row_count, pair_count), dtype=bool),
        open_prices=opens,
        high_prices=high_values,
        low_prices=low_values,
        close_prices=close_values,
    )


def _config(pair_count: int) -> OverWinerConfig:
    return OverWinerConfig(expected_symbol_count=pair_count)


def test_flat_round_trip_loses_exactly_21_bps_and_selects_no_trade() -> None:
    panel = _panel(np.full((65, 2), 100.0))
    targets = build_outcome_targets(panel, _config(2))

    assert targets.terminal_net_bps[0, 0, 0] == pytest.approx(-21.0)
    assert targets.timeout_net_bps_60[0, 1] == pytest.approx(-21.0)
    assert targets.winner_symbol_id[0] == -1


def test_winner_is_highest_positive_pair_and_uses_next_open() -> None:
    opens = np.full((65, 2), 100.0)
    closes = opens.copy()
    opens[1, 0] = 200.0
    closes[1, 0] = 200.4  # +20 gross, -21 fee = -1 net from the next open.
    closes[1, 1] = 100.8  # +80 gross, -21 fee = +59 net.
    panel = _panel(opens, closes=closes)
    targets = build_outcome_targets(panel, _config(2))

    assert targets.best_close_net_bps[0, 0] == pytest.approx(-1.0)
    assert targets.best_close_net_bps[0, 1] == pytest.approx(59.0)
    assert targets.winner_symbol_id[0] == 1
    assert targets.best_close_exit_minute[0, 1] == 1


def test_same_minute_target_stop_collision_is_stop_first() -> None:
    opens = np.full((65, 2), 100.0)
    highs = opens.copy()
    lows = opens.copy()
    highs[1, 0] = 101.0
    lows[1, 0] = 99.0
    panel = _panel(opens, highs=highs, lows=lows)
    targets = build_outcome_targets(panel, _config(2))

    assert targets.stop_first_minute[0, 0] == 1
    assert targets.target_first_minute[0, 0] == -1
    assert targets.policy_outcome[0, 0] == 1


def test_missing_minute_invalidates_full_horizon_label() -> None:
    panel = _panel(np.full((65, 2), 100.0))
    panel.availability[20, 1] = False
    targets = build_outcome_targets(panel, _config(2))

    assert not targets.label_mask[0, 1]
    assert targets.winner_symbol_id[0] == -1


def test_oracle_dynamic_programming_prefers_two_non_overlapping_trades() -> None:
    opens = np.full((65, 2), 100.0)
    closes = opens.copy()
    closes[1, 0] = 100.31  # t0/h1 = +10 net bps.
    opens[2, 0] = 99.0
    closes[2, 0] = 100.71  # t0/h2 = +50; t1/h1 = +151.7 net bps.
    panel = _panel(opens, closes=closes)
    targets = build_outcome_targets(panel, _config(2))
    result = optimize_oracle_upper_bound(panel, targets, _config(2))

    assert result.action_holding_minutes[0] == 1
    assert result.action_holding_minutes[1] == 1
    assert len(result.trades) >= 2
    exits = pd.to_datetime(result.trades["exit_time"], utc=True)
    entries = pd.to_datetime(result.trades["entry_time"], utc=True)
    assert (entries.iloc[1:].reset_index(drop=True) > exits.iloc[:-1].reset_index(drop=True)).all()
    assert result.summary["causal_strategy_result"] is False
    assert result.summary["operational_decision"].startswith("NO_TRADE")


def test_future_mutation_cannot_change_earlier_causal_features() -> None:
    timestamps = pd.date_range("2025-03-01", periods=1600, freq="1min", tz="UTC")
    close = 100.0 + np.linspace(0.0, 2.0, len(timestamps))
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": close - 0.01,
            "high": close + 0.02,
            "low": close - 0.02,
            "close": close,
            "volume": 10.0 + np.sin(np.arange(len(close)) / 10.0),
            "quote_volume": close * 10.0,
            "trade_count": 100 + np.arange(len(close)) % 5,
            "taker_base": 5.0,
        }
    )
    baseline = add_causal_features(frame)
    mutated = frame.copy()
    mutated.loc[1501:, ["open", "high", "low", "close", "volume"]] *= 10.0
    changed = add_causal_features(mutated)

    pd.testing.assert_frame_equal(
        baseline.loc[:1500, list(FEATURE_COLUMNS[: len(FEATURE_COLUMNS) - 10])],
        changed.loc[:1500, list(FEATURE_COLUMNS[: len(FEATURE_COLUMNS) - 10])],
    )


def test_flat_price_bollinger_and_rsi_features_are_finite_after_warmup() -> None:
    timestamps = pd.date_range("2025-03-01", periods=1500, freq="1min", tz="UTC")
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": 100.0,
            "high": 100.0,
            "low": 100.0,
            "close": 100.0,
            "volume": 10.0,
            "quote_volume": 1000.0,
            "trade_count": 100,
            "taker_base": 5.0,
        }
    )
    featured = add_causal_features(frame)

    assert featured.loc[1440:, "bollinger_z_20"].eq(0.0).all()
    assert featured.loc[1440:, "rsi_14"].eq(50.0).all()


def test_feature_schema_contains_no_target_or_oracle_columns() -> None:
    banned = ("future_", "target_", "winner_", "oracle_", "best_close_", "terminal_net_")
    assert not [column for column in FEATURE_COLUMNS if any(token in column for token in banned)]


def test_target_shape_must_match_declared_pair_count() -> None:
    panel = _panel(np.full((65, 2), 100.0))
    with pytest.raises(ValueError, match="expected 10 symbols"):
        build_outcome_targets(panel, OverWinerConfig())


def test_oracle_rejects_mismatched_horizon_matrix() -> None:
    panel = _panel(np.full((65, 2), 100.0))
    targets = build_outcome_targets(panel, _config(2))
    broken = OverWinerTargets(
        **{
            **targets.__dict__,
            "best_net_by_exit_minute": np.zeros((65, 59), dtype="float32"),
        }
    )
    with pytest.raises(ValueError, match="horizon matrix"):
        optimize_oracle_upper_bound(panel, broken, _config(2))
