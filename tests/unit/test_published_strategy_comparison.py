from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quantbot.research import published_strategy_comparison as comparison_core
from quantbot.research.published_strategy_comparison import (
    CTREND_FEATURE_NAMES,
    SYMBOLS,
    DailyPanel,
    StrategyWeights,
    build_ctrend_features,
    build_ctrend_weights,
    build_donchian_weights,
    build_strategy_weights,
    build_tsmom_weights,
    run_portfolio,
)


class _DeterministicForecastModel:
    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.linspace(-0.001, 0.002, len(x), dtype=np.float64)


def _stub_ctrend_fit(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int, int]]:
    calls: list[tuple[int, int, int]] = []

    def fake_fit(x: np.ndarray, y: np.ndarray) -> tuple[object, float, float, int]:
        calls.append((x.shape[0], x.shape[1], y.shape[0]))
        return _DeterministicForecastModel(), 0.001, 0.0, 1

    monkeypatch.setattr(comparison_core, "_fit_ctrend_elastic_net", fake_fit)
    return calls


def _panel(
    *,
    start: str = "2024-08-01",
    days: int = 700,
    close: np.ndarray | None = None,
) -> DailyPanel:
    timestamps = pd.date_range(start, periods=days, freq="D", tz="UTC")
    pair_count = len(SYMBOLS)
    rng = np.random.default_rng(20_260_703)
    if close is None:
        drift = np.linspace(-0.0002, 0.0006, pair_count, dtype=np.float64)[None, :]
        daily_log_returns = rng.normal(0.0, 0.008, size=(days, pair_count)) + drift
        close = 100.0 * np.exp(np.cumsum(daily_log_returns, axis=0))
    close = np.asarray(close, dtype=np.float64)
    if close.shape != (days, pair_count):
        raise ValueError("close must have one daily column per frozen symbol")
    open_price = np.vstack([close[0], close[:-1]])
    high = np.maximum(open_price, close) + 0.25
    low = np.minimum(open_price, close) - 0.25
    quote_volume = rng.lognormal(mean=np.log(1_000_000.0), sigma=0.2, size=close.shape)
    return DailyPanel(
        timestamps=timestamps,
        symbols=SYMBOLS,
        open=open_price,
        high=high,
        low=low,
        close=close,
        quote_volume=quote_volume,
    )


def _row(panel: DailyPanel, timestamp: str) -> int:
    value = pd.Timestamp(timestamp)
    value = value.tz_localize("UTC") if value.tzinfo is None else value.tz_convert("UTC")
    matches = np.flatnonzero(panel.timestamps == value)
    assert len(matches) == 1
    return int(matches[0])


def _weights_by_id(
    value: StrategyWeights | dict[str, StrategyWeights] | tuple[StrategyWeights, ...],
) -> dict[str, StrategyWeights]:
    if isinstance(value, StrategyWeights):
        return {value.strategy_id: value}
    if isinstance(value, dict):
        return value
    return {item.strategy_id: item for item in value}


def test_ctrend_features_are_future_invariant() -> None:
    panel = _panel()
    cutoff = 520
    baseline = build_ctrend_features(panel)

    changed_close = panel.close.copy()
    changed_open = panel.open.copy()
    changed_high = panel.high.copy()
    changed_low = panel.low.copy()
    changed_volume = panel.quote_volume.copy()
    changed_close[cutoff + 1 :] *= 3.0
    changed_open[cutoff + 1 :] *= 3.0
    changed_high[cutoff + 1 :] *= 3.0
    changed_low[cutoff + 1 :] *= 3.0
    changed_volume[cutoff + 1 :] *= 7.0
    mutated = replace(
        panel,
        open=changed_open,
        high=changed_high,
        low=changed_low,
        close=changed_close,
        quote_volume=changed_volume,
    )
    changed = build_ctrend_features(mutated)

    assert baseline.shape == (len(panel.timestamps), len(SYMBOLS), len(CTREND_FEATURE_NAMES))
    np.testing.assert_allclose(
        baseline[: cutoff + 1],
        changed[: cutoff + 1],
        equal_nan=True,
    )


def test_tsmom_month_end_signal_becomes_weight_only_at_next_open() -> None:
    panel = _panel(start="2024-03-01", days=500)
    march_31 = _row(panel, "2025-03-31")
    april_1 = _row(panel, "2025-04-01")
    year_ago = _row(panel, "2024-03-31")
    close = panel.close.copy()
    close[:, 0] = 100.0
    close[year_ago, 0] = 100.0
    close[march_31, 0] = 120.0
    changed = replace(panel, close=close)

    strategies = _weights_by_id(
        build_tsmom_weights(
            changed,
            pd.Timestamp("2025-03-31", tz="UTC"),
            pd.Timestamp("2025-04-03", tz="UTC"),
        )
    )

    for strategy in strategies.values():
        assert strategy.weights[march_31, 0] == pytest.approx(0.0)
        assert strategy.weights[april_1, 0] > 0.0


def test_ctrend_uses_exactly_52_complete_labels_and_ignores_unknown_future(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit_calls = _stub_ctrend_fit(monkeypatch)
    panel = _panel(start="2024-08-01", days=700)
    start = pd.Timestamp("2026-04-01", tz="UTC")
    end = pd.Timestamp("2026-05-01", tz="UTC")
    baseline = _weights_by_id(build_ctrend_weights(panel, start, end))

    cutoff = _row(panel, "2026-04-06")
    future_close = panel.close.copy()
    future_open = panel.open.copy()
    future_close[cutoff + 1 :] *= 5.0
    future_open[cutoff + 1 :] *= 5.0
    future_panel = replace(panel, close=future_close, open=future_open)
    changed = _weights_by_id(build_ctrend_weights(future_panel, start, end))

    assert fit_calls
    assert set(fit_calls) == {(52 * len(SYMBOLS), len(CTREND_FEATURE_NAMES), 52 * len(SYMBOLS))}
    for strategy_id, strategy in baseline.items():
        decision_rows = strategy.decisions
        assert not decision_rows.empty
        assert decision_rows["training_weeks"].eq(52).all()
        assert (
            pd.to_datetime(decision_rows["label_end"], utc=True)
            < pd.to_datetime(decision_rows["execution_time"], utc=True)
        ).all()
        np.testing.assert_allclose(
            strategy.weights[: cutoff + 1],
            changed[strategy_id].weights[: cutoff + 1],
        )


def test_ctrend_predicts_last_monday_without_requiring_its_future_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_ctrend_fit(monkeypatch)
    panel = _panel(start="2024-08-01", days=700)
    start = pd.Timestamp("2026-04-01", tz="UTC")
    end = pd.Timestamp("2026-07-01", tz="UTC")

    strategies = build_ctrend_weights(panel, start, end)

    for strategy in strategies.values():
        executions = pd.to_datetime(strategy.decisions["execution_time"], utc=True)
        assert executions.max() == pd.Timestamp("2026-06-29", tz="UTC")


def test_donchian_stop_cannot_reenter_from_the_same_completed_close() -> None:
    days = 430
    close = np.full((days, len(SYMBOLS)), 100.0, dtype=np.float64)
    # A flat channel makes a close both the channel high and its midpoint stop. Once an
    # active horizon stops, processing entry again on that same close would wrongly keep it long.
    panel = _panel(start="2025-01-01", days=days, close=close)
    start = pd.Timestamp("2026-02-01", tz="UTC")
    end = pd.Timestamp("2026-02-20", tz="UTC")
    strategy = build_donchian_weights(panel, start, end)

    exits = strategy.decisions.loc[strategy.decisions["action"].eq("exit")]
    assert not exits.empty
    entries = strategy.decisions.loc[strategy.decisions["action"].eq("enter")]
    collisions = exits.merge(
        entries,
        on=["execution_time", "symbol", "horizon"],
        how="inner",
        suffixes=("_exit", "_entry"),
    )
    assert collisions.empty


def test_all_generated_weights_are_long_only_fully_funded_and_deterministic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_ctrend_fit(monkeypatch)
    panel = _panel()
    start = pd.Timestamp("2026-04-01", tz="UTC")
    end = pd.Timestamp("2026-07-01", tz="UTC")
    first = build_strategy_weights(panel, start, end)
    second = build_strategy_weights(panel, start, end)

    assert first.keys() == second.keys()
    for strategy_id, strategy in first.items():
        assert strategy.weights.shape == (len(panel.timestamps), len(SYMBOLS))
        assert np.isfinite(strategy.weights).all()
        assert np.min(strategy.weights) >= 0.0
        assert np.max(strategy.weights) <= 1.0
        assert np.max(strategy.weights.sum(axis=1)) <= 1.0 + 1e-12
        np.testing.assert_array_equal(strategy.weights, second[strategy_id].weights)
        pd.testing.assert_frame_equal(strategy.decisions, second[strategy_id].decisions)
        assert strategy.metadata == second[strategy_id].metadata


def test_turnover_fee_includes_terminal_liquidation_and_unchanged_weight_is_free() -> None:
    panel = _panel(start="2026-04-01", days=4, close=np.full((4, len(SYMBOLS)), 100.0))
    weights = np.zeros((4, len(SYMBOLS)), dtype=np.float64)
    weights[:, 0] = 1.0
    strategy = StrategyWeights(
        strategy_id="constant_full_weight",
        weights=weights,
        decisions=pd.DataFrame(
            {
                "execution_time": [
                    panel.timestamps[0],
                    panel.timestamps[1],
                    panel.timestamps[3],
                ],
                "action": ["enter", "unchanged", "prospective_terminal_signal"],
            }
        ),
        metadata={},
    )

    result = run_portfolio(
        panel,
        strategy,
        validation_start=panel.timestamps[0],
        validation_end=panel.timestamps[3],
        round_trip_cost_bps=21.0,
    )

    assert result.summary["one_way_turnover"] == pytest.approx(2.0)
    assert result.summary["fee_drag_bps"] == pytest.approx(21.0)
    assert result.daily["turnover"].sum() == pytest.approx(2.0)
    assert result.daily["fee_bps"].sum() == pytest.approx(21.0)
    unchanged = result.daily.loc[result.daily["timestamp"].eq(panel.timestamps[1])].iloc[0]
    assert unchanged["turnover"] == pytest.approx(0.0)
    assert unchanged["fee_bps"] == pytest.approx(0.0)
    assert result.decisions["terminal_suppressed"].tolist() == [False, False, True]


def test_portfolio_output_is_deterministic() -> None:
    panel = _panel(start="2026-04-01", days=4, close=np.full((4, len(SYMBOLS)), 100.0))
    weights = np.zeros((4, len(SYMBOLS)), dtype=np.float64)
    weights[:3, :2] = 0.5
    strategy = StrategyWeights("deterministic", weights, pd.DataFrame(), {})

    first = run_portfolio(
        panel,
        strategy,
        panel.timestamps[0],
        panel.timestamps[3],
        21.0,
    )
    second = run_portfolio(
        panel,
        strategy,
        panel.timestamps[0],
        panel.timestamps[3],
        21.0,
    )

    pd.testing.assert_frame_equal(first.daily, second.daily)
    pd.testing.assert_frame_equal(first.decisions, second.decisions)
    assert first.summary == second.summary
