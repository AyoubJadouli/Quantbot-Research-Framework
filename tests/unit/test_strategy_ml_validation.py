from __future__ import annotations
from decimal import Decimal
from pathlib import Path

import pandas as pd

from quantbot.adapters.synthetic.generator import generate_events, write_events
from quantbot.config.loader import load_config
from quantbot.data.datasets import build_dataset
from quantbot.ml.baseline import load_model, train_baseline, evaluate_model
from quantbot.research.dynamic_trend import run_dynamic_trend_validation
from quantbot.research.validation import chronological_holdout, purged_embargo_split, walk_forward_splits
from quantbot.research.overfitting import deflated_sharpe_ratio, probability_backtest_overfitting
from quantbot.strategy.dynamic_trend import DynamicTrendConfig, DynamicTrendFollowingStrategy
from quantbot.strategy.transparent_baseline import VolatilityBreakoutBaseline


def test_strategy_abstains_on_wide_spread() -> None:
    cfg = load_config("config/research.example.yaml")
    strategy = VolatilityBreakoutBaseline(cfg.strategy, cfg.symbol)
    row = pd.Series({"timestamp": "2026-01-01T00:00:00+00:00", "momentum_bps": 100, "relative_spread_bps": 999, "dollar_volume": 10000, "realized_vol_bps": 10, "stale_flag": False})
    sig = strategy.propose(row, has_position=False)
    assert sig.abstain
    assert "spread_above_threshold" in sig.abstention_reasons


def test_dynamic_trend_strategy_buys_after_positive_trend() -> None:
    strategy = DynamicTrendFollowingStrategy(
        DynamicTrendConfig(
            lookback_bars=3,
            fast_ema_bars=2,
            slow_ema_bars=4,
            entry_momentum_bps=Decimal("5"),
            min_trend_bps=Decimal("0"),
            max_relative_spread_bps=Decimal("100"),
        ),
        "SOLUSDT",
    )
    signal = None
    for idx, close in enumerate([100, 101, 102, 103, 104]):
        signal = strategy.propose(
            pd.Series(
                {
                    "timestamp": f"2026-01-01T00:0{idx}:00+00:00",
                    "close": close,
                    "relative_spread_bps": 1,
                    "dollar_volume": 10_000,
                    "realized_vol_bps": 5,
                    "atr_bps": 10,
                    "stale_flag": False,
                    "gap_flag": False,
                }
            ),
            has_position=False,
        )
    assert signal is not None
    assert signal.side.value == "BUY"


def test_ml_train_evaluate_and_schema_validation(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    write_events(generate_events(seed=9, n=180), events)
    artifacts = build_dataset(events, tmp_path / "dataset")
    model_artifacts = train_baseline(artifacts["dataset_csv"], tmp_path / "model")
    model = load_model(model_artifacts.model_path)
    df = pd.read_csv(artifacts["dataset_csv"])
    metrics = evaluate_model(model, df.iloc[int(len(df)*0.7):])
    assert metrics["rows"] > 0
    bad = df.drop(columns=[model.feature_columns[0]])
    try:
        model.predict_frame(bad)
    except ValueError as exc:
        assert "feature schema mismatch" in str(exc)
    else:
        raise AssertionError("schema mismatch was not rejected")


def test_time_aware_validation_helpers() -> None:
    holdout = chronological_holdout(100, train_fraction=0.7)
    assert max(holdout.train_idx) < min(holdout.test_idx)
    fold = purged_embargo_split(100, test_start=40, test_end=50, horizon=2, embargo=2)
    assert len(fold.test_idx) == 10
    assert all((i < 38 or i >= 52) for i in fold.train_idx)
    wf = walk_forward_splits(100, train_size=30, test_size=10, step=20)
    assert wf
    assert deflated_sharpe_ratio(1.0, trials=5, sample_length=100) <= 1.0
    assert 0.0 <= probability_backtest_overfitting([1, -1, 2, -2], [-1, 1, 1, -1]) <= 1.0


def test_dynamic_trend_validation_runner_writes_trials(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    write_events(generate_events(seed=12, n=1800), events)
    artifacts = build_dataset(events, tmp_path / "dataset")
    trend_config = tmp_path / "trend.yaml"
    trend_config.write_text(
        """
base_overrides:
  strategy:
    order_notional: "5"
  risk:
    min_expected_net_edge_bps: "-100"
    max_order_notional: "5"
    max_turnover_quote: "10000"
    experiment_order_budget: 200
profiles:
  - name: tiny_fast
    trend:
      lookback_bars: 5
      fast_ema_bars: 3
      slow_ema_bars: 8
      entry_momentum_bps: "1"
      exit_momentum_bps: "-1"
      min_trend_bps: "0"
      trailing_atr_multiple: "3"
      min_trailing_stop_bps: "20"
      max_trailing_stop_bps: "200"
""",
        encoding="utf-8",
    )
    summary = run_dynamic_trend_validation(
        dataset_csv=artifacts["dataset_csv"],
        events_path=events,
        config_path="config/research-sol.example.yaml",
        trend_config_path=trend_config,
        out_dir=tmp_path / "trend_out",
        symbol="SOLUSDT",
        test_months=0.02,
    )
    assert summary["selected"]["profile"] == "tiny_fast"
    assert (tmp_path / "trend_out" / "dynamic_trend_trials.csv").exists()
