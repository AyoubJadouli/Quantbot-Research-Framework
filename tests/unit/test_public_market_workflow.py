from __future__ import annotations

from quantbot.adapters.binance_public.klines import BinancePublicKlineClient, kline_rows_to_events
from quantbot.adapters.replay.recorder import write_events
from quantbot.data.datasets import build_dataset
from quantbot.data.features import ENHANCED_INDICATOR_COLUMNS, events_to_frame
from quantbot.ml.decision_utility import (
    decision_pipeline_loss,
    optimize_permissive_validation,
    train_decision_utility_model,
    train_decision_utility_walk_forward,
    train_permissive_walk_forward,
)
from quantbot.research.public_workflow import (
    build_public_datasets,
    download_public_replays,
    run_public_history_research,
)


class FakeKlineClient(BinancePublicKlineClient):
    def __init__(self) -> None:
        pass

    def klines(
        self,
        symbol: str,
        interval: str = "1m",
        limit: int = 1000,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
    ) -> list[list[object]]:
        rows: list[list[object]] = []
        price = 100.0 if symbol == "BTCUSDT" else 50.0
        for idx in range(limit):
            open_time = 1_700_000_000_000 + idx * 60_000
            close = price + idx * 0.05
            rows.append(
                [
                    open_time,
                    str(close - 0.02),
                    str(close + 0.04),
                    str(close - 0.05),
                    str(close),
                    "10",
                    open_time + 59_999,
                    str(close * 10),
                ]
            )
        return rows

    def klines_between(
        self,
        symbol: str,
        interval: str,
        start_time_ms: int,
        end_time_ms: int,
        page_limit: int = 1000,
        max_rows: int | None = None,
    ) -> list[list[object]]:
        return self.klines(symbol, interval=interval, limit=max_rows or 120)


def test_kline_rows_convert_to_replay_events() -> None:
    rows = FakeKlineClient().klines("SOLUSDT", limit=3)
    events = kline_rows_to_events("SOLUSDT", rows)

    assert len(events) == 9
    assert events[0].event_type == "candle"
    assert events[1].event_type == "book_ticker"
    assert events[2].event_type == "agg_trade"
    assert events[0].symbol == "SOLUSDT"
    frame = events_to_frame(events)
    assert set(ENHANCED_INDICATOR_COLUMNS).issubset(frame.columns)


def test_download_and_build_public_datasets(tmp_path) -> None:
    replays = download_public_replays(
        ["BTCUSDT", "SOLUSDT"],
        tmp_path / "replays",
        limit=80,
        client=FakeKlineClient(),
    )
    artifacts = build_public_datasets(replays, tmp_path / "datasets")

    assert set(replays) == {"BTCUSDT", "SOLUSDT"}
    assert artifacts.combined_dataset_csv.endswith("combined_public_dataset.csv")
    assert set(artifacts.dataset_paths) == {"BTCUSDT", "SOLUSDT"}


def test_download_public_replays_accepts_lookback_window(tmp_path) -> None:
    replays = download_public_replays(
        ["SOLUSDT"],
        tmp_path / "replays",
        limit=120,
        lookback_days=2,
        client=FakeKlineClient(),
    )

    assert set(replays) == {"SOLUSDT"}
    assert replays["SOLUSDT"].endswith("SOLUSDT_1m.jsonl.gz")


def test_run_public_history_research_trains_and_backtests_per_symbol(tmp_path) -> None:
    summary = run_public_history_research(
        symbols=["SOLUSDT"],
        out_dir=tmp_path / "results",
        replay_dir=tmp_path / "replays",
        dataset_dir=tmp_path / "datasets",
        model_dir=tmp_path / "models",
        backtest_dir=tmp_path / "backtests",
        config_path="config/research-sol.example.yaml",
        lookback_days=1,
        limit_per_symbol=90,
        kline_client=FakeKlineClient(),
    )

    assert summary["completed_symbol_count"] == 1
    assert summary["failed_symbol_count"] == 0
    assert summary["ranked"][0]["symbol"] == "SOLUSDT"
    assert (tmp_path / "results" / "summary.json").exists()
    assert (tmp_path / "models" / "SOLUSDT" / "model.joblib").exists()
    assert (tmp_path / "backtests" / "SOLUSDT" / "summary.json").exists()


def test_decision_utility_loss_penalizes_bad_backtest() -> None:
    good = {
        "total_return_bps": 10,
        "max_drawdown_bps": 1,
        "turnover_quote": 100,
        "fills": 2,
        "unknown_status_count": 0,
        "rejected_order_count": 0,
    }
    bad = {
        "total_return_bps": -10,
        "max_drawdown_bps": 5,
        "turnover_quote": 100,
        "fills": 2,
        "unknown_status_count": 0,
        "rejected_order_count": 0,
    }

    assert decision_pipeline_loss(good) < decision_pipeline_loss(bad)


def test_train_decision_utility_model_runs_small_trials(tmp_path) -> None:
    rows = FakeKlineClient().klines("SOLUSDT", limit=120)
    replay = write_events(tmp_path / "events.jsonl.gz", kline_rows_to_events("SOLUSDT", rows))
    dataset = build_dataset(replay, tmp_path / "dataset")
    summary = train_decision_utility_model(
        dataset_csv=dataset["dataset_csv"],
        events_path=replay,
        config_path="config/research-sol.example.yaml",
        out_dir=tmp_path / "decision_model",
        trial_rows=30,
        max_train_rows=80,
        run_full_backtest=False,
    )

    assert summary["selected_candidate"]
    assert (tmp_path / "decision_model" / "model.joblib").exists()
    assert (tmp_path / "decision_model" / "candidate_trials.csv").exists()


def test_train_decision_utility_walk_forward_respects_chronology(tmp_path) -> None:
    rows = FakeKlineClient().klines("SOLUSDT", limit=4000)
    replay = write_events(tmp_path / "events.jsonl.gz", kline_rows_to_events("SOLUSDT", rows))
    dataset = build_dataset(replay, tmp_path / "dataset")
    summary = train_decision_utility_walk_forward(
        dataset_csv=dataset["dataset_csv"],
        events_path=replay,
        config_path="config/research-sol.example.yaml",
        out_dir=tmp_path / "walk_forward",
        train_months=0.04,
        test_months=0.04,
        embargo_minutes=1,
        trial_rows=120,
        max_train_rows=2_000,
    )

    assert summary["split"]["train_end"] < summary["split"]["test_start"]
    assert summary["test_backtest_summary"]["mode"] == "ml"
    assert (tmp_path / "walk_forward" / "test_backtest" / "summary.json").exists()


def test_train_permissive_walk_forward_writes_daily_stats(tmp_path) -> None:
    rows = FakeKlineClient().klines("SOLUSDT", limit=4000)
    replay = write_events(tmp_path / "events.jsonl.gz", kline_rows_to_events("SOLUSDT", rows))
    dataset = build_dataset(replay, tmp_path / "dataset")
    permissive_yaml = tmp_path / "permissive.yaml"
    permissive_yaml.write_text(
        """
permissiveness:
  target_min_daily_fills: 2
  default_threshold: 0.45
  min_threshold: 0.1
  max_threshold: 0.95
  underfill_penalty: 1.0
strategy:
  momentum_threshold_bps: "0.5"
  max_relative_spread_bps: "100"
  max_volatility_bps: "1000"
risk:
  min_expected_net_edge_bps: "-40"
  experiment_order_budget: 200
  max_turnover_quote: "10000"
""",
        encoding="utf-8",
    )
    summary = train_permissive_walk_forward(
        dataset_csv=dataset["dataset_csv"],
        events_path=replay,
        config_path="config/research-sol.example.yaml",
        permissiveness_config_path=permissive_yaml,
        out_dir=tmp_path / "permissive",
        train_months=0.04,
        test_months=0.04,
        embargo_minutes=1,
        trial_rows=120,
        max_train_rows=2_000,
    )

    assert summary["test_daily_trade_stats"]["days"] > 0
    assert "underfill_total" in summary["test_daily_trade_stats"]
    assert (tmp_path / "permissive" / "test_candidate_results.csv").exists()


def test_optimize_permissive_validation_writes_leaderboard(tmp_path) -> None:
    rows = FakeKlineClient().klines("SOLUSDT", limit=4000)
    replay = write_events(tmp_path / "events.jsonl.gz", kline_rows_to_events("SOLUSDT", rows))
    dataset = build_dataset(replay, tmp_path / "dataset")
    permissive_yaml = tmp_path / "permissive.yaml"
    permissive_yaml.write_text(
        """
permissiveness:
  target_min_daily_fills: 2
  default_threshold: 0.45
  min_threshold: 0.1
  max_threshold: 0.95
  underfill_penalty: 1.0
strategy:
  momentum_threshold_bps: "0.5"
  max_relative_spread_bps: "100"
  max_volatility_bps: "1000"
risk:
  min_expected_net_edge_bps: "-40"
  experiment_order_budget: 200
  max_turnover_quote: "10000"
""",
        encoding="utf-8",
    )
    optimizer_yaml = tmp_path / "optimizer.yaml"
    optimizer_yaml.write_text(
        """
profiles:
  - name: test_fast
    permissiveness:
      target_min_daily_fills: 2
      default_threshold: 0.35
      min_threshold: 0.05
      threshold_buffer: 0.03
    strategy:
      momentum_threshold_bps: "0.1"
      exit_momentum_bps: "5"
    risk:
      min_expected_net_edge_bps: "-80"
      experiment_order_budget: 200
""",
        encoding="utf-8",
    )

    summary = optimize_permissive_validation(
        dataset_csv=dataset["dataset_csv"],
        events_path=replay,
        config_path="config/research-sol.example.yaml",
        permissiveness_config_path=permissive_yaml,
        optimizer_config_path=optimizer_yaml,
        out_dir=tmp_path / "optimizer",
        train_months=0.04,
        test_months=0.04,
        embargo_minutes=1,
        max_train_rows=2_000,
        max_trials=2,
    )

    assert summary["selected"]["profile"] == "test_fast"
    assert (tmp_path / "optimizer" / "optimizer_trials.csv").exists()
    assert (tmp_path / "optimizer" / "selected_profile.yaml").exists()
