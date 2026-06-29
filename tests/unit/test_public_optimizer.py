from __future__ import annotations

from quantbot.adapters.binance_public.klines import BinancePublicKlineClient
from quantbot.research.optimizer import optimize_public_universe, simulate_candidate_window, OptimizerCandidate
from quantbot.adapters.binance_public.klines import kline_rows_to_events
from quantbot.data.features import events_to_frame


class FakeOptimizerKlineClient(BinancePublicKlineClient):
    def __init__(self) -> None:
        pass

    def klines_between(
        self,
        symbol: str,
        interval: str,
        start_time_ms: int,
        end_time_ms: int,
        page_limit: int = 1000,
        max_rows: int | None = None,
    ) -> list[list[object]]:
        rows: list[list[object]] = []
        base = 100.0 if symbol == "AAAUSDT" else 80.0
        limit = max_rows or 120
        for idx in range(limit):
            open_time = 1_700_000_000_000 + idx * 60_000
            close = base + idx * (0.08 if symbol == "AAAUSDT" else -0.01)
            rows.append(
                [
                    open_time,
                    str(close - 0.02),
                    str(close + 0.05),
                    str(close - 0.05),
                    str(close),
                    "100",
                    open_time + 59_999,
                    str(close * 100),
                ]
            )
        return rows


def test_simulate_candidate_window_can_trade_positive_trend() -> None:
    rows = FakeOptimizerKlineClient().klines_between("AAAUSDT", "1m", 0, 1, max_rows=160)
    frame = events_to_frame(kline_rows_to_events("AAAUSDT", rows))
    candidate = OptimizerCandidate("test", 1.0, -100.0, 80.0, 800.0, 100.0, 50.0)

    result = simulate_candidate_window(frame, candidate)

    assert result["trades"] >= 1
    assert result["total_return_bps"] > 0


def test_optimize_public_universe_writes_artifacts(tmp_path) -> None:
    summary = optimize_public_universe(
        symbols=["AAAUSDT", "BBBUSDT"],
        out_dir=tmp_path,
        lookback_days=1,
        limit_per_symbol=160,
        window_candles=80,
        step_candles=80,
        kline_client=FakeOptimizerKlineClient(),
    )

    assert summary["candidate_count"] >= 1
    assert summary["window_count"] > 0
    assert (tmp_path / "optimizer_model.json").exists()
    assert (tmp_path / "optimizer_candidates.csv").exists()
