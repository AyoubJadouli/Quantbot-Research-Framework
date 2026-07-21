#!/usr/bin/env python3
"""Research-only hourly opening-range breakout backtest.

This adapts intraday opening-range breakout ideas to 24/7 crypto by treating
each UTC hour as a small session.  It uses public Binance Spot 1m candles only,
has no broker path, and keeps the operational action at NO_TRADE.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.backtest_intraday_taker_flow_momentum import SYMBOLS, _load_panel, _parse_costs, _utc


DEFAULT_OUT = Path("labs/results/intraday-hourly-orb/targeted-31bps-20260707-v1")


@dataclass(frozen=True, slots=True)
class OrbSpec:
    range_minutes: int
    breakout_buffer_bps: float
    volume_ratio_min: float
    opening_momentum_min_bps: float
    take_profit_bps: float
    stop_loss_bps: float
    max_hold_minutes: int
    cooldown_minutes: int

    @property
    def spec_id(self) -> str:
        return (
            f"or{self.range_minutes}_buf{self.breakout_buffer_bps:g}_vol{self.volume_ratio_min:g}_"
            f"omom{self.opening_momentum_min_bps:g}_tp{self.take_profit_bps:g}_"
            f"sl{self.stop_loss_bps:g}_hold{self.max_hold_minutes}_cd{self.cooldown_minutes}"
        ).replace(".", "p").replace("-", "neg")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Backtest research-only hourly ORB on public Binance Spot 1m candles."
    )
    parser.add_argument("--start", default="2026-04-01T00:00:00Z")
    parser.add_argument("--end", default="2026-07-01T00:00:00Z")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/overwiner-15m-1m"))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--costs", default="31")
    parser.add_argument("--limit-specs", type=int, default=0)
    return parser


def _candidate_specs() -> list[OrbSpec]:
    specs: list[OrbSpec] = []
    exits = (
        (60.0, 40.0, 45),
        (80.0, 40.0, 45),
        (100.0, 50.0, 60),
    )
    for range_minutes in (5, 10, 15):
        for buffer_bps in (0.0, 5.0, 10.0):
            for volume_ratio in (1.0, 2.0, 3.0):
                for opening_momentum in (0.0, 10.0, 20.0):
                    for take_profit, stop_loss, max_hold in exits:
                        specs.append(
                            OrbSpec(
                                range_minutes=range_minutes,
                                breakout_buffer_bps=buffer_bps,
                                volume_ratio_min=volume_ratio,
                                opening_momentum_min_bps=opening_momentum,
                                take_profit_bps=take_profit,
                                stop_loss_bps=stop_loss,
                                max_hold_minutes=max_hold,
                                cooldown_minutes=range_minutes,
                            )
                        )
    return specs


def _hour_starts(timestamps: pd.DatetimeIndex) -> np.ndarray:
    minutes = timestamps.minute.to_numpy()
    starts = np.flatnonzero(minutes == 0)
    return starts[starts + 61 < len(timestamps)]


def _build_candidates(
    *,
    timestamps: pd.DatetimeIndex,
    matrices: dict[str, np.ndarray],
    hour_starts: np.ndarray,
    spec: OrbSpec,
) -> list[dict[str, Any]]:
    open_ = matrices["open"]
    high = matrices["high"]
    low = matrices["low"]
    close = matrices["close"]
    quote = matrices["quote_volume"]
    timestamp_values = timestamps.to_numpy()
    candidates: list[dict[str, Any]] = []
    baseline_minutes = 240

    for hour_start in hour_starts:
        baseline_start = hour_start - baseline_minutes
        if baseline_start < 0:
            continue
        range_end = hour_start + spec.range_minutes
        hour_end = min(hour_start + 60, len(timestamps) - 1)
        range_high = high[hour_start:range_end].max(axis=0)
        range_low = low[hour_start:range_end].min(axis=0)
        opening_momentum = (close[range_end - 1] / open_[hour_start] - 1.0) * 10_000.0
        range_volume = quote[hour_start:range_end].sum(axis=0)
        baseline_volume = quote[baseline_start:hour_start].sum(axis=0) * (
            float(spec.range_minutes) / float(baseline_minutes)
        )
        volume_ratio = range_volume / np.maximum(baseline_volume, 1e-12)
        range_width_bps = (range_high / np.maximum(range_low, 1e-12) - 1.0) * 10_000.0

        base_ok = (
            (volume_ratio >= spec.volume_ratio_min)
            & (opening_momentum >= spec.opening_momentum_min_bps)
            & np.isfinite(volume_ratio)
            & np.isfinite(opening_momentum)
        )
        if not bool(base_ok.any()):
            continue

        breakout_level = range_high * (1.0 + spec.breakout_buffer_bps / 10_000.0)
        for signal_index in range(range_end, hour_end):
            breakout_bps = (close[signal_index] / np.maximum(range_high, 1e-12) - 1.0) * 10_000.0
            eligible = base_ok & (close[signal_index] >= breakout_level)
            if not bool(eligible.any()):
                continue
            score = breakout_bps + opening_momentum + 5.0 * np.log1p(volume_ratio) - 0.05 * range_width_bps
            symbol_index = int(np.nanargmax(np.where(eligible, score, np.nan)))
            candidates.append(
                {
                    "signal_index": signal_index,
                    "symbol_index": symbol_index,
                    "signal_time": timestamp_values[signal_index],
                    "symbol": SYMBOLS[symbol_index],
                    "opening_momentum_bps": float(opening_momentum[symbol_index]),
                    "volume_ratio": float(volume_ratio[symbol_index]),
                    "range_width_bps": float(range_width_bps[symbol_index]),
                    "breakout_bps": float(breakout_bps[symbol_index]),
                    "score": float(score[symbol_index]),
                }
            )
    candidates.sort(key=lambda row: int(row["signal_index"]))
    return candidates


def _run_spec(
    *,
    timestamps: pd.DatetimeIndex,
    matrices: dict[str, np.ndarray],
    hour_starts: np.ndarray,
    spec: OrbSpec,
    round_trip_cost_bps: float,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    open_ = matrices["open"]
    high = matrices["high"]
    low = matrices["low"]
    timestamp_values = timestamps.to_numpy()
    half_fee = round_trip_cost_bps / 2.0
    cash = 100.0
    next_allowed = 0
    peak = cash
    maximum_drawdown_bps = 0.0
    trades: list[dict[str, Any]] = []
    daily_rows: list[dict[str, Any]] = []
    last_day: np.datetime64 | None = None

    candidates = _build_candidates(timestamps=timestamps, matrices=matrices, hour_starts=hour_starts, spec=spec)
    for candidate in candidates:
        fill_index = int(candidate["signal_index"]) + 1
        if fill_index <= next_allowed or fill_index >= len(timestamps):
            continue
        symbol_index = int(candidate["symbol_index"])
        entry = float(open_[fill_index, symbol_index])
        cash *= 1.0 - half_fee / 10_000.0
        entry_cash_after_fee = cash
        tp_price = entry * (1.0 + spec.take_profit_bps / 10_000.0)
        sl_price = entry * (1.0 - spec.stop_loss_bps / 10_000.0)
        exit_index = min(fill_index + spec.max_hold_minutes, len(timestamps) - 1)
        exit_price = float(open_[exit_index, symbol_index])
        exit_reason = "timeout"
        for probe_index in range(fill_index + 1, exit_index + 1):
            if float(low[probe_index, symbol_index]) <= sl_price:
                exit_index = probe_index
                exit_price = sl_price
                exit_reason = "stop_loss"
                break
            if float(high[probe_index, symbol_index]) >= tp_price:
                exit_index = probe_index
                exit_price = tp_price
                exit_reason = "take_profit"
                break

        gross_return = exit_price / entry - 1.0
        cash = cash * (1.0 + gross_return)
        cash *= 1.0 - half_fee / 10_000.0
        trade_net_bps = (cash / entry_cash_after_fee - 1.0) * 10_000.0
        peak = max(peak, cash)
        maximum_drawdown_bps = min(maximum_drawdown_bps, (cash / peak - 1.0) * 10_000.0)
        trades.append(
            {
                "spec_id": spec.spec_id,
                "round_trip_cost_bps": round_trip_cost_bps,
                "symbol": candidate["symbol"],
                "signal_time": candidate["signal_time"],
                "entry_time": timestamp_values[fill_index],
                "exit_time": timestamp_values[exit_index],
                "hold_minutes": exit_index - fill_index,
                "entry_price": entry,
                "exit_price": exit_price,
                "gross_bps": gross_return * 10_000.0,
                "net_bps": trade_net_bps,
                "exit_reason": exit_reason,
                "opening_momentum_bps": candidate["opening_momentum_bps"],
                "volume_ratio": candidate["volume_ratio"],
                "range_width_bps": candidate["range_width_bps"],
                "breakout_bps": candidate["breakout_bps"],
                "score": candidate["score"],
            }
        )
        next_allowed = exit_index + spec.cooldown_minutes
        day = np.datetime64(pd.Timestamp(timestamp_values[exit_index]).date())
        if last_day != day:
            daily_rows.append({"timestamp": timestamp_values[exit_index], "equity": cash, "exposure": 0.0})
            last_day = day
        elif daily_rows:
            daily_rows[-1] = {"timestamp": timestamp_values[exit_index], "equity": cash, "exposure": 0.0}

    trades_frame = pd.DataFrame(trades)
    equity = pd.DataFrame(daily_rows)
    days = max((timestamps[-1] - timestamps[0]).total_seconds() / 86_400.0, 1.0)
    wins = int((trades_frame["net_bps"] > 0.0).sum()) if not trades_frame.empty else 0
    losses = int((trades_frame["net_bps"] < 0.0).sum()) if not trades_frame.empty else 0
    summary = {
        "spec_id": spec.spec_id,
        "round_trip_cost_bps": round_trip_cost_bps,
        "ending_equity": float(cash),
        "net_return_bps": (cash / 100.0 - 1.0) * 10_000.0,
        "maximum_drawdown_bps": float(maximum_drawdown_bps),
        "trades": int(len(trades_frame)),
        "trades_per_day": float(len(trades_frame) / days),
        "wins": wins,
        "losses": losses,
        "win_rate": float(wins / len(trades_frame)) if len(trades_frame) else 0.0,
        "mean_net_bps": float(trades_frame["net_bps"].mean()) if len(trades_frame) else 0.0,
        "median_net_bps": float(trades_frame["net_bps"].median()) if len(trades_frame) else 0.0,
        "mean_gross_bps": float(trades_frame["gross_bps"].mean()) if len(trades_frame) else 0.0,
        "target_high_turnover": bool(len(trades_frame) / days >= 10.0),
        "candidate_signals": len(candidates),
        **asdict(spec),
    }
    return summary, trades_frame, equity


def _write_outputs(
    out: Path,
    *,
    payload: dict[str, Any],
    leaderboard: pd.DataFrame,
    trades: pd.DataFrame,
    daily: pd.DataFrame,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    leaderboard.to_csv(out / "leaderboard.csv", index=False)
    trades.to_csv(out / "trades.csv", index=False)
    daily.to_csv(out / "daily-equity.csv", index=False)


def main() -> int:
    args = _parser().parse_args()
    start = _utc(args.start, "start")
    end = _utc(args.end, "end")
    costs = _parse_costs(args.costs)
    timestamps, matrices, provenance = _load_panel(
        start=start,
        end=end,
        cache_dir=args.cache_dir,
        workers=args.workers,
    )
    hour_starts = _hour_starts(timestamps)
    specs = _candidate_specs()
    if args.limit_specs > 0:
        specs = specs[: args.limit_specs]

    rows: list[dict[str, Any]] = []
    trade_parts: list[pd.DataFrame] = []
    best_equity: pd.DataFrame | None = None
    best_key: tuple[float, float] | None = None
    total_runs = len(specs) * len(costs)
    completed = 0
    for spec in specs:
        for cost in costs:
            summary, trades, equity = _run_spec(
                timestamps=timestamps,
                matrices=matrices,
                hour_starts=hour_starts,
                spec=spec,
                round_trip_cost_bps=cost,
            )
            rows.append(summary)
            if not trades.empty:
                trade_parts.append(trades)
            key = (float(summary["ending_equity"]), float(summary["trades_per_day"]))
            if best_key is None or key > best_key:
                best_key = key
                best_equity = equity.assign(spec_id=spec.spec_id, round_trip_cost_bps=cost)
            completed += 1
            print(
                f"evaluated {completed}/{total_runs}: {spec.spec_id} cost={cost:g} "
                f"ending={summary['ending_equity']:.4f} trades/day={summary['trades_per_day']:.2f}",
                flush=True,
            )

    leaderboard = pd.DataFrame(rows).sort_values(
        ["ending_equity", "trades_per_day", "maximum_drawdown_bps"],
        ascending=[False, False, False],
    )
    trades_all = pd.concat(trade_parts, ignore_index=True) if trade_parts else pd.DataFrame()
    daily = best_equity if best_equity is not None else pd.DataFrame()
    primary = leaderboard[
        (leaderboard["round_trip_cost_bps"] == 31.0)
        & (leaderboard["trades_per_day"] >= 10.0)
    ]
    best_primary = primary.iloc[0].to_dict() if not primary.empty else {}
    payload = {
        "status": "research_only_hourly_orb_completed",
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "deployment_ready": False,
        "promotion_eligible": False,
        "consumed_evidence": True,
        "literature_basis": [
            "opening-range breakout and intraday momentum rules",
            "crypto intraday return/volume patterns and transaction-cost warnings",
        ],
        "spot_safe_adaptation": (
            "Treat each UTC hour as a session, buy upward range breakouts only, "
            "then exit to cash via fixed stop/target/timeout."
        ),
        "primary_filter": "31 bps round-trip cost and at least 10 completed trades/day",
        "costs_evaluated_bps": list(costs),
        "best_primary_high_turnover_31bps": best_primary,
        "best_overall": leaderboard.iloc[0].to_dict(),
        "specs_evaluated": len(specs),
        "strategy_rows": len(leaderboard),
        "hour_sessions": int(len(hour_starts)),
        "provenance": provenance,
        "artifacts": {
            "leaderboard": str(args.out / "leaderboard.csv"),
            "trades": str(args.out / "trades.csv"),
            "daily_equity": str(args.out / "daily-equity.csv"),
        },
    }
    _write_outputs(args.out, payload=payload, leaderboard=leaderboard, trades=trades_all, daily=daily)
    print(json.dumps(payload, indent=2, sort_keys=True, default=str), flush=True)
    print(f"artifacts: {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
