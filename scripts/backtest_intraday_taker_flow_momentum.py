#!/usr/bin/env python3
"""Research-only taker-flow intraday momentum backtest.

This tests a spot-safe adaptation of high-frequency order-flow literature using
Binance public 1m klines.  The signal uses aggressive buy-volume share
(`taker_quote / quote_volume`) plus a volume shock and short momentum filter.
It emits no broker-native requests and has no credential or order path.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantbot.data import public_archive


SYMBOLS = (
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "BNBUSDT",
    "DOGEUSDT",
    "SHIBUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "TRXUSDT",
)
DEFAULT_OUT = Path("labs/results/intraday-taker-flow-momentum/three-month-20260707-v1")


@dataclass(frozen=True, slots=True)
class FlowSpec:
    lookback_minutes: int
    buy_share_min: float
    volume_ratio_min: float
    momentum_min_bps: float
    max_hold_minutes: int
    take_profit_bps: float
    stop_loss_bps: float
    cooldown_minutes: int

    @property
    def spec_id(self) -> str:
        return (
            f"lb{self.lookback_minutes}_buy{self.buy_share_min:g}_vol{self.volume_ratio_min:g}_"
            f"mom{self.momentum_min_bps:g}_hold{self.max_hold_minutes}_tp{self.take_profit_bps:g}_"
            f"sl{self.stop_loss_bps:g}_cd{self.cooldown_minutes}"
        ).replace(".", "p").replace("-", "neg")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Backtest spot-safe intraday taker-flow momentum from official public "
            "Binance 1m candles. Research only; operational action remains NO_TRADE."
        )
    )
    parser.add_argument("--start", default="2026-04-01T00:00:00Z")
    parser.add_argument("--end", default="2026-07-01T00:00:00Z")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/overwiner-15m-1m"))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--limit-specs", type=int, default=0)
    parser.add_argument(
        "--preset",
        choices=("broad", "targeted"),
        default="broad",
        help="Use the broad grid or a stricter order-flow grid focused on fee-survival candidates.",
    )
    parser.add_argument(
        "--costs",
        default="21,31,51",
        help="Comma-separated round-trip cost bps values to evaluate, for example 31 or 21,31,51.",
    )
    return parser


def _utc(value: str, name: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError(f"{name} must include a timezone")
    return timestamp.tz_convert("UTC")


def _load_symbol(
    symbol: str,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    cache_dir: Path,
) -> tuple[str, pd.DataFrame, tuple[str, ...], list[dict[str, Any]]]:
    loaded = public_archive.load_spot_klines(
        symbol=symbol,
        interval="1m",
        start=start,
        end=end,
        cache_dir=cache_dir,
    )
    frame = loaded.candles.loc[
        :, ["timestamp", "open", "high", "low", "close", "quote_volume", "taker_quote"]
    ].copy()
    return symbol, frame, loaded.missing_days, [asdict(item) for item in loaded.source_files]


def _load_panel(
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    cache_dir: Path,
    workers: int,
) -> tuple[pd.DatetimeIndex, dict[str, np.ndarray], dict[str, Any]]:
    frames: dict[str, pd.DataFrame] = {}
    missing: dict[str, tuple[str, ...]] = {}
    sources: dict[str, list[dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(_load_symbol, symbol, start=start, end=end, cache_dir=cache_dir): symbol
            for symbol in SYMBOLS
        }
        for future in as_completed(futures):
            symbol, frame, missing_days, source_files = future.result()
            frames[symbol] = frame
            missing[symbol] = missing_days
            sources[symbol] = source_files
            print(f"loaded {symbol}: rows={len(frame):,} missing_days={len(missing_days)}", flush=True)

    expected = pd.date_range(start, end, freq="1min", inclusive="left")
    matrices: dict[str, np.ndarray] = {}
    for field in ("open", "high", "low", "close", "quote_volume", "taker_quote"):
        columns = []
        for symbol in SYMBOLS:
            frame = frames[symbol].set_index("timestamp").reindex(expected)
            if frame[field].isna().any():
                raise ValueError(f"{symbol} has missing {field} rows after alignment")
            columns.append(frame[field].to_numpy(dtype=np.float64))
        matrices[field] = np.column_stack(columns)
    provenance = {
        "source": "official Binance public Spot 1m archive",
        "source_base": public_archive.PUBLIC_SPOT_ARCHIVE_BASE,
        "symbols": list(SYMBOLS),
        "start": start.isoformat(),
        "end_exclusive": end.isoformat(),
        "rows_per_symbol": len(expected),
        "missing_days_by_symbol": {symbol: list(days) for symbol, days in missing.items()},
        "authenticated_exchange_access": False,
        "broker_path": False,
        "source_files_by_symbol": sources,
    }
    return expected, matrices, provenance


def _candidate_specs(preset: str) -> list[FlowSpec]:
    specs: list[FlowSpec] = []
    if preset == "targeted":
        for lookback in (10, 15):
            for buy_share in (0.64, 0.68, 0.72):
                for volume_ratio in (2.0, 3.0, 5.0):
                    for momentum in (10.0, 20.0):
                        specs.append(
                            FlowSpec(
                                lookback_minutes=lookback,
                                buy_share_min=buy_share,
                                volume_ratio_min=volume_ratio,
                                momentum_min_bps=momentum,
                                max_hold_minutes=lookback,
                                take_profit_bps=40.0,
                                stop_loss_bps=40.0,
                                cooldown_minutes=lookback,
                            )
                        )
        return specs

    for lookback in (3, 5, 10, 15):
        for buy_share in (0.56, 0.60, 0.64, 0.68):
            for volume_ratio in (1.5, 2.0, 3.0):
                for momentum in (0.0, 5.0, 10.0):
                    specs.append(
                        FlowSpec(
                            lookback_minutes=lookback,
                            buy_share_min=buy_share,
                            volume_ratio_min=volume_ratio,
                            momentum_min_bps=momentum,
                            max_hold_minutes=lookback,
                            take_profit_bps=40.0,
                            stop_loss_bps=40.0,
                            cooldown_minutes=lookback,
                        )
                    )
    return specs


def _parse_costs(value: str) -> tuple[float, ...]:
    costs = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    if not costs:
        raise ValueError("--costs must include at least one numeric cost value")
    return costs


def _rolling_features(
    *,
    timestamps: pd.DatetimeIndex,
    matrices: dict[str, np.ndarray],
    lookback: int,
) -> dict[str, np.ndarray]:
    close = matrices["close"]
    quote = matrices["quote_volume"]
    taker = matrices["taker_quote"]
    quote_frame = pd.DataFrame(quote, index=timestamps, columns=SYMBOLS)
    taker_frame = pd.DataFrame(taker, index=timestamps, columns=SYMBOLS)
    close_frame = pd.DataFrame(close, index=timestamps, columns=SYMBOLS)
    volume_sum = quote_frame.rolling(lookback, min_periods=lookback).sum()
    taker_sum = taker_frame.rolling(lookback, min_periods=lookback).sum()
    buy_share = (taker_sum / volume_sum.replace(0.0, np.nan)).to_numpy(dtype=np.float64)
    volume_baseline = (
        quote_frame.rolling(max(60, lookback * 12), min_periods=max(60, lookback * 12)).median()
        * float(lookback)
    )
    volume_ratio = (volume_sum / volume_baseline.replace(0.0, np.nan)).to_numpy(dtype=np.float64)
    momentum = (close_frame / close_frame.shift(lookback) - 1.0).to_numpy(dtype=np.float64) * 10_000.0
    score = (buy_share - 0.5) * np.sqrt(np.maximum(volume_ratio, 0.0))
    return {
        "buy_share": buy_share,
        "volume_ratio": volume_ratio,
        "momentum_bps": momentum,
        "score": score,
    }


def _run_spec(
    *,
    timestamps: pd.DatetimeIndex,
    matrices: dict[str, np.ndarray],
    features_by_lookback: dict[int, dict[str, np.ndarray]],
    spec: FlowSpec,
    round_trip_cost_bps: float,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    timestamp_values = timestamps.to_numpy()
    day_values = timestamps.normalize().to_numpy()
    open_ = matrices["open"]
    high = matrices["high"]
    low = matrices["low"]
    features = features_by_lookback[spec.lookback_minutes]
    half_fee = round_trip_cost_bps / 2.0
    cash = 100.0
    position: dict[str, Any] | None = None
    next_allowed = max(60, spec.lookback_minutes * 12) + 1
    trades: list[dict[str, Any]] = []
    daily_rows: list[dict[str, Any]] = []
    current_day: np.datetime64 | None = None
    pending_daily: dict[str, Any] | None = None
    peak_equity = cash
    maximum_drawdown_bps = 0.0

    def record_equity(row_index: int, value: float, exposure: float) -> None:
        nonlocal current_day, maximum_drawdown_bps, peak_equity, pending_daily
        if value > peak_equity:
            peak_equity = value
        drawdown_bps = (value / peak_equity - 1.0) * 10_000.0 if peak_equity else 0.0
        if drawdown_bps < maximum_drawdown_bps:
            maximum_drawdown_bps = drawdown_bps

        day = day_values[row_index]
        if current_day is None:
            current_day = day
        elif day != current_day:
            if pending_daily is not None:
                daily_rows.append(pending_daily)
            current_day = day
        pending_daily = {
            "timestamp": timestamp_values[row_index],
            "equity": value,
            "exposure": exposure,
        }

    for signal_index in range(next_allowed, len(timestamps) - 1):
        fill_index = signal_index + 1
        if position is None:
            if signal_index < next_allowed:
                record_equity(fill_index, cash, 0.0)
                continue
            buy_share = features["buy_share"][signal_index]
            volume_ratio = features["volume_ratio"][signal_index]
            momentum = features["momentum_bps"][signal_index]
            score = features["score"][signal_index]
            eligible = (
                (buy_share >= spec.buy_share_min)
                & (volume_ratio >= spec.volume_ratio_min)
                & (momentum >= spec.momentum_min_bps)
                & np.isfinite(score)
            )
            if bool(eligible.any()):
                symbol_index = int(np.nanargmax(np.where(eligible, score, np.nan)))
                entry_price = float(open_[fill_index, symbol_index])
                cash *= 1.0 - half_fee / 10_000.0
                position = {
                    "symbol_index": symbol_index,
                    "symbol": SYMBOLS[symbol_index],
                    "entry_signal_time": timestamp_values[signal_index],
                    "entry_time": timestamp_values[fill_index],
                    "entry_index": fill_index,
                    "entry_price": entry_price,
                    "buy_share": float(buy_share[symbol_index]),
                    "volume_ratio": float(volume_ratio[symbol_index]),
                    "momentum_bps": float(momentum[symbol_index]),
                    "score": float(score[symbol_index]),
                    "entry_cash_after_fee": cash,
                }
                record_equity(fill_index, cash, 1.0)
                continue
            record_equity(fill_index, cash, 0.0)
            continue

        symbol_index = int(position["symbol_index"])
        hold = fill_index - int(position["entry_index"])
        entry = float(position["entry_price"])
        tp_price = entry * (1.0 + spec.take_profit_bps / 10_000.0)
        sl_price = entry * (1.0 - spec.stop_loss_bps / 10_000.0)
        exit_reason = ""
        exit_price = float(open_[fill_index, symbol_index])
        if float(low[fill_index, symbol_index]) <= sl_price:
            exit_price = sl_price
            exit_reason = "stop_loss"
        elif float(high[fill_index, symbol_index]) >= tp_price:
            exit_price = tp_price
            exit_reason = "take_profit"
        elif hold >= spec.max_hold_minutes or signal_index == len(timestamps) - 2:
            exit_reason = "timeout"
        else:
            mark = cash * exit_price / entry
            record_equity(fill_index, mark, 1.0)
            continue

        gross_return = exit_price / entry - 1.0
        cash = cash * (1.0 + gross_return)
        cash *= 1.0 - half_fee / 10_000.0
        trade_net_bps = (cash / float(position["entry_cash_after_fee"]) - 1.0) * 10_000.0
        trades.append(
            {
                "spec_id": spec.spec_id,
                "round_trip_cost_bps": round_trip_cost_bps,
                "symbol": position["symbol"],
                "entry_signal_time": position["entry_signal_time"],
                "entry_time": position["entry_time"],
                "exit_time": timestamp_values[fill_index],
                "hold_minutes": hold,
                "entry_price": entry,
                "exit_price": exit_price,
                "buy_share": position["buy_share"],
                "volume_ratio": position["volume_ratio"],
                "momentum_bps": position["momentum_bps"],
                "score": position["score"],
                "gross_bps": gross_return * 10_000.0,
                "net_bps": trade_net_bps,
                "exit_reason": exit_reason,
            }
        )
        position = None
        next_allowed = fill_index + spec.cooldown_minutes
        record_equity(fill_index, cash, 0.0)

    trades_frame = pd.DataFrame(trades)
    if pending_daily is not None:
        daily_rows.append(pending_daily)
    equity = pd.DataFrame(daily_rows)
    ending_equity = cash if equity.empty else float(equity["equity"].iloc[-1])
    days = max((timestamps[-1] - timestamps[0]).total_seconds() / 86_400.0, 1.0)
    wins = int((trades_frame["net_bps"] > 0.0).sum()) if not trades_frame.empty else 0
    losses = int((trades_frame["net_bps"] < 0.0).sum()) if not trades_frame.empty else 0
    summary = {
        "spec_id": spec.spec_id,
        "round_trip_cost_bps": round_trip_cost_bps,
        "ending_equity": ending_equity,
        "net_return_bps": (ending_equity / 100.0 - 1.0) * 10_000.0,
        "maximum_drawdown_bps": maximum_drawdown_bps,
        "trades": int(len(trades_frame)),
        "trades_per_day": float(len(trades_frame) / days),
        "wins": wins,
        "losses": losses,
        "win_rate": float(wins / len(trades_frame)) if len(trades_frame) else 0.0,
        "mean_net_bps": float(trades_frame["net_bps"].mean()) if len(trades_frame) else 0.0,
        "median_net_bps": float(trades_frame["net_bps"].median()) if len(trades_frame) else 0.0,
        "mean_gross_bps": float(trades_frame["gross_bps"].mean()) if len(trades_frame) else 0.0,
        "target_high_turnover": bool(len(trades_frame) / days >= 10.0),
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
    timestamps, matrices, provenance = _load_panel(
        start=start,
        end=end,
        cache_dir=args.cache_dir,
        workers=args.workers,
    )
    specs = _candidate_specs(args.preset)
    if args.limit_specs > 0:
        specs = specs[: args.limit_specs]
    costs = _parse_costs(args.costs)
    lookbacks = sorted({spec.lookback_minutes for spec in specs})
    features_by_lookback = {
        lookback: _rolling_features(timestamps=timestamps, matrices=matrices, lookback=lookback)
        for lookback in lookbacks
    }

    rows: list[dict[str, Any]] = []
    trade_parts: list[pd.DataFrame] = []
    best_equity: pd.DataFrame | None = None
    best_key: tuple[float, float] | None = None
    total_runs = len(specs) * len(costs)
    completed_runs = 0
    for spec in specs:
        for cost in costs:
            summary, trades, equity = _run_spec(
                timestamps=timestamps,
                matrices=matrices,
                features_by_lookback=features_by_lookback,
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
            completed_runs += 1
            print(
                f"evaluated {completed_runs}/{total_runs}: {spec.spec_id} cost={cost:g} "
                f"ending={summary['ending_equity']:.4f} trades/day={summary['trades_per_day']:.2f}",
                flush=True,
            )

    leaderboard = pd.DataFrame(rows).sort_values(
        ["ending_equity", "trades_per_day", "maximum_drawdown_bps"],
        ascending=[False, False, False],
    )
    trades_all = pd.concat(trade_parts, ignore_index=True) if trade_parts else pd.DataFrame()
    daily = pd.DataFrame()
    if best_equity is not None and not best_equity.empty:
        daily = best_equity.assign(timestamp=pd.to_datetime(best_equity["timestamp"], utc=True))

    primary = leaderboard[
        (leaderboard["round_trip_cost_bps"] == 31.0)
        & (leaderboard["trades_per_day"] >= 10.0)
    ]
    best_primary = primary.iloc[0].to_dict() if not primary.empty else {}
    payload = {
        "status": "research_only_intraday_taker_flow_momentum_completed",
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "deployment_ready": False,
        "promotion_eligible": False,
        "consumed_evidence": True,
        "literature_basis": [
            "order-flow imbalance and short-horizon return predictability",
            "crypto intraday momentum and taker-flow pattern literature",
        ],
        "spot_safe_adaptation": (
            "Long the strongest taker-buy-share plus volume-shock symbol; no short leg, "
            "no leverage, no broker, exit to cash."
        ),
        "preset": args.preset,
        "costs_evaluated_bps": list(costs),
        "primary_filter": "31 bps round-trip cost and at least 10 completed trades/day",
        "best_primary_high_turnover_31bps": best_primary,
        "best_overall": leaderboard.iloc[0].to_dict(),
        "specs_evaluated": len(specs),
        "strategy_rows": len(leaderboard),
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
