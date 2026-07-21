#!/usr/bin/env python3
"""Research-only intraday residual mean-reversion backtest.

This is a spot-safe adaptation of statistical-arbitrage literature.  Classical
stat arb and pairs trading are long/short; this diagnostic only buys one
underperforming spot asset versus a cross-sectional market factor, exits to
cash, and never creates broker-native requests.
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
DEFAULT_OUT = Path("labs/results/intraday-residual-reversal/three-month-20260707-v1")


@dataclass(frozen=True, slots=True)
class ReversalSpec:
    lookback_minutes: int
    entry_z: float
    exit_z: float
    max_hold_minutes: int
    market_floor_bps: float
    cooldown_minutes: int

    @property
    def spec_id(self) -> str:
        return (
            f"lb{self.lookback_minutes}_ez{self.entry_z:g}_xz{self.exit_z:g}_"
            f"hold{self.max_hold_minutes}_mkt{self.market_floor_bps:g}_cd{self.cooldown_minutes}"
        ).replace("-", "neg")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Backtest spot-safe intraday residual mean reversion from official public "
            "Binance 1m candles. Research only; operational action remains NO_TRADE."
        )
    )
    parser.add_argument("--start", default="2026-04-01T00:00:00Z")
    parser.add_argument("--end", default="2026-07-01T00:00:00Z")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/raw/overwiner-15m-1m"),
        help="Official public archive cache root.",
    )
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument(
        "--limit-specs",
        type=int,
        default=0,
        help="Optional positive cap for quick smoke diagnostics.",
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
    frame = loaded.candles.loc[:, ["timestamp", "open", "high", "low", "close"]].copy()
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
    for field in ("open", "high", "low", "close"):
        values = []
        for symbol in SYMBOLS:
            frame = frames[symbol].set_index("timestamp").reindex(expected)
            if frame[field].isna().any():
                raise ValueError(f"{symbol} has missing {field} rows after alignment")
            values.append(frame[field].to_numpy(dtype=np.float64))
        matrices[field] = np.column_stack(values)
    provenance = {
        "source": "official Binance public Spot 1m archive",
        "source_base": public_archive.PUBLIC_SPOT_ARCHIVE_BASE,
        "symbols": list(SYMBOLS),
        "start": start.isoformat(),
        "end_exclusive": end.isoformat(),
        "rows_per_symbol": len(expected),
        "missing_days_by_symbol": {symbol: list(days) for symbol, days in missing.items()},
        "source_files_by_symbol": sources,
        "authenticated_exchange_access": False,
        "broker_path": False,
    }
    return expected, matrices, provenance


def _candidate_specs() -> list[ReversalSpec]:
    specs: list[ReversalSpec] = []
    for lookback in (15, 30, 60):
        for entry_z in (1.5, 2.0, 2.5):
            for hold in (15, 30, 60):
                specs.append(
                    ReversalSpec(
                        lookback_minutes=lookback,
                        entry_z=entry_z,
                        exit_z=-0.25,
                        max_hold_minutes=hold,
                        market_floor_bps=-25.0,
                        cooldown_minutes=lookback,
                    )
                )
    return specs


def _signals(
    close: np.ndarray,
    *,
    timestamps: pd.DatetimeIndex,
    spec: ReversalSpec,
) -> tuple[np.ndarray, np.ndarray]:
    log_close = np.log(close)
    returns = np.diff(log_close, axis=0, prepend=log_close[:1])
    market = np.mean(returns, axis=1)
    residual = returns - market[:, None]
    residual_frame = pd.DataFrame(residual, index=timestamps, columns=SYMBOLS)
    rolling_sum = residual_frame.rolling(spec.lookback_minutes, min_periods=spec.lookback_minutes).sum()
    rolling_std = (
        residual_frame.rolling(spec.lookback_minutes, min_periods=spec.lookback_minutes).std(ddof=0)
        * np.sqrt(float(spec.lookback_minutes))
    )
    z = (rolling_sum / rolling_std.replace(0.0, np.nan)).to_numpy(dtype=np.float64)
    market_sum = pd.Series(market, index=timestamps).rolling(
        spec.lookback_minutes,
        min_periods=spec.lookback_minutes,
    ).sum()
    market_bps = (np.expm1(market_sum.to_numpy(dtype=np.float64)) * 10_000.0)
    return z, market_bps


def _run_spec(
    *,
    timestamps: pd.DatetimeIndex,
    matrices: dict[str, np.ndarray],
    spec: ReversalSpec,
    round_trip_cost_bps: float,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    open_ = matrices["open"]
    close = matrices["close"]
    z, market_bps = _signals(close, timestamps=timestamps, spec=spec)
    half_fee = round_trip_cost_bps / 2.0
    cash = 100.0
    peak = cash
    position: dict[str, Any] | None = None
    next_allowed_index = spec.lookback_minutes + 1
    trades: list[dict[str, Any]] = []
    equity_rows: list[dict[str, Any]] = []

    for signal_index in range(spec.lookback_minutes, len(timestamps) - 1):
        fill_index = signal_index + 1
        timestamp = timestamps[fill_index]
        if position is None:
            if signal_index < next_allowed_index:
                equity_rows.append({"timestamp": timestamp, "equity": cash, "exposure": 0.0})
                continue
            row = z[signal_index]
            if not np.isfinite(row).any() or not np.isfinite(market_bps[signal_index]):
                equity_rows.append({"timestamp": timestamp, "equity": cash, "exposure": 0.0})
                continue
            symbol_index = int(np.nanargmin(row))
            entry_signal = float(row[symbol_index])
            if entry_signal <= -spec.entry_z and float(market_bps[signal_index]) >= spec.market_floor_bps:
                entry_price = float(open_[fill_index, symbol_index])
                cash *= 1.0 - half_fee / 10_000.0
                position = {
                    "symbol_index": symbol_index,
                    "symbol": SYMBOLS[symbol_index],
                    "entry_signal_time": timestamps[signal_index],
                    "entry_time": timestamp,
                    "entry_index": fill_index,
                    "entry_price": entry_price,
                    "entry_z": entry_signal,
                    "entry_market_bps": float(market_bps[signal_index]),
                    "entry_cash_after_fee": cash,
                }
                equity_rows.append({"timestamp": timestamp, "equity": cash, "exposure": 1.0})
                continue
            equity_rows.append({"timestamp": timestamp, "equity": cash, "exposure": 0.0})
            continue

        symbol_index = int(position["symbol_index"])
        mark = cash * float(open_[fill_index, symbol_index]) / float(position["entry_price"])
        hold = fill_index - int(position["entry_index"])
        exit_signal = float(z[signal_index, symbol_index])
        should_exit = (
            hold >= spec.max_hold_minutes
            or (np.isfinite(exit_signal) and exit_signal >= spec.exit_z)
            or signal_index == len(timestamps) - 2
        )
        if should_exit:
            exit_price = float(open_[fill_index, symbol_index])
            gross_return = exit_price / float(position["entry_price"]) - 1.0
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
                    "exit_signal_time": timestamps[signal_index],
                    "exit_time": timestamp,
                    "hold_minutes": hold,
                    "entry_price": position["entry_price"],
                    "exit_price": exit_price,
                    "entry_z": position["entry_z"],
                    "exit_z": exit_signal,
                    "entry_market_bps": position["entry_market_bps"],
                    "gross_bps": gross_return * 10_000.0,
                    "net_bps": trade_net_bps,
                    "exit_reason": "max_hold" if hold >= spec.max_hold_minutes else "mean_reversion",
                }
            )
            position = None
            next_allowed_index = fill_index + spec.cooldown_minutes
            mark = cash
        peak = max(peak, mark)
        equity_rows.append({"timestamp": timestamp, "equity": mark, "exposure": 1.0 if position else 0.0})

    trades_frame = pd.DataFrame(trades)
    equity = pd.DataFrame(equity_rows)
    if equity.empty:
        maximum_drawdown_bps = 0.0
        ending_equity = cash
    else:
        values = equity["equity"].astype(float)
        drawdown = values / values.cummax() - 1.0
        maximum_drawdown_bps = float(drawdown.min() * 10_000.0)
        ending_equity = float(values.iloc[-1])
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
    specs = _candidate_specs()
    if args.limit_specs > 0:
        specs = specs[: args.limit_specs]

    rows: list[dict[str, Any]] = []
    trade_parts: list[pd.DataFrame] = []
    best_equity: pd.DataFrame | None = None
    best_key: tuple[float, float] | None = None
    for spec in specs:
        for cost in (21.0, 31.0, 51.0):
            summary, trades, equity = _run_spec(
                timestamps=timestamps,
                matrices=matrices,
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

    leaderboard = pd.DataFrame(rows).sort_values(
        ["ending_equity", "trades_per_day", "maximum_drawdown_bps"],
        ascending=[False, False, False],
    )
    trades_all = pd.concat(trade_parts, ignore_index=True) if trade_parts else pd.DataFrame()
    daily = pd.DataFrame()
    if best_equity is not None and not best_equity.empty:
        daily = (
            best_equity.assign(timestamp=pd.to_datetime(best_equity["timestamp"], utc=True))
            .set_index("timestamp")
            .resample("1D")
            .agg({"equity": "last", "exposure": "mean", "spec_id": "last", "round_trip_cost_bps": "last"})
            .dropna(subset=["equity"])
            .reset_index()
        )

    primary = leaderboard[
        (leaderboard["round_trip_cost_bps"] == 31.0)
        & (leaderboard["trades_per_day"] >= 10.0)
    ]
    best_primary = primary.iloc[0].to_dict() if not primary.empty else {}
    payload = {
        "status": "research_only_intraday_residual_reversal_completed",
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "deployment_ready": False,
        "promotion_eligible": False,
        "consumed_evidence": True,
        "literature_basis": [
            "short-horizon statistical arbitrage and residual mean reversion",
            "cryptocurrency pairs/statistical-arbitrage studies adapted to spot long-only constraints",
        ],
        "spot_safe_adaptation": (
            "Long the most negative residual-z symbol versus the equal-weight market factor; "
            "no short leg, no leverage, no broker, exit to cash."
        ),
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
