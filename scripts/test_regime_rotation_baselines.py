from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from quantbot.research.volume_perturbation import load_compact_candles


def _window_return_bps(frame: pd.DataFrame) -> float:
    ordered = frame.sort_values("timestamp")
    return float((ordered["close"].iloc[-1] / ordered["open"].iloc[0] - 1.0) * 10000.0)


def _monthly_windows(start: str, end: str) -> list[pd.Timestamp]:
    starts = list(pd.date_range(start=start, end=end, freq="MS", tz="UTC"))
    final = pd.Timestamp(end).tz_convert("UTC") if pd.Timestamp(end).tzinfo else pd.Timestamp(end, tz="UTC")
    if starts[-1] != final:
        starts.append(final)
    return starts


def _evaluate_monthly(
    candles: pd.DataFrame,
    *,
    start: str,
    end: str,
    formation_days: float,
    min_symbol_rows: int,
    min_window_rows: int,
    roundtrip_fee_bps: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    counts = candles.groupby("symbol").size()
    symbols = counts[counts >= min_symbol_rows].index.tolist()
    candles = candles[candles["symbol"].isin(symbols)].copy()

    momentum_rows: list[dict[str, Any]] = []
    reversal_rows: list[dict[str, Any]] = []
    boundaries = _monthly_windows(start, end)
    for hold_start, hold_end in zip(boundaries[:-1], boundaries[1:]):
        formation_start = hold_start - pd.Timedelta(days=formation_days)
        formation_end = hold_start
        stats: list[tuple[str, float, float]] = []
        for symbol, symbol_frame in candles.groupby("symbol"):
            formation = symbol_frame[
                (symbol_frame["timestamp"] >= formation_start) & (symbol_frame["timestamp"] < formation_end)
            ]
            hold = symbol_frame[(symbol_frame["timestamp"] >= hold_start) & (symbol_frame["timestamp"] < hold_end)]
            if len(formation) >= min_window_rows and len(hold) >= min_window_rows:
                stats.append((str(symbol), _window_return_bps(formation), _window_return_bps(hold)))
        symbol_stats = pd.DataFrame(stats, columns=["symbol", "formation_bps", "hold_bps"]).sort_values(
            "formation_bps"
        )
        if symbol_stats.empty:
            continue
        formation_equal_weight = float(symbol_stats["formation_bps"].mean())
        hold_equal_weight = float(symbol_stats["hold_bps"].mean())
        worst = symbol_stats.iloc[0]
        best = symbol_stats.iloc[-1]

        momentum_trade = formation_equal_weight > 0.0
        momentum_rows.append(
            {
                "hold_start": hold_start.isoformat(),
                "hold_end": hold_end.isoformat(),
                "formation_equal_weight_bps": formation_equal_weight,
                "hold_equal_weight_bps": hold_equal_weight,
                "selected_symbol": str(best["symbol"]) if momentum_trade else "NO_TRADE",
                "selected_formation_bps": float(best["formation_bps"]) if momentum_trade else 0.0,
                "selected_hold_bps": float(best["hold_bps"]) if momentum_trade else 0.0,
                "rule_trade": bool(momentum_trade),
                "rule_return_bps": float(best["hold_bps"] - roundtrip_fee_bps) if momentum_trade else 0.0,
            }
        )

        reversal_trade = formation_equal_weight < 0.0
        reversal_rows.append(
            {
                "hold_start": hold_start.isoformat(),
                "hold_end": hold_end.isoformat(),
                "formation_equal_weight_bps": formation_equal_weight,
                "hold_equal_weight_bps": hold_equal_weight,
                "selected_symbol": str(worst["symbol"]) if reversal_trade else "NO_TRADE",
                "selected_formation_bps": float(worst["formation_bps"]) if reversal_trade else 0.0,
                "selected_hold_bps": float(worst["hold_bps"]) if reversal_trade else 0.0,
                "rule_trade": bool(reversal_trade),
                "rule_return_bps": float(worst["hold_bps"] - roundtrip_fee_bps) if reversal_trade else 0.0,
            }
        )
    return pd.DataFrame(momentum_rows), pd.DataFrame(reversal_rows)


def _summarize(rows: pd.DataFrame, *, starting_cash: float) -> dict[str, Any]:
    cash = starting_cash
    peak = cash
    max_drawdown_bps = 0.0
    equity_rows: list[dict[str, Any]] = []
    for row in rows.to_dict(orient="records"):
        before = cash
        cash *= 1.0 + float(row["rule_return_bps"]) / 10000.0
        peak = max(peak, cash)
        drawdown_bps = float((cash / peak - 1.0) * 10000.0)
        max_drawdown_bps = min(max_drawdown_bps, drawdown_bps)
        equity_rows.append({**row, "cash_before": before, "cash_after": cash, "drawdown_bps": drawdown_bps})
    return {
        "windows": int(len(rows)),
        "trades": int(rows["rule_trade"].sum()) if len(rows) else 0,
        "wins": int((rows["rule_return_bps"] > 0).sum()) if len(rows) else 0,
        "losses": int((rows["rule_return_bps"] < 0).sum()) if len(rows) else 0,
        "return_sum_bps": float(rows["rule_return_bps"].sum()) if len(rows) else 0.0,
        "avg_trade_bps": float(rows.loc[rows["rule_trade"], "rule_return_bps"].mean()) if rows["rule_trade"].any() else 0.0,
        "final_cash_usdt": cash,
        "compounded_return_bps": float((cash / starting_cash - 1.0) * 10000.0),
        "max_drawdown_bps": max_drawdown_bps,
        "equity_rows": equity_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Research-only monthly regime rotation baselines.")
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--out", type=Path, default=Path("labs/results/regime_rotation_baselines"))
    parser.add_argument("--start", default="2024-10-01T00:00:00Z")
    parser.add_argument("--end", default="2026-06-23T07:45:00Z")
    parser.add_argument("--formation-days", type=float, default=30.0)
    parser.add_argument("--min-symbol-rows", type=int, default=180000)
    parser.add_argument("--min-window-rows", type=int, default=1000)
    parser.add_argument("--roundtrip-fee-bps", type=float, default=20.0)
    parser.add_argument("--starting-cash-usdt", type=float, default=100.0)
    args = parser.parse_args()

    candles = load_compact_candles(args.candle_dir, interval=args.interval)
    candles["timestamp"] = pd.to_datetime(candles["timestamp"], utc=True)
    momentum, reversal = _evaluate_monthly(
        candles,
        start=args.start,
        end=args.end,
        formation_days=args.formation_days,
        min_symbol_rows=args.min_symbol_rows,
        min_window_rows=args.min_window_rows,
        roundtrip_fee_bps=args.roundtrip_fee_bps,
    )
    momentum_summary = _summarize(momentum, starting_cash=args.starting_cash_usdt)
    reversal_summary = _summarize(reversal, starting_cash=args.starting_cash_usdt)

    args.out.mkdir(parents=True, exist_ok=True)
    momentum_path = args.out / "monthly_regime_momentum.csv"
    reversal_path = args.out / "monthly_regime_reversal.csv"
    momentum_equity_path = args.out / "monthly_regime_momentum_equity.csv"
    reversal_equity_path = args.out / "monthly_regime_reversal_equity.csv"
    momentum.to_csv(momentum_path, index=False)
    reversal.to_csv(reversal_path, index=False)
    pd.DataFrame(momentum_summary.pop("equity_rows")).to_csv(momentum_equity_path, index=False)
    pd.DataFrame(reversal_summary.pop("equity_rows")).to_csv(reversal_equity_path, index=False)

    summary = {
        "status": "research_only_rotation_baseline",
        "note": "Spot-only monthly baseline. Uses no leverage or shorting. Trades are paper/research rows only.",
        "config": vars(args) | {"candle_dir": str(args.candle_dir), "out": str(args.out)},
        "momentum": momentum_summary,
        "reversal": reversal_summary,
        "artifacts": {
            "momentum_csv": str(momentum_path),
            "momentum_equity_csv": str(momentum_equity_path),
            "reversal_csv": str(reversal_path),
            "reversal_equity_csv": str(reversal_equity_path),
        },
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()

