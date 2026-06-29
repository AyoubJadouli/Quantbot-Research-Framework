from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from quantbot.research.volume_perturbation import load_compact_candles
from test_regime_rotation_baselines import _summarize
from test_regime_rotation_generalized import _parse_float_values


def _simulate_symbol_exit(
    symbol_frame: pd.DataFrame,
    *,
    hold_start: pd.Timestamp,
    hold_end: pd.Timestamp,
    stop_loss_bps: float,
    take_profit_bps: float,
) -> dict[str, Any]:
    hold = symbol_frame[(symbol_frame["timestamp"] >= hold_start) & (symbol_frame["timestamp"] < hold_end)].sort_values(
        "timestamp"
    )
    if hold.empty:
        return {"gross_return_bps": 0.0, "exit_reason": "missing_data", "exit_timestamp": None}

    entry_price = float(hold["open"].iloc[0])
    stop_price = entry_price * (1.0 - stop_loss_bps / 10000.0) if stop_loss_bps > 0.0 else None
    target_price = entry_price * (1.0 + take_profit_bps / 10000.0) if take_profit_bps > 0.0 else None

    for row in hold.itertuples(index=False):
        low = float(row.low)
        high = float(row.high)
        # Conservative same-candle ordering: if stop and target both print, count the stop.
        if stop_price is not None and low <= stop_price:
            return {
                "gross_return_bps": -float(stop_loss_bps),
                "exit_reason": "stop",
                "exit_timestamp": row.timestamp,
            }
        if target_price is not None and high >= target_price:
            return {
                "gross_return_bps": float(take_profit_bps),
                "exit_reason": "target",
                "exit_timestamp": row.timestamp,
            }

    close_price = float(hold["close"].iloc[-1])
    return {
        "gross_return_bps": float((close_price / entry_price - 1.0) * 10000.0),
        "exit_reason": "period_close",
        "exit_timestamp": hold["timestamp"].iloc[-1],
    }


def _apply_overlay(
    selected: pd.DataFrame,
    symbol_frames: dict[str, pd.DataFrame],
    *,
    stop_loss_bps: float,
    take_profit_bps: float,
    roundtrip_fee_bps: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in selected.to_dict(orient="records"):
        output = dict(row)
        trade = bool(row.get("rule_trade", False))
        selected_symbols = str(row.get("selected_symbol", "NO_TRADE"))
        if not trade or selected_symbols == "NO_TRADE":
            output.update(
                {
                    "overlay_stop_loss_bps": stop_loss_bps,
                    "overlay_take_profit_bps": take_profit_bps,
                    "overlay_exit_reasons": "NO_TRADE",
                    "overlay_exit_timestamps": "",
                    "overlay_gross_return_bps": 0.0,
                    "rule_return_bps": 0.0,
                    "rule_trade": False,
                }
            )
            rows.append(output)
            continue

        hold_start = pd.Timestamp(row["hold_start"])
        hold_end = pd.Timestamp(row["hold_end"])
        if hold_start.tzinfo is None:
            hold_start = hold_start.tz_localize("UTC")
        if hold_end.tzinfo is None:
            hold_end = hold_end.tz_localize("UTC")

        symbols = [symbol for symbol in selected_symbols.split(",") if symbol and symbol != "NO_TRADE"]
        symbol_results = [
            _simulate_symbol_exit(
                symbol_frames[symbol],
                hold_start=hold_start,
                hold_end=hold_end,
                stop_loss_bps=stop_loss_bps,
                take_profit_bps=take_profit_bps,
            )
            for symbol in symbols
            if symbol in symbol_frames
        ]
        if not symbol_results:
            gross_return_bps = 0.0
            exit_reasons = "missing_data"
            exit_timestamps = ""
        else:
            gross_return_bps = float(pd.Series([item["gross_return_bps"] for item in symbol_results]).mean())
            exit_reasons = ",".join(str(item["exit_reason"]) for item in symbol_results)
            exit_timestamps = ",".join(str(item["exit_timestamp"]) for item in symbol_results)

        output.update(
            {
                "overlay_stop_loss_bps": stop_loss_bps,
                "overlay_take_profit_bps": take_profit_bps,
                "overlay_exit_reasons": exit_reasons,
                "overlay_exit_timestamps": exit_timestamps,
                "overlay_gross_return_bps": gross_return_bps,
                "rule_return_bps": gross_return_bps - roundtrip_fee_bps,
                "rule_trade": bool(symbol_results),
            }
        )
        rows.append(output)
    return pd.DataFrame(rows)


def _reason_counts(rows: pd.DataFrame) -> dict[str, int]:
    counts: dict[str, int] = {}
    for raw in rows.loc[rows["rule_trade"], "overlay_exit_reasons"].astype(str):
        for reason in raw.split(","):
            if not reason:
                continue
            counts[reason] = counts.get(reason, 0) + 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Fixed exit overlay grid for saved monthly rotation selections.")
    parser.add_argument("--candle-dir", type=Path, required=True)
    parser.add_argument("--selected-rows", type=Path, required=True)
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--out", type=Path, default=Path("labs/results/regime_rotation_exit_overlay"))
    parser.add_argument("--stop-loss-bps-values", default="0,1500,2500,3500")
    parser.add_argument("--take-profit-bps-values", default="0,3000,5000,8000")
    parser.add_argument("--roundtrip-fee-bps", type=float, default=20.0)
    parser.add_argument("--starting-cash-usdt", type=float, default=100.0)
    args = parser.parse_args()

    stop_loss_values = _parse_float_values(args.stop_loss_bps_values)
    take_profit_values = _parse_float_values(args.take_profit_bps_values)
    candles = load_compact_candles(args.candle_dir, interval=args.interval)
    candles["timestamp"] = pd.to_datetime(candles["timestamp"], utc=True)
    symbol_frames = {str(symbol): frame.sort_values("timestamp") for symbol, frame in candles.groupby("symbol")}
    selected = pd.read_csv(args.selected_rows)

    args.out.mkdir(parents=True, exist_ok=True)
    frontier_rows: list[dict[str, Any]] = []
    best_rows: pd.DataFrame | None = None
    best_profile: dict[str, Any] | None = None
    for stop_loss_bps in stop_loss_values:
        for take_profit_bps in take_profit_values:
            rows = _apply_overlay(
                selected,
                symbol_frames,
                stop_loss_bps=stop_loss_bps,
                take_profit_bps=take_profit_bps,
                roundtrip_fee_bps=args.roundtrip_fee_bps,
            )
            summary = _summarize(rows, starting_cash=args.starting_cash_usdt)
            summary.pop("equity_rows")
            profile = {
                "stop_loss_bps": stop_loss_bps,
                "take_profit_bps": take_profit_bps,
                **summary,
                "exit_reason_counts": _reason_counts(rows),
            }
            frontier_rows.append(profile)
            if best_profile is None or profile["final_cash_usdt"] > best_profile["final_cash_usdt"]:
                best_profile = profile
                best_rows = rows

    frontier = pd.DataFrame(frontier_rows).sort_values(
        ["final_cash_usdt", "max_drawdown_bps", "trades"], ascending=[False, False, False]
    )
    frontier_path = args.out / "exit_overlay_frontier.csv"
    best_rows_path = args.out / "best_overlay_rows.csv"
    frontier.to_csv(frontier_path, index=False)
    if best_rows is not None:
        best_rows.to_csv(best_rows_path, index=False)

    payload = {
        "status": "research_only_exit_overlay_grid",
        "note": (
            "Fixed stop/target overlay grid for already-selected monthly rotation rows. "
            "Best row is validation-grid diagnostic, not a promoted setting."
        ),
        "config": vars(args)
        | {
            "candle_dir": str(args.candle_dir),
            "selected_rows": str(args.selected_rows),
            "out": str(args.out),
            "stop_loss_bps_values": stop_loss_values,
            "take_profit_bps_values": take_profit_values,
        },
        "best_profile": best_profile,
        "artifacts": {
            "frontier_csv": str(frontier_path),
            "best_overlay_rows_csv": str(best_rows_path),
        },
    }
    (args.out / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
