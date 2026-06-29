from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from quantbot.research.volume_perturbation import load_compact_candles
from test_regime_rotation_baselines import _summarize
from test_regime_rotation_exit_overlay import _apply_overlay
from test_regime_rotation_generalized import _compound_return_bps, _max_drawdown_bps, _parse_float_values


def _profile_key(stop_loss_bps: float, take_profit_bps: float) -> str:
    return f"stop={stop_loss_bps:g},target={take_profit_bps:g}"


def _score_history(
    rows: pd.DataFrame,
    *,
    max_drawdown_weight: float,
    loss_penalty_bps: float,
    min_trades: int,
    low_trade_penalty_bps: float,
) -> dict[str, float]:
    returns = rows["rule_return_bps"]
    trade_count = int(rows["rule_trade"].sum())
    losses = int((returns < 0).sum())
    compounded = _compound_return_bps(returns)
    max_drawdown = _max_drawdown_bps(returns)
    score = (
        compounded
        - abs(max_drawdown) * max_drawdown_weight
        - losses * loss_penalty_bps
        - max(0, min_trades - trade_count) * low_trade_penalty_bps
    )
    return {
        "selection_score": float(score),
        "calibration_compounded_return_bps": float(compounded),
        "calibration_trades": float(trade_count),
        "calibration_losses": float(losses),
        "calibration_max_drawdown_bps": float(max_drawdown),
    }


def _causal_select_exit(
    profile_rows: dict[str, pd.DataFrame],
    *,
    exit_calibration_windows: int,
    max_drawdown_weight: float,
    loss_penalty_bps: float,
    min_trades: int,
    low_trade_penalty_bps: float,
) -> pd.DataFrame:
    starts = sorted(next(iter(profile_rows.values()))["hold_start"].unique().tolist())
    rows: list[dict[str, Any]] = []
    for idx, hold_start in enumerate(starts):
        if idx < exit_calibration_windows:
            continue
        history_starts = starts[idx - exit_calibration_windows : idx]
        selection_rows: list[dict[str, Any]] = []
        for key, frame in profile_rows.items():
            history = frame[frame["hold_start"].isin(history_starts)]
            stop_loss_raw, take_profit_raw = key.split(",")
            stop_loss_bps = float(stop_loss_raw.split("=")[1])
            take_profit_bps = float(take_profit_raw.split("=")[1])
            selection_rows.append(
                {
                    "profile_key": key,
                    "stop_loss_bps": stop_loss_bps,
                    "take_profit_bps": take_profit_bps,
                    **_score_history(
                        history,
                        max_drawdown_weight=max_drawdown_weight,
                        loss_penalty_bps=loss_penalty_bps,
                        min_trades=min_trades,
                        low_trade_penalty_bps=low_trade_penalty_bps,
                    ),
                }
            )
        selection = pd.DataFrame(selection_rows).sort_values(
            ["selection_score", "calibration_compounded_return_bps", "calibration_trades"],
            ascending=[False, False, False],
        )
        chosen = selection.iloc[0].to_dict()
        selected = profile_rows[str(chosen["profile_key"])]
        current = selected[selected["hold_start"] == hold_start].iloc[0].to_dict()
        rows.append({**current, **{f"chosen_{key}": value for key, value in chosen.items()}})
    return pd.DataFrame(rows)


def _string_counts(series: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for key, value in series.value_counts().items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal stop/target selector for saved monthly rotation selections.")
    parser.add_argument("--candle-dir", type=Path, required=True)
    parser.add_argument("--selected-rows", type=Path, required=True)
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--out", type=Path, default=Path("labs/results/regime_rotation_causal_exit_overlay"))
    parser.add_argument("--stop-loss-bps-values", default="0,1500,2500,3500,5000")
    parser.add_argument("--take-profit-bps-values", default="0")
    parser.add_argument("--exit-calibration-windows", type=int, default=6)
    parser.add_argument("--max-drawdown-weight", type=float, default=0.2)
    parser.add_argument("--loss-penalty-bps", type=float, default=150.0)
    parser.add_argument("--min-trades", type=int, default=2)
    parser.add_argument("--low-trade-penalty-bps", type=float, default=250.0)
    parser.add_argument("--roundtrip-fee-bps", type=float, default=20.0)
    parser.add_argument("--starting-cash-usdt", type=float, default=100.0)
    args = parser.parse_args()

    stop_loss_values = _parse_float_values(args.stop_loss_bps_values)
    take_profit_values = _parse_float_values(args.take_profit_bps_values)
    candles = load_compact_candles(args.candle_dir, interval=args.interval)
    candles["timestamp"] = pd.to_datetime(candles["timestamp"], utc=True)
    symbol_frames = {str(symbol): frame.sort_values("timestamp") for symbol, frame in candles.groupby("symbol")}
    selected = pd.read_csv(args.selected_rows)

    profile_rows: dict[str, pd.DataFrame] = {}
    for stop_loss_bps in stop_loss_values:
        for take_profit_bps in take_profit_values:
            profile_rows[_profile_key(stop_loss_bps, take_profit_bps)] = _apply_overlay(
                selected,
                symbol_frames,
                stop_loss_bps=stop_loss_bps,
                take_profit_bps=take_profit_bps,
                roundtrip_fee_bps=args.roundtrip_fee_bps,
            )

    causal = _causal_select_exit(
        profile_rows,
        exit_calibration_windows=args.exit_calibration_windows,
        max_drawdown_weight=args.max_drawdown_weight,
        loss_penalty_bps=args.loss_penalty_bps,
        min_trades=args.min_trades,
        low_trade_penalty_bps=args.low_trade_penalty_bps,
    )
    summary = _summarize(causal, starting_cash=args.starting_cash_usdt)
    equity_rows = summary.pop("equity_rows")

    args.out.mkdir(parents=True, exist_ok=True)
    selected_path = args.out / "causal_exit_selected_rows.csv"
    equity_path = args.out / "causal_exit_equity.csv"
    causal.to_csv(selected_path, index=False)
    pd.DataFrame(equity_rows).to_csv(equity_path, index=False)

    payload = {
        "status": "research_only_causal_exit_overlay",
        "note": (
            "Selects stop/target overlay using prior selected monthly windows only. "
            "Entry rows are assumed to come from an already-causal selector."
        ),
        "config": vars(args)
        | {
            "candle_dir": str(args.candle_dir),
            "selected_rows": str(args.selected_rows),
            "out": str(args.out),
            "stop_loss_bps_values": stop_loss_values,
            "take_profit_bps_values": take_profit_values,
        },
        "summary": summary,
        "chosen_profile_counts": _string_counts(causal["chosen_profile_key"]),
        "artifacts": {
            "causal_exit_selected_rows_csv": str(selected_path),
            "causal_exit_equity_csv": str(equity_path),
        },
    }
    (args.out / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
