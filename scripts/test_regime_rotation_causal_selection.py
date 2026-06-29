from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from test_regime_rotation_baselines import _evaluate_monthly, _summarize
from quantbot.research.volume_perturbation import load_compact_candles


def _compound_return_bps(returns: pd.Series) -> float:
    cash = 1.0
    for value in returns.astype(float):
        cash *= 1.0 + value / 10000.0
    return float((cash - 1.0) * 10000.0)


def _max_drawdown_bps(returns: pd.Series) -> float:
    cash = 1.0
    peak = 1.0
    max_drawdown = 0.0
    for value in returns.astype(float):
        cash *= 1.0 + value / 10000.0
        peak = max(peak, cash)
        max_drawdown = min(max_drawdown, (cash / peak - 1.0) * 10000.0)
    return float(max_drawdown)


def _selection_score(history: pd.DataFrame, *, min_trades: int) -> float:
    trade_count = int(history["rule_trade"].sum())
    return_bps = _compound_return_bps(history["rule_return_bps"])
    drawdown_penalty = abs(_max_drawdown_bps(history["rule_return_bps"])) * 0.20
    low_trade_penalty = max(0, min_trades - trade_count) * 250.0
    loss_penalty = int((history["rule_return_bps"] < 0).sum()) * 150.0
    return return_bps - drawdown_penalty - low_trade_penalty - loss_penalty


def _build_candidate_rows(
    candles: pd.DataFrame,
    *,
    formation_days_values: list[float],
    start: str,
    end: str,
    min_symbol_rows: int,
    min_window_rows: int,
    roundtrip_fee_bps: float,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for formation_days in formation_days_values:
        momentum, _ = _evaluate_monthly(
            candles,
            start=start,
            end=end,
            formation_days=formation_days,
            min_symbol_rows=min_symbol_rows,
            min_window_rows=min_window_rows,
            roundtrip_fee_bps=roundtrip_fee_bps,
        )
        momentum["formation_days"] = formation_days
        frames.append(momentum)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(["hold_start", "formation_days"]).reset_index(drop=True)


def _causal_select(
    candidates: pd.DataFrame,
    *,
    calibration_windows: int,
    min_calibration_trades: int,
    include_no_trade_candidate: bool,
) -> pd.DataFrame:
    starts = sorted(candidates["hold_start"].unique().tolist())
    rows: list[dict[str, Any]] = []
    for idx, hold_start in enumerate(starts):
        if idx < calibration_windows:
            continue
        history_starts = starts[idx - calibration_windows : idx]
        history = candidates[candidates["hold_start"].isin(history_starts)].copy()
        validation = candidates[candidates["hold_start"] == hold_start].copy()
        selection_rows: list[dict[str, Any]] = []
        for formation_days, group in history.groupby("formation_days"):
            selection_rows.append(
                {
                    "formation_days": float(formation_days),
                    "selection_score": _selection_score(group, min_trades=min_calibration_trades),
                    "calibration_compounded_return_bps": _compound_return_bps(group["rule_return_bps"]),
                    "calibration_trades": int(group["rule_trade"].sum()),
                    "calibration_losses": int((group["rule_return_bps"] < 0).sum()),
                    "calibration_max_drawdown_bps": _max_drawdown_bps(group["rule_return_bps"]),
                }
            )
        if include_no_trade_candidate:
            selection_rows.append(
                {
                    "formation_days": 0.0,
                    "selection_score": 0.0,
                    "calibration_compounded_return_bps": 0.0,
                    "calibration_trades": 0,
                    "calibration_losses": 0,
                    "calibration_max_drawdown_bps": 0.0,
                }
            )
        selection = pd.DataFrame(selection_rows).sort_values(
            ["selection_score", "calibration_compounded_return_bps", "calibration_trades"],
            ascending=[False, False, False],
        )
        chosen = selection.iloc[0].to_dict()
        if float(chosen["formation_days"]) == 0.0:
            selected = validation.iloc[0].to_dict()
            selected.update(
                {
                    "formation_days": 0.0,
                    "selected_symbol": "NO_TRADE",
                    "selected_formation_bps": 0.0,
                    "selected_hold_bps": 0.0,
                    "rule_trade": False,
                    "rule_return_bps": 0.0,
                }
            )
        else:
            selected = validation[validation["formation_days"] == float(chosen["formation_days"])].iloc[0].to_dict()
        rows.append({**selected, **{f"chosen_{key}": value for key, value in chosen.items()}})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal selector for monthly regime momentum formation windows.")
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--out", type=Path, default=Path("labs/results/regime_rotation_causal_selection"))
    parser.add_argument("--start", default="2024-10-01T00:00:00Z")
    parser.add_argument("--end", default="2026-06-23T07:45:00Z")
    parser.add_argument("--formation-days-values", default="30,45,60,90")
    parser.add_argument("--calibration-windows", type=int, default=6)
    parser.add_argument("--min-calibration-trades", type=int, default=2)
    parser.add_argument("--min-symbol-rows", type=int, default=180000)
    parser.add_argument("--min-window-rows", type=int, default=1000)
    parser.add_argument("--roundtrip-fee-bps", type=float, default=20.0)
    parser.add_argument("--starting-cash-usdt", type=float, default=100.0)
    parser.add_argument("--no-no-trade-candidate", action="store_true")
    args = parser.parse_args()

    formation_days_values = [float(value.strip()) for value in args.formation_days_values.split(",") if value.strip()]
    candles = load_compact_candles(args.candle_dir, interval=args.interval)
    candles["timestamp"] = pd.to_datetime(candles["timestamp"], utc=True)
    candidates = _build_candidate_rows(
        candles,
        formation_days_values=formation_days_values,
        start=args.start,
        end=args.end,
        min_symbol_rows=args.min_symbol_rows,
        min_window_rows=args.min_window_rows,
        roundtrip_fee_bps=args.roundtrip_fee_bps,
    )
    selected = _causal_select(
        candidates,
        calibration_windows=args.calibration_windows,
        min_calibration_trades=args.min_calibration_trades,
        include_no_trade_candidate=not args.no_no_trade_candidate,
    )
    summary = _summarize(selected, starting_cash=args.starting_cash_usdt)
    equity_rows = summary.pop("equity_rows")

    args.out.mkdir(parents=True, exist_ok=True)
    candidates_path = args.out / "formation_candidate_rows.csv"
    selected_path = args.out / "causal_selected_rows.csv"
    equity_path = args.out / "causal_equity.csv"
    candidates.to_csv(candidates_path, index=False)
    selected.to_csv(selected_path, index=False)
    pd.DataFrame(equity_rows).to_csv(equity_path, index=False)

    payload = {
        "status": "research_only_causal_parameter_selection",
        "note": "Selects monthly regime-momentum formation windows using prior months only; paper/research only.",
        "config": vars(args) | {"candle_dir": str(args.candle_dir), "out": str(args.out)},
        "summary": summary,
        "artifacts": {
            "formation_candidate_rows_csv": str(candidates_path),
            "causal_selected_rows_csv": str(selected_path),
            "causal_equity_csv": str(equity_path),
        },
    }
    (args.out / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()

