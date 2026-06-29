from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantbot.research.all4one import All4OneConfig, run_all4one_research
from quantbot.research.volume_perturbation import load_compact_candles


CHAMPION_THRESHOLD = {
    "min_buy_probability": 0.60,
    "min_symbol_probability": 0.40,
    "min_predicted_net_bps": 240.0,
}


def _champion_config(*, train_months: float, calibration_months: float, validation_months: float) -> All4OneConfig:
    return replace(
        All4OneConfig(),
        train_months=train_months,
        calibration_months=calibration_months,
        validation_months=validation_months,
        max_dip_distance_bps=30.0,
        stop_loss_bps=260.0,
        min_exit_net_bps=80.0,
        max_target_net_bps=260.0,
        max_trades_per_day=4,
        min_sell_continue_probability=0.75,
    )


def _read_trades(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    if "entry_timestamp" in frame:
        frame["entry_timestamp"] = pd.to_datetime(frame["entry_timestamp"], utc=True)
    if "exit_timestamp" in frame:
        frame["exit_timestamp"] = pd.to_datetime(frame["exit_timestamp"], utc=True)
    return frame


def _trade_risk_metrics(trades: pd.DataFrame, *, starting_cash: float) -> dict[str, float]:
    if trades.empty:
        return {
            "realized_loss_bps": 0.0,
            "worst_trade_bps": 0.0,
            "max_drawdown_bps": 0.0,
            "fills_per_day": 0.0,
        }
    equity = pd.concat(
        [
            pd.Series([starting_cash]),
            trades["cash_after_usdt"].astype(float),
        ],
        ignore_index=True,
    )
    running_peak = equity.cummax()
    drawdown_bps = (equity / running_peak - 1.0) * 10000.0
    span_days = max(
        1.0,
        (
            pd.Timestamp(trades["exit_timestamp"].max()) - pd.Timestamp(trades["entry_timestamp"].min())
        ).total_seconds()
        / 86400.0,
    )
    return {
        "realized_loss_bps": float((-trades.loc[trades["net_bps"] < 0.0, "net_bps"]).sum()),
        "worst_trade_bps": float(trades["net_bps"].min()),
        "max_drawdown_bps": float(drawdown_bps.min()),
        "fills_per_day": float(len(trades) / span_days),
    }


def _fold_ends(candle_dir: Path, interval: str, *, folds: int | None, all_folds: bool, config: All4OneConfig) -> list[pd.Timestamp]:
    candles = load_compact_candles(candle_dir, interval=interval)
    start = pd.Timestamp(candles["timestamp"].min()).tz_convert("UTC")
    end = pd.Timestamp(candles["timestamp"].max()).tz_convert("UTC")
    step = pd.Timedelta(days=30.4375 * config.validation_months)
    min_end = start + pd.Timedelta(days=30.4375 * (config.train_months + config.validation_months)) + pd.Timedelta(
        hours=config.dip_lookback_hours + 24
    )
    ends: list[pd.Timestamp] = []
    current = end
    while current >= min_end:
        ends.append(current)
        current -= step
        if not all_folds and folds is not None and len(ends) >= folds:
            break
    return sorted(ends)


def _aggregate(rows: list[dict[str, Any]], *, starting_cash: float) -> dict[str, Any]:
    if not rows:
        return {}
    returns = np.array([float(row["return_bps"]) for row in rows], dtype=float)
    holds = np.array(
        [
            float(row["equal_weight_hold_bps"])
            for row in rows
            if row.get("equal_weight_hold_bps") is not None
        ],
        dtype=float,
    )
    compounded_return_bps = float((np.prod(1.0 + returns / 10000.0) - 1.0) * 10000.0)
    compounded_hold_bps = float((np.prod(1.0 + holds / 10000.0) - 1.0) * 10000.0) if len(holds) else None
    fills = int(sum(int(row["fills"]) for row in rows))
    wins = int(sum(int(row["wins"]) for row in rows))
    losses = int(sum(int(row["losses"]) for row in rows))
    return {
        "folds": len(rows),
        "positive_return_folds": int(sum(float(row["return_bps"]) > 0.0 for row in rows)),
        "positive_vs_hold_folds": int(
            sum(
                row.get("return_minus_equal_hold_bps") is not None
                and float(row["return_minus_equal_hold_bps"]) > 0.0
                for row in rows
            )
        ),
        "fills": fills,
        "wins": wins,
        "losses": losses,
        "win_rate": float(wins / fills) if fills else 0.0,
        "compounded_return_bps": compounded_return_bps,
        "final_cash_if_compounded_usdt": float(starting_cash * (1.0 + compounded_return_bps / 10000.0)),
        "compounded_equal_weight_hold_bps": compounded_hold_bps,
        "compounded_return_minus_hold_bps": compounded_return_bps - compounded_hold_bps
        if compounded_hold_bps is not None
        else None,
        "realized_loss_bps": float(sum(float(row["realized_loss_bps"]) for row in rows)),
        "worst_trade_bps": float(min(float(row["worst_trade_bps"]) for row in rows)),
        "worst_fold_return_bps": float(min(returns)),
        "best_fold_return_bps": float(max(returns)),
        "average_fills_per_day": float(np.mean([float(row["fills_per_day"]) for row in rows])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one_walkforward_sl_supervisor/frozen_champion"))
    parser.add_argument("--folds", type=int, default=6)
    parser.add_argument("--all-folds", action="store_true")
    parser.add_argument("--train-months", type=float, default=9.0)
    parser.add_argument("--calibration-months", type=float, default=1.0)
    parser.add_argument("--validation-months", type=float, default=1.0)
    parser.add_argument("--model-max-iter", type=int, default=180)
    parser.add_argument("--min-buy-after-trough-bars", type=int, default=0)
    parser.add_argument("--max-buy-after-trough-bars", type=int, default=None)
    parser.add_argument("--sell-before-peak-bars", type=int, default=0)
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()

    config = _champion_config(
        train_months=args.train_months,
        calibration_months=args.calibration_months,
        validation_months=args.validation_months,
    )
    config = replace(
        config,
        model_max_iter=args.model_max_iter,
        min_buy_after_trough_bars=args.min_buy_after_trough_bars,
        max_buy_after_trough_bars=args.max_buy_after_trough_bars,
        sell_before_peak_bars=args.sell_before_peak_bars,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    fold_ends = _fold_ends(
        args.candle_dir,
        args.interval,
        folds=args.folds,
        all_folds=args.all_folds,
        config=config,
    )
    rows: list[dict[str, Any]] = []
    all_trades: list[pd.DataFrame] = []
    for fold_number, end_ts in enumerate(fold_ends, start=1):
        fold_dir = args.out / f"fold_{fold_number:02d}_{end_ts.strftime('%Y%m%d')}"
        summary = run_all4one_research(
            candle_dir=args.candle_dir,
            out_dir=fold_dir,
            interval=args.interval,
            config=config,
            end_timestamp=end_ts,
            fixed_threshold=CHAMPION_THRESHOLD,
            write_plots=not args.skip_plots,
            write_predictions=True,
        )
        trades = _read_trades(fold_dir / "validation_trades.csv")
        risk = _trade_risk_metrics(trades, starting_cash=config.starting_cash_usdt)
        if not trades.empty:
            trades.insert(0, "fold", fold_number)
            all_trades.append(trades)
        account = summary["paper_account"]
        paper = summary["paper_trades"]
        row = {
            "fold": fold_number,
            "fold_dir": str(fold_dir),
            "validation_start": summary["split"]["validation_start"],
            "validation_end": summary["split"]["validation_end"],
            "return_bps": float(account["return_bps"]),
            "final_cash_usdt": float(account["final_cash_usdt"]),
            "equal_weight_hold_bps": paper["equal_weight_hold_bps"],
            "return_minus_equal_hold_bps": paper["return_minus_equal_hold_bps"],
            "fills": int(paper["fills"]),
            "wins": int(paper["wins"]),
            "losses": int(paper["losses"]),
            "win_rate": float(paper["win_rate"]),
            "avg_net_bps": float(paper["avg_net_bps"]),
            **risk,
        }
        rows.append(row)
        print(
            "fold={fold} end={end} return_bps={ret:.2f} hold_bps={hold} fills={fills} wins={wins} losses={losses}".format(
                fold=fold_number,
                end=end_ts.date(),
                ret=row["return_bps"],
                hold=f"{row['equal_weight_hold_bps']:.2f}" if row["equal_weight_hold_bps"] is not None else "NA",
                fills=row["fills"],
                wins=row["wins"],
                losses=row["losses"],
            ),
            flush=True,
        )

    fold_frame = pd.DataFrame(rows)
    fold_frame.to_csv(args.out / "fold_summary.csv", index=False)
    if all_trades:
        pd.concat(all_trades, ignore_index=True).to_csv(args.out / "all_trades.csv", index=False)
    else:
        pd.DataFrame().to_csv(args.out / "all_trades.csv", index=False)
    result = {
        "strategy": "all4one_frozen_champion_walkforward",
        "status": "research_only_paper_test",
        "config": asdict(config),
        "fixed_threshold": CHAMPION_THRESHOLD,
        "folds": rows,
        "aggregate": _aggregate(rows, starting_cash=config.starting_cash_usdt),
        "artifacts": {
            "fold_summary_csv": str(args.out / "fold_summary.csv"),
            "all_trades_csv": str(args.out / "all_trades.csv"),
            "fold_dirs": [str(args.out / f"fold_{idx:02d}_{end_ts.strftime('%Y%m%d')}") for idx, end_ts in enumerate(fold_ends, start=1)],
        },
        "note": "Frozen champion walk-forward benchmark. No top-layer SL model is promoted by this test.",
    }
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"aggregate": result["aggregate"], "summary": str(args.out / "summary.json")}, indent=2))


if __name__ == "__main__":
    main()
