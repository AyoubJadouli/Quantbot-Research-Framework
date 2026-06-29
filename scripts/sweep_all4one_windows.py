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


FIXED_THRESHOLD = {
    "min_buy_probability": 0.60,
    "min_symbol_probability": 0.40,
    "min_predicted_net_bps": 240.0,
}


def _parse_floats(raw: str) -> list[float]:
    return [float(part.strip()) for part in raw.split(",") if part.strip()]


def _fold_ends(
    candle_dir: Path,
    interval: str,
    *,
    folds: int,
    config: All4OneConfig,
) -> list[pd.Timestamp]:
    candles = load_compact_candles(candle_dir, interval=interval)
    start = pd.Timestamp(candles["timestamp"].min()).tz_convert("UTC")
    end = pd.Timestamp(candles["timestamp"].max()).tz_convert("UTC")
    step = pd.Timedelta(days=30.4375 * config.validation_months)
    min_end = start + pd.Timedelta(days=30.4375 * (config.train_months + config.validation_months))
    min_end += pd.Timedelta(hours=config.dip_lookback_hours + 24)
    ends: list[pd.Timestamp] = []
    current = end
    while current >= min_end and len(ends) < folds:
        ends.append(current)
        current -= step
    return sorted(ends)


def _read_trades(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        trades = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    return trades


def _aggregate(rows: list[dict[str, Any]], *, starting_cash: float) -> dict[str, Any]:
    returns = np.array([float(row["return_bps"]) for row in rows], dtype=float)
    holds = np.array([float(row["equal_weight_hold_bps"]) for row in rows], dtype=float)
    fills = int(sum(int(row["fills"]) for row in rows))
    wins = int(sum(int(row["wins"]) for row in rows))
    losses = int(sum(int(row["losses"]) for row in rows))
    compounded_return_bps = float((np.prod(1.0 + returns / 10000.0) - 1.0) * 10000.0)
    compounded_hold_bps = float((np.prod(1.0 + holds / 10000.0) - 1.0) * 10000.0)
    return {
        "folds": len(rows),
        "positive_return_folds": int(sum(returns > 0.0)),
        "positive_vs_hold_folds": int(sum((returns - holds) > 0.0)),
        "fills": fills,
        "wins": wins,
        "losses": losses,
        "win_rate": float(wins / fills) if fills else 0.0,
        "compounded_return_bps": compounded_return_bps,
        "final_cash_if_compounded_usdt": float(starting_cash * (1.0 + compounded_return_bps / 10000.0)),
        "compounded_equal_weight_hold_bps": compounded_hold_bps,
        "compounded_return_minus_hold_bps": compounded_return_bps - compounded_hold_bps,
        "worst_fold_return_bps": float(returns.min()) if len(returns) else 0.0,
        "best_fold_return_bps": float(returns.max()) if len(returns) else 0.0,
        "avg_return_bps": float(returns.mean()) if len(returns) else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Research-only All4One dip/sell/stop window sweep.")
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one_window_sweep"))
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--train-months", type=float, default=9.0)
    parser.add_argument("--calibration-months", type=float, default=1.0)
    parser.add_argument("--validation-months", type=float, default=1.0)
    parser.add_argument("--buy-hours", default="0.5,1,2,4,6,8,12,18,24")
    parser.add_argument("--sell-hours", default="6,12,24,48")
    parser.add_argument("--stop-loss-bps", default="140,220,260")
    parser.add_argument("--min-exit-bps", type=float, default=80.0)
    parser.add_argument("--max-target-bps", type=float, default=260.0)
    parser.add_argument("--min-sell-continue-probability", type=float, default=0.75)
    parser.add_argument("--max-dip-distance-bps", type=float, default=30.0)
    parser.add_argument("--max-trades-per-day", type=int, default=4)
    parser.add_argument("--min-buy-probability", type=float, default=0.60)
    parser.add_argument("--min-symbol-probability", type=float, default=0.40)
    parser.add_argument("--min-predicted-net-bps", type=float, default=240.0)
    parser.add_argument("--max-candidates", type=int, default=0)
    parser.add_argument("--model-max-iter", type=int, default=120)
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()

    base = replace(
        All4OneConfig(),
        train_months=args.train_months,
        calibration_months=args.calibration_months,
        validation_months=args.validation_months,
        max_dip_distance_bps=args.max_dip_distance_bps,
        min_exit_net_bps=args.min_exit_bps,
        max_target_net_bps=args.max_target_bps,
        max_trades_per_day=args.max_trades_per_day,
        min_sell_continue_probability=args.min_sell_continue_probability,
        model_max_iter=args.model_max_iter,
    )
    fixed_threshold = {
        "min_buy_probability": args.min_buy_probability,
        "min_symbol_probability": args.min_symbol_probability,
        "min_predicted_net_bps": args.min_predicted_net_bps,
    }
    candidates: list[All4OneConfig] = []
    for buy_hours in _parse_floats(args.buy_hours):
        for sell_hours in _parse_floats(args.sell_hours):
            for stop_loss_bps in _parse_floats(args.stop_loss_bps):
                candidates.append(
                    replace(
                        base,
                        dip_lookback_hours=buy_hours,
                        peak_window_hours=sell_hours,
                        sell_lookahead_hours=min(2.0, sell_hours),
                        stop_loss_bps=stop_loss_bps,
                    )
                )
    if args.max_candidates > 0:
        candidates = candidates[: args.max_candidates]

    args.out.mkdir(parents=True, exist_ok=True)
    aggregate_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    for candidate_id, config in enumerate(candidates, start=1):
        fold_ends = _fold_ends(args.candle_dir, args.interval, folds=args.folds, config=config)
        rows: list[dict[str, Any]] = []
        for fold_number, end_ts in enumerate(fold_ends, start=1):
            fold_dir = args.out / f"candidate_{candidate_id:03d}" / f"fold_{fold_number:02d}_{end_ts:%Y%m%d}"
            summary = run_all4one_research(
                candle_dir=args.candle_dir,
                out_dir=fold_dir,
                interval=args.interval,
                config=config,
                end_timestamp=end_ts,
                fixed_threshold=fixed_threshold,
                write_plots=not args.skip_plots,
                write_predictions=False,
            )
            trades = _read_trades(fold_dir / "validation_trades.csv")
            exit_reasons = trades["exit_reason"].value_counts().to_dict() if "exit_reason" in trades else {}
            row = {
                "candidate_id": candidate_id,
                "fold": fold_number,
                "fold_dir": str(fold_dir),
                "validation_start": summary["split"]["validation_start"],
                "validation_end": summary["split"]["validation_end"],
                "dip_lookback_hours": config.dip_lookback_hours,
                "peak_window_hours": config.peak_window_hours,
                "stop_loss_bps": config.stop_loss_bps,
                "return_bps": float(summary["paper_account"]["return_bps"]),
                "equal_weight_hold_bps": float(summary["paper_trades"]["equal_weight_hold_bps"]),
                "fills": int(summary["paper_trades"]["fills"]),
                "wins": int(summary["paper_trades"]["wins"]),
                "losses": int(summary["paper_trades"]["losses"]),
                "win_rate": float(summary["paper_trades"]["win_rate"]),
                "stop_loss_exits": int(exit_reasons.get("stop_loss", 0)),
                "target_hit_exits": int(exit_reasons.get("target_hit", 0)),
                "sell_model_exits": int(exit_reasons.get("sell_model", 0)),
                "timeout_exits": int(exit_reasons.get("timeout_close", 0)),
            }
            rows.append(row)
            fold_rows.append(row)
        aggregate = {
            "candidate_id": candidate_id,
            "dip_lookback_hours": config.dip_lookback_hours,
            "peak_window_hours": config.peak_window_hours,
            "stop_loss_bps": config.stop_loss_bps,
            **_aggregate(rows, starting_cash=config.starting_cash_usdt),
            "stop_loss_exits": int(sum(row["stop_loss_exits"] for row in rows)),
            "target_hit_exits": int(sum(row["target_hit_exits"] for row in rows)),
            "sell_model_exits": int(sum(row["sell_model_exits"] for row in rows)),
            "timeout_exits": int(sum(row["timeout_exits"] for row in rows)),
        }
        aggregate_rows.append(aggregate)
        print(
            "candidate={candidate_id:03d} buy_h={buy:g} sell_h={sell:g} sl={sl:g} "
            "return_bps={ret:.2f} fills={fills} win_rate={win:.2%}".format(
                candidate_id=candidate_id,
                buy=config.dip_lookback_hours,
                sell=config.peak_window_hours,
                sl=config.stop_loss_bps,
                ret=aggregate["compounded_return_bps"],
                fills=aggregate["fills"],
                win=aggregate["win_rate"],
            ),
            flush=True,
        )

    aggregate_frame = pd.DataFrame(aggregate_rows).sort_values(
        ["compounded_return_bps", "positive_return_folds", "win_rate"],
        ascending=[False, False, False],
    )
    fold_frame = pd.DataFrame(fold_rows)
    aggregate_frame.to_csv(args.out / "window_sweep_summary.csv", index=False)
    fold_frame.to_csv(args.out / "window_sweep_folds.csv", index=False)
    best = aggregate_frame.iloc[0].to_dict() if not aggregate_frame.empty else {}
    result = {
        "selection_warning": (
            "Research-only paper simulation. Candidates are selected on the tested folds and require "
            "fresh out-of-sample confirmation before promotion."
        ),
        "config": {
            "fixed_threshold": FIXED_THRESHOLD,
            "effective_fixed_threshold": fixed_threshold,
            "base_config": asdict(base),
            "buy_hours": _parse_floats(args.buy_hours),
            "sell_hours": _parse_floats(args.sell_hours),
            "stop_loss_bps": _parse_floats(args.stop_loss_bps),
            "folds": args.folds,
            "max_candidates": args.max_candidates,
        },
        "best": best,
        "artifacts": {
            "summary_csv": str(args.out / "window_sweep_summary.csv"),
            "folds_csv": str(args.out / "window_sweep_folds.csv"),
        },
    }
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
