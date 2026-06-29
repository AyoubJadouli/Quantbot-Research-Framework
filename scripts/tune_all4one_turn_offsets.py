from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pandas as pd

from quantbot.research.all4one import (
    All4OneConfig,
    _choose_thresholds,
    _fit_models,
    _hold_bps,
    _predict,
    _simulate_predictions,
    build_all4one_dataset,
    run_all4one_research,
)
from quantbot.research.volume_perturbation import load_compact_candles


def _score(summary: dict[str, Any]) -> float:
    trades = summary["paper_trades"]
    account = summary["paper_account"]
    metrics = summary["metrics"]
    fills = int(trades["fills"])
    return (
        float(account["return_bps"])
        + float(trades["win_rate"]) * 2000.0
        + float(metrics["validation_buy_precision"]) * 1500.0
        - max(0, 30 - fills) * 80.0
        - max(0.0, -float(trades["return_minus_equal_hold_bps"])) * 0.2
    )


def _split_bounds(
    candles: pd.DataFrame,
    config: All4OneConfig,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = pd.Timestamp(candles["timestamp"].max()).tz_convert("UTC")
    validation_start = end - pd.Timedelta(days=30.4375 * config.validation_months)
    train_start = validation_start - pd.Timedelta(days=30.4375 * config.train_months)
    calibration_start = validation_start - pd.Timedelta(days=30.4375 * config.calibration_months)
    return train_start, calibration_start, validation_start, end


def _trade_summary(trades: pd.DataFrame, config: All4OneConfig) -> dict[str, Any]:
    fills = int(len(trades))
    wins = int(trades["is_win"].sum()) if fills else 0
    final_cash = float(trades["cash_after_usdt"].iloc[-1]) if fills else config.starting_cash_usdt
    return {
        "fills": fills,
        "wins": wins,
        "losses": fills - wins,
        "win_rate": float(wins / fills) if fills else 0.0,
        "avg_net_bps": float(trades["net_bps"].mean()) if fills else 0.0,
        "gross_sum_net_bps": float(trades["net_bps"].sum()) if fills else 0.0,
        "final_cash_usdt": final_cash,
        "return_bps": (final_cash / config.starting_cash_usdt - 1.0) * 10000.0,
        "exit_reasons": trades["exit_reason"].value_counts().to_dict() if fills else {},
    }


def _run_total_period_diagnostic(
    *,
    candle_dir: Path,
    out_dir: Path,
    config: All4OneConfig,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    candles = load_compact_candles(candle_dir, interval="5m")
    symbols = sorted(candles["symbol"].unique().tolist())
    train_start, calibration_start, validation_start, end = _split_bounds(candles, config)
    warmup = pd.Timedelta(hours=config.dip_lookback_hours + 24)
    candles = candles[
        (candles["timestamp"] >= train_start - warmup) & (candles["timestamp"] <= end)
    ].copy()
    dataset, long_features, feature_columns = build_all4one_dataset(
        candles,
        config,
        symbols=symbols,
    )

    train_full = dataset[
        (dataset["timestamp"] >= train_start) & (dataset["timestamp"] < validation_start)
    ].copy()
    model_train = train_full[train_full["timestamp"] < calibration_start].copy()
    calibration = train_full[train_full["timestamp"] >= calibration_start].copy()
    total = dataset[(dataset["timestamp"] >= train_start) & (dataset["timestamp"] <= end)].copy()

    inner_models = _fit_models(model_train, long_features, feature_columns, config)
    calibration_predictions = _predict(calibration, inner_models, feature_columns, config)
    threshold = _choose_thresholds(calibration_predictions, long_features, inner_models, config)
    final_models = _fit_models(train_full, long_features, feature_columns, config)
    total_predictions = _predict(total, final_models, feature_columns, config)
    total_trades = _simulate_predictions(
        total_predictions,
        long_features,
        final_models,
        min_buy_probability=threshold["min_buy_probability"],
        min_symbol_probability=threshold["min_symbol_probability"],
        min_predicted_net_bps=threshold["min_predicted_net_bps"],
        config=config,
    )
    total_trades.to_csv(out_dir / "total_period_trades.csv", index=False)
    hold_bps = _hold_bps(candles, train_start, end)
    summary = {
        "note": (
            "Total-period diagnostic includes in-sample train/calibration rows; "
            "use validation metrics for out-of-sample evidence."
        ),
        "split": {
            "train_start": train_start.isoformat(),
            "calibration_start": calibration_start.isoformat(),
            "validation_start": validation_start.isoformat(),
            "end": end.isoformat(),
        },
        "threshold": threshold,
        "config": asdict(config),
        "paper_trades": _trade_summary(total_trades, config),
        "equal_weight_hold_bps": hold_bps,
        "artifacts": {"total_period_trades_csv": str(out_dir / "total_period_trades.csv")},
    }
    summary["return_minus_equal_hold_bps"] = (
        summary["paper_trades"]["return_bps"] - hold_bps if hold_bps is not None else None
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candle-dir",
        type=Path,
        default=Path("data/klines/public_2y_top_halal_5m"),
    )
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one_5m_turn_offsets"))
    parser.add_argument("--model-max-iter", type=int, default=45)
    parser.add_argument("--max-sell-training-entries", type=int, default=300)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    trials_dir = args.out / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)

    base = All4OneConfig(
        max_dip_distance_bps=30.0,
        min_future_net_bps=35.0,
        max_success_drawdown_bps=220.0,
        stop_loss_bps=260.0,
        min_exit_net_bps=80.0,
        max_target_net_bps=260.0,
        max_trades_per_day=4,
        min_sell_continue_probability=0.75,
        min_buy_probability_grid=(0.35, 0.45, 0.55, 0.60),
        min_symbol_probability_grid=(0.15, 0.25, 0.35, 0.40),
        min_predicted_net_bps_grid=(80.0, 140.0, 200.0, 240.0),
        model_max_iter=args.model_max_iter,
        max_sell_training_entries=args.max_sell_training_entries,
    )
    offset_points = [
        (0, None, 0),
        (1, 6, 1),
        (1, 12, 2),
        (2, 8, 2),
        (2, 12, 3),
        (3, 18, 3),
        (6, 24, 6),
    ]

    rows: list[dict[str, Any]] = []
    best: tuple[float, dict[str, Any], Path, All4OneConfig] | None = None
    for trial_id, (min_after, max_after, sell_before) in enumerate(offset_points):
        config = replace(
            base,
            min_buy_after_trough_bars=min_after,
            max_buy_after_trough_bars=max_after,
            sell_before_peak_bars=sell_before,
        )
        trial_path = trials_dir / f"trial_{trial_id:03d}"
        print(
            "trial",
            trial_id,
            {
                "min_buy_after_trough_bars": min_after,
                "max_buy_after_trough_bars": max_after,
                "sell_before_peak_bars": sell_before,
            },
            flush=True,
        )
        try:
            summary = run_all4one_research(
                candle_dir=args.candle_dir,
                out_dir=trial_path,
                config=config,
                write_plots=False,
                write_predictions=False,
            )
        except ValueError as exc:
            rows.append(
                {"trial": trial_id, "status": "skipped", "error": str(exc), **asdict(config)}
            )
            continue
        score = _score(summary)
        row = {
            "trial": trial_id,
            "status": "ok",
            "score": score,
            "validation_buy_precision": summary["metrics"]["validation_buy_precision"],
            "validation_auc": summary["metrics"]["validation_auc"],
            "paper_return_bps": summary["paper_account"]["return_bps"],
            "final_cash_usdt": summary["paper_account"]["final_cash_usdt"],
            "fills": summary["paper_trades"]["fills"],
            "wins": summary["paper_trades"]["wins"],
            "losses": summary["paper_trades"]["losses"],
            "win_rate": summary["paper_trades"]["win_rate"],
            "avg_net_bps": summary["paper_trades"]["avg_net_bps"],
            "return_minus_equal_hold_bps": summary["paper_trades"]["return_minus_equal_hold_bps"],
            **summary["threshold"],
            **asdict(config),
        }
        rows.append(row)
        print(
            "result",
            {
                "return_bps": row["paper_return_bps"],
                "fills": row["fills"],
                "win_rate": row["win_rate"],
                "precision": row["validation_buy_precision"],
            },
            flush=True,
        )
        if best is None or score > best[0]:
            best = (score, summary, trial_path, config)

    trials = pd.DataFrame(rows)
    trials_csv = args.out / "turn_offset_trials.csv"
    trials.to_csv(trials_csv, index=False)
    if best is None:
        raise SystemExit("no feasible turn-offset trial")

    _, selected_summary, selected_path, selected_config = best
    selected_out = args.out / "selected"
    if selected_out.exists():
        shutil.rmtree(selected_out)
    shutil.copytree(selected_path, selected_out)
    total_summary = _run_total_period_diagnostic(
        candle_dir=args.candle_dir,
        out_dir=args.out / "total_period",
        config=selected_config,
    )
    selected_summary = json.loads((selected_out / "summary.json").read_text(encoding="utf-8"))
    selected_summary["turn_offset_optimizer"] = {
        "selection": (
            "validation paper score with offset labels and class-imbalance-aware abstention"
        ),
        "trials_csv": str(trials_csv),
        "selected_dir": str(selected_out),
        "total_period_summary": str(args.out / "total_period/summary.json"),
        "trial_count": len(rows),
        "academic_note": (
            "Directional-change and triple-barrier/meta-labeling literature supports "
            "confirmation/exit labels, but reports no universal best offset."
        ),
    }
    selected_summary["total_period_diagnostic"] = total_summary
    selected_summary["artifacts"]["trials_csv"] = str(trials_csv)
    selected_summary["artifacts"]["total_period_summary"] = str(
        args.out / "total_period/summary.json"
    )
    (args.out / "summary.json").write_text(
        json.dumps(selected_summary, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    (selected_out / "summary.json").write_text(
        json.dumps(selected_summary, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    print(json.dumps(selected_summary, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
