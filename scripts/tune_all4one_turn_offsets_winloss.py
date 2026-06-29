from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pandas as pd

from quantbot.research.all4one import All4OneConfig, run_all4one_research


def _loss_bps_from_trades(path: Path) -> tuple[float, float]:
    if not path.exists():
        return 0.0, 0.0
    trades = pd.read_csv(path)
    if trades.empty or "net_bps" not in trades:
        return 0.0, 0.0
    losses = trades.loc[trades["net_bps"] < 0.0, "net_bps"].astype(float)
    if losses.empty:
        return 0.0, 0.0
    return float((-losses).sum()), float(losses.min())


def _score(summary: dict[str, Any], *, loss_bps: float, worst_loss_bps: float) -> float:
    trades = summary["paper_trades"]
    account = summary["paper_account"]
    fills = int(trades["fills"])
    wins = int(trades["wins"])
    losses = int(trades["losses"])
    win_rate = float(trades["win_rate"])
    return_bps = float(account["return_bps"])
    hold_delta = float(trades["return_minus_equal_hold_bps"])

    coverage_penalty = max(0, 35 - fills) * 120.0
    loss_count_penalty = losses * 110.0
    loss_depth_penalty = loss_bps * 0.45 + max(0.0, -worst_loss_bps) * 2.0
    return (
        return_bps
        + win_rate * 3500.0
        + wins * 45.0
        + max(0.0, hold_delta) * 0.35
        - max(0.0, -hold_delta) * 0.35
        - coverage_penalty
        - loss_count_penalty
        - loss_depth_penalty
    )


def _candidate_configs(
    base: All4OneConfig,
    *,
    model_max_iter: int,
    sell_entries: int,
) -> list[All4OneConfig]:
    offset_points = [
        (0, None, 0),
        (1, 10, 1),
        (1, 14, 2),
        (2, 8, 1),
        (2, 8, 2),
        (2, 12, 2),
        (2, 16, 3),
        (3, 12, 2),
        (3, 18, 3),
        (4, 20, 4),
        (6, 24, 6),
    ]
    exec_profiles = [
        {
            "max_dip_distance_bps": 15.0,
            "stop_loss_bps": 220.0,
            "min_exit_net_bps": 80.0,
            "max_target_net_bps": 400.0,
            "max_trades_per_day": 3,
            "min_sell_continue_probability": 0.75,
        },
        {
            "max_dip_distance_bps": 30.0,
            "stop_loss_bps": 260.0,
            "min_exit_net_bps": 80.0,
            "max_target_net_bps": 260.0,
            "max_trades_per_day": 4,
            "min_sell_continue_probability": 0.75,
        },
        {
            "max_dip_distance_bps": 20.0,
            "stop_loss_bps": 220.0,
            "min_exit_net_bps": 80.0,
            "max_target_net_bps": 260.0,
            "max_trades_per_day": 3,
            "min_sell_continue_probability": 0.70,
        },
    ]
    configs: list[All4OneConfig] = []
    for offset_index, (min_after, max_after, sell_before) in enumerate(offset_points):
        # Try the most relevant execution profile first for each offset, and rotate
        # a second profile through the list to keep the search bounded.
        profiles = [exec_profiles[offset_index % len(exec_profiles)]]
        if offset_index in (0, 4, 5, 8):
            profiles.append(exec_profiles[1])
        for profile in profiles:
            configs.append(
                replace(
                    base,
                    **profile,
                    min_buy_after_trough_bars=min_after,
                    max_buy_after_trough_bars=max_after,
                    sell_before_peak_bars=sell_before,
                    min_future_net_bps=35.0,
                    max_success_drawdown_bps=220.0,
                    min_buy_probability_grid=(0.55, 0.60),
                    min_symbol_probability_grid=(0.35, 0.40),
                    min_predicted_net_bps_grid=(200.0, 240.0),
                    model_max_iter=model_max_iter,
                    max_sell_training_entries=sell_entries,
                )
            )
    return configs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candle-dir",
        type=Path,
        default=Path("data/klines/public_2y_top_halal_5m"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("labs/results/all4one_5m_turn_offsets_winloss"),
    )
    parser.add_argument("--model-max-iter", type=int, default=28)
    parser.add_argument("--max-sell-training-entries", type=int, default=160)
    parser.add_argument("--max-trials", type=int, default=15)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    trials_dir = args.out / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)

    base = All4OneConfig()
    configs = _candidate_configs(
        base,
        model_max_iter=args.model_max_iter,
        sell_entries=args.max_sell_training_entries,
    )[: args.max_trials]

    rows: list[dict[str, Any]] = []
    best: tuple[float, dict[str, Any], Path] | None = None
    for trial_id, config in enumerate(configs):
        trial_path = trials_dir / f"trial_{trial_id:03d}"
        print(
            "trial",
            trial_id,
            {
                "min_after": config.min_buy_after_trough_bars,
                "max_after": config.max_buy_after_trough_bars,
                "sell_before": config.sell_before_peak_bars,
                "max_dip": config.max_dip_distance_bps,
                "stop": config.stop_loss_bps,
                "target": config.max_target_net_bps,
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

        loss_bps, worst_loss_bps = _loss_bps_from_trades(trial_path / "validation_trades.csv")
        score = _score(summary, loss_bps=loss_bps, worst_loss_bps=worst_loss_bps)
        row = {
            "trial": trial_id,
            "status": "ok",
            "score": score,
            "loss_bps": loss_bps,
            "worst_loss_bps": worst_loss_bps,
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
                "score": score,
                "return_bps": row["paper_return_bps"],
                "fills": row["fills"],
                "wins": row["wins"],
                "losses": row["losses"],
                "loss_bps": loss_bps,
            },
            flush=True,
        )
        if best is None or score > best[0]:
            best = (score, summary, trial_path)

    trials = pd.DataFrame(rows).sort_values("score", ascending=False)
    trials_csv = args.out / "turn_offset_winloss_trials.csv"
    trials.to_csv(trials_csv, index=False)
    if best is None:
        raise SystemExit("no feasible win/loss turn-offset trial")

    _, selected_summary, selected_path = best
    selected_out = args.out / "selected"
    if selected_out.exists():
        shutil.rmtree(selected_out)
    shutil.copytree(selected_path, selected_out)
    selected_summary = json.loads((selected_out / "summary.json").read_text(encoding="utf-8"))
    selected_summary["turn_offset_winloss_optimizer"] = {
        "selection": (
            "bounded offset-plus-execution search; score maximizes return and wins "
            "while penalizing loss count, loss bps, hold underperformance, and too-few fills"
        ),
        "trials_csv": str(trials_csv),
        "selected_dir": str(selected_out),
        "trial_count": len(rows),
        "warning": "Validation-period optimizer result; paper research only, not forward proof.",
    }
    selected_summary["artifacts"]["trials_csv"] = str(trials_csv)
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
