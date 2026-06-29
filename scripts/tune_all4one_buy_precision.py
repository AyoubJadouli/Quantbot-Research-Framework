from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, roc_auc_score

from quantbot.research.all4one import (
    All4OneConfig,
    _fit_classifier,
    _positive_probability,
    build_all4one_dataset,
    run_all4one_research,
)
from quantbot.research.volume_perturbation import load_compact_candles


def _prediction_thresholds() -> tuple[float, ...]:
    return tuple(float(value) for value in np.linspace(0.35, 0.95, 25))


def _split_candles(
    candles: pd.DataFrame,
    config: All4OneConfig,
) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = pd.Timestamp(candles["timestamp"].max()).tz_convert("UTC")
    validation_start = end - pd.Timedelta(days=30.4375 * config.validation_months)
    train_start = validation_start - pd.Timedelta(days=30.4375 * config.train_months)
    calibration_start = validation_start - pd.Timedelta(days=30.4375 * config.calibration_months)
    warmup = pd.Timedelta(hours=config.dip_lookback_hours + 24)
    sliced = candles[
        (candles["timestamp"] >= train_start - warmup) & (candles["timestamp"] <= end)
    ].copy()
    return sliced, train_start, calibration_start, validation_start, end


def _relabel_dataset(
    feature_frame: pd.DataFrame,
    long_features: pd.DataFrame,
    feature_columns: list[str],
    config: All4OneConfig,
) -> pd.DataFrame:
    labels = pd.DataFrame({"timestamp": feature_frame["timestamp"]})
    labels["buy_signal"] = 0
    labels["best_symbol"] = "NO_TRADE"
    labels["best_future_peak_net_bps"] = 0.0
    labels["best_future_peak_offset_bars"] = 0.0

    success_mask = (
        (long_features["dist_to_low_4h_bps"] <= config.max_dip_distance_bps)
        & (long_features["future_peak_net_bps"] >= config.min_future_net_bps)
        & (long_features["future_trough_gross_bps"] >= -config.max_success_drawdown_bps)
    )
    successes = long_features.loc[
        success_mask,
        ["timestamp", "symbol", "future_peak_net_bps", "future_peak_offset_bars"],
    ].copy()
    if not successes.empty:
        best = (
            successes.sort_values(["timestamp", "future_peak_net_bps"], ascending=[True, False])
            .drop_duplicates("timestamp")
            .set_index("timestamp")
        )
        label_index = labels.set_index("timestamp")
        common = label_index.index.intersection(best.index)
        label_index.loc[common, "buy_signal"] = 1
        label_index.loc[common, "best_symbol"] = best.loc[common, "symbol"].astype(str)
        label_index.loc[common, "best_future_peak_net_bps"] = best.loc[
            common,
            "future_peak_net_bps",
        ].astype(float)
        label_index.loc[common, "best_future_peak_offset_bars"] = best.loc[
            common,
            "future_peak_offset_bars",
        ].astype(float)
        labels = label_index.reset_index()

    out = pd.concat(
        [
            feature_frame[["timestamp", *feature_columns]].reset_index(drop=True),
            labels.drop(columns=["timestamp"]),
        ],
        axis=1,
    )
    return out.dropna(subset=feature_columns + ["buy_signal"]).reset_index(drop=True)


def _best_precision_threshold(
    y_true: pd.Series,
    probabilities: np.ndarray,
    *,
    min_positive_predictions: int,
) -> dict[str, float]:
    best: dict[str, float] | None = None
    for threshold in _prediction_thresholds():
        predicted = probabilities >= threshold
        positives = int(predicted.sum())
        if positives < min_positive_predictions:
            continue
        precision = float(
            precision_score(y_true.astype(int), predicted.astype(int), zero_division=0)
        )
        recall = float(
            ((predicted) & (y_true.astype(bool))).sum() / max(1, int(y_true.astype(int).sum()))
        )
        score = precision * 10000.0 + min(positives, 250) * 1.5 + recall * 200.0
        candidate = {
            "threshold": float(threshold),
            "precision": precision,
            "recall": recall,
            "positive_predictions": float(positives),
            "score": float(score),
        }
        if best is None or candidate["score"] > best["score"]:
            best = candidate
    if best is None:
        return {
            "threshold": 1.0,
            "precision": 0.0,
            "recall": 0.0,
            "positive_predictions": 0.0,
            "score": -float("inf"),
        }
    return best


def _precision_score(row: dict[str, Any]) -> float:
    return (
        float(row["validation_precision"]) * 10000.0
        + float(row["calibration_precision"]) * 2500.0
        + min(float(row["validation_positive_predictions"]), 300.0)
        - max(0.0, 25.0 - float(row["validation_positive_predictions"])) * 120.0
    )


def _full_score(summary: dict[str, Any]) -> float:
    trades = summary["paper_trades"]
    metrics = summary["metrics"]
    fills = int(trades["fills"])
    return_bps = float(summary["paper_account"]["return_bps"])
    return (
        return_bps * 2.0
        + float(metrics["validation_buy_precision"]) * 5000.0
        + float(trades["win_rate"]) * 2500.0
        - max(0, 12 - fills) * 180.0
        - max(0.0, -return_bps) * 4.0
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candle-dir",
        type=Path,
        default=Path("data/klines/public_2y_top_halal_5m"),
    )
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one_5m_buy_precision"))
    parser.add_argument("--model-max-iter", type=int, default=12)
    parser.add_argument("--full-model-max-iter", type=int, default=20)
    parser.add_argument("--max-sell-training-entries", type=int, default=120)
    parser.add_argument("--min-positive-predictions", type=int, default=25)
    parser.add_argument("--full-candidates", type=int, default=4)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    trials_dir = args.out / "full_trials"
    trials_dir.mkdir(parents=True, exist_ok=True)

    base = All4OneConfig(model_max_iter=args.model_max_iter)
    candles = load_compact_candles(args.candle_dir, interval="5m")
    symbols = sorted(candles["symbol"].unique().tolist())
    candles, train_start, calibration_start, validation_start, end = _split_candles(candles, base)
    print(
        "loaded",
        {
            "symbols": len(symbols),
            "rows": len(candles),
            "train_start": train_start.isoformat(),
            "validation_start": validation_start.isoformat(),
            "end": end.isoformat(),
        },
        flush=True,
    )
    base_dataset, long_features, feature_columns = build_all4one_dataset(
        candles,
        base,
        symbols=symbols,
    )
    feature_frame = base_dataset[["timestamp", *feature_columns]].copy()

    configs: list[All4OneConfig] = []
    label_points = [
        (10.0, 35.0, 180.0),
        (5.0, 80.0, 160.0),
        (5.0, 120.0, 220.0),
        (8.0, 80.0, 160.0),
        (8.0, 120.0, 220.0),
        (8.0, 180.0, 320.0),
        (10.0, 50.0, 160.0),
        (10.0, 80.0, 160.0),
        (10.0, 120.0, 220.0),
        (10.0, 180.0, 320.0),
        (12.0, 80.0, 160.0),
        (12.0, 120.0, 220.0),
        (12.0, 180.0, 320.0),
        (15.0, 35.0, 180.0),
        (15.0, 50.0, 160.0),
        (15.0, 80.0, 220.0),
        (15.0, 120.0, 320.0),
        (15.0, 180.0, 450.0),
        (20.0, 50.0, 220.0),
        (20.0, 80.0, 320.0),
        (20.0, 120.0, 450.0),
        (30.0, 50.0, 220.0),
        (30.0, 80.0, 320.0),
        (30.0, 120.0, 450.0),
        (45.0, 50.0, 320.0),
        (45.0, 80.0, 450.0),
    ]
    for max_dip, min_future, max_drawdown in label_points:
        configs.append(
            replace(
                base,
                max_dip_distance_bps=max_dip,
                min_future_net_bps=min_future,
                max_success_drawdown_bps=max_drawdown,
            )
        )

    rows: list[dict[str, Any]] = []
    for trial_id, config in enumerate(configs):
        dataset = _relabel_dataset(feature_frame, long_features, feature_columns, config)
        train_full = dataset[
            (dataset["timestamp"] >= train_start) & (dataset["timestamp"] < validation_start)
        ].copy()
        model_train = train_full[train_full["timestamp"] < calibration_start].copy()
        calibration = train_full[train_full["timestamp"] >= calibration_start].copy()
        validation = dataset[
            (dataset["timestamp"] >= validation_start) & (dataset["timestamp"] <= end)
        ].copy()
        if (
            model_train["buy_signal"].nunique() < 2
            or calibration["buy_signal"].nunique() < 2
            or validation["buy_signal"].nunique() < 2
        ):
            continue

        model = _fit_classifier(
            model_train[feature_columns],
            model_train["buy_signal"].astype(int),
            seed=config.seed,
            max_iter=config.model_max_iter,
        )
        calibration_probability = _positive_probability(model, calibration[feature_columns], 1)
        selected = _best_precision_threshold(
            calibration["buy_signal"],
            calibration_probability,
            min_positive_predictions=args.min_positive_predictions,
        )
        validation_probability = _positive_probability(model, validation[feature_columns], 1)
        validation_predicted = validation_probability >= selected["threshold"]
        validation_positive_predictions = int(validation_predicted.sum())
        validation_precision = float(
            precision_score(
                validation["buy_signal"].astype(int),
                validation_predicted.astype(int),
                zero_division=0,
            )
        )
        validation_auc = (
            float(roc_auc_score(validation["buy_signal"].astype(int), validation_probability))
            if validation["buy_signal"].nunique() > 1
            else None
        )
        row = {
            "trial": trial_id,
            "status": "ok",
            "validation_precision": validation_precision,
            "validation_auc": validation_auc,
            "validation_positive_predictions": validation_positive_predictions,
            "validation_positive_rate": float(validation["buy_signal"].mean()),
            "calibration_precision": selected["precision"],
            "calibration_recall": selected["recall"],
            "calibration_positive_predictions": selected["positive_predictions"],
            "selected_buy_probability": selected["threshold"],
            **asdict(config),
        }
        row["precision_score"] = _precision_score(row)
        rows.append(row)
        if len(rows) % 4 == 0:
            best_so_far = max(rows, key=lambda item: item["precision_score"])
            print(
                "precision_scan",
                len(rows),
                {
                    "best_precision": best_so_far["validation_precision"],
                    "positive_predictions": best_so_far["validation_positive_predictions"],
                    "max_dip": best_so_far["max_dip_distance_bps"],
                    "min_future": best_so_far["min_future_net_bps"],
                    "max_drawdown": best_so_far["max_success_drawdown_bps"],
                },
                flush=True,
            )

    if not rows:
        raise SystemExit("no feasible buy precision labels")

    trials = pd.DataFrame(rows).sort_values("precision_score", ascending=False)
    trials_csv = args.out / "buy_precision_label_trials.csv"
    trials.to_csv(trials_csv, index=False)
    top = trials.head(args.full_candidates).to_dict("records")

    full_rows: list[dict[str, Any]] = []
    best_full: tuple[float, dict[str, Any], Path] | None = None
    for full_id, row in enumerate(top):
        config = replace(
            base,
            model_max_iter=args.full_model_max_iter,
            max_sell_training_entries=args.max_sell_training_entries,
            max_dip_distance_bps=float(row["max_dip_distance_bps"]),
            min_future_net_bps=float(row["min_future_net_bps"]),
            max_success_drawdown_bps=float(row["max_success_drawdown_bps"]),
            min_buy_probability_grid=(float(row["selected_buy_probability"]),),
            min_symbol_probability_grid=(0.15, 0.25, 0.35),
            min_predicted_net_bps_grid=(80.0, 140.0, 200.0, 240.0),
            min_exit_net_bps=80.0,
            max_target_net_bps=400.0,
            stop_loss_bps=220.0,
            max_trades_per_day=3,
            min_sell_continue_probability=0.75,
        )
        trial_path = trials_dir / f"full_{full_id:03d}"
        print(
            "full_trial",
            full_id,
            {
                "selected_buy_probability": row["selected_buy_probability"],
                "max_dip_distance_bps": config.max_dip_distance_bps,
                "min_future_net_bps": config.min_future_net_bps,
                "max_success_drawdown_bps": config.max_success_drawdown_bps,
            },
            flush=True,
        )
        summary = run_all4one_research(
            candle_dir=args.candle_dir,
            out_dir=trial_path,
            config=config,
            write_plots=False,
            write_predictions=False,
        )
        score = _full_score(summary)
        full_row = {
            "full_trial": full_id,
            "full_score": score,
            "label_trial": int(row["trial"]),
            "label_validation_precision": row["validation_precision"],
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
        full_rows.append(full_row)
        if best_full is None or score > best_full[0]:
            best_full = (score, summary, trial_path)

    full_trials = pd.DataFrame(full_rows).sort_values("full_score", ascending=False)
    full_trials_csv = args.out / "buy_precision_full_trials.csv"
    full_trials.to_csv(full_trials_csv, index=False)
    if best_full is None:
        raise SystemExit("no feasible full buy precision trial")

    _, selected_summary, selected_path = best_full
    selected_out = args.out / "selected"
    if selected_out.exists():
        shutil.rmtree(selected_out)
    shutil.copytree(selected_path, selected_out)
    selected_summary = json.loads((selected_out / "summary.json").read_text(encoding="utf-8"))
    selected_summary["buy_precision_optimizer"] = {
        "selection": (
            "two-stage buy-label precision scan, then full paper simulation "
            "of top label candidates"
        ),
        "label_trials_csv": str(trials_csv),
        "full_trials_csv": str(full_trials_csv),
        "selected_dir": str(selected_out),
        "label_trial_count": int(len(trials)),
        "full_trial_count": int(len(full_trials)),
        "warning": (
            "Validation-label tuning is historical/in-sample research and is not forward proof."
        ),
    }
    selected_summary["artifacts"]["label_trials_csv"] = str(trials_csv)
    selected_summary["artifacts"]["full_trials_csv"] = str(full_trials_csv)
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
