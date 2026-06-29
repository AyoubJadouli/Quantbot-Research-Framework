from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from train_all4one_cnn_lstm_acceptance import (
    DEFAULT_CONV_CHANNELS,
    DEFAULT_DROPOUT,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_LOOKBACK_BARS,
    DEFAULT_LSTM_HIDDEN,
    _load_dataset,
    _predict,
    _score_trades,
    _standardize,
    _train_model,
)
from train_all4one_sl_acceptance import _feature_columns, _load_candidates, _predict_probability


def _make_failure_model(kind: str, seed: int) -> Any:
    if kind == "logistic":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed)),
            ]
        )
    if kind == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=0.08,
            class_weight="balanced",
            random_state=seed,
        )
    raise ValueError(f"unsupported failure model kind: {kind}")


def _join_tabular(meta: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    left = meta.copy()
    right = candidates.copy()
    left["entry_timestamp"] = pd.to_datetime(left["entry_timestamp"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S%z")
    right["entry_timestamp"] = pd.to_datetime(right["entry_timestamp"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S%z")
    left["net_bps_round"] = left["net_bps"].round(8)
    right["net_bps_round"] = right["net_bps"].round(8)
    merged = left.merge(
        right,
        on=["fold", "entry_timestamp", "symbol", "net_bps_round"],
        how="left",
        suffixes=("", "_tab"),
    )
    if merged.isna().any().any():
        merged = merged.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return merged


def _select_thresholds(
    scored: pd.DataFrame,
    *,
    min_fills: int,
    target_fills: int,
    min_win_rate: float,
    min_avg_net_bps: float,
) -> dict[str, float]:
    best: dict[str, float] | None = None
    for cnn_threshold in np.arange(0.10, 0.91, 0.05):
        primary = scored[scored["cnn_probability"] >= cnn_threshold].copy()
        if primary.empty:
            continue
        for failure_threshold in np.arange(0.05, 0.96, 0.05):
            accepted = primary[primary["failure_probability"] <= failure_threshold].copy()
            metrics = _score_trades(accepted)
            fills = int(metrics["fills"])
            win_rate = float(metrics["win_rate"])
            avg_net = float(metrics["avg_net_bps"])
            fill_shortfall = max(0, min_fills - fills)
            target_shortfall = max(0, target_fills - fills)
            quality_penalty = 0.0
            if win_rate < min_win_rate:
                quality_penalty += (min_win_rate - win_rate) * 2500.0
            if avg_net < min_avg_net_bps:
                quality_penalty += (min_avg_net_bps - avg_net) * 10.0
            score = (
                float(metrics["return_bps"])
                - 0.16 * float(metrics["realized_loss_bps"])
                + 220.0 * win_rate
                + 1.5 * min(fills, target_fills)
                - 100.0 * fill_shortfall
                - 5.0 * target_shortfall
                - quality_penalty
            )
            row = {
                "cnn_threshold": float(cnn_threshold),
                "failure_threshold": float(failure_threshold),
                "score": float(score),
                "train_fills": float(fills),
                "train_return_bps": float(metrics["return_bps"]),
                "train_win_rate": win_rate,
                "train_avg_net_bps": avg_net,
                "train_realized_loss_bps": float(metrics["realized_loss_bps"]),
            }
            if best is None or row["score"] > best["score"]:
                best = row
    return best or {
        "cnn_threshold": 1.0,
        "failure_threshold": 0.0,
        "score": -float("inf"),
        "train_fills": 0.0,
        "train_return_bps": 0.0,
        "train_win_rate": 0.0,
        "train_avg_net_bps": 0.0,
        "train_realized_loss_bps": 0.0,
    }


def _accept(scored: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    accepted = scored[
        (scored["cnn_probability"] >= thresholds["cnn_threshold"])
        & (scored["failure_probability"] <= thresholds["failure_threshold"])
    ].copy()
    accepted["cnn_threshold"] = thresholds["cnn_threshold"]
    accepted["failure_threshold"] = thresholds["failure_threshold"]
    return accepted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--frozen-dir",
        type=Path,
        default=Path("labs/results/all4one_walkforward_sl_supervisor/frozen_turn_focus"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("labs/results/all4one_walkforward_sl_supervisor/cnn_failure_filter_v1"),
    )
    parser.add_argument("--failure-kind", choices=["logistic", "hgb"], default="logistic")
    parser.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK_BARS)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--conv-channels", type=int, default=DEFAULT_CONV_CHANNELS)
    parser.add_argument("--lstm-hidden", type=int, default=DEFAULT_LSTM_HIDDEN)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--min-fills", type=int, default=40)
    parser.add_argument("--target-fills", type=int, default=70)
    parser.add_argument("--min-win-rate", type=float, default=0.52)
    parser.add_argument("--min-avg-net-bps", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20260624)
    args = parser.parse_args()

    x, meta, symbols = _load_dataset(args.frozen_dir, args.lookback)
    tabular = _load_candidates(args.frozen_dir)
    if meta.empty or tabular.empty:
        raise SystemExit(f"no candidate trades found under {args.frozen_dir}")
    joined = _join_tabular(meta, tabular)
    tabular_features = _feature_columns(tabular)
    failure_features = [feature for feature in tabular_features if feature in joined.columns] + ["cnn_probability"]
    args.out.mkdir(parents=True, exist_ok=True)
    joined.to_csv(args.out / "candidate_trades.csv", index=False)
    rows: list[dict[str, Any]] = []
    accepted_rows: list[pd.DataFrame] = []
    scored_rows: list[pd.DataFrame] = []
    models_dir = args.out / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    for fold in sorted(joined["fold"].unique()):
        train_mask = joined["fold"].to_numpy() < fold
        test_mask = joined["fold"].to_numpy() == fold
        train_meta = joined[train_mask].copy()
        test_meta = joined[test_mask].copy()
        baseline = _score_trades(test_meta)
        if train_meta["fold"].nunique() < 1 or train_meta["sl_label"].nunique() < 2:
            rows.append(
                {
                    "fold": int(fold),
                    "status": "skipped_no_prior_training",
                    "baseline_return_bps": baseline["return_bps"],
                    "baseline_fills": baseline["fills"],
                    "filtered_return_bps": None,
                    "filtered_fills": 0,
                }
            )
            continue

        train_x, test_x, scaler = _standardize(x[train_mask], x[test_mask])
        cnn = _train_model(
            train_x,
            train_meta["sl_label"].astype(float).to_numpy(),
            conv_channels=args.conv_channels,
            lstm_hidden=args.lstm_hidden,
            dropout=args.dropout,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed + int(fold),
        )
        train_scored = train_meta.copy()
        test_scored = test_meta.copy()
        train_scored["cnn_probability"] = _predict(cnn, train_x)
        test_scored["cnn_probability"] = _predict(cnn, test_x)

        failure = _make_failure_model(args.failure_kind, args.seed + 1000 + int(fold))
        failure.fit(train_scored[failure_features], (1 - train_scored["sl_label"].astype(int)).astype(int))
        train_scored["failure_probability"] = _predict_probability(failure, train_scored[failure_features])
        test_scored["failure_probability"] = _predict_probability(failure, test_scored[failure_features])
        thresholds = _select_thresholds(
            train_scored,
            min_fills=args.min_fills,
            target_fills=args.target_fills,
            min_win_rate=args.min_win_rate,
            min_avg_net_bps=args.min_avg_net_bps,
        )
        cnn_only = test_scored[test_scored["cnn_probability"] >= thresholds["cnn_threshold"]].copy()
        accepted = _accept(test_scored, thresholds)
        accepted_rows.append(accepted)
        scored_rows.append(test_scored)
        cnn_metrics = _score_trades(cnn_only)
        filtered = _score_trades(accepted)
        rows.append(
            {
                "fold": int(fold),
                "status": "ok",
                "failure_kind": args.failure_kind,
                **thresholds,
                "train_rows": int(len(train_meta)),
                "test_rows": int(len(test_meta)),
                "baseline_return_bps": baseline["return_bps"],
                "cnn_only_return_bps": cnn_metrics["return_bps"],
                "filtered_return_bps": filtered["return_bps"],
                "return_delta_bps": filtered["return_bps"] - baseline["return_bps"],
                "failure_filter_delta_bps": filtered["return_bps"] - cnn_metrics["return_bps"],
                "baseline_fills": baseline["fills"],
                "cnn_only_fills": cnn_metrics["fills"],
                "filtered_fills": filtered["fills"],
                "baseline_wins": baseline["wins"],
                "cnn_only_wins": cnn_metrics["wins"],
                "filtered_wins": filtered["wins"],
                "baseline_losses": baseline["losses"],
                "cnn_only_losses": cnn_metrics["losses"],
                "filtered_losses": filtered["losses"],
                "baseline_win_rate": baseline["win_rate"],
                "cnn_only_win_rate": cnn_metrics["win_rate"],
                "filtered_win_rate": filtered["win_rate"],
                "baseline_realized_loss_bps": baseline["realized_loss_bps"],
                "cnn_only_realized_loss_bps": cnn_metrics["realized_loss_bps"],
                "filtered_realized_loss_bps": filtered["realized_loss_bps"],
                "baseline_worst_trade_bps": baseline["worst_trade_bps"],
                "filtered_worst_trade_bps": filtered["worst_trade_bps"],
            }
        )
        torch.save(cnn.state_dict(), models_dir / f"fold_{int(fold):02d}_cnn_lstm.pt")
        joblib.dump(scaler, models_dir / f"fold_{int(fold):02d}_cnn_scaler.joblib")
        joblib.dump(failure, models_dir / f"fold_{int(fold):02d}_failure_{args.failure_kind}.joblib")

    fold_results = pd.DataFrame(rows).sort_values("fold")
    fold_results.to_csv(args.out / "cnn_failure_fold_results.csv", index=False)
    accepted = pd.concat(accepted_rows, ignore_index=True) if accepted_rows else pd.DataFrame()
    scored = pd.concat(scored_rows, ignore_index=True) if scored_rows else pd.DataFrame()
    accepted.to_csv(args.out / "accepted_trades.csv", index=False)
    scored.to_csv(args.out / "scored_candidate_trades.csv", index=False)
    comparable = fold_results[fold_results["status"] == "ok"].copy()
    aggregate = {
        "comparable_folds": int(len(comparable)),
        "positive_filtered_folds": int((comparable["filtered_return_bps"] > 0.0).sum()) if len(comparable) else 0,
        "improved_folds": int((comparable["return_delta_bps"] > 0.0).sum()) if len(comparable) else 0,
        "baseline_return_bps_sum": float(comparable["baseline_return_bps"].sum()) if len(comparable) else 0.0,
        "cnn_only_return_bps_sum": float(comparable["cnn_only_return_bps"].sum()) if len(comparable) else 0.0,
        "filtered_return_bps_sum": float(comparable["filtered_return_bps"].sum()) if len(comparable) else 0.0,
        "return_delta_bps_sum": float(comparable["return_delta_bps"].sum()) if len(comparable) else 0.0,
        "failure_filter_delta_bps_sum": float(comparable["failure_filter_delta_bps"].sum()) if len(comparable) else 0.0,
        "baseline_fills": int(comparable["baseline_fills"].sum()) if len(comparable) else 0,
        "cnn_only_fills": int(comparable["cnn_only_fills"].sum()) if len(comparable) else 0,
        "filtered_fills": int(comparable["filtered_fills"].sum()) if len(comparable) else 0,
        "baseline_wins": int(comparable["baseline_wins"].sum()) if len(comparable) else 0,
        "filtered_wins": int(comparable["filtered_wins"].sum()) if len(comparable) else 0,
        "baseline_losses": int(comparable["baseline_losses"].sum()) if len(comparable) else 0,
        "filtered_losses": int(comparable["filtered_losses"].sum()) if len(comparable) else 0,
        "baseline_realized_loss_bps": float(comparable["baseline_realized_loss_bps"].sum()) if len(comparable) else 0.0,
        "filtered_realized_loss_bps": float(comparable["filtered_realized_loss_bps"].sum()) if len(comparable) else 0.0,
    }
    summary = {
        "strategy": "all4one_cnn_lstm_plus_failure_filter",
        "status": "research_only_cnn_primary_failure_filter_test",
        "failure_kind": args.failure_kind,
        "architecture": {
            "stage1": "fixed_45m_all_symbol_cnn_lstm",
            "stage2": f"{args.failure_kind}_failure_probability",
            "lookback_bars": args.lookback,
            "lookback_minutes": args.lookback * 5,
            "symbols": symbols,
        },
        "candidate_rows": int(len(joined)),
        "folds": fold_results.to_dict(orient="records"),
        "aggregate": aggregate,
        "artifacts": {
            "candidate_trades_csv": str(args.out / "candidate_trades.csv"),
            "scored_candidate_trades_csv": str(args.out / "scored_candidate_trades.csv"),
            "accepted_trades_csv": str(args.out / "accepted_trades.csv"),
            "fold_results_csv": str(args.out / "cnn_failure_fold_results.csv"),
            "models_dir": str(models_dir),
        },
        "note": (
            "Research-only cascade. The first stage is the fixed 45m CNN+LSTM buy acceptance model. "
            "The second stage predicts likely failures among first-stage candidates and blocks them. "
            "No broker-native orders are created."
        ),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"aggregate": aggregate, "summary": str(args.out / "summary.json")}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
