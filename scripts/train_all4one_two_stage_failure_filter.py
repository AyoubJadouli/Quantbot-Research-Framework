from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from train_all4one_sl_acceptance import (
    _feature_columns,
    _load_candidates,
    _predict_probability,
    _score_trades,
)


def _make_model(kind: str, seed: int) -> Any:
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
    raise ValueError(f"unsupported model kind: {kind}")


def _probability(model: Any, x: pd.DataFrame) -> np.ndarray:
    return _predict_probability(model, x)


def _failure_feature_columns(base_features: list[str]) -> list[str]:
    return [*base_features, "stage1_win_probability"]


def _select_cascade_thresholds(
    train_scored: pd.DataFrame,
    *,
    min_fills: int,
    target_fills: int,
    min_win_rate: float,
    min_avg_net_bps: float,
) -> dict[str, float]:
    best: dict[str, float] | None = None
    for accept_threshold in np.arange(0.20, 0.81, 0.05):
        primary = train_scored[train_scored["stage1_win_probability"] >= accept_threshold].copy()
        if primary.empty:
            continue
        for failure_threshold in np.arange(0.10, 0.91, 0.05):
            accepted = primary[primary["failure_probability"] <= failure_threshold].copy()
            metrics = _score_trades(accepted, starting_cash=100.0)
            fills = int(metrics["fills"])
            win_rate = float(metrics["win_rate"])
            avg_net = float(metrics["avg_net_bps"])
            fill_shortfall = max(0, min_fills - fills)
            target_shortfall = max(0, target_fills - fills)
            quality_penalty = 0.0
            if win_rate < min_win_rate:
                quality_penalty += (min_win_rate - win_rate) * 2500.0
            if avg_net < min_avg_net_bps:
                quality_penalty += (min_avg_net_bps - avg_net) * 12.0
            score = (
                float(metrics["return_bps"])
                - 0.18 * float(metrics["realized_loss_bps"])
                + 220.0 * win_rate
                + 1.0 * min(fills, target_fills)
                - 90.0 * fill_shortfall
                - 8.0 * target_shortfall
                - quality_penalty
            )
            row = {
                "accept_threshold": float(accept_threshold),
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
        "accept_threshold": 1.0,
        "failure_threshold": 0.0,
        "score": -float("inf"),
        "train_fills": 0.0,
        "train_return_bps": 0.0,
        "train_win_rate": 0.0,
        "train_avg_net_bps": 0.0,
        "train_realized_loss_bps": 0.0,
    }


def _accepted_by_cascade(frame: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    accepted = frame[
        (frame["stage1_win_probability"] >= thresholds["accept_threshold"])
        & (frame["failure_probability"] <= thresholds["failure_threshold"])
    ].copy()
    accepted["stage1_accept_threshold"] = thresholds["accept_threshold"]
    accepted["failure_block_threshold"] = thresholds["failure_threshold"]
    return accepted


def _fold_quality(test_scored: pd.DataFrame, accepted: pd.DataFrame) -> dict[str, float | None]:
    try:
        stage1_auc = float(roc_auc_score(test_scored["sl_label"].astype(int), test_scored["stage1_win_probability"]))
    except ValueError:
        stage1_auc = None
    try:
        failure_auc = float(roc_auc_score((1 - test_scored["sl_label"].astype(int)), test_scored["failure_probability"]))
    except ValueError:
        failure_auc = None
    if accepted.empty:
        precision = 0.0
    else:
        precision = precision_score(
            test_scored["sl_label"].astype(int),
            test_scored.index.isin(accepted.index).astype(int),
            zero_division=0,
        )
    return {
        "stage1_auc": stage1_auc,
        "failure_auc": failure_auc,
        "accept_precision": float(precision),
    }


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
        default=Path("labs/results/all4one_walkforward_sl_supervisor/two_stage_failure_filter_v1"),
    )
    parser.add_argument("--stage1-kind", choices=["logistic", "hgb"], default="logistic")
    parser.add_argument("--failure-kind", choices=["logistic", "hgb"], default="logistic")
    parser.add_argument("--min-fills", type=int, default=30)
    parser.add_argument("--target-fills", type=int, default=55)
    parser.add_argument("--min-win-rate", type=float, default=0.53)
    parser.add_argument("--min-avg-net-bps", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20260624)
    args = parser.parse_args()

    candidates = _load_candidates(args.frozen_dir)
    if candidates.empty:
        raise SystemExit(f"no candidate trades found under {args.frozen_dir}")
    base_features = _feature_columns(candidates)
    failure_features = _failure_feature_columns(base_features)
    args.out.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(args.out / "candidate_trades.csv", index=False)
    rows: list[dict[str, Any]] = []
    accepted_rows: list[pd.DataFrame] = []
    scored_rows: list[pd.DataFrame] = []
    models_dir = args.out / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    for fold in sorted(candidates["fold"].unique()):
        train = candidates[candidates["fold"] < fold].copy()
        test = candidates[candidates["fold"] == fold].copy()
        baseline = _score_trades(test, starting_cash=100.0)
        if train["fold"].nunique() < 1 or train["sl_label"].nunique() < 2:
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

        stage1 = _make_model(args.stage1_kind, args.seed + int(fold))
        stage1.fit(train[base_features], train["sl_label"].astype(int))
        train_scored = train.copy()
        test_scored = test.copy()
        train_scored["stage1_win_probability"] = _probability(stage1, train[base_features])
        test_scored["stage1_win_probability"] = _probability(stage1, test[base_features])

        failure = _make_model(args.failure_kind, args.seed + 1000 + int(fold))
        failure_y = (1 - train_scored["sl_label"].astype(int)).astype(int)
        failure.fit(train_scored[failure_features], failure_y)
        train_scored["failure_probability"] = _probability(failure, train_scored[failure_features])
        test_scored["failure_probability"] = _probability(failure, test_scored[failure_features])

        thresholds = _select_cascade_thresholds(
            train_scored,
            min_fills=args.min_fills,
            target_fills=args.target_fills,
            min_win_rate=args.min_win_rate,
            min_avg_net_bps=args.min_avg_net_bps,
        )
        accepted = _accepted_by_cascade(test_scored, thresholds)
        baseline_stage1 = test_scored[test_scored["stage1_win_probability"] >= thresholds["accept_threshold"]].copy()
        accepted_rows.append(accepted)
        scored_rows.append(test_scored)
        filtered = _score_trades(accepted, starting_cash=100.0)
        primary = _score_trades(baseline_stage1, starting_cash=100.0)
        quality = _fold_quality(test_scored, accepted)
        rows.append(
            {
                "fold": int(fold),
                "status": "ok",
                "stage1_kind": args.stage1_kind,
                "failure_kind": args.failure_kind,
                **thresholds,
                "train_rows": int(len(train)),
                "test_rows": int(len(test)),
                "baseline_return_bps": baseline["return_bps"],
                "stage1_only_return_bps": primary["return_bps"],
                "filtered_return_bps": filtered["return_bps"],
                "return_delta_bps": filtered["return_bps"] - baseline["return_bps"],
                "stage1_to_filtered_delta_bps": filtered["return_bps"] - primary["return_bps"],
                "baseline_fills": baseline["fills"],
                "stage1_only_fills": primary["fills"],
                "filtered_fills": filtered["fills"],
                "baseline_wins": baseline["wins"],
                "stage1_only_wins": primary["wins"],
                "filtered_wins": filtered["wins"],
                "baseline_losses": baseline["losses"],
                "stage1_only_losses": primary["losses"],
                "filtered_losses": filtered["losses"],
                "baseline_win_rate": baseline["win_rate"],
                "stage1_only_win_rate": primary["win_rate"],
                "filtered_win_rate": filtered["win_rate"],
                "baseline_realized_loss_bps": baseline["realized_loss_bps"],
                "stage1_only_realized_loss_bps": primary["realized_loss_bps"],
                "filtered_realized_loss_bps": filtered["realized_loss_bps"],
                "baseline_worst_trade_bps": baseline["worst_trade_bps"],
                "filtered_worst_trade_bps": filtered["worst_trade_bps"],
                **quality,
            }
        )
        joblib.dump(stage1, models_dir / f"fold_{int(fold):02d}_stage1_{args.stage1_kind}.joblib")
        joblib.dump(failure, models_dir / f"fold_{int(fold):02d}_failure_{args.failure_kind}.joblib")

    fold_results = pd.DataFrame(rows).sort_values("fold")
    fold_results.to_csv(args.out / "two_stage_fold_results.csv", index=False)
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
        "stage1_only_return_bps_sum": float(comparable["stage1_only_return_bps"].sum()) if len(comparable) else 0.0,
        "filtered_return_bps_sum": float(comparable["filtered_return_bps"].sum()) if len(comparable) else 0.0,
        "return_delta_bps_sum": float(comparable["return_delta_bps"].sum()) if len(comparable) else 0.0,
        "stage1_to_filtered_delta_bps_sum": float(comparable["stage1_to_filtered_delta_bps"].sum()) if len(comparable) else 0.0,
        "baseline_fills": int(comparable["baseline_fills"].sum()) if len(comparable) else 0,
        "stage1_only_fills": int(comparable["stage1_only_fills"].sum()) if len(comparable) else 0,
        "filtered_fills": int(comparable["filtered_fills"].sum()) if len(comparable) else 0,
        "baseline_wins": int(comparable["baseline_wins"].sum()) if len(comparable) else 0,
        "filtered_wins": int(comparable["filtered_wins"].sum()) if len(comparable) else 0,
        "baseline_losses": int(comparable["baseline_losses"].sum()) if len(comparable) else 0,
        "filtered_losses": int(comparable["filtered_losses"].sum()) if len(comparable) else 0,
        "baseline_realized_loss_bps": float(comparable["baseline_realized_loss_bps"].sum()) if len(comparable) else 0.0,
        "filtered_realized_loss_bps": float(comparable["filtered_realized_loss_bps"].sum()) if len(comparable) else 0.0,
    }
    summary = {
        "strategy": "all4one_two_stage_failure_filter_v1",
        "status": "research_only_cascade_filter_test",
        "stage1_kind": args.stage1_kind,
        "failure_kind": args.failure_kind,
        "feature_columns": base_features,
        "failure_feature_columns": failure_features,
        "candidate_rows": int(len(candidates)),
        "folds": fold_results.to_dict(orient="records"),
        "aggregate": aggregate,
        "artifacts": {
            "candidate_trades_csv": str(args.out / "candidate_trades.csv"),
            "scored_candidate_trades_csv": str(args.out / "scored_candidate_trades.csv"),
            "accepted_trades_csv": str(args.out / "accepted_trades.csv"),
            "fold_results_csv": str(args.out / "two_stage_fold_results.csv"),
            "models_dir": str(models_dir),
        },
        "note": (
            "Research-only two-stage cascade. Stage 1 is a permissive buy/acceptance model; stage 2 "
            "learns likely failures among stage-1 candidates and blocks them. It filters existing "
            "paper candidates only and does not create broker-native orders."
        ),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"aggregate": aggregate, "summary": str(args.out / "summary.json")}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
