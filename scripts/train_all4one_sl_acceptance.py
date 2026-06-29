from __future__ import annotations

import argparse
from dataclasses import asdict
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

from quantbot.research.all4one import SYMBOL_FEATURES_5M


ENTRY_FEATURES = [
    "ret_5m_bps",
    "ret_15m_bps",
    "ret_1h_bps",
    "ret_4h_bps",
    "ret_6h_bps",
    "ret_12h_bps",
    "volatility_1h_bps",
    "volatility_4h_bps",
    "downside_volatility_4h_bps",
    "atr_1h_bps",
    "atr_4h_bps",
    "range_5m_bps",
    "body_5m_bps",
    "close_location_5m",
    "upper_wick_5m_bps",
    "lower_wick_5m_bps",
    "volume_z_1h",
    "volume_z_4h",
    "volume_trend_1h_vs_4h",
    "dist_to_low_4h_bps",
    "dist_to_high_4h_bps",
    "bars_since_low_4h",
    "position_4h",
    "drawdown_from_4h_high_bps",
    "rebound_from_4h_low_bps",
    "rsi_1h",
    "rsi_4h",
    "macd_1h_4h_bps",
    "ema_trend_1h_4h_bps",
    "bollinger_z_4h",
    "vwap_dist_1h_bps",
    "vwap_dist_4h_bps",
    "x_ret_1h_rank",
    "x_ret_4h_rank",
    "x_volume_z_rank",
    "x_position_4h_rank",
    "x_drawdown_rank",
    "x_volatility_rank",
    "x_vwap_dist_rank",
    "x_market_ret_1h_mean_bps",
    "x_market_ret_4h_mean_bps",
    "x_market_breadth_1h",
    "x_market_volatility_4h_median_bps",
]

BASE_FEATURES = [
    "buy_probability",
    "predicted_symbol_probability",
    "predicted_peak_net_bps",
    "predicted_peak_offset_bars",
    "target_net_bps",
    "model_score",
    "candidate_count",
]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_fold_candidates(fold_dir: Path, fold: int) -> pd.DataFrame:
    trades_path = fold_dir / "validation_trades.csv"
    predictions_path = fold_dir / "validation_predictions.csv"
    if not trades_path.exists() or trades_path.stat().st_size == 0:
        return pd.DataFrame()
    trades = pd.read_csv(trades_path)
    if trades.empty:
        return pd.DataFrame()
    predictions = pd.read_csv(predictions_path)
    trades["entry_timestamp"] = pd.to_datetime(trades["entry_timestamp"], utc=True)
    trades["exit_timestamp"] = pd.to_datetime(trades["exit_timestamp"], utc=True)
    predictions["timestamp"] = pd.to_datetime(predictions["timestamp"], utc=True)
    pred_lookup = predictions.set_index("timestamp", drop=False)
    symbols = sorted(trades["symbol"].astype(str).unique().tolist())
    rows: list[dict[str, Any]] = []
    for trade in trades.itertuples(index=False):
        timestamp = pd.Timestamp(trade.entry_timestamp)
        if timestamp not in pred_lookup.index:
            continue
        pred = pred_lookup.loc[timestamp]
        if isinstance(pred, pd.DataFrame):
            pred = pred.iloc[0]
        symbol = str(trade.symbol)
        row: dict[str, Any] = {
            "fold": fold,
            "entry_timestamp": timestamp.isoformat(),
            "exit_timestamp": pd.Timestamp(trade.exit_timestamp).isoformat(),
            "symbol": symbol,
            "net_bps": float(trade.net_bps),
            "is_win": int(bool(trade.is_win)),
            "sl_label": int(float(trade.net_bps) > 0.0),
            "exit_reason": str(trade.exit_reason),
            "cash_before_usdt": float(trade.cash_before_usdt),
            "cash_after_usdt": float(trade.cash_after_usdt),
        }
        for feature in BASE_FEATURES:
            if feature == "target_net_bps":
                row[feature] = float(trade.target_net_bps)
            elif feature in pred:
                row[feature] = float(pred[feature])
            elif hasattr(trade, feature):
                row[feature] = float(getattr(trade, feature))
            else:
                row[feature] = 0.0
        for feature in ENTRY_FEATURES:
            column = f"{symbol}__{feature}"
            row[f"entry_{feature}"] = float(pred[column]) if column in pred else 0.0
        for known_symbol in symbols:
            row[f"symbol_is_{known_symbol}"] = 1.0 if symbol == known_symbol else 0.0
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out


def _load_candidates(frozen_dir: Path) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    fold_dirs = sorted(path for path in frozen_dir.glob("fold_*") if path.is_dir())
    for fold, fold_dir in enumerate(fold_dirs, start=1):
        candidates = _load_fold_candidates(fold_dir, fold)
        if not candidates.empty:
            rows.append(candidates)
    if not rows:
        return pd.DataFrame()
    candidates = pd.concat(rows, ignore_index=True)
    symbol_columns = sorted(column for column in candidates.columns if column.startswith("symbol_is_"))
    for column in symbol_columns:
        candidates[column] = candidates[column].fillna(0.0)
    return candidates


def _feature_columns(candidates: pd.DataFrame) -> list[str]:
    columns = BASE_FEATURES + [f"entry_{feature}" for feature in ENTRY_FEATURES]
    columns.extend(sorted(column for column in candidates.columns if column.startswith("symbol_is_")))
    return [column for column in columns if column in candidates.columns]


def _make_model(kind: str, seed: int) -> Any:
    if kind == "logistic":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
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


def _score_trades(trades: pd.DataFrame, *, starting_cash: float) -> dict[str, Any]:
    fills = int(len(trades))
    if fills == 0:
        return {
            "fills": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "return_bps": 0.0,
            "final_cash_usdt": starting_cash,
            "avg_net_bps": 0.0,
            "realized_loss_bps": 0.0,
            "worst_trade_bps": 0.0,
        }
    cash = starting_cash
    for net_bps in trades["net_bps"].astype(float):
        cash *= 1.0 + net_bps / 10000.0
    wins = int((trades["net_bps"].astype(float) > 0.0).sum())
    return {
        "fills": fills,
        "wins": wins,
        "losses": fills - wins,
        "win_rate": float(wins / fills),
        "return_bps": float((cash / starting_cash - 1.0) * 10000.0),
        "final_cash_usdt": float(cash),
        "avg_net_bps": float(trades["net_bps"].astype(float).mean()),
        "realized_loss_bps": float((-trades.loc[trades["net_bps"] < 0.0, "net_bps"]).sum()),
        "worst_trade_bps": float(trades["net_bps"].astype(float).min()),
    }


def _select_threshold(frame: pd.DataFrame, *, min_fills: int) -> dict[str, float]:
    best: dict[str, float] | None = None
    for threshold in np.arange(0.35, 0.91, 0.05):
        accepted = frame[frame["sl_probability"] >= threshold].copy()
        metrics = _score_trades(accepted, starting_cash=100.0)
        score = (
            float(metrics["return_bps"])
            - 0.20 * float(metrics["realized_loss_bps"])
            + 180.0 * float(metrics["win_rate"])
            - max(0, min_fills - int(metrics["fills"])) * 70.0
        )
        row = {
            "threshold": float(threshold),
            "score": float(score),
            "fills": float(metrics["fills"]),
            "return_bps": float(metrics["return_bps"]),
            "win_rate": float(metrics["win_rate"]),
            "realized_loss_bps": float(metrics["realized_loss_bps"]),
        }
        if best is None or row["score"] > best["score"]:
            best = row
    return best or {"threshold": 1.0, "score": -float("inf"), "fills": 0.0}


def _predict_probability(model: Any, x: pd.DataFrame) -> np.ndarray:
    if not hasattr(model, "predict_proba"):
        return np.zeros(len(x))
    classes = list(model.classes_) if hasattr(model, "classes_") else list(model[-1].classes_)
    probabilities = model.predict_proba(x)
    if 1 not in classes:
        return np.zeros(len(x))
    return probabilities[:, classes.index(1)]


def _baseline_fold_metrics(candidates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fold, frame in candidates.groupby("fold"):
        metrics = _score_trades(frame, starting_cash=100.0)
        rows.append({"fold": int(fold), **metrics})
    return pd.DataFrame(rows).sort_values("fold")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--frozen-dir",
        type=Path,
        default=Path("labs/results/all4one_walkforward_sl_supervisor/frozen_champion"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("labs/results/all4one_walkforward_sl_supervisor/sl_acceptance_v1"),
    )
    parser.add_argument("--model-kind", choices=["logistic", "hgb"], default="logistic")
    parser.add_argument("--min-train-folds", type=int, default=1)
    parser.add_argument("--min-fills", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260624)
    args = parser.parse_args()

    candidates = _load_candidates(args.frozen_dir)
    if candidates.empty:
        raise SystemExit(f"no candidate trades found under {args.frozen_dir}")
    feature_columns = _feature_columns(candidates)
    args.out.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(args.out / "candidate_trades.csv", index=False)
    baseline_folds = _baseline_fold_metrics(candidates)
    baseline_folds.to_csv(args.out / "baseline_fold_metrics.csv", index=False)

    rows: list[dict[str, Any]] = []
    accepted_rows: list[pd.DataFrame] = []
    models_dir = args.out / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for fold in sorted(candidates["fold"].unique()):
        train = candidates[candidates["fold"] < fold].copy()
        test = candidates[candidates["fold"] == fold].copy()
        if train["fold"].nunique() < args.min_train_folds or train["sl_label"].nunique() < 2:
            row = {
                "fold": int(fold),
                "status": "skipped_no_prior_training",
                "threshold": None,
                "baseline_return_bps": _score_trades(test, starting_cash=100.0)["return_bps"],
                "filtered_return_bps": None,
                "baseline_fills": int(len(test)),
                "filtered_fills": 0,
            }
            rows.append(row)
            continue
        model = _make_model(args.model_kind, args.seed + int(fold))
        model.fit(train[feature_columns], train["sl_label"].astype(int))
        train_scored = train.copy()
        test_scored = test.copy()
        train_scored["sl_probability"] = _predict_probability(model, train[feature_columns])
        test_scored["sl_probability"] = _predict_probability(model, test[feature_columns])
        threshold = _select_threshold(train_scored, min_fills=args.min_fills)
        accepted = test_scored[test_scored["sl_probability"] >= threshold["threshold"]].copy()
        accepted["sl_threshold"] = threshold["threshold"]
        accepted_rows.append(accepted)
        baseline = _score_trades(test, starting_cash=100.0)
        filtered = _score_trades(accepted, starting_cash=100.0)
        try:
            auc = roc_auc_score(test_scored["sl_label"].astype(int), test_scored["sl_probability"])
        except ValueError:
            auc = None
        precision = precision_score(
            test_scored["sl_label"].astype(int),
            (test_scored["sl_probability"] >= threshold["threshold"]).astype(int),
            zero_division=0,
        )
        rows.append(
            {
                "fold": int(fold),
                "status": "ok",
                "model_kind": args.model_kind,
                "threshold": threshold["threshold"],
                "train_folds": int(train["fold"].nunique()),
                "train_rows": int(len(train)),
                "test_rows": int(len(test)),
                "test_auc": auc,
                "test_accept_precision": float(precision),
                "baseline_return_bps": baseline["return_bps"],
                "filtered_return_bps": filtered["return_bps"],
                "return_delta_bps": filtered["return_bps"] - baseline["return_bps"],
                "baseline_fills": baseline["fills"],
                "filtered_fills": filtered["fills"],
                "baseline_wins": baseline["wins"],
                "filtered_wins": filtered["wins"],
                "baseline_losses": baseline["losses"],
                "filtered_losses": filtered["losses"],
                "baseline_win_rate": baseline["win_rate"],
                "filtered_win_rate": filtered["win_rate"],
                "baseline_realized_loss_bps": baseline["realized_loss_bps"],
                "filtered_realized_loss_bps": filtered["realized_loss_bps"],
                "baseline_worst_trade_bps": baseline["worst_trade_bps"],
                "filtered_worst_trade_bps": filtered["worst_trade_bps"],
            }
        )
        joblib.dump(model, models_dir / f"fold_{int(fold):02d}_{args.model_kind}.joblib")

    fold_results = pd.DataFrame(rows).sort_values("fold")
    fold_results.to_csv(args.out / "sl_acceptance_fold_results.csv", index=False)
    accepted = pd.concat(accepted_rows, ignore_index=True) if accepted_rows else pd.DataFrame()
    accepted.to_csv(args.out / "accepted_trades.csv", index=False)
    comparable_folds = fold_results[fold_results["status"] == "ok"].copy()
    if comparable_folds.empty:
        aggregate = {"comparable_folds": 0}
    else:
        aggregate = {
            "comparable_folds": int(len(comparable_folds)),
            "positive_filtered_folds": int((comparable_folds["filtered_return_bps"] > 0.0).sum()),
            "improved_folds": int((comparable_folds["return_delta_bps"] > 0.0).sum()),
            "baseline_return_bps_sum": float(comparable_folds["baseline_return_bps"].sum()),
            "filtered_return_bps_sum": float(comparable_folds["filtered_return_bps"].sum()),
            "return_delta_bps_sum": float(comparable_folds["return_delta_bps"].sum()),
            "baseline_fills": int(comparable_folds["baseline_fills"].sum()),
            "filtered_fills": int(comparable_folds["filtered_fills"].sum()),
            "baseline_losses": int(comparable_folds["baseline_losses"].sum()),
            "filtered_losses": int(comparable_folds["filtered_losses"].sum()),
            "baseline_realized_loss_bps": float(comparable_folds["baseline_realized_loss_bps"].sum()),
            "filtered_realized_loss_bps": float(comparable_folds["filtered_realized_loss_bps"].sum()),
        }
    summary = {
        "strategy": "all4one_sl_acceptance_v1",
        "status": "research_only_filter_test",
        "model_kind": args.model_kind,
        "feature_columns": feature_columns,
        "candidate_rows": int(len(candidates)),
        "folds": fold_results.to_dict(orient="records"),
        "aggregate": aggregate,
        "artifacts": {
            "candidate_trades_csv": str(args.out / "candidate_trades.csv"),
            "accepted_trades_csv": str(args.out / "accepted_trades.csv"),
            "baseline_fold_metrics_csv": str(args.out / "baseline_fold_metrics.csv"),
            "sl_acceptance_fold_results_csv": str(args.out / "sl_acceptance_fold_results.csv"),
            "models_dir": str(models_dir),
        },
        "note": (
            "Research-only SL acceptance filter. It filters already-executed frozen benchmark candidates "
            "and does not backfill skipped opportunities or create broker-native orders."
        ),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"aggregate": aggregate, "summary": str(args.out / "summary.json")}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
