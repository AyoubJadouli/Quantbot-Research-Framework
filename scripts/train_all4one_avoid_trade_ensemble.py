from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from quantbot.research.all4one import All4OneConfig, SYMBOL_FEATURES_5M
from train_all4one_outcome_targets import _build_long_dataset


def _positive_probability(model: Any, x: pd.DataFrame) -> np.ndarray:
    probabilities = model.predict_proba(x)
    classes = list(getattr(model, "classes_", []))
    if 1 in classes:
        return probabilities[:, classes.index(1)]
    return np.zeros(len(x), dtype=float)


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def _safe_ap(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return float(average_precision_score(y, p))


def _fit_models(train_x: pd.DataFrame, train_y: pd.Series, seed: int, max_iter: int) -> dict[str, Any]:
    return {
        "hgb": HistGradientBoostingClassifier(
            max_iter=max_iter,
            learning_rate=0.045,
            max_leaf_nodes=31,
            l2_regularization=0.06,
            class_weight="balanced",
            random_state=seed,
        ).fit(train_x, train_y.astype(int)),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=180,
            max_depth=10,
            min_samples_leaf=25,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ).fit(train_x, train_y.astype(int)),
        "random_forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=9,
            min_samples_leaf=30,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ).fit(train_x, train_y.astype(int)),
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.30, class_weight="balanced", max_iter=1000, random_state=seed),
        ).fit(train_x, train_y.astype(int)),
    }


def _ensemble_probability(models: dict[str, Any], x: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    parts = {name: _positive_probability(model, x) for name, model in models.items()}
    stacked = np.column_stack(list(parts.values()))
    return stacked.mean(axis=1), parts


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an All4One avoid-trade ensemble for fallback loss filtering.")
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one_avoid_trade_ensemble"))
    parser.add_argument("--train-months", type=float, default=21.0)
    parser.add_argument("--validation-months", type=float, default=3.0)
    parser.add_argument("--fallback-hours", type=float, default=1.75)
    parser.add_argument("--fallback-target-bps", type=float, default=20.0)
    parser.add_argument("--fallback-stop-bps", type=float, default=100.0)
    parser.add_argument("--max-iter", type=int, default=120)
    parser.add_argument("--max-train-rows", type=int, default=0)
    parser.add_argument("--max-validation-rows", type=int, default=0)
    parser.add_argument(
        "--symbols",
        default="",
        help="Optional comma-separated symbol subset for focused avoid models, e.g. WLDUSDT,TAOUSDT,ZECUSDT.",
    )
    parser.add_argument("--seed", type=int, default=20260625)
    args = parser.parse_args()

    config = replace(
        All4OneConfig(),
        train_months=args.train_months,
        validation_months=args.validation_months,
        calibration_months=0.0,
        peak_window_hours=args.fallback_hours,
        min_exit_net_bps=args.fallback_target_bps,
        stop_loss_bps=args.fallback_stop_bps,
        max_target_net_bps=args.fallback_target_bps,
    )
    long = _build_long_dataset(args.candle_dir, "5m", config).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    symbol_filter = tuple(symbol.strip().upper() for symbol in args.symbols.split(",") if symbol.strip())
    if symbol_filter:
        long = long[long["symbol"].astype(str).str.upper().isin(symbol_filter)].copy()
        if long.empty:
            raise SystemExit(f"No rows matched --symbols={args.symbols!r}")
    end = pd.Timestamp(long["timestamp"].max()).tz_convert("UTC")
    validation_start = end - pd.Timedelta(days=30.4375 * args.validation_months)
    train_start = validation_start - pd.Timedelta(days=30.4375 * args.train_months)
    train = long[(long["timestamp"] >= train_start) & (long["timestamp"] < validation_start)].copy()
    validation = long[(long["timestamp"] >= validation_start) & (long["timestamp"] <= end)].copy()
    rng = np.random.default_rng(args.seed)
    full_train_rows = len(train)
    full_validation_rows = len(validation)
    if args.max_train_rows > 0 and len(train) > args.max_train_rows:
        train = train.iloc[np.sort(rng.choice(len(train), size=args.max_train_rows, replace=False))].copy()
    if args.max_validation_rows > 0 and len(validation) > args.max_validation_rows:
        validation = validation.iloc[np.sort(rng.choice(len(validation), size=args.max_validation_rows, replace=False))].copy()

    def labels(frame: pd.DataFrame) -> dict[str, pd.Series]:
        stop = frame["stop_hit_risk"].astype(int)
        target_before_stop = frame["target_before_stop"].astype(int)
        close_loss = (frame["future_close_net_bps"].astype(float) <= 0.0).astype(int)
        weak_timeout = ((target_before_stop == 0) & (stop == 0) & (close_loss == 1)).astype(int)
        any_bad = ((stop == 1) | (weak_timeout == 1)).astype(int)
        good_trade = ((target_before_stop == 1) | ((stop == 0) & (frame["future_close_net_bps"].astype(float) > 0.0))).astype(int)
        return {
            "avoid_any_bad": any_bad,
            "avoid_stop": stop,
            "avoid_weak_timeout": weak_timeout,
            "good_trade": good_trade,
        }

    train_labels = labels(train)
    validation_labels = labels(validation)
    feature_columns = list(SYMBOL_FEATURES_5M)
    train_x = train[feature_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    validation_x = validation[feature_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    all_models: dict[str, dict[str, Any]] = {}
    predictions = validation[[
        "timestamp",
        "symbol",
        "target_before_stop",
        "stop_hit_risk",
        "future_peak_net_bps",
        "future_trough_gross_bps",
        "future_close_net_bps",
    ]].copy()
    metrics: dict[str, Any] = {}
    for target, train_y in train_labels.items():
        models = _fit_models(train_x, train_y, args.seed, args.max_iter)
        all_models[target] = models
        ensemble, parts = _ensemble_probability(models, validation_x)
        predictions[f"{target}_probability"] = ensemble
        for name, values in parts.items():
            predictions[f"{target}_{name}_probability"] = values
        y = validation_labels[target].astype(int).to_numpy()
        metrics[f"{target}_auc"] = _safe_auc(y, ensemble)
        metrics[f"{target}_ap"] = _safe_ap(y, ensemble)

    predictions["avoid_trade_probability"] = np.maximum.reduce(
        [
            predictions["avoid_any_bad_probability"].to_numpy(float),
            predictions["avoid_stop_probability"].to_numpy(float),
            predictions["avoid_weak_timeout_probability"].to_numpy(float),
        ]
    )

    args.out.mkdir(parents=True, exist_ok=True)
    model_dir = args.out / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(all_models, model_dir / "avoid_trade_ensemble.joblib")
    predictions_path = args.out / "validation_avoid_trade_predictions.csv"
    predictions.to_csv(predictions_path, index=False)
    summary = {
        "strategy": "all4one_avoid_trade_ensemble",
        "status": "research_only_loss_avoidance_model",
        "config": asdict(config),
        "failure_labels": {
            "avoid_any_bad": "stop hit or weak timeout close loss",
            "avoid_stop": "short-horizon stop-loss label",
            "avoid_weak_timeout": "no target/no stop but future close is non-positive",
            "good_trade": "target-before-stop or non-stop positive close",
        },
        "split": {
            "symbols": list(symbol_filter) if symbol_filter else "all",
            "train_start": train_start.isoformat(),
            "validation_start": validation_start.isoformat(),
            "validation_end": end.isoformat(),
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "full_train_rows_before_cap": int(full_train_rows),
            "full_validation_rows_before_cap": int(full_validation_rows),
        },
        "metrics": metrics,
        "artifacts": {
            "validation_predictions_csv": str(predictions_path),
            "models_dir": str(model_dir),
        },
        "note": "Research-only avoid model. It emits candidate veto probabilities and does not create broker-native orders.",
    }
    summary_path = args.out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"metrics": metrics, "summary": str(summary_path)}, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
