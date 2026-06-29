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
            l2_regularization=0.05,
            class_weight="balanced",
            random_state=seed,
        ).fit(train_x, train_y.astype(int)),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=220,
            max_depth=10,
            min_samples_leaf=25,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ).fit(train_x, train_y.astype(int)),
        "random_forest": RandomForestClassifier(
            n_estimators=180,
            max_depth=9,
            min_samples_leaf=30,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ).fit(train_x, train_y.astype(int)),
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.35,
                class_weight="balanced",
                max_iter=1000,
                random_state=seed,
            ),
        ).fit(train_x, train_y.astype(int)),
    }


def _ensemble_probability(models: dict[str, Any], x: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    parts = {name: _positive_probability(model, x) for name, model in models.items()}
    stacked = np.column_stack(list(parts.values()))
    return stacked.mean(axis=1), parts


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an All4One candidate-quality ensemble for fallback ranking.")
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one_candidate_quality_ensemble"))
    parser.add_argument("--train-months", type=float, default=21.0)
    parser.add_argument("--validation-months", type=float, default=3.0)
    parser.add_argument("--max-iter", type=int, default=180)
    parser.add_argument("--seed", type=int, default=20260625)
    args = parser.parse_args()

    config = replace(
        All4OneConfig(),
        train_months=args.train_months,
        validation_months=args.validation_months,
        calibration_months=0.0,
        min_exit_net_bps=100.0,
        stop_loss_bps=260.0,
        max_target_net_bps=260.0,
    )
    long = _build_long_dataset(args.candle_dir, "5m", config).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    end = pd.Timestamp(long["timestamp"].max()).tz_convert("UTC")
    validation_start = end - pd.Timedelta(days=30.4375 * args.validation_months)
    train_start = validation_start - pd.Timedelta(days=30.4375 * args.train_months)
    train = long[(long["timestamp"] >= train_start) & (long["timestamp"] < validation_start)].copy()
    validation = long[(long["timestamp"] >= validation_start) & (long["timestamp"] <= end)].copy()
    feature_columns = list(SYMBOL_FEATURES_5M)
    train_x = train[feature_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    validation_x = validation[feature_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    targets = {
        "target_before_stop": train["target_before_stop"].astype(int),
        "high_mfe": train["high_mfe"].astype(int),
        "safe_non_stop": (train["stop_hit_risk"].astype(int) == 0).astype(int),
        "positive_close_return": train["positive_close_return"].astype(int),
    }
    all_models: dict[str, dict[str, Any]] = {}
    predictions = validation[[
        "timestamp",
        "symbol",
        "target_before_stop",
        "high_mfe",
        "stop_hit_risk",
        "positive_close_return",
        "future_peak_net_bps",
        "future_trough_gross_bps",
    ]].copy()
    metrics: dict[str, Any] = {}
    for target, train_y in targets.items():
        models = _fit_models(train_x, train_y, args.seed, args.max_iter)
        all_models[target] = models
        ensemble, parts = _ensemble_probability(models, validation_x)
        predictions[f"quality_{target}_probability"] = ensemble
        for name, values in parts.items():
            predictions[f"quality_{target}_{name}_probability"] = values
        if target == "safe_non_stop":
            y = (validation["stop_hit_risk"].astype(int) == 0).astype(int).to_numpy()
        else:
            y = validation[target].astype(int).to_numpy()
        metrics[f"{target}_auc"] = _safe_auc(y, ensemble)
        metrics[f"{target}_ap"] = _safe_ap(y, ensemble)

    predictions["quality_composite_probability"] = (
        predictions["quality_target_before_stop_probability"]
        * predictions["quality_high_mfe_probability"]
        * predictions["quality_safe_non_stop_probability"]
    ).pow(1.0 / 3.0)

    args.out.mkdir(parents=True, exist_ok=True)
    model_dir = args.out / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(all_models, model_dir / "candidate_quality_ensemble.joblib")
    predictions_path = args.out / "validation_candidate_quality_predictions.csv"
    predictions.to_csv(predictions_path, index=False)
    summary = {
        "strategy": "all4one_candidate_quality_ensemble",
        "status": "research_only_model_predictions",
        "config": asdict(config),
        "split": {
            "train_start": train_start.isoformat(),
            "validation_start": validation_start.isoformat(),
            "validation_end": end.isoformat(),
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
        },
        "models": ["hist_gradient_boosting", "extra_trees", "random_forest", "logistic"],
        "metrics": metrics,
        "artifacts": {
            "validation_predictions_csv": str(predictions_path),
            "models_dir": str(model_dir),
        },
        "note": "Research-only ensemble. It emits fallback-ranking probabilities and does not create broker-native orders.",
    }
    summary_path = args.out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"metrics": metrics, "summary": str(summary_path)}, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
