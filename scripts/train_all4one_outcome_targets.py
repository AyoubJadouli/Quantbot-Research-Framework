from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    mean_absolute_error,
    roc_auc_score,
)

from quantbot.research.all4one import All4OneConfig, SYMBOL_FEATURES_5M, _add_symbol_features_and_labels
from quantbot.research.volume_perturbation import load_compact_candles


def _safe_auc(y_true: pd.Series, probability: np.ndarray) -> float | None:
    if y_true.nunique() < 2:
        return None
    return float(roc_auc_score(y_true.astype(int), probability))


def _safe_ap(y_true: pd.Series, probability: np.ndarray) -> float | None:
    if y_true.nunique() < 2:
        return None
    return float(average_precision_score(y_true.astype(int), probability))


def _future_close_bps(close: pd.Series, bars: int, roundtrip_fee_bps: float) -> pd.Series:
    return (close.shift(-bars) / close - 1.0) * 10000.0 - roundtrip_fee_bps


def _future_realized_vol_bps(close: pd.Series, bars: int) -> pd.Series:
    returns = np.log(close / close.shift(1)).fillna(0.0) * 10000.0
    return returns.pow(2).shift(-bars + 1).rolling(bars, min_periods=max(2, bars // 2)).sum().pow(0.5)


def _add_outcome_targets(frame: pd.DataFrame, config: All4OneConfig) -> pd.DataFrame:
    out = frame.copy()
    horizon = config.peak_window_bars
    out["future_close_net_bps"] = _future_close_bps(out["close"].astype(float), horizon, config.roundtrip_fee_bps)
    out["future_realized_vol_bps"] = _future_realized_vol_bps(out["close"].astype(float), horizon)
    out["target_before_stop"] = (
        (out["future_peak_net_bps"] >= config.min_exit_net_bps)
        & (out["future_trough_gross_bps"] >= -config.stop_loss_bps)
    ).astype(int)
    out["stop_hit_risk"] = (out["future_trough_gross_bps"] <= -config.stop_loss_bps).astype(int)
    out["positive_close_return"] = (out["future_close_net_bps"] > 0.0).astype(int)
    out["high_mfe"] = (out["future_peak_net_bps"] >= config.min_exit_net_bps).astype(int)
    vol_threshold = out["future_realized_vol_bps"].rolling(1000, min_periods=100).quantile(0.65)
    out["high_future_volatility"] = (out["future_realized_vol_bps"] >= vol_threshold).astype(int)
    return out


def _build_long_dataset(candle_dir: Path, interval: str, config: All4OneConfig) -> pd.DataFrame:
    candles = load_compact_candles(candle_dir, interval=interval)
    frames = []
    for _, symbol_frame in candles.groupby("symbol"):
        featured = _add_symbol_features_and_labels(symbol_frame, config)
        frames.append(_add_outcome_targets(featured, config))
    long = pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    for rank_col, source in {
        "x_ret_1h_rank": "ret_1h_bps",
        "x_ret_4h_rank": "ret_4h_bps",
        "x_volume_z_rank": "volume_z_4h",
        "x_position_4h_rank": "position_4h",
        "x_drawdown_rank": "drawdown_from_4h_high_bps",
        "x_volatility_rank": "volatility_4h_bps",
        "x_vwap_dist_rank": "vwap_dist_4h_bps",
    }.items():
        long[rank_col] = long.groupby("timestamp")[source].rank(pct=True)
    market_context = long.groupby("timestamp").agg(
        x_market_ret_1h_mean_bps=("ret_1h_bps", "mean"),
        x_market_ret_4h_mean_bps=("ret_4h_bps", "mean"),
        x_market_breadth_1h=("ret_1h_bps", lambda values: float((values > 0.0).mean())),
        x_market_volatility_4h_median_bps=("volatility_4h_bps", "median"),
    )
    long = long.join(market_context, on="timestamp")
    for column in SYMBOL_FEATURES_5M:
        long[column] = long[column].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    targets = [
        "future_peak_net_bps",
        "future_trough_gross_bps",
        "future_close_net_bps",
        "future_realized_vol_bps",
        "target_before_stop",
        "stop_hit_risk",
        "positive_close_return",
        "high_mfe",
        "high_future_volatility",
    ]
    return long.dropna(subset=SYMBOL_FEATURES_5M + targets).reset_index(drop=True)


def _fit_classifier(train_x: pd.DataFrame, train_y: pd.Series, seed: int, max_iter: int) -> Any:
    if train_y.nunique() < 2:
        model = DummyClassifier(strategy="constant", constant=int(train_y.iloc[0]))
    else:
        model = HistGradientBoostingClassifier(
            max_iter=max_iter,
            learning_rate=0.045,
            max_leaf_nodes=31,
            l2_regularization=0.05,
            class_weight="balanced",
            random_state=seed,
        )
    model.fit(train_x, train_y.astype(int))
    return model


def _fit_regressor(train_x: pd.DataFrame, train_y: pd.Series, seed: int, max_iter: int) -> Any:
    if train_y.nunique() < 2:
        model = DummyRegressor(strategy="mean")
    else:
        model = HistGradientBoostingRegressor(
            max_iter=max_iter,
            learning_rate=0.045,
            max_leaf_nodes=31,
            l2_regularization=0.05,
            random_state=seed,
        )
    model.fit(train_x, train_y.astype(float))
    return model


def _positive_probability(model: Any, x: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x)
        classes = list(getattr(model, "classes_", []))
        if 1 in classes:
            return probabilities[:, classes.index(1)]
        return np.zeros(len(x), dtype=float)
    return model.predict(x).astype(float)


def _threshold_frontier(y_true: pd.Series, probability: np.ndarray, *, target: str) -> list[dict[str, Any]]:
    y = y_true.astype(int).to_numpy()
    rows: list[dict[str, Any]] = []
    for threshold in np.arange(0.05, 0.96, 0.05):
        prediction = (probability >= threshold).astype(int)
        accepted = int(prediction.sum())
        rows.append(
            {
                "target": target,
                "threshold": float(threshold),
                "accepted": accepted,
                "coverage": float(accepted / max(len(y), 1)),
                "precision": float(precision_score(y, prediction, zero_division=0)),
                "recall": float(recall_score(y, prediction, zero_division=0)),
            }
        )
    return rows


def _precision_gate_frontier(
    validation: pd.DataFrame,
    probabilities: dict[str, np.ndarray],
    config: All4OneConfig,
) -> list[dict[str, Any]]:
    max_buy_after_trough_bars = (
        config.dip_lookback_bars
        if config.max_buy_after_trough_bars is None
        else config.max_buy_after_trough_bars
    )
    candidate = (
        (validation["dist_to_low_4h_bps"].astype(float) <= config.max_dip_distance_bps)
        & (validation["bars_since_low_4h"].astype(float) >= config.min_buy_after_trough_bars)
        & (validation["bars_since_low_4h"].astype(float) <= max_buy_after_trough_bars)
    ).to_numpy()
    high_mfe = probabilities.get("high_mfe")
    stop_risk = probabilities.get("stop_hit_risk")
    if high_mfe is None or stop_risk is None:
        return []
    actual_high_mfe = validation["high_mfe"].astype(int).to_numpy()
    actual_stop = validation["stop_hit_risk"].astype(int).to_numpy()
    actual_target_before_stop = validation["target_before_stop"].astype(int).to_numpy()
    rows: list[dict[str, Any]] = []
    for mfe_threshold in np.arange(0.55, 0.96, 0.05):
        for max_stop_probability in np.arange(0.05, 0.86, 0.05):
            accepted = candidate & (high_mfe >= mfe_threshold) & (stop_risk <= max_stop_probability)
            count = int(accepted.sum())
            if count == 0:
                rows.append(
                    {
                        "mfe_threshold": float(mfe_threshold),
                        "max_stop_probability": float(max_stop_probability),
                        "accepted": 0,
                        "coverage_all_rows": 0.0,
                        "coverage_candidates": 0.0,
                        "high_mfe_precision": 0.0,
                        "stop_hit_rate": 0.0,
                        "target_before_stop_precision": 0.0,
                        "avg_future_peak_net_bps": 0.0,
                        "avg_future_trough_gross_bps": 0.0,
                    }
                )
                continue
            rows.append(
                {
                    "mfe_threshold": float(mfe_threshold),
                    "max_stop_probability": float(max_stop_probability),
                    "accepted": count,
                    "coverage_all_rows": float(count / max(len(validation), 1)),
                    "coverage_candidates": float(count / max(int(candidate.sum()), 1)),
                    "high_mfe_precision": float(actual_high_mfe[accepted].mean()),
                    "stop_hit_rate": float(actual_stop[accepted].mean()),
                    "target_before_stop_precision": float(actual_target_before_stop[accepted].mean()),
                    "avg_future_peak_net_bps": float(validation.loc[accepted, "future_peak_net_bps"].mean()),
                    "avg_future_trough_gross_bps": float(validation.loc[accepted, "future_trough_gross_bps"].mean()),
                }
            )
    return rows


def _evaluate_classifier(train: pd.DataFrame, validation: pd.DataFrame, feature_columns: list[str], target: str, seed: int, max_iter: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model = _fit_classifier(train[feature_columns], train[target], seed, max_iter)
    probability = _positive_probability(model, validation[feature_columns])
    predicted = (probability >= 0.5).astype(int)
    y = validation[target].astype(int)
    frontier = _threshold_frontier(y, probability, target=target)
    viable = [row for row in frontier if row["accepted"] >= 50]
    best_precision = max(viable or frontier, key=lambda row: (row["precision"], row["accepted"]))
    return (
        {
            "target": target,
            "kind": "classifier",
            "train_positive_rate": float(train[target].mean()),
            "validation_positive_rate": float(validation[target].mean()),
            "roc_auc": _safe_auc(y, probability),
            "average_precision": _safe_ap(y, probability),
            "balanced_accuracy_at_050": float(balanced_accuracy_score(y, predicted)) if y.nunique() > 1 else None,
            "best_precision_threshold": best_precision["threshold"],
            "best_precision": best_precision["precision"],
            "best_precision_recall": best_precision["recall"],
            "best_precision_accepted": best_precision["accepted"],
            "best_precision_coverage": best_precision["coverage"],
            "model": model,
        },
        frontier,
    )


def _evaluate_regressor(train: pd.DataFrame, validation: pd.DataFrame, feature_columns: list[str], target: str, seed: int, max_iter: int) -> dict[str, Any]:
    model = _fit_regressor(train[feature_columns], train[target], seed, max_iter)
    prediction = model.predict(validation[feature_columns])
    y = validation[target].astype(float).to_numpy()
    corr = float(np.corrcoef(prediction, y)[0, 1]) if np.std(prediction) > 1e-9 and np.std(y) > 1e-9 else None
    return {
        "target": target,
        "kind": "regressor",
        "validation_mae": float(mean_absolute_error(y, prediction)),
        "validation_corr": corr,
        "model": model,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare learnable All4One outcome targets from OHLCV+indicators.")
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one_outcome_targets"))
    parser.add_argument("--train-months", type=float, default=1.0)
    parser.add_argument("--validation-months", type=float, default=0.25)
    parser.add_argument("--model-max-iter", type=int, default=80)
    parser.add_argument("--seed", type=int, default=20260624)
    args = parser.parse_args()

    config = replace(
        All4OneConfig(),
        train_months=args.train_months,
        validation_months=args.validation_months,
        calibration_months=0.0,
        max_dip_distance_bps=30.0,
        min_exit_net_bps=100.0,
        stop_loss_bps=260.0,
        max_target_net_bps=260.0,
        model_max_iter=args.model_max_iter,
    )
    long = _build_long_dataset(args.candle_dir, args.interval, config)
    end = pd.Timestamp(long["timestamp"].max()).tz_convert("UTC")
    validation_start = end - pd.Timedelta(days=30.4375 * args.validation_months)
    train_start = validation_start - pd.Timedelta(days=30.4375 * args.train_months)
    train = long[(long["timestamp"] >= train_start) & (long["timestamp"] < validation_start)].copy()
    validation = long[(long["timestamp"] >= validation_start) & (long["timestamp"] <= end)].copy()
    if len(train) < 500 or len(validation) < 100:
        raise SystemExit(f"not enough rows: train={len(train)} validation={len(validation)}")

    classifier_targets = [
        "target_before_stop",
        "stop_hit_risk",
        "positive_close_return",
        "high_mfe",
        "high_future_volatility",
    ]
    regressor_targets = [
        "future_peak_net_bps",
        "future_trough_gross_bps",
        "future_close_net_bps",
        "future_realized_vol_bps",
    ]
    rows: list[dict[str, Any]] = []
    frontier_rows: list[dict[str, Any]] = []
    models: dict[str, Any] = {}
    validation_probabilities: dict[str, np.ndarray] = {}
    for offset, target in enumerate(classifier_targets):
        result, frontier = _evaluate_classifier(
            train,
            validation,
            SYMBOL_FEATURES_5M,
            target,
            args.seed + offset,
            args.model_max_iter,
        )
        models[target] = result.pop("model")
        validation_probabilities[target] = _positive_probability(models[target], validation[SYMBOL_FEATURES_5M])
        rows.append(result)
        frontier_rows.extend(frontier)
    for offset, target in enumerate(regressor_targets, start=100):
        result = _evaluate_regressor(
            train,
            validation,
            SYMBOL_FEATURES_5M,
            target,
            args.seed + offset,
            args.model_max_iter,
        )
        models[target] = result.pop("model")
        rows.append(result)

    args.out.mkdir(parents=True, exist_ok=True)
    model_dir = args.out / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, model_dir / f"{name}.joblib")
    metrics = pd.DataFrame(rows)
    metrics.to_csv(args.out / "target_metrics.csv", index=False)
    frontier = pd.DataFrame(frontier_rows)
    frontier.to_csv(args.out / "target_precision_frontier.csv", index=False)
    gate_frontier = pd.DataFrame(_precision_gate_frontier(validation, validation_probabilities, config))
    gate_frontier.to_csv(args.out / "precision_gate_frontier.csv", index=False)
    validation_labels_path = args.out / "validation_labeled_ohlcv_indicators.csv"
    validation[
        ["timestamp", "symbol"]
        + SYMBOL_FEATURES_5M
        + classifier_targets
        + regressor_targets
    ].to_csv(validation_labels_path, index=False)
    best_classifiers = metrics[metrics["kind"] == "classifier"].sort_values(
        ["roc_auc", "average_precision"],
        ascending=[False, False],
        na_position="last",
    )
    best_regressors = metrics[metrics["kind"] == "regressor"].sort_values(
        ["validation_corr"],
        ascending=[False],
        na_position="last",
    )
    viable_gates = gate_frontier[gate_frontier["accepted"] >= 25].copy() if not gate_frontier.empty else pd.DataFrame()
    if not viable_gates.empty:
        viable_gates["precision_score"] = (
            viable_gates["target_before_stop_precision"]
            + viable_gates["high_mfe_precision"]
            - viable_gates["stop_hit_rate"]
            + np.minimum(viable_gates["coverage_candidates"] * 10.0, 0.5)
        )
        best_gate = viable_gates.sort_values(
            ["precision_score", "target_before_stop_precision", "accepted"],
            ascending=[False, False, False],
        ).iloc[0].to_dict()
    else:
        best_gate = None
    summary = {
        "status": "research_only_outcome_target_predictability_scan",
        "academic_rationale": {
            "exact_minimum": "Rejected as primary target because exact turning points are sparse and noisy.",
            "tested_targets": {
                "target_before_stop": "Triple-barrier style target: profit barrier before stop/time barrier.",
                "stop_hit_risk": "Maximum adverse excursion / stop-risk proxy.",
                "high_mfe": "Maximum favorable excursion above target, easier than exact peak timing.",
                "high_future_volatility": "Realized volatility/risk state, often more persistent than returns.",
                "positive_close_return": "Coarse forward return direction over the holding horizon.",
            },
        },
        "config": asdict(config),
        "split": {
            "train_start": train_start.isoformat(),
            "validation_start": validation_start.isoformat(),
            "validation_end": end.isoformat(),
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
        },
        "best_classifier": best_classifiers.iloc[0].to_dict() if not best_classifiers.empty else None,
        "best_regressor": best_regressors.iloc[0].to_dict() if not best_regressors.empty else None,
        "best_precision_gate": best_gate,
        "metrics": metrics.to_dict(orient="records"),
        "artifacts": {
            "target_metrics_csv": str(args.out / "target_metrics.csv"),
            "target_precision_frontier_csv": str(args.out / "target_precision_frontier.csv"),
            "precision_gate_frontier_csv": str(args.out / "precision_gate_frontier.csv"),
            "validation_labeled_ohlcv_indicators_csv": str(validation_labels_path),
            "models_dir": str(model_dir),
        },
        "note": "Uses OHLCV-derived All4One indicators only. Research/paper output; no broker order path.",
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(
        json.dumps(
            {
                "best_classifier": summary["best_classifier"],
                "best_regressor": summary["best_regressor"],
                "best_precision_gate": summary["best_precision_gate"],
                "summary": str(args.out / "summary.json"),
            },
            indent=2,
            sort_keys=True,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
