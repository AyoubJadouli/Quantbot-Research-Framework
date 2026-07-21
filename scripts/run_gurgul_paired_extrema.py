#!/usr/bin/env python3
"""Run the research-only Gurgul-inspired paired daily-extrema campaign."""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantbot.data.public_archive import PublicArchiveLoadResult, load_spot_klines
from quantbot.research.gurgul_extrema import (
    FEATURE_NAMES,
    DailyExtremaNet,
    DailySamples,
    DeepFamily,
    ModelFamily,
    PredictionSlice,
    RobustFeatureScaler,
    balanced_rows,
    buy_and_hold_benchmark,
    decision_rows,
    event_metrics,
    make_daily_samples,
    purged_training_rows,
    seed_everything,
    select_threshold,
    sequence_values,
    simulate_paired_strategy,
)

DEFAULT_CONFIG = Path("config/gurgul-paired-extrema.research.yaml")


class _OfflineNotFoundResponse:
    status_code = 404
    headers: dict[str, str] = {}

    def raise_for_status(self) -> None:
        return None


@dataclass
class FittedTargetModel:
    family: ModelFamily
    estimator: BaseEstimator | DailyExtremaNet
    scaler: RobustFeatureScaler
    sequence_days: int

    def predict(self, sample: DailySamples, rows: np.ndarray) -> np.ndarray:
        sequence = sequence_values(sample, rows, self.sequence_days)
        scaled = self.scaler.transform(sequence)
        if self.family in {"lstm", "tft_proxy"}:
            model = cast(DailyExtremaNet, self.estimator)
            model.eval()
            scores: list[np.ndarray] = []
            with torch.no_grad():
                for start in range(0, len(scaled), 512):
                    batch = torch.from_numpy(scaled[start : start + 512])
                    scores.append(torch.sigmoid(model(batch)).cpu().numpy())
            return np.concatenate(scores).astype(float)
        estimator = cast(Any, self.estimator)
        flat = scaled.reshape(len(scaled), -1)
        return np.asarray(estimator.predict_proba(flat)[:, 1], dtype=float)


def _json_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return sha256(encoded).hexdigest()


def _period(value: object) -> pd.Timestamp:
    timestamp = pd.Timestamp(str(value))
    if timestamp.tzinfo is None:
        raise ValueError(f"timestamp must include timezone: {value}")
    return timestamp.tz_convert("UTC")


def _read_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("configuration must be a mapping")
    expected = {
        "research_only": True,
        "trade_authorized": False,
        "deployment_ready": False,
        "operational_action": "NO_TRADE",
        "promotion_eligible": False,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"unsafe configuration: {key} must be {value!r}")
    compliance = payload.get("compliance", {})
    for key, value in {
        "policy_mode": "research_only_no_orders",
        "spot_only": True,
        "fully_funded": True,
        "allow_short": False,
        "allow_leverage": False,
        "allow_borrowing": False,
    }.items():
        if compliance.get(key) != value:
            raise ValueError(f"unsafe compliance setting: {key}")
    strategy = payload.get("strategy", {})
    if strategy.get("execute_next_open") is not True:
        raise ValueError("strategy must execute at the next open")
    if strategy.get("conflict_action") != "HOLD_STATE":
        raise ValueError("conflicting extrema forecasts must preserve state")
    return payload


def _load_frames(
    config: dict[str, Any], *, local_only: bool
) -> tuple[dict[str, pd.DataFrame], list[dict[str, object]]]:
    data = config["data"]
    start = _period(data["start"])
    end = _period(data["end_exclusive"])

    def deny_network(*_args: object, **_kwargs: object) -> _OfflineNotFoundResponse:
        return _OfflineNotFoundResponse()

    frames: dict[str, pd.DataFrame] = {}
    sources: list[dict[str, object]] = []
    for symbol_value in config["symbols"]:
        symbol = str(symbol_value)
        result: PublicArchiveLoadResult = load_spot_klines(
            symbol=symbol,
            interval="1d",
            start=start,
            end=end,
            cache_dir=Path(str(data["cache_dir"])),
            http_get=deny_network if local_only else None,
        )
        if result.missing_days:
            raise ValueError(f"{symbol} has missing daily archives: {result.missing_days[:10]}")
        expected = pd.date_range(start, end, freq="1D", inclusive="left")
        if data.get("require_complete_grid") is True and not pd.DatetimeIndex(
            result.candles["timestamp"]
        ).equals(expected):
            raise ValueError(f"{symbol} daily grid is incomplete")
        frames[symbol] = result.candles
        sources.extend(asdict(source) for source in result.source_files)
        print(f"loaded {symbol}: {len(result.candles):,} daily bars", flush=True)
    return frames, sources


def _fit_target_model(
    family: ModelFamily,
    sample: DailySamples,
    rows: np.ndarray,
    labels: np.ndarray,
    config: dict[str, Any],
    *,
    seed: int,
    smoke: bool,
) -> FittedTargetModel:
    model_config = config["models"]
    sequence_days = int(config["target"]["sequence_days"])
    selected = balanced_rows(
        labels,
        rows,
        negative_to_positive_ratio=int(model_config["negative_to_positive_ratio"]),
        seed=seed,
    )
    raw = sequence_values(sample, selected, sequence_days)
    scaler = RobustFeatureScaler.fit(raw.reshape(-1, raw.shape[-1]))
    values = scaler.transform(raw)
    target = labels[selected].astype(int)
    if family == "logistic":
        estimator: BaseEstimator | DailyExtremaNet = LogisticRegression(
            C=0.5,
            class_weight="balanced",
            max_iter=500,
            random_state=seed,
        )
        cast(Any, estimator).fit(values.reshape(len(values), -1), target)
    elif family == "hist_gradient_boosting":
        estimator = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=30 if smoke else 120,
            max_leaf_nodes=15,
            min_samples_leaf=10,
            l2_regularization=1.0,
            random_state=seed,
        )
        cast(Any, estimator).fit(values.reshape(len(values), -1), target)
    elif family == "mlp":
        estimator = MLPClassifier(
            hidden_layer_sizes=(48, 24),
            alpha=0.002,
            batch_size=min(128, len(values)),
            learning_rate_init=0.001,
            max_iter=15 if smoke else 100,
            shuffle=False,
            random_state=seed,
        )
        cast(Any, estimator).fit(values.reshape(len(values), -1), target)
    else:
        deep_family: DeepFamily = family
        estimator = DailyExtremaNet(
            deep_family,
            input_size=len(FEATURE_NAMES),
            hidden_size=int(model_config["hidden_size"]),
            dropout=0.1,
        )
        dataset = TensorDataset(
            torch.from_numpy(values), torch.from_numpy(target.astype("float32"))
        )
        loader = DataLoader(
            dataset,
            batch_size=int(model_config["deep_batch_size"]),
            shuffle=True,
            num_workers=0,
        )
        optimizer = torch.optim.AdamW(
            estimator.parameters(),
            lr=float(model_config["learning_rate"]),
            weight_decay=float(model_config["weight_decay"]),
        )
        epochs = 2 if smoke else int(model_config["deep_epochs"])
        estimator.train()
        for _ in range(epochs):
            for batch_values, batch_target in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.binary_cross_entropy_with_logits(
                    estimator(batch_values), batch_target
                )
                loss.backward()  # type: ignore[no-untyped-call]
                nn.utils.clip_grad_norm_(estimator.parameters(), 1.0)
                optimizer.step()
    return FittedTargetModel(
        family=family,
        estimator=estimator,
        scaler=scaler,
        sequence_days=sequence_days,
    )


def _fit_pair(
    family: ModelFamily,
    sample: DailySamples,
    training_rows: np.ndarray,
    config: dict[str, Any],
    *,
    seed: int,
    smoke: bool,
) -> tuple[FittedTargetModel, FittedTargetModel]:
    minimum = _fit_target_model(
        family,
        sample,
        training_rows,
        sample.minimum_labels,
        config,
        seed=seed,
        smoke=smoke,
    )
    maximum = _fit_target_model(
        family,
        sample,
        training_rows,
        sample.maximum_labels,
        config,
        seed=seed + 1,
        smoke=smoke,
    )
    return minimum, maximum


def _prediction_slice(
    sample: DailySamples,
    rows: np.ndarray,
    models: tuple[FittedTargetModel, FittedTargetModel],
) -> PredictionSlice:
    return PredictionSlice(
        sample=sample,
        rows=rows,
        minimum_scores=models[0].predict(sample, rows),
        maximum_scores=models[1].predict(sample, rows),
    )


def _fold_end(start: pd.Timestamp, months: int) -> pd.Timestamp:
    return cast(pd.Timestamp, start + pd.DateOffset(months=months))


def _profile_summary(rows: list[dict[str, object]]) -> dict[str, float | int | bool]:
    returns = np.asarray(
        [float(cast(Any, row["strategy_return_bps"])) for row in rows]
    )
    excess = np.asarray(
        [float(cast(Any, row["excess_vs_buy_hold_bps"])) for row in rows]
    )
    factors = np.maximum(1.0 + returns / 10_000.0, 1e-9)
    return {
        "folds": len(rows),
        "positive_folds": int((returns > 0.0).sum()),
        "positive_excess_folds": int((excess > 0.0).sum()),
        "median_fold_return_bps": float(np.median(returns)),
        "median_excess_vs_buy_hold_bps": float(np.median(excess)),
        "compounded_fold_return_bps": float((np.prod(factors) - 1.0) * 10_000.0),
        "mean_minimum_average_precision": float(
            np.mean(
                [float(cast(Any, row["minimum_average_precision"])) for row in rows]
            )
        ),
        "mean_maximum_average_precision": float(
            np.mean(
                [float(cast(Any, row["maximum_average_precision"])) for row in rows]
            )
        ),
        "completed_cycles": int(
            sum(int(cast(Any, row["completed_cycles"])) for row in rows)
        ),
    }


def _save_model(
    model: FittedTargetModel,
    path: Path,
    *,
    symbol: str,
    target: str,
) -> None:
    if model.family in {"lstm", "tft_proxy"}:
        deep = cast(DailyExtremaNet, model.estimator)
        torch.save(
            {
                "state_dict": deep.state_dict(),
                "family": model.family,
                "symbol": symbol,
                "target": target,
                "feature_names": FEATURE_NAMES,
                "sequence_days": model.sequence_days,
                "scaler_median": torch.from_numpy(model.scaler.median),
                "scaler_scale": torch.from_numpy(model.scaler.scale),
                "trade_authorized": False,
                "deployment_ready": False,
                "operational_action": "NO_TRADE",
            },
            path.with_suffix(".pt"),
        )
    else:
        # Store only import-stable sklearn/numpy objects.  Serializing the
        # runner-local FittedTargetModel class would record it as
        # ``__main__.FittedTargetModel`` when this file is executed directly,
        # making the checkpoint impossible to load from another process.
        joblib.dump(
            {
                "estimator": model.estimator,
                "family": model.family,
                "symbol": symbol,
                "target": target,
                "feature_names": FEATURE_NAMES,
                "sequence_days": model.sequence_days,
                "scaler_median": model.scaler.median,
                "scaler_scale": model.scaler.scale,
                "trade_authorized": False,
                "deployment_ready": False,
                "operational_action": "NO_TRADE",
            },
            path.with_suffix(".joblib"),
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()

    config = _read_config(args.config)
    if args.smoke:
        config = deepcopy(config)
        config["target"]["windows_days"] = [7]
        config["cross_validation"]["fold_test_starts"] = config["cross_validation"][
            "fold_test_starts"
        ][-2:]
    seed = int(config["models"]["seed"])
    seed_everything(seed)
    torch.set_num_threads(int(config["models"]["torch_threads"]))
    output = args.out or Path(str(config["results"]["output_dir"]))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory must be new or empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir()

    frames, sources = _load_frames(
        config, local_only=bool(args.local_only or config["data"].get("local_only"))
    )
    symbols = [str(value) for value in config["symbols"]]
    sequence_days = int(config["target"]["sequence_days"])
    warmup_row = 90
    strategy = config["strategy"]
    primary_cost = float(strategy["round_trip_cost_bps"])
    thresholds = [float(value) for value in strategy["threshold_grid"]]
    folds = [_period(value) for value in config["cross_validation"]["fold_test_starts"]]
    test_months = int(config["cross_validation"]["fold_test_months"])
    calibration_days = int(config["cross_validation"]["calibration_days"])

    samples_by_window = {
        int(window): {
            symbol: make_daily_samples(symbol, frames[symbol], int(window))
            for symbol in symbols
        }
        for window in config["target"]["windows_days"]
    }
    fold_rows: list[dict[str, object]] = []
    profile_rows: list[dict[str, object]] = []
    family_values = [cast(ModelFamily, str(value)) for value in config["models"]["families"]]
    for window_days, samples in samples_by_window.items():
        for family_index, family in enumerate(family_values):
            current_fold_rows: list[dict[str, object]] = []
            print(f"profile window={window_days}d family={family}", flush=True)
            for fold_index, test_start in enumerate(folds):
                test_end = _fold_end(test_start, test_months)
                calibration_start = test_start - pd.Timedelta(days=calibration_days)
                calibration_predictions: dict[str, PredictionSlice] = {}
                test_predictions: dict[str, PredictionSlice] = {}
                for symbol_index, symbol in enumerate(symbols):
                    sample = samples[symbol]
                    training_rows = purged_training_rows(
                        sample, before=calibration_start, sequence_days=sequence_days
                    )
                    training_rows = training_rows[training_rows >= warmup_row]
                    calibration_rows = decision_rows(
                        sample,
                        execution_start=calibration_start,
                        execution_end=test_start,
                        sequence_days=sequence_days,
                    )
                    test_rows = decision_rows(
                        sample,
                        execution_start=test_start,
                        execution_end=test_end,
                        sequence_days=sequence_days,
                    )
                    model_seed = seed + window_days * 10_000 + family_index * 1_000
                    model_seed += fold_index * 10 + symbol_index * 2
                    models = _fit_pair(
                        family,
                        sample,
                        training_rows,
                        config,
                        seed=model_seed,
                        smoke=args.smoke,
                    )
                    calibration_predictions[symbol] = _prediction_slice(
                        sample, calibration_rows, models
                    )
                    test_predictions[symbol] = _prediction_slice(sample, test_rows, models)
                threshold, calibration_summary, threshold_passed = select_threshold(
                    calibration_predictions,
                    execution_start=calibration_start,
                    execution_end=test_start,
                    thresholds=thresholds,
                    round_trip_cost_bps=primary_cost,
                    minimum_completed_cycles=int(
                        strategy["minimum_calibration_completed_cycles"]
                    ),
                )
                result = simulate_paired_strategy(
                    test_predictions,
                    execution_start=test_start,
                    execution_end=test_end,
                    threshold=threshold,
                    round_trip_cost_bps=primary_cost,
                )
                benchmark = buy_and_hold_benchmark(
                    samples,
                    execution_start=test_start,
                    execution_end=test_end,
                    round_trip_cost_bps=primary_cost,
                )
                metrics = event_metrics(test_predictions, threshold)
                row: dict[str, object] = {
                    "window_days": window_days,
                    "family": family,
                    "fold": fold_index + 1,
                    "test_start": str(test_start),
                    "test_end": str(test_end),
                    "threshold": threshold,
                    "threshold_calibration_passed": threshold_passed,
                    "calibration_return_bps": calibration_summary["return_bps"],
                    "strategy_return_bps": result.summary["return_bps"],
                    "buy_hold_return_bps": benchmark["return_bps"],
                    "excess_vs_buy_hold_bps": float(result.summary["return_bps"])
                    - benchmark["return_bps"],
                    "maximum_drawdown_bps": result.summary["maximum_drawdown_bps"],
                    "completed_cycles": result.summary["completed_cycles"],
                    "wins": result.summary["wins"],
                    "losses": result.summary["losses"],
                    **metrics,
                }
                fold_rows.append(row)
                current_fold_rows.append(row)
                print(
                    f"  fold={fold_index + 1} threshold={threshold:.2f} "
                    f"return={float(result.summary['return_bps']):.2f}bps "
                    f"cycles={int(result.summary['completed_cycles'])}",
                    flush=True,
                )
            profile = _profile_summary(current_fold_rows)
            support_passed = int(profile["completed_cycles"]) >= int(
                strategy["minimum_cv_completed_cycles"]
            )
            gate_passed = (
                support_passed
                and int(profile["positive_folds"])
                >= int(strategy["minimum_cv_positive_folds"])
                and float(profile["median_fold_return_bps"]) > 0.0
                and float(profile["compounded_fold_return_bps"]) > 0.0
            )
            profile_rows.append(
                {
                    "window_days": window_days,
                    "family": family,
                    "cv_support_passed": support_passed,
                    "cv_gate_passed": gate_passed,
                    **profile,
                }
            )

    profiles = pd.DataFrame(profile_rows).sort_values(
        [
            "cv_gate_passed",
            "cv_support_passed",
            "compounded_fold_return_bps",
            "median_fold_return_bps",
        ],
        ascending=[False, False, False, False],
    )
    pd.DataFrame(fold_rows).to_csv(output / "cv-folds.csv", index=False)
    profiles.to_csv(output / "cv-profile-comparison.csv", index=False)
    selected_window = int(profiles.iloc[0]["window_days"])
    selected_family = cast(ModelFamily, str(profiles.iloc[0]["family"]))
    selected_cv_gate = bool(profiles.iloc[0]["cv_gate_passed"])
    print(
        f"frozen before holdout: window={selected_window}d family={selected_family} "
        f"cv_gate={selected_cv_gate}",
        flush=True,
    )

    samples = samples_by_window[selected_window]
    final_calibration_start = _period(
        config["cross_validation"]["final_calibration_start"]
    )
    holdout_start = _period(config["cross_validation"]["final_holdout_start"])
    holdout_end = _period(config["cross_validation"]["final_holdout_end_exclusive"])
    final_models: dict[str, tuple[FittedTargetModel, FittedTargetModel]] = {}
    calibration_predictions = {}
    holdout_predictions = {}
    prediction_rows: list[pd.DataFrame] = []
    selected_family_index = family_values.index(selected_family)
    for symbol_index, symbol in enumerate(symbols):
        sample = samples[symbol]
        training_rows = purged_training_rows(
            sample, before=final_calibration_start, sequence_days=sequence_days
        )
        training_rows = training_rows[training_rows >= warmup_row]
        models = _fit_pair(
            selected_family,
            sample,
            training_rows,
            config,
            seed=seed + selected_window * 10_000 + selected_family_index * 1_000 + symbol_index * 2,
            smoke=args.smoke,
        )
        final_models[symbol] = models
        calibration_rows = decision_rows(
            sample,
            execution_start=final_calibration_start,
            execution_end=holdout_start,
            sequence_days=sequence_days,
        )
        holdout_rows = decision_rows(
            sample,
            execution_start=holdout_start,
            execution_end=holdout_end,
            sequence_days=sequence_days,
        )
        calibration_predictions[symbol] = _prediction_slice(sample, calibration_rows, models)
        holdout_predictions[symbol] = _prediction_slice(sample, holdout_rows, models)
        prediction_rows.append(
            pd.DataFrame(
                {
                    "symbol": symbol,
                    "decision_timestamp": sample.timestamps[holdout_rows],
                    "execution_timestamp": sample.timestamps[holdout_rows + 1],
                    "minimum_score": holdout_predictions[symbol].minimum_scores,
                    "maximum_score": holdout_predictions[symbol].maximum_scores,
                    "minimum_label": sample.minimum_labels[holdout_rows],
                    "maximum_label": sample.maximum_labels[holdout_rows],
                    "label_valid": sample.label_valid[holdout_rows],
                }
            )
        )
        _save_model(
            models[0],
            output / "models" / f"{symbol}-minimum",
            symbol=symbol,
            target="minimum",
        )
        _save_model(
            models[1],
            output / "models" / f"{symbol}-maximum",
            symbol=symbol,
            target="maximum",
        )

    final_threshold, final_calibration, final_threshold_passed = select_threshold(
        calibration_predictions,
        execution_start=final_calibration_start,
        execution_end=holdout_start,
        thresholds=thresholds,
        round_trip_cost_bps=primary_cost,
        minimum_completed_cycles=int(strategy["minimum_calibration_completed_cycles"]),
    )
    pd.concat(prediction_rows, ignore_index=True).to_csv(
        output / "holdout-predictions.csv", index=False
    )
    holdout_by_cost: dict[str, dict[str, float | int]] = {}
    for cost_value in strategy["cost_stress_bps"]:
        cost = float(cost_value)
        result = simulate_paired_strategy(
            holdout_predictions,
            execution_start=holdout_start,
            execution_end=holdout_end,
            threshold=final_threshold,
            round_trip_cost_bps=cost,
        )
        holdout_by_cost[str(cost)] = result.summary
        result.events.to_csv(output / f"holdout-events-{int(cost)}bps.csv", index=False)
        result.daily.to_csv(output / f"holdout-daily-{int(cost)}bps.csv", index=False)
    holdout_metrics = event_metrics(holdout_predictions, final_threshold)
    benchmark_by_cost = {
        str(float(cost)): buy_and_hold_benchmark(
            samples,
            execution_start=holdout_start,
            execution_end=holdout_end,
            round_trip_cost_bps=float(cost),
        )
        for cost in strategy["cost_stress_bps"]
    }
    primary_holdout = holdout_by_cost[str(primary_cost)]
    research_gate = (
        selected_cv_gate
        and final_threshold_passed
        and float(holdout_by_cost["21.0"]["return_bps"]) > 0.0
        and float(primary_holdout["return_bps"]) > 0.0
    )
    summary = {
        "campaign_id": config["campaign_id"],
        "status": "COMPLETED_RESEARCH_ONLY",
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "deployment_ready": False,
        "promotion_eligible": False,
        "paper_doi": config["paper"]["doi"],
        "adaptation_notice": config["paper"]["adaptation_notice"],
        "selected_window_days": selected_window,
        "selected_family": selected_family,
        "selected_cv_gate_passed": selected_cv_gate,
        "selected_cv": profiles.iloc[0].to_dict(),
        "final_threshold": final_threshold,
        "final_threshold_calibration_passed": final_threshold_passed,
        "final_calibration": final_calibration,
        "holdout_event_metrics": holdout_metrics,
        "holdout_by_cost": holdout_by_cost,
        "holdout_buy_and_hold_by_cost": benchmark_by_cost,
        "research_gate_passed": research_gate,
        "profile_count": len(profiles),
        "fold_count": len(folds),
        "config_sha256": _json_hash(config),
        "source_manifest_sha256": _json_hash(sources),
        "source_file_count": len(sources),
        "limitations": config.get("limitations", []),
        "notes": [
            "The profile was frozen from seven expanding CV folds before holdout scoring.",
            "Minimum and maximum classifiers are separate and transact only at the next "
            "daily open.",
            "Conflicting signals preserve the current cash/inventory state.",
            "The paper assumes zero transaction costs; this adaptation charges every Spot side.",
            "Histogram gradient boosting and tft_proxy are explicit local approximations, "
            "not exact XGBoost/TFT.",
        ],
    }
    (output / "source-manifest.json").write_text(
        json.dumps(sources, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "selected_window_days": selected_window,
                "selected_family": selected_family,
                "selected_cv_gate_passed": selected_cv_gate,
                "final_threshold": final_threshold,
                "holdout_31bps": primary_holdout,
                "research_gate_passed": research_gate,
                "operational_action": "NO_TRADE",
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
