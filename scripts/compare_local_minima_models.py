#!/usr/bin/env python3
"""Research-only local-extremum model and window comparison."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader

from quantbot.data.public_archive import PublicArchiveLoadResult, load_spot_klines
from quantbot.ml.local_minima_campaign import (
    BASE_FEATURES,
    ExtremumKind,
    MinimaSequenceDataset,
    PolicySpec,
    RobustSequenceScaler,
    SampleRefs,
    SequenceBottomModel,
    SymbolSamples,
    WindowSpec,
    balanced_training_refs,
    event_metrics,
    labels_for_refs,
    localization_metrics,
    make_symbol_samples,
    multitask_loss,
    seed_everything,
    select_threshold,
    simulate_policy,
    split_refs,
    tabular_for_refs,
)


class _OfflineNotFoundResponse:
    status_code = 404
    headers: dict[str, str] = {}

    def raise_for_status(self) -> None:
        return None


def _json_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return sha256(encoded).hexdigest()


def _read_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("configuration must be a mapping")
    safety = payload.get("safety", {})
    required = {
        "operational_action": "NO_TRADE",
        "paper_research_only": True,
        "trade_authorized": False,
        "deployment_ready": False,
        "no_mainnet_order_path": True,
        "no_authenticated_exchange_path": True,
        "no_broker_native_requests": True,
    }
    for key, expected in required.items():
        if safety.get(key) != expected:
            raise ValueError(f"unsafe configuration: safety.{key} must be {expected!r}")
    policy = payload.get("paper_policy", {})
    if policy.get("execute_next_open") is not True:
        raise ValueError("paper policy must execute at the next open")
    if policy.get("same_candle_collision") != "stop_first":
        raise ValueError("paper policy must resolve same-candle collisions stop-first")
    return payload


def _period(value: object) -> pd.Timestamp:
    timestamp = pd.Timestamp(str(value))
    if timestamp.tzinfo is None:
        raise ValueError(f"timestamp must include timezone: {value}")
    return timestamp.tz_convert("UTC")


def _load_frames(
    config: dict[str, Any], *, local_only: bool
) -> tuple[dict[str, pd.DataFrame], list[dict[str, object]]]:
    data = config["data"]
    start = _period(data["load_start"])
    end = _period(data["load_end_exclusive"])
    frames: dict[str, pd.DataFrame] = {}
    sources: list[dict[str, object]] = []

    def deny_network(*_args: object, **_kwargs: object) -> _OfflineNotFoundResponse:
        return _OfflineNotFoundResponse()

    for symbol in config["symbols"]:
        result: PublicArchiveLoadResult = load_spot_klines(
            symbol=str(symbol),
            interval=str(data["interval"]),
            start=start,
            end=end,
            cache_dir=Path(str(data["cache_dir"])),
            http_get=deny_network if local_only else None,
        )
        if result.missing_days:
            raise ValueError(f"{symbol} has missing archive days: {result.missing_days[:10]}")
        frame = result.candles
        expected = pd.date_range(start, end, freq="5min", inclusive="left")
        if data.get("require_complete_grid") is True and not pd.DatetimeIndex(
            frame["timestamp"]
        ).equals(expected):
            missing = expected.difference(pd.DatetimeIndex(frame["timestamp"]))
            raise ValueError(
                f"{symbol} does not have a complete 5-minute grid; missing={len(missing)}"
            )
        frames[str(symbol)] = frame
        sources.extend(asdict(source) for source in result.source_files)
        print(f"loaded {symbol}: {len(frame):,} complete 5-minute bars", flush=True)
    return frames, sources


def _sample_sets(
    samples: list[SymbolSamples], config: dict[str, Any], *, smoke: bool
) -> tuple[SampleRefs, SampleRefs, SampleRefs, SampleRefs]:
    splits = config["splits"]
    lookback = int(config["target"]["lookback_bars"])
    train = split_refs(
        samples,
        start=_period(splits["train_start"]),
        end=_period(splits["train_end_exclusive"]),
        lookback=lookback,
    )
    validation = split_refs(
        samples,
        start=_period(splits["validation_start"]),
        end=_period(splits["validation_end_exclusive"]),
        lookback=lookback,
    )
    holdout = split_refs(
        samples,
        start=_period(splits["holdout_start"]),
        end=_period(splits["holdout_end_exclusive"]),
        lookback=lookback,
    )
    training = config["training"]
    balanced = balanced_training_refs(
        samples,
        train,
        negative_ratio=int(training["negative_to_positive_ratio"]),
        maximum_rows=5_000 if smoke else int(training["maximum_training_rows"]),
        seed=int(training["seed"]),
    )
    if smoke:
        validation = SampleRefs(validation.symbol_ids[::12], validation.rows[::12])
        holdout = SampleRefs(holdout.symbol_ids[::6], holdout.rows[::6])
    return train, balanced, validation, holdout


def _tabular_models(seed: int, smoke: bool) -> dict[str, BaseEstimator]:
    trees = 30 if smoke else 160
    iterations = 25 if smoke else 120
    return {
        "logistic": make_pipeline(
            RobustScaler(),
            LogisticRegression(
                C=0.5, class_weight="balanced", max_iter=300, random_state=seed
            ),
        ),
        "weighted_linear_svm": make_pipeline(
            StandardScaler(),
            LinearSVC(C=0.2, class_weight="balanced", max_iter=4_000, random_state=seed),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=trees,
            min_samples_leaf=20,
            max_features=0.5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_iter=iterations,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=0.5,
            random_state=seed,
        ),
        "gaussian_causal_bayes": make_pipeline(StandardScaler(), GaussianNB()),
        "mlp": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                alpha=0.001,
                batch_size=512,
                learning_rate_init=0.001,
                max_iter=5 if smoke else 25,
                shuffle=False,
                random_state=seed,
            ),
        ),
    }


def _predict_estimator(model: BaseEstimator, values: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(values)
        return np.asarray(probability[:, 1], dtype=float)
    decision = np.asarray(model.decision_function(values), dtype=float)
    decision = np.clip(decision, -30.0, 30.0)
    return cast(np.ndarray, 1.0 / (1.0 + np.exp(-decision)))


def _train_deep(
    name: str,
    samples: list[SymbolSamples],
    train_refs: SampleRefs,
    validation_refs: SampleRefs,
    config: dict[str, Any],
    *,
    smoke: bool,
) -> tuple[SequenceBottomModel, RobustSequenceScaler, np.ndarray, list[dict[str, float]]]:
    training = config["training"]
    lookback = int(config["target"]["lookback_bars"])
    scaler = RobustSequenceScaler.fit(samples, train_refs)
    train_dataset = MinimaSequenceDataset(samples, train_refs, scaler, lookback)
    validation_dataset = MinimaSequenceDataset(samples, validation_refs, scaler, lookback)
    kind = "attention_cnn_lstm" if name == "plr_attention_cnn_lstm" else name
    model = SequenceBottomModel(
        kind=kind,  # type: ignore[arg-type]
        input_size=len(BASE_FEATURES),
        hidden_size=int(training["hidden_size"]),
        lookback=lookback,
    )
    batch_size = int(training["deep_batch_size"])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    validation_loader = DataLoader(
        validation_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    labels = labels_for_refs(samples, train_refs)
    positive_weight = float((~labels).sum() / max(labels.sum(), 1))
    history: list[dict[str, float]] = []
    epochs = 1 if smoke else int(training["deep_epochs"])
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            output = model(batch["x"])
            loss = multitask_loss(
                output,
                batch["label"],
                batch["net"],
                positive_weight=positive_weight,
                focal=name in {"attention_cnn_lstm", "plr_attention_cnn_lstm"},
            )
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["gradient_clip"]))
            optimizer.step()
            running += float(loss.detach()) * len(batch["x"])
            seen += len(batch["x"])
        scores, _, validation_loss = _predict_deep(model, validation_loader)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": running / max(seen, 1),
                "validation_loss": validation_loss,
            }
        )
        print(
            f"{name}: epoch={epoch} train_loss={history[-1]['train_loss']:.5f} "
            f"validation_loss={validation_loss:.5f}",
            flush=True,
        )
    if name == "plr_attention_cnn_lstm":
        candidate = np.asarray(
            [
                samples[int(symbol_id)].plr_candidate[int(row)]
                for symbol_id, row in zip(
                    validation_refs.symbol_ids, validation_refs.rows, strict=True
                )
            ]
        )
        scores = np.where(candidate, scores, 0.0)
    return model, scaler, scores, history


@torch.no_grad()
def _predict_deep(
    model: SequenceBottomModel, loader: DataLoader[dict[str, torch.Tensor]]
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    scores: list[np.ndarray] = []
    representations: list[np.ndarray] = []
    total_loss = 0.0
    seen = 0
    for batch in loader:
        output = model(batch["x"])
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            output["event_logit"], batch["label"]
        )
        scores.append(torch.sigmoid(output["event_logit"]).cpu().numpy())
        representations.append(output["representation"].cpu().numpy())
        total_loss += float(loss) * len(batch["x"])
        seen += len(batch["x"])
    return np.concatenate(scores), np.concatenate(representations), total_loss / max(seen, 1)


def _deep_predict_refs(
    model: SequenceBottomModel,
    scaler: RobustSequenceScaler,
    samples: list[SymbolSamples],
    refs: SampleRefs,
    config: dict[str, Any],
    *,
    plr_mask: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    dataset = MinimaSequenceDataset(
        samples, refs, scaler, int(config["target"]["lookback_bars"])
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["training"]["deep_batch_size"]),
        shuffle=False,
        num_workers=0,
    )
    scores, representations, _ = _predict_deep(model, loader)
    if plr_mask:
        candidate = np.asarray(
            [
                samples[int(symbol_id)].plr_candidate[int(row)]
                for symbol_id, row in zip(refs.symbol_ids, refs.rows, strict=True)
            ]
        )
        scores = np.where(candidate, scores, 0.0)
    return scores, representations


def _evaluate_scores(
    samples: list[SymbolSamples],
    refs: SampleRefs,
    scores: np.ndarray,
    threshold: float,
    window: WindowSpec,
    policy: PolicySpec,
) -> tuple[dict[str, Any], pd.DataFrame]:
    labels = labels_for_refs(samples, refs)
    metrics: dict[str, Any] = event_metrics(labels, scores, threshold)
    metrics["localization"] = localization_metrics(
        samples, refs, scores, threshold, window.bars
    )
    paper, trades = simulate_policy(
        samples, refs, scores, threshold, cost_bps=policy.round_trip_cost_bps
    )
    metrics["paper_31bps"] = paper
    return metrics, trades


def _result_row(
    name: str, validation: dict[str, Any], threshold: float, passed: bool
) -> dict[str, object]:
    paper = validation["paper_31bps"]
    return {
        "model": name,
        "threshold": threshold,
        "validation_gate_passed": passed,
        "validation_average_precision": validation["average_precision"],
        "validation_precision": validation["precision"],
        "validation_recall": validation["recall"],
        "validation_f1": validation["f1"],
        "validation_trades": paper["trades"],
        "validation_mean_net_bps": paper["mean_net_bps"],
        "validation_return_bps": paper["compounded_return_bps"],
        "validation_max_drawdown_bps": paper["maximum_drawdown_bps"],
    }


def main(
    default_config: Path = Path("config/local-minima-comparison.research.yaml"),
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=default_config
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()

    config = _read_config(args.config)
    extremum = cast(ExtremumKind, str(config["target"].get("extremum", "minimum")))
    if extremum not in {"minimum", "maximum"}:
        raise ValueError("target.extremum must be 'minimum' or 'maximum'")
    if extremum == "maximum":
        policy_config = config.get("paper_policy", {})
        if policy_config.get("spot_sell_to_cash_then_reenter") is not True:
            raise ValueError("maximum policy must be a Spot sell-to-cash/re-entry cycle")
        if policy_config.get("shorting_allowed") is not False:
            raise ValueError("maximum policy must explicitly prohibit shorting")
    if args.smoke:
        config = deepcopy(config)
        config["data"]["load_end_exclusive"] = "2026-07-01T00:00:00Z"
        config["splits"]["validation_end_exclusive"] = "2026-06-24T00:00:00Z"
        config["splits"]["holdout_start"] = "2026-06-24T00:00:00Z"
        config["splits"]["holdout_end_exclusive"] = "2026-07-01T00:00:00Z"
    seed = int(config["training"]["seed"])
    seed_everything(seed)
    torch.set_num_threads(int(config["training"]["torch_threads"]))
    output = args.out or Path(str(config["results"]["output_dir"]))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory must be new or empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir()

    frames, sources = _load_frames(config, local_only=args.local_only)
    policy = PolicySpec(
        take_profit_bps=float(config["paper_policy"]["take_profit_bps"]),
        stop_loss_bps=float(config["paper_policy"]["stop_loss_bps"]),
        round_trip_cost_bps=float(config["paper_policy"]["round_trip_cost_bps"]),
    )
    minimum_trades = 3 if args.smoke else int(config["paper_policy"]["minimum_validation_trades"])

    scout_rows: list[dict[str, object]] = []
    scout_payloads: dict[int, tuple[list[SymbolSamples], SampleRefs, SampleRefs, SampleRefs]] = {}
    for bars in config["target"]["candidate_window_bars"]:
        window = WindowSpec(bars=int(bars), rebound_bps=float(config["target"]["rebound_bps"]))
        samples = [
            make_symbol_samples(symbol, frames[symbol], window, policy, extremum=extremum)
            for symbol in config["symbols"]
        ]
        _, train_refs, validation_refs, holdout_refs = _sample_sets(
            samples, config, smoke=args.smoke
        )
        x_train = tabular_for_refs(samples, train_refs)
        y_train = labels_for_refs(samples, train_refs)
        x_validation = tabular_for_refs(samples, validation_refs)
        model = HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_iter=25 if args.smoke else 120,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=0.5,
            random_state=seed,
        )
        model.fit(x_train, y_train)
        scores = model.predict_proba(x_validation)[:, 1]
        threshold, paper, passed = select_threshold(
            samples,
            validation_refs,
            scores,
            cost_bps=policy.round_trip_cost_bps,
            minimum_trades=minimum_trades,
        )
        scout_rows.append(
            {
                "window_bars": window.bars,
                "window_minutes": window.minutes,
                "threshold": threshold,
                "validation_gate_passed": passed,
                **paper,
            }
        )
        scout_payloads[window.bars] = (samples, train_refs, validation_refs, holdout_refs)
        print(
            f"window scout {window.minutes}m: return={paper['compounded_return_bps']:.2f}bps "
            f"trades={paper['trades']} passed={passed}",
            flush=True,
        )
    scout = pd.DataFrame(scout_rows).sort_values(
        ["validation_gate_passed", "compounded_return_bps", "mean_net_bps"],
        ascending=[False, False, False],
    )
    scout.to_csv(output / "window-scout.csv", index=False)
    selected_bars = int(scout.iloc[0]["window_bars"])
    selected_window = WindowSpec(
        bars=selected_bars, rebound_bps=float(config["target"]["rebound_bps"])
    )
    samples, train_refs, validation_refs, holdout_refs = scout_payloads[selected_bars]
    x_train = tabular_for_refs(samples, train_refs)
    y_train = labels_for_refs(samples, train_refs)
    x_validation = tabular_for_refs(samples, validation_refs)
    x_holdout = tabular_for_refs(samples, holdout_refs)

    validation_scores: dict[str, np.ndarray] = {}
    holdout_predictors: dict[str, Any] = {}
    histories: dict[str, list[dict[str, float]]] = {}
    for name, model in _tabular_models(seed, args.smoke).items():
        print(f"training {name} on {len(train_refs):,} rows", flush=True)
        model.fit(x_train, y_train)
        validation_scores[name] = _predict_estimator(model, x_validation)
        holdout_predictors[name] = model
        joblib.dump(model, output / "models" / f"{name}.joblib")

    deep_names = (
        "cnn",
        "gru",
        "lstm",
        "transformer",
        "cnn_gru",
        "attention_cnn_lstm",
        "plr_attention_cnn_lstm",
    )
    deep_payloads: dict[str, tuple[SequenceBottomModel, RobustSequenceScaler]] = {}
    for name in deep_names:
        print(f"training {name} on {len(train_refs):,} rows", flush=True)
        model, scaler, scores, history = _train_deep(
            name,
            samples,
            train_refs,
            validation_refs,
            config,
            smoke=args.smoke,
        )
        validation_scores[name] = scores
        deep_payloads[name] = (model, scaler)
        histories[name] = history
        torch.save(
            {
                "state_dict": model.state_dict(),
                "kind": model.kind,
                "input_features": list(BASE_FEATURES),
                "scaler_median": torch.from_numpy(scaler.median),
                "scaler_scale": torch.from_numpy(scaler.scale),
                "deployment_ready": False,
                "operational_action": "NO_TRADE",
            },
            output / "models" / f"{name}.pt",
        )

    gru_model, gru_scaler = deep_payloads["gru"]
    _, train_representation = _deep_predict_refs(
        gru_model, gru_scaler, samples, train_refs, config
    )
    _, validation_representation = _deep_predict_refs(
        gru_model, gru_scaler, samples, validation_refs, config
    )
    feature_boost = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=25 if args.smoke else 120,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        l2_regularization=0.5,
        random_state=seed,
    )
    feature_boost.fit(train_representation, y_train)
    validation_scores["gru_feature_boosting"] = feature_boost.predict_proba(
        validation_representation
    )[:, 1]
    holdout_predictors["gru_feature_boosting"] = feature_boost
    joblib.dump(feature_boost, output / "models" / "gru_feature_boosting.joblib")

    validation_results: dict[str, dict[str, Any]] = {}
    thresholds: dict[str, float] = {}
    gate_passed: dict[str, bool] = {}
    comparison_rows: list[dict[str, object]] = []
    for name, scores in validation_scores.items():
        threshold, _, passed = select_threshold(
            samples,
            validation_refs,
            scores,
            cost_bps=policy.round_trip_cost_bps,
            minimum_trades=minimum_trades,
        )
        validation, trades = _evaluate_scores(
            samples, validation_refs, scores, threshold, selected_window, policy
        )
        thresholds[name] = threshold
        gate_passed[name] = passed
        validation_results[name] = validation
        comparison_rows.append(_result_row(name, validation, threshold, passed))
        trades.to_csv(output / f"validation-trades-{name}.csv", index=False)

    comparison = pd.DataFrame(comparison_rows).sort_values(
        ["validation_gate_passed", "validation_return_bps", "validation_average_precision"],
        ascending=[False, False, False],
    )
    comparison.to_csv(output / "model-comparison-validation.csv", index=False)
    selected_model = str(comparison.iloc[0]["model"])
    selected_gate_passed = bool(comparison.iloc[0]["validation_gate_passed"])
    print(
        f"frozen selection before holdout: model={selected_model} "
        f"window={selected_window.minutes}m "
        f"gate_passed={selected_gate_passed}",
        flush=True,
    )

    holdout_scores: dict[str, np.ndarray] = {}
    for name, predictor in holdout_predictors.items():
        if name == "gru_feature_boosting":
            _, representation = _deep_predict_refs(
                gru_model, gru_scaler, samples, holdout_refs, config
            )
            holdout_scores[name] = predictor.predict_proba(representation)[:, 1]
        else:
            holdout_scores[name] = _predict_estimator(predictor, x_holdout)
    for name, (model, scaler) in deep_payloads.items():
        scores, _ = _deep_predict_refs(
            model,
            scaler,
            samples,
            holdout_refs,
            config,
            plr_mask=name == "plr_attention_cnn_lstm",
        )
        holdout_scores[name] = scores

    holdout_results: dict[str, dict[str, Any]] = {}
    holdout_rows: list[dict[str, object]] = []
    for name, scores in holdout_scores.items():
        result, trades = _evaluate_scores(
            samples, holdout_refs, scores, thresholds[name], selected_window, policy
        )
        holdout_results[name] = result
        paper = result["paper_31bps"]
        holdout_rows.append(
            {
                "model": name,
                "validation_selected": name == selected_model,
                "validation_gate_passed": gate_passed[name],
                "holdout_average_precision": result["average_precision"],
                "holdout_precision": result["precision"],
                "holdout_recall": result["recall"],
                "holdout_f1": result["f1"],
                "holdout_trades": paper["trades"],
                "holdout_mean_net_bps": paper["mean_net_bps"],
                "holdout_return_bps": paper["compounded_return_bps"],
                "holdout_max_drawdown_bps": paper["maximum_drawdown_bps"],
            }
        )
        trades.to_csv(output / f"holdout-trades-{name}.csv", index=False)
    pd.DataFrame(holdout_rows).sort_values("model").to_csv(
        output / "model-comparison-holdout.csv", index=False
    )

    selected_stress: dict[str, dict[str, float | int]] = {}
    for cost in config["paper_policy"]["cost_stress_bps"]:
        paper, trades = simulate_policy(
            samples,
            holdout_refs,
            holdout_scores[selected_model],
            thresholds[selected_model],
            cost_bps=float(cost),
        )
        selected_stress[str(float(cost))] = paper
        trades.to_csv(output / f"selected-holdout-trades-{int(float(cost))}bps.csv", index=False)

    operational_action = "PAPER_CANDIDATE" if selected_gate_passed else "NO_TRADE"
    summary = {
        "campaign_id": config["campaign_id"],
        "extremum": extremum,
        "status": "COMPLETED_RESEARCH_ONLY",
        "operational_action": "NO_TRADE",
        "research_selection": operational_action,
        "trade_authorized": False,
        "deployment_ready": False,
        "selected_window": asdict(selected_window),
        "selected_model": selected_model,
        "selected_validation_gate_passed": selected_gate_passed,
        "selected_threshold": thresholds[selected_model],
        "selected_validation": validation_results[selected_model],
        "selected_holdout": holdout_results[selected_model],
        "selected_holdout_cost_stress": selected_stress,
        "window_scout": scout_rows,
        "validation_models": validation_results,
        "holdout_models": holdout_results,
        "training_history": histories,
        "sample_counts": {
            "balanced_training": len(train_refs),
            "validation": len(validation_refs),
            "holdout": len(holdout_refs),
            "training_positive": int(y_train.sum()),
        },
        "model_count": len(validation_scores),
        "models": sorted(validation_scores),
        "policy": asdict(policy),
        "config_sha256": _json_hash(config),
        "source_manifest_sha256": _json_hash(sources),
        "source_file_count": len(sources),
        "limitations": config.get("limitations", []),
        "notes": [
            "The window and model were frozen from validation metrics before holdout scoring.",
            "Holdout results for non-selected models are diagnostics and were not used "
            "to reselect.",
            "Histogram gradient boosting is the installed CPU-safe tree control, not exact "
            "XGBoost.",
            "GRU feature boosting reproduces the deep-feature/tree-head idea, not the full "
            "WGAN-GP paper.",
            "For maximum targets, paper returns measure sell-to-cash/re-entry advantage versus "
            "continuous holding; they do not represent a short position.",
        ],
    }
    (output / "source-manifest.json").write_text(
        json.dumps(sources, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=str, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
