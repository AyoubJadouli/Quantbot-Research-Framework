#!/usr/bin/env python3
"""Iteratively refine false-positive OverWiner buy proposals, research only."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "quantbot-matplotlib"),
)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

from quantbot.ml.overwiner_buy_refiner import (  # noqa: E402
    BUY_REFINER_INPUT_COUNT,
    BuyPrecisionRefiner,
    BuyRefinerConfig,
    BuyRefinerDataset,
    PrecisionFrontierRow,
    build_buy_refiner_features,
    build_precision_frontier,
    initial_class_balanced_weights,
    select_precision_frontier_row,
    update_hard_negative_multipliers,
    weighted_refiner_loss,
)
from quantbot.ml.overwiner_forced_entry_exit import (  # noqa: E402
    DEFAULT_TIMEOUTS,
    ForcedEntryExitModelConfig,
    ForcedEntryModel,
    ForcedExitModel,
    replay_forced_policy,
)
from scripts import train_overwiner_forced_entry_exit as base  # noqa: E402

DEFAULT_CONFIG = Path("config/overwiner-buy-refiner.research.yaml")
SELECTION_NAME = "selection-manifest.json"
SELECTION_SEAL_NAME = "selection-seal.json"
SCORE_OPENED_NAME = "consumed-score-opened.json"
BASE_ENTRY_NAME = "base-entry-model.pt"
BASE_EXIT_NAME = "base-exit-model.pt"
REFINER_NAME = "buy-refiner-model.pt"
ROUND_FRONTIER_NAME = "november-round-frontier.csv"
CALIBRATION_NAME = "december-threshold-frontier.csv"
OOF_CANDIDATES_NAME = "oof-candidates.csv"
SUMMARY_NAME = "summary.json"
SCORE_CANDIDATES_NAME = "score-candidates.csv"
SCORE_TRADES_NAME = "accepted-score-trades.csv"
SCENARIOS_NAME = "scenario-summary.csv"
PLOT_NAME = "refined-vs-base-equity.png"
ARTIFACT_MANIFEST_NAME = "artifact-manifest.json"


@dataclass(frozen=True)
class LedgerBundle:
    dataset: BuyRefinerDataset
    trades: pd.DataFrame


@dataclass(frozen=True)
class RefinerFit:
    model: BuyPrecisionRefiner
    epoch_metrics: tuple[dict[str, float], ...]
    probabilities: np.ndarray


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train or score the iterative false-positive buy refiner. "
            "Research only; no broker path is created."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--selection-only", action="store_true")
    mode.add_argument("--score-consumed", action="store_true")
    return parser


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return {str(key): item for key, item in value.items()}


def _sequence(value: object, name: str) -> list[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be a sequence")
    return list(value)


def _load_config(path: Path) -> dict[str, Any]:
    config = _mapping(yaml.safe_load(path.read_text(encoding="utf-8")), "config")
    if set(config) != {
        "mode",
        "campaign_id",
        "data",
        "base_model",
        "splits",
        "sampling",
        "refiner",
        "training",
        "reporting",
        "safety",
    }:
        raise ValueError("refiner top-level configuration contract changed")
    if config.get("mode") != "research_only_no_orders":
        raise ValueError("refiner mode must remain research_only_no_orders")
    if config.get("campaign_id") != "overwiner_buy_refiner_posthoc_20260705_v1":
        raise ValueError("refiner campaign identity changed")
    safety = _mapping(config.get("safety"), "safety")
    required_safety = {
        "research_only": True,
        "post_hoc_consumed_evidence": True,
        "refiner_may_abstain": True,
        "stale_gap_or_schema_failure_action": "NO_TRADE",
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "deployment_ready": False,
        "no_mainnet_order_path": True,
        "score_may_not_repair_model_or_policy": True,
    }
    if any(safety.get(key) != value for key, value in required_safety.items()):
        raise ValueError("refiner safety boundary changed")
    data = _mapping(config.get("data"), "data")
    frozen_data = {
        "inherited_config": "config/overwiner-forced-entry-exit.research.yaml",
        "inherited_result": "labs/results/overwiner-forced-entry-exit/full-20260705-v1",
        "interval": "1m",
        "symbols": list(base.FROZEN_SYMBOLS),
    }
    if data != frozen_data:
        raise ValueError("refiner requires the frozen one-minute ten-pair universe")
    base_config = _mapping(config.get("base_model"), "base model")
    frozen_base = {
        "name": "medium_balanced",
        "pair_hidden": 32,
        "pair_embedding": 8,
        "context_size": 48,
        "exit_hidden": 64,
        "dropout": 0.10,
        "learning_rate": 0.0007,
        "duration_penalty_bps_per_minute": 0.10,
        "epochs": 2,
        "exit_probability_threshold": 0.50,
        "round_trip_cost_bps": 21.0,
        "robust_label_cost_bps": 31.0,
        "fee_stress_bps": [21.0, 31.0, 41.0],
    }
    if base_config != frozen_base:
        raise ValueError("two-epoch base model contract changed")
    splits = _mapping(config.get("splits"), "splits")
    frozen_splits = {
        "purge_minutes": 61,
        "oof_folds": [
            {
                "name": "jul_2025",
                "train_end_exclusive": "2025-07-01T00:00:00Z",
                "score_start": "2025-07-01T00:00:00Z",
                "score_terminal_open": "2025-07-31T23:59:00Z",
            },
            {
                "name": "sep_2025",
                "train_end_exclusive": "2025-09-01T00:00:00Z",
                "score_start": "2025-09-01T00:00:00Z",
                "score_terminal_open": "2025-09-30T23:59:00Z",
            },
            {
                "name": "nov_2025",
                "train_end_exclusive": "2025-11-01T00:00:00Z",
                "score_start": "2025-11-01T00:00:00Z",
                "score_terminal_open": "2025-11-30T23:59:00Z",
            },
        ],
        "round_fit_folds": ["jul_2025", "sep_2025"],
        "round_validation_fold": "nov_2025",
        "final_base_train_end_exclusive": "2025-12-01T00:00:00Z",
        "threshold_calibration_start": "2025-12-01T00:00:00Z",
        "threshold_calibration_terminal_open": "2025-12-31T23:59:00Z",
        "consumed_score_start": "2026-01-01T00:01:00Z",
        "consumed_score_terminal_open": "2026-06-30T23:00:00Z",
    }
    if splits != frozen_splits:
        raise ValueError("refiner temporal split contract changed")
    sampling = _mapping(config.get("sampling"), "sampling")
    frozen_sampling = {
        "oof_entry_rows": 40_000,
        "oof_exit_entry_rows": 8_000,
        "final_entry_rows": 120_000,
        "final_exit_entry_rows": 24_000,
        "exit_elapsed_minutes": list(range(1, 61)),
        "deterministic_seed": 20_260_759,
    }
    if sampling != frozen_sampling:
        raise ValueError("refiner base exit training must cover every elapsed minute")
    refiner = _mapping(config.get("refiner"), "refiner")
    frozen_refiner = {
        "input_size": BUY_REFINER_INPUT_COUNT,
        "hidden_size": 64,
        "bottleneck_size": 32,
        "dropout": 0.10,
        "learning_rate": 0.0005,
        "weight_decay": 0.0001,
        "gradient_clip": 1.0,
        "batch_size": 512,
        "epochs_per_round": 2,
        "maximum_rounds": 5,
        "mining_probability_threshold": 0.50,
        "hard_negative_multiplier": 2.0,
        "maximum_hard_negative_multiplier": 16.0,
        "acceptance_thresholds": [
            0.50,
            0.55,
            0.60,
            0.65,
            0.70,
            0.75,
            0.80,
            0.85,
            0.90,
            0.95,
            0.975,
            0.99,
        ],
        "minimum_trades": 30,
        "minimum_active_days": 15,
    }
    if refiner != frozen_refiner:
        raise ValueError("refiner architecture or mining protocol changed")
    if _mapping(config.get("training"), "training") != {
        "device": "cpu",
        "torch_threads": 8,
    }:
        raise ValueError("refiner deterministic training contract changed")
    if _mapping(config.get("reporting"), "reporting") != {
        "starting_cash_usdt": 100.0,
        "output_dir": "labs/results/overwiner-buy-refiner/posthoc-20260705-v1",
    }:
        raise ValueError("refiner reporting/output contract changed")
    return config


def _refiner_config(config: Mapping[str, Any]) -> BuyRefinerConfig:
    raw = _mapping(config["refiner"], "refiner")
    return BuyRefinerConfig(
        input_size=int(raw["input_size"]),
        hidden_size=int(raw["hidden_size"]),
        bottleneck_size=int(raw["bottleneck_size"]),
        dropout=float(raw["dropout"]),
        learning_rate=float(raw["learning_rate"]),
        seed=int(_mapping(config["sampling"], "sampling")["deterministic_seed"]),
    )


def _base_model_config(config: Mapping[str, Any], seed: int) -> ForcedEntryExitModelConfig:
    raw = _mapping(config["base_model"], "base model")
    return ForcedEntryExitModelConfig(
        name=str(raw["name"]),
        pair_hidden=int(raw["pair_hidden"]),
        pair_embedding=int(raw["pair_embedding"]),
        context_size=int(raw["context_size"]),
        exit_hidden=int(raw["exit_hidden"]),
        dropout=float(raw["dropout"]),
        learning_rate=float(raw["learning_rate"]),
        duration_penalty_bps_per_minute=float(
            raw["duration_penalty_bps_per_minute"]
        ),
        seed=seed,
    )


def _train_base_models(
    data: base.CampaignData,
    config: Mapping[str, Any],
    inherited: Mapping[str, Any],
    *,
    fit_stop: int,
    final: bool,
    smoke: bool,
    seed: int,
    device: torch.device,
) -> base.TrainedModels:
    sampling = _mapping(config["sampling"], "sampling")
    inherited_training = _mapping(inherited["training"], "inherited training")
    inherited_execution = _mapping(inherited["execution"], "inherited execution")
    if final:
        entry_cap = 2_048 if smoke else int(sampling["final_entry_rows"])
        exit_cap = 768 if smoke else int(sampling["final_exit_entry_rows"])
    else:
        entry_cap = 1_024 if smoke else int(sampling["oof_entry_rows"])
        exit_cap = 384 if smoke else int(sampling["oof_exit_entry_rows"])
    elapsed = [
        int(value)
        for value in _sequence(sampling["exit_elapsed_minutes"], "elapsed")
    ]
    return base._train_models(
        data,
        _base_model_config(config, seed),
        fit_stop=fit_stop,
        entry_cap=entry_cap,
        exit_entry_cap=exit_cap,
        elapsed_grid=elapsed,
        execution=inherited_execution,
        training=inherited_training,
        epochs=2,
        device=device,
    )


def _replay_dynamic_with_scores(
    data: base.CampaignData,
    models: base.TrainedModels,
    start_open: int,
    terminal_open: int,
    threshold: float,
    training: Mapping[str, Any],
    execution: Mapping[str, Any],
    device: torch.device,
) -> tuple[pd.DataFrame, np.ndarray]:
    prediction_start = start_open - 1
    scores, contexts = base._predict_panels(
        data,
        models,
        prediction_start,
        terminal_open,
        int(training["batch_size"]),
        device,
    )
    prior_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        result = replay_forced_policy(
            scores,
            contexts,
            models.exit_model,
            data.prices.open_prices,
            data.high_prices,
            data.low_prices,
            data.prices.close_prices,
            models.pair_reference_prices,
            start_open_index=start_open,
            end_open_index=terminal_open,
            sell_probability_threshold=threshold,
            round_trip_cost_bps=float(execution["round_trip_cost_bps"]),
            prediction_start_index=prediction_start,
            timeouts=DEFAULT_TIMEOUTS,
            timestamps_ns=data.store.timestamps,
            device=device,
        )
    finally:
        torch.set_num_threads(prior_threads)
    result.validate()
    return base._trade_frame(result, data), scores


def _ledger_bundle(
    data: base.CampaignData,
    models: base.TrainedModels,
    config: Mapping[str, Any],
    inherited: Mapping[str, Any],
    *,
    start_open: int,
    terminal_open: int,
    device: torch.device,
) -> LedgerBundle:
    inherited_training = _mapping(inherited["training"], "inherited training")
    inherited_execution = _mapping(inherited["execution"], "inherited execution")
    frame, scores = _replay_dynamic_with_scores(
        data,
        models,
        start_open,
        terminal_open,
        float(_mapping(config["base_model"], "base model")["exit_probability_threshold"]),
        inherited_training,
        inherited_execution,
        device,
    )
    frame = frame.loc[frame["exit_reason"] != "terminal_liquidation"].copy()
    if frame.empty:
        raise ValueError("base ledger contains no non-terminal trades")
    prediction_start = start_open - 1
    decisions = frame["entry_decision_index"].to_numpy(dtype=np.int64)
    selected_scores = np.asarray(scores[decisions - prediction_start], dtype=np.float32)
    pair = frame["pair_id"].to_numpy(dtype=np.int64)
    timeout = frame["timeout_minutes"].to_numpy(dtype=np.int64)
    expected_action = selected_scores.reshape(len(frame), -1).argmax(axis=1)
    observed_action = pair * len(DEFAULT_TIMEOUTS) + np.asarray(
        [DEFAULT_TIMEOUTS.index(int(value)) for value in timeout],
        dtype=np.int64,
    )
    if not np.array_equal(expected_action, observed_action):
        raise ValueError("base trade action differs from its causal entry score argmax")
    market = base._market_rows(
        data,
        decisions,
        models.feature_scaler,
        models.ohlcv_scaler,
    )
    features = build_buy_refiner_features(
        market,
        selected_scores,
        pair,
        timeout,
    )
    robust_cost = float(
        _mapping(config["base_model"], "base model")["robust_label_cost_bps"]
    )
    robust_net = frame["gross_bps"].to_numpy(dtype=np.float64) - robust_cost
    entry_open = frame["entry_open_index"].to_numpy(dtype=np.int64)
    entry_time = np.asarray(data.store.timestamps[entry_open], dtype=np.int64)
    dataset = BuyRefinerDataset(
        features=features,
        profitable=np.asarray(robust_net > 0.0, dtype=bool),
        net_bps=np.asarray(robust_net, dtype=np.float32),
        entry_time_ns=entry_time,
    )
    dataset.validate()
    frame["robust_net_31bps"] = robust_net
    frame["robust_profitable"] = robust_net > 0.0
    return LedgerBundle(dataset=dataset, trades=frame.reset_index(drop=True))


def _concat_datasets(datasets: Sequence[BuyRefinerDataset]) -> BuyRefinerDataset:
    result = BuyRefinerDataset(
        features=np.concatenate([value.features for value in datasets]),
        profitable=np.concatenate([value.profitable for value in datasets]),
        net_bps=np.concatenate([value.net_bps for value in datasets]),
        entry_time_ns=np.concatenate([value.entry_time_ns for value in datasets]),
    )
    order = np.argsort(result.entry_time_ns, kind="stable")
    ordered = BuyRefinerDataset(
        features=result.features[order],
        profitable=result.profitable[order],
        net_bps=result.net_bps[order],
        entry_time_ns=result.entry_time_ns[order],
    )
    ordered.validate()
    return ordered


def _predict_refiner(
    model: BuyPrecisionRefiner,
    features: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    values = np.asarray(features, dtype=np.float32)
    probabilities = np.empty(len(values), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            stop = min(start + batch_size, len(values))
            logits = model(torch.from_numpy(values[start:stop]).to(device))
            probabilities[start:stop] = torch.sigmoid(logits).cpu().numpy()
    if not bool(np.isfinite(probabilities).all()):
        raise FloatingPointError("refiner produced non-finite probabilities")
    return probabilities


def _train_refiner_round(
    config: Mapping[str, Any],
    dataset: BuyRefinerDataset,
    multipliers: np.ndarray,
    device: torch.device,
) -> RefinerFit:
    raw = _mapping(config["refiner"], "refiner")
    model = BuyPrecisionRefiner(_refiner_config(config)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=model.config.learning_rate,
        weight_decay=float(raw["weight_decay"]),
    )
    base_weights = initial_class_balanced_weights(dataset.profitable)
    weights = np.asarray(base_weights * multipliers, dtype=np.float32)
    weights /= float(weights.mean())
    batch_size = int(raw["batch_size"])
    epochs = int(raw["epochs_per_round"])
    rng = np.random.default_rng(model.config.seed)
    history: list[dict[str, float]] = []
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(dataset.features))
        total_loss = 0.0
        total_rows = 0
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            feature = torch.from_numpy(dataset.features[rows]).to(device)
            label = torch.from_numpy(dataset.profitable[rows]).to(device)
            sample_weight = torch.from_numpy(weights[rows]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = weighted_refiner_loss(model(feature), label, sample_weight)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("refiner loss became non-finite")
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(raw["gradient_clip"]),
            )
            optimizer.step()
            total_loss += float(loss.detach()) * len(rows)
            total_rows += len(rows)
        history.append(
            {
                "epoch": float(epoch + 1),
                "weighted_bce": total_loss / total_rows,
            }
        )
    probabilities = _predict_refiner(model, dataset.features, batch_size, device)
    return RefinerFit(model=model, epoch_metrics=tuple(history), probabilities=probabilities)


def _frontier(
    config: Mapping[str, Any],
    probabilities: np.ndarray,
    dataset: BuyRefinerDataset,
) -> tuple[PrecisionFrontierRow, ...]:
    raw = _mapping(config["refiner"], "refiner")
    return build_precision_frontier(
        probabilities,
        dataset,
        [
            float(value)
            for value in _sequence(raw["acceptance_thresholds"], "thresholds")
        ],
        minimum_trades=int(raw["minimum_trades"]),
        minimum_active_days=int(raw["minimum_active_days"]),
    )


def _run_round_search(
    config: Mapping[str, Any],
    train: BuyRefinerDataset,
    validation: BuyRefinerDataset,
    device: torch.device,
) -> tuple[int, pd.DataFrame, bool]:
    raw = _mapping(config["refiner"], "refiner")
    multipliers = np.ones(len(train.features), dtype=np.float32)
    ledger: list[dict[str, object]] = []
    selected_rows: list[tuple[int, PrecisionFrontierRow, bool]] = []
    for round_number in range(1, int(raw["maximum_rounds"]) + 1):
        maximum_multiplier_used = float(multipliers.max())
        fit = _train_refiner_round(config, train, multipliers, device)
        validation_probability = _predict_refiner(
            fit.model,
            validation.features,
            int(raw["batch_size"]),
            device,
        )
        frontier = _frontier(config, validation_probability, validation)
        try:
            selected, supported = select_precision_frontier_row(frontier)
        except ValueError as error:
            if "minimum support" not in str(error):
                raise
            selected = None
            supported = False
        updated, hard = update_hard_negative_multipliers(
            fit.probabilities,
            train.profitable,
            multipliers,
            threshold=float(raw["mining_probability_threshold"]),
            factor=float(raw["hard_negative_multiplier"]),
            maximum=float(raw["maximum_hard_negative_multiplier"]),
        )
        for row in frontier:
            ledger.append(
                {
                    "round": round_number,
                    "selected_for_round": (
                        selected is not None and row.threshold == selected.threshold
                    ),
                    "round_has_supported_threshold": selected is not None,
                    "round_supported_profitable": supported,
                    "maximum_multiplier_used": maximum_multiplier_used,
                    "hard_negatives_discovered_after_fit": int(hard.sum()),
                    "maximum_multiplier_for_next_round": float(updated.max()),
                    "training_last_weighted_bce": fit.epoch_metrics[-1][
                        "weighted_bce"
                    ],
                    **asdict(row),
                }
            )
        if selected is not None:
            selected_rows.append((round_number, selected, supported))
        multipliers = updated
    if not selected_rows:
        raise ValueError("no refiner round meets the minimum support contract")
    supported_rows = [value for value in selected_rows if value[2]]
    pool = supported_rows or selected_rows
    selected_round, _, supported = max(
        pool,
        key=lambda value: (
            value[1].precision_wilson_lower_95 if value[2] else -1.0,
            value[1].total_log_return,
            value[1].trades,
            -value[0],
        ),
    )
    return selected_round, pd.DataFrame(ledger), supported


def _fit_selected_rounds(
    config: Mapping[str, Any],
    dataset: BuyRefinerDataset,
    rounds: int,
    device: torch.device,
) -> tuple[RefinerFit, tuple[dict[str, object], ...]]:
    raw = _mapping(config["refiner"], "refiner")
    multipliers = np.ones(len(dataset.features), dtype=np.float32)
    audit: list[dict[str, object]] = []
    final: RefinerFit | None = None
    for round_number in range(1, rounds + 1):
        maximum_multiplier_used = float(multipliers.max())
        final = _train_refiner_round(config, dataset, multipliers, device)
        updated, hard = update_hard_negative_multipliers(
            final.probabilities,
            dataset.profitable,
            multipliers,
            threshold=float(raw["mining_probability_threshold"]),
            factor=float(raw["hard_negative_multiplier"]),
            maximum=float(raw["maximum_hard_negative_multiplier"]),
        )
        audit.append(
            {
                "round": round_number,
                "maximum_multiplier_used": maximum_multiplier_used,
                "hard_negatives_discovered_after_fit": int(hard.sum()),
                "maximum_multiplier_for_next_round": float(updated.max()),
                "epoch_metrics": list(final.epoch_metrics),
            }
        )
        multipliers = updated
    if final is None:
        raise RuntimeError("selected refiner round count produced no model")
    return final, tuple(audit)


def _candidate_frame(
    bundle: LedgerBundle,
    probabilities: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    if probabilities.shape != (len(bundle.trades),):
        raise ValueError("candidate probabilities do not align with the base ledger")
    result = bundle.trades.copy()
    result["refiner_probability"] = probabilities
    result["accepted"] = probabilities >= threshold
    return result


def _empty_performance(
    cost_bps: float,
    starting_cash: float,
    elapsed_days: float,
) -> dict[str, object]:
    return {
        "cost_bps": cost_bps,
        "trades": 0,
        "trades_per_day": 0.0,
        "gross_mean_bps": 0.0,
        "gross_median_bps": 0.0,
        "net_mean_bps": 0.0,
        "net_median_bps": 0.0,
        "break_even_round_trip_cost_bps": 0.0,
        "wins": 0,
        "losses": 0,
        "win_rate": 0.0,
        "profit_factor": None,
        "total_log_return": 0.0,
        "compounded_return_bps": 0.0,
        "final_equity": starting_cash,
        "maximum_closed_trade_drawdown_bps": 0.0,
        "maximum_intratrade_drawdown_bps": 0.0,
        "daily_cvar_10_log_return": 0.0,
        "positive_months": 0,
        "scored_months": 0,
        "average_holding_minutes": 0.0,
        "median_holding_minutes": 0.0,
        "timeout_share": 0.0,
        "maximum_symbol_trade_share": 0.0,
        "maximum_symbol_exposure_share": 0.0,
        "fee_drag_sum_bps": 0.0,
        "exposure_fraction": 0.0,
        "valid_idle_minutes": int(round(elapsed_days * 1_440.0)),
        "active_days": 0,
        "monthly_log_returns": {},
        "timeout_share_by_minutes": {},
        "holding_share_by_minutes": {},
        "exit_reason_share": {},
        "symbol_trade_share": {},
        "symbol_exposure_share": {},
        "daily_log_returns": {},
    }


def _filtered_performance(
    data: base.CampaignData,
    trades: pd.DataFrame,
    *,
    cost_bps: float,
    starting_cash: float,
    start_open: int,
    terminal_open: int,
) -> dict[str, object]:
    start_time = pd.to_datetime(
        int(data.store.timestamps[start_open]), unit="ns", utc=True
    )
    end_time = pd.to_datetime(
        int(data.store.timestamps[terminal_open]), unit="ns", utc=True
    )
    elapsed_minutes = terminal_open - start_open
    elapsed_days = elapsed_minutes / 1_440.0
    if trades.empty:
        return _empty_performance(cost_bps, starting_cash, elapsed_days)
    metrics = base._performance(
        trades,
        cost_bps=cost_bps,
        starting_cash=starting_cash,
        start_time=start_time,
        end_time=end_time,
    )
    held_minutes = int(trades["holding_minutes"].sum())
    metrics["exposure_fraction"] = held_minutes / elapsed_minutes
    metrics["valid_idle_minutes"] = elapsed_minutes - held_minutes
    metrics["active_days"] = int(
        pd.to_datetime(trades["entry_time"], utc=True).dt.floor("D").nunique()
    )
    metrics["maximum_intratrade_drawdown_bps"] = (
        base._conservative_intratrade_drawdown_bps(data, trades, cost_bps)
    )
    return metrics


def _plot_equity(
    path: Path,
    base_trades: pd.DataFrame,
    accepted: pd.DataFrame,
    starting_cash: float,
) -> None:
    figure, axis = plt.subplots(figsize=(14, 7), constrained_layout=True)
    for name, trades, color in (
        ("unrefined two-epoch base", base_trades, "#64748B"),
        ("iterative precision refiner", accepted, "#7C3AED"),
    ):
        if trades.empty:
            continue
        net = trades["gross_bps"].to_numpy(dtype=np.float64) - 21.0
        equity = starting_cash * np.exp(np.cumsum(np.log1p(net / 10_000.0)))
        axis.step(
            pd.to_datetime(trades["exit_time"], utc=True),
            np.maximum(equity, np.finfo(float).tiny),
            where="post",
            label=name,
            color=color,
            linewidth=1.6,
        )
    axis.set_yscale("log")
    axis.set_title(
        "OverWiner Iterative False-Positive Buy Refiner — Consumed Diagnostic",
        loc="left",
        fontsize=15,
        fontweight="bold",
    )
    axis.set_ylabel("Equity from 100 USDT · log scale")
    axis.set_xlabel("UTC · rejected base trades remain cash")
    axis.grid(True, which="both", color="#CBD5E1", alpha=0.55)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    figure.savefig(path, dpi=180, facecolor="#F8FAFC")
    plt.close(figure)


def _numeric_metric(metrics: Mapping[str, object], name: str) -> float:
    value = metrics[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"metric {name!r} must be numeric, got {type(value).__name__}")
    return float(value)


def _source_and_data_hashes(
    config_path: Path,
    inherited_path: Path,
    data: base.CampaignData,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    sources, data_hashes, archives = base._source_and_data_hashes(
        inherited_path,
        data,
    )
    for path in (
        config_path,
        Path(__file__),
        Path("src/quantbot/ml/overwiner_buy_refiner.py"),
        Path("docs/exec-plans/active/0059-overwiner-iterative-buy-refiner.md"),
    ):
        sources[str(path)] = base._sha256_file(path)
    return dict(sorted(sources.items())), data_hashes, archives


def _verify_inherited_selection(
    config: Mapping[str, Any],
    inherited_path: Path,
    data: base.CampaignData,
) -> str:
    inherited_out = Path(str(_mapping(config["data"], "data")["inherited_result"]))
    selection_path = inherited_out / base.SELECTION_NAME
    selection = _mapping(
        json.loads(selection_path.read_text(encoding="utf-8")),
        "inherited selection",
    )
    base._verify_selection_integrity(
        inherited_out,
        inherited_path,
        selection,
        data,
    )
    return base._sha256_file(selection_path)


def _save_selection(
    out: Path,
    config_path: Path,
    config: Mapping[str, Any],
    inherited_path: Path,
    data: base.CampaignData,
    models: base.TrainedModels,
    refiner_fit: RefinerFit,
    selected_round: int,
    selected_threshold: float,
    round_supported: bool,
    calibration_supported: bool,
    round_frontier: pd.DataFrame,
    calibration: pd.DataFrame,
    oof_candidates: pd.DataFrame,
    refit_audit: Sequence[dict[str, object]],
    inherited_selection_sha256: str,
    elapsed_seconds: float,
    smoke: bool,
) -> dict[str, object]:
    torch.save(models.entry_model.state_dict(), out / BASE_ENTRY_NAME)
    torch.save(models.exit_model.state_dict(), out / BASE_EXIT_NAME)
    torch.save(refiner_fit.model.state_dict(), out / REFINER_NAME)
    round_frontier.to_csv(out / ROUND_FRONTIER_NAME, index=False)
    calibration.to_csv(out / CALIBRATION_NAME, index=False)
    oof_candidates.to_csv(out / OOF_CANDIDATES_NAME, index=False)
    sources, data_hashes, archives = _source_and_data_hashes(
        config_path,
        inherited_path,
        data,
    )
    selection: dict[str, object] = {
        "schema_version": "overwiner-buy-refiner-selection.v1",
        "campaign_id": config["campaign_id"],
        "status": "REFINER_SELECTION_FROZEN_CONSUMED_SCORE_UNOPENED",
        "smoke": smoke,
        "research_only": True,
        "post_hoc_consumed_evidence": True,
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "deployment_ready": False,
        "selected_round": selected_round,
        "selected_threshold": selected_threshold,
        "round_search_supported_profitable": round_supported,
        "december_threshold_supported_profitable": calibration_supported,
        "base_model_config": asdict(models.config),
        "refiner_config": asdict(refiner_fit.model.config),
        "base_entry_metadata": models.entry_model.metadata(),
        "base_exit_metadata": models.exit_model.metadata(),
        "refiner_metadata": refiner_fit.model.metadata(),
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "base_epochs": 2,
        "epochs_per_refiner_round": 2,
        "feature_scaler": models.feature_scaler.to_dict(),
        "ohlcv_scaler": models.ohlcv_scaler.to_dict(),
        "pair_reference_prices": models.pair_reference_prices.tolist(),
        "base_entry_epoch_metrics": list(models.entry_epoch_metrics),
        "base_exit_epoch_metrics": list(models.exit_epoch_metrics),
        "refiner_epoch_metrics": list(refiner_fit.epoch_metrics),
        "refiner_refit_audit": list(refit_audit),
        "inherited_selection_sha256": inherited_selection_sha256,
        "source_sha256": sources,
        "data_sha256": data_hashes,
        "archive_sha256": archives,
        "base_entry_checkpoint_sha256": base._sha256_file(out / BASE_ENTRY_NAME),
        "base_exit_checkpoint_sha256": base._sha256_file(out / BASE_EXIT_NAME),
        "refiner_checkpoint_sha256": base._sha256_file(out / REFINER_NAME),
        "round_frontier_sha256": base._sha256_file(out / ROUND_FRONTIER_NAME),
        "calibration_sha256": base._sha256_file(out / CALIBRATION_NAME),
        "oof_candidates_sha256": base._sha256_file(out / OOF_CANDIDATES_NAME),
        "selection_elapsed_seconds": elapsed_seconds,
    }
    base._write_json(out / SELECTION_NAME, selection)
    base._write_json(
        out / SELECTION_SEAL_NAME,
        {
            "schema_version": "overwiner-buy-refiner-selection-seal.v1",
            "campaign_id": config["campaign_id"],
            "selection_manifest_sha256": base._sha256_file(out / SELECTION_NAME),
        },
    )
    return selection


def _run_selection_into(
    config_path: Path,
    config: dict[str, Any],
    inherited_path: Path,
    inherited: dict[str, Any],
    data: base.CampaignData,
    out: Path,
    *,
    smoke: bool,
) -> dict[str, object]:
    if out.exists():
        raise FileExistsError(f"refusing to overwrite refiner selection: {out}")
    out.mkdir(parents=True)
    started = time.monotonic()
    training = _mapping(config["training"], "training")
    splits = _mapping(config["splits"], "splits")
    sampling = _mapping(config["sampling"], "sampling")
    device = torch.device(str(training["device"]))
    torch.set_num_threads(int(training["torch_threads"]))
    inherited_selection_sha = _verify_inherited_selection(config, inherited_path, data)
    fold_bundles: dict[str, LedgerBundle] = {}
    oof_frames: list[pd.DataFrame] = []
    base_seed = int(sampling["deterministic_seed"])
    for fold_index, raw_fold in enumerate(_sequence(splits["oof_folds"], "OOF folds")):
        fold = _mapping(raw_fold, "OOF fold")
        print(f"training two-epoch base fold={fold['name']}", flush=True)
        fit_stop = base._timestamp_index(
            data.store.timestamps,
            str(fold["train_end_exclusive"]),
        )
        models = _train_base_models(
            data,
            config,
            inherited,
            fit_stop=fit_stop,
            final=False,
            smoke=smoke,
            seed=base_seed + fold_index * 100,
            device=device,
        )
        start_open = base._timestamp_index(
            data.store.timestamps,
            str(fold["score_start"]),
        )
        terminal_open = base._timestamp_index(
            data.store.timestamps,
            str(fold["score_terminal_open"]),
        )
        bundle = _ledger_bundle(
            data,
            models,
            config,
            inherited,
            start_open=start_open,
            terminal_open=terminal_open,
            device=device,
        )
        name = str(fold["name"])
        fold_bundles[name] = bundle
        frame = bundle.trades.copy()
        frame.insert(0, "fold", name)
        oof_frames.append(frame)
        print(
            f"  candidates={len(frame):,} robust_wins="
            f"{int(bundle.dataset.profitable.sum()):,}",
            flush=True,
        )
    fit_names = [str(value) for value in _sequence(splits["round_fit_folds"], "fit")]
    round_train = _concat_datasets([fold_bundles[name].dataset for name in fit_names])
    validation_name = str(splits["round_validation_fold"])
    selected_round, round_frontier, round_supported = _run_round_search(
        config,
        round_train,
        fold_bundles[validation_name].dataset,
        device,
    )
    print(
        f"selected hard-negative round={selected_round} supported={round_supported}",
        flush=True,
    )
    fold_names = [
        str(_mapping(value, "fold")["name"])
        for value in _sequence(splits["oof_folds"], "folds")
    ]
    all_oof = _concat_datasets([fold_bundles[name].dataset for name in fold_names])
    refiner_fit, refit_audit = _fit_selected_rounds(
        config,
        all_oof,
        selected_round,
        device,
    )
    final_fit_stop = base._timestamp_index(
        data.store.timestamps,
        str(splits["final_base_train_end_exclusive"]),
    )
    final_models = _train_base_models(
        data,
        config,
        inherited,
        fit_stop=final_fit_stop,
        final=True,
        smoke=smoke,
        seed=base_seed + 10_000,
        device=device,
    )
    calibration_start = base._timestamp_index(
        data.store.timestamps,
        str(splits["threshold_calibration_start"]),
    )
    calibration_terminal = base._timestamp_index(
        data.store.timestamps,
        str(splits["threshold_calibration_terminal_open"]),
    )
    calibration_bundle = _ledger_bundle(
        data,
        final_models,
        config,
        inherited,
        start_open=calibration_start,
        terminal_open=calibration_terminal,
        device=device,
    )
    raw_refiner = _mapping(config["refiner"], "refiner")
    calibration_probability = _predict_refiner(
        refiner_fit.model,
        calibration_bundle.dataset.features,
        int(raw_refiner["batch_size"]),
        device,
    )
    calibration_frontier = _frontier(
        config,
        calibration_probability,
        calibration_bundle.dataset,
    )
    selected_threshold_row, calibration_supported = select_precision_frontier_row(
        calibration_frontier
    )
    calibration_frame = pd.DataFrame([asdict(value) for value in calibration_frontier])
    calibration_frame["selected"] = np.isclose(
        calibration_frame["threshold"],
        selected_threshold_row.threshold,
    )
    oof_candidates = pd.concat(oof_frames, ignore_index=True)
    return _save_selection(
        out,
        config_path,
        config,
        inherited_path,
        data,
        final_models,
        refiner_fit,
        selected_round,
        selected_threshold_row.threshold,
        round_supported,
        calibration_supported,
        round_frontier,
        calibration_frame,
        oof_candidates,
        refit_audit,
        inherited_selection_sha,
        time.monotonic() - started,
        smoke,
    )


def _run_selection(
    config_path: Path,
    config: dict[str, Any],
    inherited_path: Path,
    inherited: dict[str, Any],
    data: base.CampaignData,
    out: Path,
    *,
    smoke: bool,
) -> dict[str, object]:
    if out.exists():
        raise FileExistsError(f"refusing to overwrite refiner selection: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    prefix = f".{out.name}.selection-in-progress-"
    with tempfile.TemporaryDirectory(prefix=prefix, dir=out.parent) as temporary:
        staging = Path(temporary) / "selection"
        result = _run_selection_into(
            config_path,
            config,
            inherited_path,
            inherited,
            data,
            staging,
            smoke=smoke,
        )
        staging.replace(out)
    return result


def _load_models(
    out: Path,
    selection: Mapping[str, Any],
    device: torch.device,
) -> tuple[base.TrainedModels, BuyPrecisionRefiner]:
    model_config = ForcedEntryExitModelConfig(
        **_mapping(selection["base_model_config"], "base model config")
    )
    entry = ForcedEntryModel(model_config).to(device)
    exit_model = ForcedExitModel(model_config).to(device)
    refiner_config = BuyRefinerConfig(
        **_mapping(selection["refiner_config"], "refiner config")
    )
    refiner = BuyPrecisionRefiner(refiner_config).to(device)
    entry.load_state_dict(
        cast(
            dict[str, torch.Tensor],
            torch.load(out / BASE_ENTRY_NAME, map_location=device, weights_only=True),
        ),
        strict=True,
    )
    exit_model.load_state_dict(
        cast(
            dict[str, torch.Tensor],
            torch.load(out / BASE_EXIT_NAME, map_location=device, weights_only=True),
        ),
        strict=True,
    )
    refiner.load_state_dict(
        cast(
            dict[str, torch.Tensor],
            torch.load(out / REFINER_NAME, map_location=device, weights_only=True),
        ),
        strict=True,
    )
    models = base.TrainedModels(
        config=model_config,
        entry_model=entry,
        exit_model=exit_model,
        feature_scaler=base._scaler_from_dict(selection["feature_scaler"]),
        ohlcv_scaler=base._scaler_from_dict(selection["ohlcv_scaler"]),
        pair_reference_prices=np.asarray(
            selection["pair_reference_prices"], dtype=np.float64
        ),
        entry_epoch_metrics=tuple(
            cast(list[dict[str, float]], selection["base_entry_epoch_metrics"])
        ),
        exit_epoch_metrics=tuple(
            cast(list[dict[str, float]], selection["base_exit_epoch_metrics"])
        ),
        entry_rows=0,
        exit_rows=0,
    )
    return models, refiner


def _verify_selection(
    out: Path,
    config_path: Path,
    config: Mapping[str, Any],
    inherited_path: Path,
    data: base.CampaignData,
    selection: Mapping[str, Any],
) -> None:
    if selection.get("schema_version") != "overwiner-buy-refiner-selection.v1":
        raise ValueError("consumed score selection schema changed")
    if selection.get("campaign_id") != config.get("campaign_id"):
        raise ValueError("consumed score selection campaign changed")
    if selection.get("status") != "REFINER_SELECTION_FROZEN_CONSUMED_SCORE_UNOPENED":
        raise ValueError("consumed score requires a frozen refiner selection")
    if selection.get("smoke") is not False:
        raise ValueError("smoke refiner selection cannot score consumed history")
    seal = _mapping(
        json.loads((out / SELECTION_SEAL_NAME).read_text(encoding="utf-8")),
        "selection seal",
    )
    if (
        seal.get("schema_version") != "overwiner-buy-refiner-selection-seal.v1"
        or seal.get("campaign_id") != selection.get("campaign_id")
        or seal.get("selection_manifest_sha256")
        != base._sha256_file(out / SELECTION_NAME)
    ):
        raise ValueError("refiner selection differs from its seal")
    sources, data_hashes, archives = _source_and_data_hashes(
        config_path,
        inherited_path,
        data,
    )
    if selection.get("source_sha256") != sources:
        raise ValueError("refiner source hashes changed after selection")
    if selection.get("data_sha256") != data_hashes:
        raise ValueError("refiner data hashes changed after selection")
    if selection.get("archive_sha256") != archives:
        raise ValueError("refiner archive hashes changed after selection")
    inherited_selection_sha = _verify_inherited_selection(config, inherited_path, data)
    if selection.get("inherited_selection_sha256") != inherited_selection_sha:
        raise ValueError("inherited Plan 0058 selection changed")
    checks = {
        BASE_ENTRY_NAME: selection["base_entry_checkpoint_sha256"],
        BASE_EXIT_NAME: selection["base_exit_checkpoint_sha256"],
        REFINER_NAME: selection["refiner_checkpoint_sha256"],
        ROUND_FRONTIER_NAME: selection["round_frontier_sha256"],
        CALIBRATION_NAME: selection["calibration_sha256"],
        OOF_CANDIDATES_NAME: selection["oof_candidates_sha256"],
    }
    for name, expected in checks.items():
        if base._sha256_file(out / name) != expected:
            raise ValueError(f"refiner selection artifact hash mismatch: {name}")


def _run_consumed_score(
    config_path: Path,
    config: dict[str, Any],
    inherited_path: Path,
    inherited: dict[str, Any],
    data: base.CampaignData,
    out: Path,
) -> dict[str, object]:
    selection_path = out / SELECTION_NAME
    if not selection_path.is_file():
        raise FileNotFoundError("consumed score requires a refiner selection")
    if (out / SUMMARY_NAME).exists() or (out / SCORE_OPENED_NAME).exists():
        raise FileExistsError("refiner consumed score is already opened")
    selection = _mapping(
        json.loads(selection_path.read_text(encoding="utf-8")),
        "refiner selection",
    )
    _verify_selection(
        out,
        config_path,
        config,
        inherited_path,
        data,
        selection,
    )
    base._write_json_exclusive(
        out / SCORE_OPENED_NAME,
        {
            "schema_version": "overwiner-buy-refiner-score-opened.v1",
            "campaign_id": config["campaign_id"],
            "selection_manifest_sha256": base._sha256_file(selection_path),
            "opened_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "status": "POSTHOC_CONSUMED_SCORE_OPENED_IRREVERSIBLY",
        },
    )
    training = _mapping(config["training"], "training")
    reporting = _mapping(config["reporting"], "reporting")
    splits = _mapping(config["splits"], "splits")
    device = torch.device(str(training["device"]))
    torch.set_num_threads(int(training["torch_threads"]))
    models, refiner = _load_models(out, selection, device)
    start_open = base._timestamp_index(
        data.store.timestamps,
        str(splits["consumed_score_start"]),
    )
    terminal_open = base._timestamp_index(
        data.store.timestamps,
        str(splits["consumed_score_terminal_open"]),
    )
    bundle = _ledger_bundle(
        data,
        models,
        config,
        inherited,
        start_open=start_open,
        terminal_open=terminal_open,
        device=device,
    )
    raw_refiner = _mapping(config["refiner"], "refiner")
    probabilities = _predict_refiner(
        refiner,
        bundle.dataset.features,
        int(raw_refiner["batch_size"]),
        device,
    )
    threshold = float(selection["selected_threshold"])
    candidates = _candidate_frame(bundle, probabilities, threshold)
    accepted = candidates.loc[candidates["accepted"]].copy()
    candidates.to_csv(out / SCORE_CANDIDATES_NAME, index=False)
    accepted.to_csv(out / SCORE_TRADES_NAME, index=False)
    starting_cash = float(reporting["starting_cash_usdt"])
    scenario_rows: list[dict[str, object]] = []
    diagnostics: dict[str, dict[str, object]] = {}
    for scenario, trades in (("unrefined_base", bundle.trades), ("refined", accepted)):
        for cost in (21.0, 31.0, 41.0):
            metrics = _filtered_performance(
                data,
                trades,
                cost_bps=cost,
                starting_cash=starting_cash,
                start_open=start_open,
                terminal_open=terminal_open,
            )
            diagnostics[f"{scenario}@{int(cost)}bps"] = metrics
            scenario_rows.append(
                {
                    "scenario": scenario,
                    **{
                        key: value
                        for key, value in metrics.items()
                        if not isinstance(value, dict)
                    },
                }
            )
    pd.DataFrame(scenario_rows).to_csv(out / SCENARIOS_NAME, index=False)
    _plot_equity(out / PLOT_NAME, bundle.trades, accepted, starting_cash)
    primary = diagnostics["refined@21bps"]
    stress = diagnostics["refined@31bps"]
    robust_labels = np.asarray(bundle.dataset.profitable, dtype=bool)
    accepted_mask = np.asarray(candidates["accepted"], dtype=bool)
    base_wins = int(robust_labels.sum())
    accepted_wins = int((robust_labels & accepted_mask).sum())
    removed_false_positives = int(((~robust_labels) & (~accepted_mask)).sum())
    gates = {
        "december_supported_profitable": bool(
            selection["december_threshold_supported_profitable"]
        ),
        "positive_at_21bps": _numeric_metric(primary, "total_log_return") > 0.0,
        "positive_at_31bps": _numeric_metric(stress, "total_log_return") > 0.0,
        "minimum_30_trades": _numeric_metric(primary, "trades") >= 30,
        "minimum_15_active_days": _numeric_metric(primary, "active_days") >= 15,
        "positive_at_least_four_months": _numeric_metric(primary, "positive_months")
        >= 4,
        "maximum_drawdown_at_most_25pct": _numeric_metric(
            primary, "maximum_intratrade_drawdown_bps"
        )
        >= -2_500.0,
        "maximum_pair_exposure_at_most_35pct": _numeric_metric(
            primary, "maximum_symbol_exposure_share"
        )
        <= 0.35,
    }
    status = (
        "POSTHOC_REFINER_DIAGNOSTIC_POSITIVE_NOT_PROMOTABLE"
        if all(gates.values())
        else "ITERATIVE_BUY_REFINER_UNPROFITABLE_OR_UNSUPPORTED"
    )
    summary: dict[str, object] = {
        "schema_version": "overwiner-buy-refiner-result.v1",
        "campaign_id": config["campaign_id"],
        "status": status,
        "research_only": True,
        "post_hoc_consumed_evidence": True,
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "deployment_ready": False,
        "base_epochs": 2,
        "selected_refinement_round": selection["selected_round"],
        "selected_threshold": threshold,
        "historical_gates": gates,
        "primary": primary,
        "stress_31bps": stress,
        "unrefined_primary": diagnostics["unrefined_base@21bps"],
        "scenario_diagnostics": diagnostics,
        "refinement_effect": {
            "base_candidates": len(candidates),
            "accepted_candidates": int(accepted_mask.sum()),
            "base_robust_wins_31bps": base_wins,
            "accepted_robust_wins_31bps": accepted_wins,
            "true_positive_retention": accepted_wins / base_wins if base_wins else 0.0,
            "removed_robust_false_positives": removed_false_positives,
            "false_positive_removal_rate": (
                removed_false_positives / int((~robust_labels).sum())
            ),
            "accepted_robust_precision": (
                accepted_wins / int(accepted_mask.sum()) if accepted_mask.any() else 0.0
            ),
        },
        "score_window": {
            "start": pd.to_datetime(
                int(data.store.timestamps[start_open]), unit="ns", utc=True
            ).isoformat(),
            "terminal_open": pd.to_datetime(
                int(data.store.timestamps[terminal_open]), unit="ns", utc=True
            ).isoformat(),
        },
        "selection_manifest_sha256": base._sha256_file(selection_path),
        "limitations": [
            "January-June was already consumed by prior project experiments.",
            "The refiner filters an immutable base ledger and does not reschedule rejected trades.",
            "Candle replay omits spread, slippage, latency, impact and missed fills.",
            "No result creates paper, testnet or live order authority.",
        ],
    }
    base._write_json(out / SUMMARY_NAME, summary)
    material = (
        SELECTION_NAME,
        SELECTION_SEAL_NAME,
        SCORE_OPENED_NAME,
        BASE_ENTRY_NAME,
        BASE_EXIT_NAME,
        REFINER_NAME,
        ROUND_FRONTIER_NAME,
        CALIBRATION_NAME,
        OOF_CANDIDATES_NAME,
        SUMMARY_NAME,
        SCORE_CANDIDATES_NAME,
        SCORE_TRADES_NAME,
        SCENARIOS_NAME,
        PLOT_NAME,
    )
    base._write_json(
        out / ARTIFACT_MANIFEST_NAME,
        {name: base._sha256_file(out / name) for name in material},
    )
    return summary


def main() -> int:
    args = _parser().parse_args()
    config = _load_config(args.config)
    torch.use_deterministic_algorithms(True)
    reporting = _mapping(config["reporting"], "reporting")
    canonical_out = Path(str(reporting["output_dir"]))
    if args.smoke and (args.out is None or args.out == canonical_out):
        raise SystemExit("smoke mode requires an explicit noncanonical --out")
    if args.smoke and args.score_consumed:
        raise SystemExit("smoke selection cannot score consumed history")
    out = args.out or canonical_out
    inherited_path = Path(str(_mapping(config["data"], "data")["inherited_config"]))
    inherited = base._load_config(inherited_path)
    data = base._load_campaign_data(inherited, args.workers)
    if args.validate_only:
        inherited_selection_sha = _verify_inherited_selection(
            config,
            inherited_path,
            data,
        )
        print(
            json.dumps(
                {
                    "status": "VALID_REFINER_RESEARCH_INPUTS_NO_TRAINING",
                    "operational_action": "NO_TRADE",
                    "inherited_selection_sha256": inherited_selection_sha,
                    "validation": data.validation,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.score_consumed:
        result = _run_consumed_score(
            args.config,
            config,
            inherited_path,
            inherited,
            data,
            out,
        )
    else:
        result = _run_selection(
            args.config,
            config,
            inherited_path,
            inherited,
            data,
            out,
            smoke=args.smoke,
        )
    display = {
        "campaign_id": result["campaign_id"],
        "status": result["status"],
        "operational_action": result["operational_action"],
        "output_dir": str(out),
        "selected_round": result.get("selected_round", result.get("selected_refinement_round")),
        "selected_threshold": result.get("selected_threshold"),
    }
    if "primary" in result:
        display["primary"] = {
            key: value
            for key, value in _mapping(result["primary"], "primary").items()
            if not isinstance(value, dict)
        }
    print(json.dumps(display, indent=2, sort_keys=True, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
