#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
from copy import deepcopy
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from quantbot.ml.gru_competing_risk import (
    CompetingRiskSequenceDataset,
    EntryRule,
    GRUCompetingRiskModel,
    add_competing_risk_labels,
    backtest_dynamic_predictions,
    competing_risk_loss,
    policy_metadata,
    prediction_frame,
)
from quantbot.ml.multitimeframe_sequence import (
    RobustTensorScaler,
    SequenceModelConfig,
    frame_to_tensor,
    model_metadata,
)
from quantbot.research.chronos_edge import ChronosEdgeConfig
from quantbot.research.flat_multitimeframe import build_flat_multitimeframe_dataset

try:
    from scripts.compare_multitimeframe_sequence_models import _seed_everything, _stride_by_symbol
    from scripts.run_chronos_edge_40 import _candle_period, _period
    from scripts.train_flat_multitimeframe_chronos import _load_minute_frame
except ModuleNotFoundError:
    from compare_multitimeframe_sequence_models import _seed_everything, _stride_by_symbol
    from run_chronos_edge_40 import _candle_period, _period
    from train_flat_multitimeframe_chronos import _load_minute_frame


def _move(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: value.to(device) for name, value in batch.items()}


@torch.no_grad()
def _loss(
    model: GRUCompetingRiskModel,
    loader: DataLoader,
    device: torch.device,
    timeout_weight: float,
    label_smoothing: float,
) -> float:
    model.eval()
    total = 0.0
    samples = 0
    for raw_batch in loader:
        batch = _move(raw_batch, device)
        outputs = model(batch["x"], batch["symbol"])
        loss, _ = competing_risk_loss(outputs, batch, timeout_weight, label_smoothing)
        total += float(loss) * len(batch["x"])
        samples += len(batch["x"])
    return total / max(samples, 1)


def _train(
    model: GRUCompetingRiskModel,
    train_loader: DataLoader,
    calibration_loss_loader: DataLoader,
    device: torch.device,
    *,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    timeout_weight: float,
    label_smoothing: float,
) -> tuple[GRUCompetingRiskModel, list[dict[str, float]]]:
    optimizer = torch.optim.AdamW(model.parameters(), learning_rate, weight_decay=weight_decay)
    model.to(device)
    best_state = deepcopy(model.state_dict())
    best_loss = float("inf")
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        samples = 0
        for raw_batch in train_loader:
            batch = _move(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch["x"], batch["symbol"])
            loss, _ = competing_risk_loss(outputs, batch, timeout_weight, label_smoothing)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.detach()) * len(batch["x"])
            samples += len(batch["x"])
        calibration_loss = _loss(
            model,
            calibration_loss_loader,
            device,
            timeout_weight,
            label_smoothing,
        )
        row = {
            "epoch": float(epoch),
            "train_loss": running / max(samples, 1),
            "calibration_loss": calibration_loss,
        }
        history.append(row)
        if calibration_loss < best_loss:
            best_loss = calibration_loss
            best_state = deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def _predict(
    model: GRUCompetingRiskModel,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probabilities: list[np.ndarray] = []
    timeout_returns: list[np.ndarray] = []
    for raw_batch in loader:
        batch = _move(raw_batch, device)
        outputs = model(batch["x"], batch["symbol"])
        probabilities.append(torch.softmax(outputs["outcome_logits"], dim=-1).cpu().numpy())
        timeout_returns.append(outputs["timeout_returns"].cpu().numpy() * 100.0)
    return np.concatenate(probabilities), np.concatenate(timeout_returns)


def _entry_rules() -> list[EntryRule]:
    return [
        EntryRule(target, stop, expected, risk)
        for target, stop, expected, risk in itertools.product(
            (0.45, 0.55, 0.65),
            (0.25, 0.35, 0.45),
            (0.0, 7.5),
            (0.5,),
        )
    ]


def _purged_period(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    purge_end = pd.Timestamp(end, tz="UTC") - pd.Timedelta(minutes=65)
    timestamps = pd.to_datetime(frame["timestamp"], utc=True)
    return frame[(timestamps >= pd.Timestamp(start, tz="UTC")) & (timestamps < purge_end)].copy()


def _monthly_returns(trades: pd.DataFrame) -> dict[str, float]:
    if trades.empty:
        return {}
    work = trades.copy()
    work["month"] = pd.to_datetime(work["entry_time"], utc=True).dt.strftime("%Y-%m")
    returns: dict[str, float] = {}
    for month, group in work.groupby("month"):
        returns[str(month)] = float(
            (np.prod(1.0 + group["net_bps"].to_numpy(dtype=float) / 10_000.0) - 1.0) * 10_000.0
        )
    return returns


def _concentration(trades: pd.DataFrame) -> dict[str, float]:
    if trades.empty:
        return {"largest_symbol_share": 0.0, "largest_month_share": 0.0}
    months = pd.to_datetime(trades["entry_time"], utc=True).dt.strftime("%Y-%m")
    return {
        "largest_symbol_share": float(trades["symbol"].value_counts(normalize=True).max()),
        "largest_month_share": float(months.value_counts(normalize=True).max()),
    }


def _calibrate_rule(
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    timeout_returns: np.ndarray,
    candles: dict[str, pd.DataFrame],
) -> tuple[EntryRule, dict[str, Any], pd.DataFrame, bool]:
    rows: list[tuple[EntryRule, dict[str, Any], pd.DataFrame]] = []
    for rule in _entry_rules():
        predictions = prediction_frame(frame, probabilities, timeout_returns, rule)
        summary, trades = backtest_dynamic_predictions(predictions, candles)
        rows.append((rule, summary, trades))
    eligible = [
        row
        for row in rows
        if row[1]["trades"] >= 12
        and row[1]["total_return_bps"] > 0
        and row[1]["average_net_bps"] > 0
    ]
    pool = eligible or [row for row in rows if row[1]["trades"] >= 12] or rows
    selected = max(
        pool,
        key=lambda row: (
            row[1]["total_return_bps"],
            -row[1]["max_drawdown_bps"],
            row[1]["trades"],
        ),
    )
    return (*selected, bool(eligible))


def _trial_configs(count: int) -> list[dict[str, Any]]:
    architectures = list(
        itertools.product(
            (24, 32, 48, 64),
            (1, 2),
            ("last", "mean", "attention"),
            ("attention", "concat"),
            (False, True),
            (False, True),
        )
    )
    random.Random(20260702).shuffle(architectures)
    if count > len(architectures):
        raise ValueError(f"requested {count} trials but only {len(architectures)} are defined")
    learning_rates = (0.0004, 0.0007, 0.0010, 0.0014)
    dropouts = (0.05, 0.10, 0.15, 0.25)
    weights = (0.00001, 0.0001, 0.001)
    timeout_weights = (0.10, 0.20, 0.35)
    smoothing = (0.0, 0.03, 0.06)
    configs: list[dict[str, Any]] = []
    for index, values in enumerate(architectures[:count]):
        hidden, layers, pooling, fusion, residual, bidirectional = values
        configs.append(
            {
                "trial": index + 1,
                "hidden_size": hidden,
                "recurrent_layers": layers,
                "temporal_pooling": pooling,
                "timeframe_fusion": fusion,
                "residual_connection": residual,
                "bidirectional": bidirectional,
                "dropout": dropouts[index % len(dropouts)],
                "learning_rate": learning_rates[(index // len(dropouts)) % len(learning_rates)],
                "weight_decay": weights[index % len(weights)],
                "timeout_weight": timeout_weights[(index // 3) % len(timeout_weights)],
                "label_smoothing": smoothing[(index // 7) % len(smoothing)],
                "seed": 20260702 + index,
            }
        )
    return configs


def _model_config(trial: dict[str, Any]) -> SequenceModelConfig:
    return SequenceModelConfig(
        architecture="gru",
        hidden_size=int(trial["hidden_size"]),
        recurrent_layers=int(trial["recurrent_layers"]),
        temporal_pooling=str(trial["temporal_pooling"]),  # type: ignore[arg-type]
        timeframe_fusion=str(trial["timeframe_fusion"]),  # type: ignore[arg-type]
        residual_connection=bool(trial["residual_connection"]),
        bidirectional=bool(trial["bidirectional"]),
        dropout=float(trial["dropout"]),
        seed=int(trial["seed"]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 100 GRU competing-risk experiments.")
    parser.add_argument("--warmup-start", default="2024-09-01")
    parser.add_argument("--train-start", default="2025-03-01")
    parser.add_argument("--calibration-start", default="2026-01-01")
    parser.add_argument("--validation-start", default="2026-03-01")
    parser.add_argument("--test-start", default="2026-04-01")
    parser.add_argument("--end", default="2026-06-30", help="Inclusive date.")
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--training-stride", type=int, default=18)
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("data/raw/flat-multitimeframe/archive-1m")
    )
    parser.add_argument("--out", type=Path, default=Path("labs/results/gru-competing-risk-100"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("labs/checkpoints/gru-competing-risk-100/winner.pt"),
    )
    args = parser.parse_args()
    if args.trials < 1:
        raise SystemExit("--trials must be positive")

    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    device = torch.device("cpu")
    end = date.fromisoformat(args.end)
    end_exclusive = (end + timedelta(days=1)).isoformat()
    chronos_config = ChronosEdgeConfig()
    frames: list[pd.DataFrame] = []
    candles: dict[str, pd.DataFrame] = {}
    for symbol in args.symbols:
        minute_frame, missing = _load_minute_frame(
            symbol, date.fromisoformat(args.warmup_start), end, args.cache_dir
        )
        if minute_frame.empty or missing:
            raise SystemExit(f"incomplete data for {symbol}: missing={missing}")
        print(f"building causal sequence data for {symbol}", flush=True)
        frame, symbol_candles, _ = build_flat_multitimeframe_dataset(
            minute_frame, symbol, chronos_config
        )
        labeled = add_competing_risk_labels(frame)
        labeled = labeled.dropna(subset=["timeout_net_12"])
        frames.append(labeled)
        candles[symbol] = symbol_candles
        del minute_frame
    data = pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"])
    train_full = _purged_period(data, args.train_start, args.calibration_start)
    calibration = _purged_period(data, args.calibration_start, args.validation_start)
    validation = _purged_period(data, args.validation_start, args.test_start)
    test = _period(data, args.test_start, end_exclusive)
    train = _stride_by_symbol(train_full, args.training_stride)
    calibration_loss = _stride_by_symbol(calibration, 12)
    print(
        f"rows train={len(train):,}/{len(train_full):,} calibration={len(calibration):,} "
        f"validation={len(validation):,} test={len(test):,}",
        flush=True,
    )

    train_raw = frame_to_tensor(train)
    scaler = RobustTensorScaler.fit(train_raw)
    train_tensor = scaler.transform(train_raw)
    calibration_tensor = scaler.transform(frame_to_tensor(calibration))
    validation_tensor = scaler.transform(frame_to_tensor(validation))
    test_tensor = scaler.transform(frame_to_tensor(test))
    calibration_loss_position = pd.MultiIndex.from_frame(
        calibration[["timestamp", "symbol"]]
    ).get_indexer(pd.MultiIndex.from_frame(calibration_loss[["timestamp", "symbol"]]))
    calibration_loss_tensor = calibration_tensor[calibration_loss_position].copy()
    symbol_mapping = {symbol: index for index, symbol in enumerate(sorted(args.symbols))}
    train_dataset = CompetingRiskSequenceDataset(train, train_tensor, symbol_mapping)
    calibration_loss_dataset = CompetingRiskSequenceDataset(
        calibration_loss, calibration_loss_tensor, symbol_mapping
    )
    calibration_dataset = CompetingRiskSequenceDataset(
        calibration, calibration_tensor, symbol_mapping
    )
    validation_dataset = CompetingRiskSequenceDataset(validation, validation_tensor, symbol_mapping)
    test_dataset = CompetingRiskSequenceDataset(test, test_tensor, symbol_mapping)
    calibration_loader = DataLoader(
        calibration_dataset, args.batch_size, shuffle=False, num_workers=0
    )
    validation_loader = DataLoader(
        validation_dataset, args.batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(test_dataset, args.batch_size, shuffle=False, num_workers=0)
    calibration_candles = _candle_period(candles, args.calibration_start, args.validation_start)
    validation_candles = _candle_period(candles, args.validation_start, args.test_start)
    test_candles = _candle_period(candles, args.test_start, end_exclusive)
    args.out.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    trial_rows: list[dict[str, Any]] = []
    winner: dict[str, Any] | None = None
    winner_state: dict[str, torch.Tensor] | None = None
    winner_predictions: pd.DataFrame | None = None
    for trial in _trial_configs(args.trials):
        trial_id = int(trial["trial"])
        _seed_everything(int(trial["seed"]))
        generator = torch.Generator().manual_seed(int(trial["seed"]))
        train_loader = DataLoader(
            train_dataset,
            args.batch_size,
            shuffle=True,
            num_workers=0,
            generator=generator,
        )
        calibration_loss_loader = DataLoader(
            calibration_loss_dataset, args.batch_size, shuffle=False, num_workers=0
        )
        config = _model_config(trial)
        model = GRUCompetingRiskModel(config, len(symbol_mapping))
        model, history = _train(
            model,
            train_loader,
            calibration_loss_loader,
            device,
            epochs=args.epochs,
            learning_rate=float(trial["learning_rate"]),
            weight_decay=float(trial["weight_decay"]),
            timeout_weight=float(trial["timeout_weight"]),
            label_smoothing=float(trial["label_smoothing"]),
        )
        calibration_probabilities, calibration_timeouts = _predict(
            model, calibration_loader, device
        )
        rule, calibration_summary, _, calibration_passed = _calibrate_rule(
            calibration,
            calibration_probabilities,
            calibration_timeouts,
            calibration_candles,
        )
        validation_probabilities, validation_timeouts = _predict(model, validation_loader, device)
        predictions = prediction_frame(
            validation, validation_probabilities, validation_timeouts, rule
        )
        validation_summary, validation_trades = backtest_dynamic_predictions(
            predictions, validation_candles
        )
        monthly = _monthly_returns(validation_trades)
        concentration = _concentration(validation_trades)
        validation_passed = bool(
            calibration_passed
            and validation_summary["trades"] >= 8
            and validation_summary["total_return_bps"] > 0
            and validation_summary["average_net_bps"] > 0
            and concentration["largest_symbol_share"] <= 0.80
        )
        row = {
            **trial,
            "parameters": model_metadata(model)["parameters"],
            "best_calibration_loss": min(item["calibration_loss"] for item in history),
            **{f"rule_{key}": value for key, value in asdict(rule).items()},
            **{f"calibration_{key}": value for key, value in calibration_summary.items()},
            **{f"validation_{key}": value for key, value in validation_summary.items()},
            **concentration,
            "validation_monthly_returns": json.dumps(monthly, sort_keys=True),
            "calibration_passed": calibration_passed,
            "validation_passed": validation_passed,
        }
        trial_rows.append(row)
        rank = (
            int(validation_passed),
            int(validation_summary["trades"] >= 8),
            float(validation_summary["total_return_bps"]),
            -float(validation_summary["max_drawdown_bps"]),
        )
        if winner is None or rank > winner["rank"]:
            winner = {
                "rank": rank,
                "trial": trial,
                "model_config": asdict(config),
                "history": history,
                "entry_rule": asdict(rule),
                "calibration": calibration_summary,
                "validation": validation_summary,
                "validation_monthly_returns": monthly,
                "validation_concentration": concentration,
                "validation_passed": validation_passed,
            }
            winner_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            winner_predictions = predictions.copy()
            winner_validation_trades = validation_trades.copy()
        print(
            f"trial={trial_id:03d}/{args.trials} val={validation_summary['total_return_bps']:+.2f} "
            f"trades={validation_summary['trades']} pass={validation_passed}",
            flush=True,
        )

    if winner is None or winner_state is None or winner_predictions is None:
        raise RuntimeError("no trial completed")
    trial_frame = pd.DataFrame(trial_rows).sort_values(
        ["validation_passed", "validation_total_return_bps", "validation_max_drawdown_bps"],
        ascending=[False, False, True],
    )
    trial_frame.to_csv(args.out / "trials.csv", index=False)
    winner_predictions.to_csv(args.out / "winner-validation-predictions.csv.gz", index=False)
    winner_validation_trades.to_csv(args.out / "winner-validation-trades.csv", index=False)

    winner_model = GRUCompetingRiskModel(
        SequenceModelConfig(**winner["model_config"]), len(symbol_mapping)
    )
    winner_model.load_state_dict(winner_state)
    test_probabilities, test_timeouts = _predict(winner_model, test_loader, device)
    frozen_rule = EntryRule(**winner["entry_rule"])
    test_predictions = prediction_frame(test, test_probabilities, test_timeouts, frozen_rule)
    test_active, test_trades = backtest_dynamic_predictions(test_predictions, test_candles)
    test_predictions.to_csv(args.out / "winner-test-predictions.csv.gz", index=False)
    test_trades.to_csv(args.out / "winner-test-trades.csv", index=False)
    test_monthly = _monthly_returns(test_trades)
    test_concentration = _concentration(test_trades)
    selected_is_active = bool(winner["validation_passed"])
    frozen_backtest = (
        test_active
        if selected_is_active
        else {
            **test_active,
            "total_return_bps": 0.0,
            "ending_cash": 100.0,
            "max_drawdown_bps": 0.0,
            "trades": 0,
            "wins_at_least_30bps": 0,
            "win_rate_at_least_30bps": 0.0,
            "profitable_trade_rate": 0.0,
            "average_net_bps": 0.0,
            "median_net_bps": 0.0,
            "fees_bps_total": 0.0,
        }
    )
    promotion = (
        "PROSPECTIVE_PAPER_REVIEW_REQUIRED"
        if selected_is_active
        and test_active["total_return_bps"] > 0
        and test_active["average_net_bps"] > 0
        else "REJECT_NO_TRADE"
    )
    checkpoint = {
        "research_only": True,
        "deployment_ready": False,
        "trial": winner["trial"],
        "model_config": winner["model_config"],
        "model_state_dict": winner_state,
        "scaler": scaler.to_dict(),
        "symbol_mapping": symbol_mapping,
        "entry_rule": winner["entry_rule"],
        "policies": policy_metadata(),
        "promotion_decision": promotion,
    }
    torch.save(checkpoint, args.checkpoint)
    top_columns = [
        "trial",
        "validation_passed",
        "validation_total_return_bps",
        "validation_trades",
        "validation_average_net_bps",
        "validation_win_rate_at_least_30bps",
        "validation_max_drawdown_bps",
    ]
    summary = {
        "strategy": "GRU Competing-Risk 30",
        "research_only": True,
        "deployment_ready": False,
        "completed_trials": len(trial_rows),
        "requested_trials": args.trials,
        "input_tensor": [6, 5, 14],
        "round_trip_cost_bps": 20.0,
        "train_period": [args.train_start, args.calibration_start],
        "calibration_period": [args.calibration_start, args.validation_start],
        "model_selection_validation_period": [args.validation_start, args.test_start],
        "comparative_test_period": [args.test_start, end_exclusive],
        "test_period_is_pristine": False,
        "rows": {
            "train_before_stride": len(train_full),
            "train_after_stride": len(train),
            "calibration": len(calibration),
            "validation": len(validation),
            "test": len(test),
        },
        "winner": winner,
        "winner_active_test": test_active,
        "winner_frozen_test": frozen_backtest,
        "winner_test_monthly_returns": test_monthly,
        "winner_test_concentration": test_concentration,
        "top_10_validation": trial_frame[top_columns].head(10).to_dict(orient="records"),
        "promotion_decision": promotion,
        "checkpoint": str(args.checkpoint),
        "warning": (
            "One hundred trials create substantial selection bias. April-June was opened once by "
            "this runner but was already exposed by prior strategy families."
        ),
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
