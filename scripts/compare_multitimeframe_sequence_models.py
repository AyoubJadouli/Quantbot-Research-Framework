#!/usr/bin/env python3
from __future__ import annotations

import argparse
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
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from quantbot.ml.multitimeframe_sequence import (
    MultiTaskSequenceDataset,
    MultiTimeframeSequenceModel,
    RobustTensorScaler,
    SequenceModelConfig,
    SequenceTrainingConfig,
    frame_to_tensor,
    model_metadata,
    multitask_loss,
)
from quantbot.research.chronos_edge import (
    HORIZON_BARS,
    STOP_LOSS_BPS,
    TAKE_PROFIT_BPS,
    ChronosEdgeConfig,
    backtest_predictions,
)
from quantbot.research.flat_multitimeframe import build_flat_multitimeframe_dataset

try:
    from scripts.run_chronos_edge_40 import _candle_period, _period
    from scripts.train_flat_multitimeframe_chronos import _load_minute_frame
    from scripts.tune_chronos_edge_40 import (
        apply_output_profile,
        refine_threshold,
        search_output_profiles,
    )
except ModuleNotFoundError:
    from run_chronos_edge_40 import _candle_period, _period
    from train_flat_multitimeframe_chronos import _load_minute_frame
    from tune_chronos_edge_40 import (
        apply_output_profile,
        refine_threshold,
        search_output_profiles,
    )


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _move(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


@torch.no_grad()
def _average_loss(
    model: MultiTimeframeSequenceModel,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total = 0.0
    samples = 0
    for raw_batch in loader:
        batch = _move(raw_batch, device)
        outputs = model(batch["x"], batch["symbol"])
        loss, _ = multitask_loss(outputs, batch)
        total += float(loss) * len(batch["x"])
        samples += len(batch["x"])
    return total / max(1, samples)


def _train_model(
    model: MultiTimeframeSequenceModel,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    config: SequenceTrainingConfig,
    device: torch.device,
) -> tuple[MultiTimeframeSequenceModel, list[dict[str, float]]]:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    model.to(device)
    best_state = deepcopy(model.state_dict())
    best_loss = float("inf")
    stale_epochs = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        running = 0.0
        samples = 0
        for raw_batch in train_loader:
            batch = _move(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch["x"], batch["symbol"])
            loss, _ = multitask_loss(outputs, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
            running += float(loss.detach()) * len(batch["x"])
            samples += len(batch["x"])
        train_loss = running / max(1, samples)
        validation_loss = _average_loss(model, validation_loader, device)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "validation_loss": validation_loss,
            }
        )
        print(
            f"epoch={epoch} train_loss={train_loss:.5f} val_loss={validation_loss:.5f}",
            flush=True,
        )
        if validation_loss < best_loss - 1e-5:
            best_loss = validation_loss
            best_state = deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break
    model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def _predict(
    model: MultiTimeframeSequenceModel,
    loader: DataLoader,
    frame: pd.DataFrame,
    device: torch.device,
) -> tuple[pd.DataFrame, dict[str, float]]:
    model.eval()
    probabilities: list[np.ndarray] = []
    horizons: list[np.ndarray] = []
    take_profits: list[np.ndarray] = []
    stop_losses: list[np.ndarray] = []
    future_maximums: list[np.ndarray] = []
    nets: list[np.ndarray] = []
    timeframe_weights: list[np.ndarray] = []
    for raw_batch in loader:
        batch = _move(raw_batch, device)
        outputs = model(batch["x"], batch["symbol"])
        probabilities.append(torch.sigmoid(outputs["viability_logit"]).cpu().numpy())
        horizons.append(outputs["horizon_logits"].argmax(dim=1).cpu().numpy())
        take_profits.append(outputs["take_profit_logits"].argmax(dim=1).cpu().numpy())
        stop_losses.append(outputs["stop_loss_logits"].argmax(dim=1).cpu().numpy())
        future_maximums.append(outputs["future_max"].cpu().numpy() * 100.0)
        nets.append(outputs["net"].cpu().numpy() * 100.0)
        timeframe_weights.append(outputs["timeframe_weights"].cpu().numpy())
    probability = np.concatenate(probabilities)
    horizon_index = np.concatenate(horizons)
    tp_index = np.concatenate(take_profits)
    sl_index = np.concatenate(stop_losses)
    future_max = np.concatenate(future_maximums)
    net = np.concatenate(nets)
    weights = np.concatenate(timeframe_weights)
    predictions = frame[
        ["timestamp", "symbol", "next_open", "oracle_viable", "oracle_net_bps"]
    ].copy()
    predictions["viability_probability"] = probability
    predictions["predicted_horizon_bars"] = np.asarray(HORIZON_BARS)[horizon_index]
    predictions["predicted_horizon_minutes"] = predictions["predicted_horizon_bars"] * 5
    predictions["predicted_tp_bps"] = np.asarray(TAKE_PROFIT_BPS)[tp_index]
    predictions["predicted_sl_bps"] = np.asarray(STOP_LOSS_BPS)[sl_index]
    predictions["predicted_future_max_bps"] = future_max
    predictions["predicted_oracle_net_bps"] = net

    target = frame["oracle_viable"].to_numpy(dtype=int)
    viable = target == 1
    metrics = {
        "viability_roc_auc": float(roc_auc_score(target, probability)),
        "viability_average_precision": float(average_precision_score(target, probability)),
        "viability_brier": float(brier_score_loss(target, probability)),
        "horizon_accuracy_on_viable": float(
            accuracy_score(
                frame.loc[viable, "oracle_horizon_bars"],
                np.asarray(HORIZON_BARS)[horizon_index[viable]],
            )
        ),
        "take_profit_accuracy_on_viable": float(
            accuracy_score(
                frame.loc[viable, "oracle_tp_bps"],
                np.asarray(TAKE_PROFIT_BPS)[tp_index[viable]],
            )
        ),
        "stop_loss_accuracy_on_viable": float(
            accuracy_score(
                frame.loc[viable, "oracle_sl_bps"],
                np.asarray(STOP_LOSS_BPS)[sl_index[viable]],
            )
        ),
        "future_max_mae_bps_on_viable": float(
            mean_absolute_error(frame.loc[viable, "future_max_bps_in_interval"], future_max[viable])
        ),
        "oracle_net_mae_bps": float(mean_absolute_error(frame["oracle_net_bps"], net)),
    }
    for index, timeframe in enumerate(("1m", "5m", "15m", "1h", "1d", "7d")):
        metrics[f"mean_attention_{timeframe}"] = float(weights[:, index].mean())
    return predictions, metrics


def _evaluate_profile(
    profile: dict[str, object],
    predictions: pd.DataFrame,
    candles: dict[str, pd.DataFrame],
    config: ChronosEdgeConfig,
) -> tuple[dict[str, Any], pd.DataFrame]:
    filtered = apply_output_profile(
        predictions,
        int(profile["max_tp_bps"]),
        int(profile["max_sl_bps"]),
        int(profile["max_horizon_minutes"]),
    )
    return backtest_predictions(filtered, candles, float(profile["threshold"]), config)


def _safe_profile(active: dict[str, object]) -> dict[str, object]:
    if int(active["trades"]) >= 10 and float(active["total_return_bps"]) > 0:
        return dict(active)
    safe = dict(active)
    safe["threshold"] = 1.0
    safe["selection_decision"] = "NO_TRADE: active validation profile was not profitable"
    return safe


def _stride_by_symbol(frame: pd.DataFrame, stride: int) -> pd.DataFrame:
    sampled = [
        symbol_frame.sort_values("timestamp").iloc[::stride]
        for _, symbol_frame in frame.groupby("symbol", sort=True)
    ]
    return (
        pd.concat(sampled, ignore_index=True)
        .sort_values(["timestamp", "symbol"])
        .reset_index(drop=True)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare GRU, LSTM, and Transformer encoders.")
    parser.add_argument("--warmup-start", default="2024-09-01")
    parser.add_argument("--train-start", default="2025-03-01")
    parser.add_argument("--validation-start", default="2026-03-01")
    parser.add_argument("--test-start", default="2026-04-01")
    parser.add_argument("--end", default="2026-06-30", help="Inclusive date.")
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    parser.add_argument("--architectures", nargs="+", default=["gru", "lstm", "transformer"])
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("data/raw/flat-multitimeframe/archive-1m")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("labs/results/multitimeframe-sequence-comparison")
    )
    parser.add_argument(
        "--checkpoints", type=Path, default=Path("labs/checkpoints/multitimeframe-sequence")
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--training-stride", type=int, default=6)
    parser.add_argument("--hidden-size", type=int, default=48)
    args = parser.parse_args()

    unknown = set(args.architectures) - {"gru", "lstm", "transformer"}
    if unknown:
        raise SystemExit(f"unknown architectures: {sorted(unknown)}")
    _seed_everything(20260701)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    device = torch.device("cpu")
    end = date.fromisoformat(args.end)
    end_exclusive = (end + timedelta(days=1)).isoformat()
    chronos_config = ChronosEdgeConfig()
    data_frames: list[pd.DataFrame] = []
    candles: dict[str, pd.DataFrame] = {}
    for symbol in args.symbols:
        minute_frame, missing = _load_minute_frame(
            symbol, date.fromisoformat(args.warmup_start), end, args.cache_dir
        )
        if minute_frame.empty or missing:
            raise SystemExit(f"incomplete data for {symbol}: missing={missing}")
        print(f"building tensor source for {symbol}", flush=True)
        frame, symbol_candles, _ = build_flat_multitimeframe_dataset(
            minute_frame, symbol, chronos_config
        )
        data_frames.append(frame)
        candles[symbol] = symbol_candles
        del minute_frame
    data = pd.concat(data_frames, ignore_index=True).sort_values(["timestamp", "symbol"])
    train_full = _period(data, args.train_start, args.validation_start)
    validation = _period(data, args.validation_start, args.test_start)
    test = _period(data, args.test_start, end_exclusive)
    train = _stride_by_symbol(train_full, args.training_stride)
    validation_training = _stride_by_symbol(validation, 3)
    print(f"rows train={len(train):,} val={len(validation):,} test={len(test):,}", flush=True)

    train_tensor = frame_to_tensor(train)
    scaler = RobustTensorScaler.fit(train_tensor)
    train_tensor = scaler.transform(train_tensor)
    validation_tensor = scaler.transform(frame_to_tensor(validation))
    test_tensor = scaler.transform(frame_to_tensor(test))
    validation_position = pd.MultiIndex.from_frame(validation[["timestamp", "symbol"]]).get_indexer(
        pd.MultiIndex.from_frame(validation_training[["timestamp", "symbol"]])
    )
    validation_training_tensor = validation_tensor[validation_position].copy()
    symbol_mapping = {symbol: index for index, symbol in enumerate(sorted(args.symbols))}
    training_config = SequenceTrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        training_stride=args.training_stride,
    )
    train_dataset = MultiTaskSequenceDataset(train, train_tensor, symbol_mapping)
    validation_training_dataset = MultiTaskSequenceDataset(
        validation_training, validation_training_tensor, symbol_mapping
    )
    validation_dataset = MultiTaskSequenceDataset(validation, validation_tensor, symbol_mapping)
    test_dataset = MultiTaskSequenceDataset(test, test_tensor, symbol_mapping)
    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config.batch_size,
        shuffle=True,
        num_workers=0,
    )
    validation_training_loader = DataLoader(
        validation_training_dataset,
        batch_size=training_config.batch_size,
        shuffle=False,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=training_config.batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=training_config.batch_size, shuffle=False, num_workers=0
    )
    validation_candles = _candle_period(candles, args.validation_start, args.test_start)
    test_candles = _candle_period(candles, args.test_start, end_exclusive)
    args.out.mkdir(parents=True, exist_ok=True)
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    architecture_results: dict[str, Any] = {}

    for architecture in args.architectures:
        print(f"training architecture={architecture}", flush=True)
        _seed_everything(training_config.seed)
        model_config = SequenceModelConfig(
            architecture=architecture,
            hidden_size=args.hidden_size,
            feedforward_size=args.hidden_size * 2,
        )
        model = MultiTimeframeSequenceModel(model_config, len(symbol_mapping))
        metadata = model_metadata(model)
        model, history = _train_model(
            model, train_loader, validation_training_loader, training_config, device
        )
        validation_predictions, validation_metrics = _predict(
            model, validation_loader, validation, device
        )
        test_predictions, test_metrics = _predict(model, test_loader, test, device)
        grid, coarse_profile, _ = search_output_profiles(
            validation_predictions,
            validation_candles,
            chronos_config,
            architecture,
        )
        if int(coarse_profile["trades"]) >= 10:
            threshold_grid, active_profile, validation_active_trades = refine_threshold(
                validation_predictions,
                validation_candles,
                chronos_config,
                coarse_profile,
            )
        else:
            threshold_grid = pd.DataFrame()
            active_profile = coarse_profile
            _, validation_active_trades = _evaluate_profile(
                active_profile, validation_predictions, validation_candles, chronos_config
            )
        selected_profile = _safe_profile(active_profile)
        validation_selected, validation_selected_trades = _evaluate_profile(
            selected_profile, validation_predictions, validation_candles, chronos_config
        )
        test_selected, test_selected_trades = _evaluate_profile(
            selected_profile, test_predictions, test_candles, chronos_config
        )
        test_diagnostic, test_diagnostic_trades = _evaluate_profile(
            active_profile, test_predictions, test_candles, chronos_config
        )
        architecture_dir = args.out / architecture
        architecture_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(architecture_dir / "training-history.csv", index=False)
        grid.to_csv(architecture_dir / "validation-profile-grid.csv", index=False)
        threshold_grid.to_csv(architecture_dir / "validation-threshold-grid.csv", index=False)
        validation_active_trades.to_csv(
            architecture_dir / "validation-active-trades.csv", index=False
        )
        validation_selected_trades.to_csv(
            architecture_dir / "validation-selected-trades.csv", index=False
        )
        test_selected_trades.to_csv(architecture_dir / "test-selected-trades.csv", index=False)
        test_diagnostic_trades.to_csv(
            architecture_dir / "test-active-diagnostic-trades.csv", index=False
        )
        validation_predictions.to_csv(
            architecture_dir / "validation-predictions.csv.gz", index=False
        )
        test_predictions.to_csv(architecture_dir / "test-predictions.csv.gz", index=False)
        checkpoint = {
            "architecture": architecture,
            "deployment_ready": False,
            "research_only": True,
            "model_config": asdict(model_config),
            "training_config": asdict(training_config),
            "model_state_dict": {
                key: value.detach().cpu() for key, value in model.state_dict().items()
            },
            "scaler": scaler.to_dict(),
            "symbol_mapping": symbol_mapping,
            "selected_profile": selected_profile,
            "active_validation_profile": active_profile,
        }
        torch.save(checkpoint, args.checkpoints / f"{architecture}.pt")
        architecture_results[architecture] = {
            "model": metadata,
            "epochs_completed": len(history),
            "best_validation_loss": min(row["validation_loss"] for row in history),
            "validation_metrics": validation_metrics,
            "test_metrics": test_metrics,
            "active_validation_profile": active_profile,
            "selected_profile": selected_profile,
            "validation_selected_backtest": validation_selected,
            "test_selected_backtest": test_selected,
            "test_active_diagnostic": test_diagnostic,
            "checkpoint": str(args.checkpoints / f"{architecture}.pt"),
        }
        print(
            f"completed {architecture}: val_auc={validation_metrics['viability_roc_auc']:.4f} "
            f"test_return_bps={test_selected['total_return_bps']:.2f}",
            flush=True,
        )

    comparison = {
        "strategy": "Multi-Timeframe Sequence Encoder Comparison",
        "research_only": True,
        "deployment_ready": False,
        "device": str(device),
        "train_period": [args.train_start, args.validation_start],
        "validation_period": [args.validation_start, args.test_start],
        "comparative_test_period": [args.test_start, end_exclusive],
        "test_period_is_pristine": False,
        "rows": {
            "train_before_stride": len(train_full),
            "train_after_stride": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "tensor_shape_per_sample": [6, 5, 14],
        "training_config": asdict(training_config),
        "architectures": architecture_results,
    }
    (args.out / "summary.json").write_text(
        json.dumps(comparison, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps(comparison, indent=2, sort_keys=True, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
