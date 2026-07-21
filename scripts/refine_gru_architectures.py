#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader

from quantbot.ml.multitimeframe_sequence import (
    MultiTaskSequenceDataset,
    MultiTimeframeSequenceModel,
    RobustTensorScaler,
    SequenceModelConfig,
    SequenceTrainingConfig,
    frame_to_tensor,
    model_metadata,
)
from quantbot.research.chronos_edge import ChronosEdgeConfig
from quantbot.research.flat_multitimeframe import build_flat_multitimeframe_dataset

try:
    from scripts.compare_multitimeframe_sequence_models import (
        _evaluate_profile,
        _predict,
        _safe_profile,
        _seed_everything,
        _stride_by_symbol,
        _train_model,
    )
    from scripts.run_chronos_edge_40 import _candle_period, _period
    from scripts.train_flat_multitimeframe_chronos import _load_minute_frame
    from scripts.tune_chronos_edge_40 import refine_threshold, search_output_profiles
except ModuleNotFoundError:
    from compare_multitimeframe_sequence_models import (
        _evaluate_profile,
        _predict,
        _safe_profile,
        _seed_everything,
        _stride_by_symbol,
        _train_model,
    )
    from run_chronos_edge_40 import _candle_period, _period
    from train_flat_multitimeframe_chronos import _load_minute_frame
    from tune_chronos_edge_40 import refine_threshold, search_output_profiles


VARIANTS: dict[str, dict[str, Any]] = {
    "baseline_48x2_last": {
        "hidden_size": 48,
        "recurrent_layers": 2,
    },
    "compact_64x1_last": {
        "hidden_size": 64,
        "recurrent_layers": 1,
    },
    "deep_64x3_last": {
        "hidden_size": 64,
        "recurrent_layers": 3,
    },
    "mean_64x2": {
        "hidden_size": 64,
        "recurrent_layers": 2,
        "temporal_pooling": "mean",
    },
    "temporal_attention_64x2": {
        "hidden_size": 64,
        "recurrent_layers": 2,
        "temporal_pooling": "attention",
    },
    "bidirectional_48x1": {
        "hidden_size": 48,
        "recurrent_layers": 1,
        "bidirectional": True,
    },
    "separate_timeframes_48x1": {
        "hidden_size": 48,
        "recurrent_layers": 1,
        "separate_timeframe_encoders": True,
    },
    "concat_attention_64x2": {
        "hidden_size": 64,
        "recurrent_layers": 2,
        "temporal_pooling": "attention",
        "timeframe_fusion": "concat",
    },
    "residual_attention_64x2": {
        "hidden_size": 64,
        "recurrent_layers": 2,
        "temporal_pooling": "attention",
        "residual_connection": True,
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Refine GRU architecture on fixed MTF inputs.")
    parser.add_argument("--warmup-start", default="2024-09-01")
    parser.add_argument("--train-start", default="2025-03-01")
    parser.add_argument("--validation-start", default="2026-03-01")
    parser.add_argument("--test-start", default="2026-04-01")
    parser.add_argument("--end", default="2026-06-30", help="Inclusive date.")
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("data/raw/flat-multitimeframe/archive-1m")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("labs/results/gru-architecture-refinement")
    )
    parser.add_argument(
        "--checkpoints", type=Path, default=Path("labs/checkpoints/gru-architecture-refinement")
    )
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--training-stride", type=int, default=6)
    args = parser.parse_args()

    unknown = set(args.variants) - set(VARIANTS)
    if unknown:
        raise SystemExit(f"unknown variants: {sorted(unknown)}")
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
    validation_position = pd.MultiIndex.from_frame(validation[["timestamp", "symbol"]]).get_indexer(
        pd.MultiIndex.from_frame(validation_training[["timestamp", "symbol"]])
    )
    validation_training_tensor = validation_tensor[validation_position].copy()
    symbol_mapping = {symbol: index for index, symbol in enumerate(sorted(args.symbols))}
    training_config = SequenceTrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        training_stride=args.training_stride,
        patience=1,
    )
    train_loader = DataLoader(
        MultiTaskSequenceDataset(train, train_tensor, symbol_mapping),
        batch_size=training_config.batch_size,
        shuffle=True,
        num_workers=0,
    )
    validation_training_loader = DataLoader(
        MultiTaskSequenceDataset(validation_training, validation_training_tensor, symbol_mapping),
        batch_size=training_config.batch_size,
        shuffle=False,
        num_workers=0,
    )
    validation_loader = DataLoader(
        MultiTaskSequenceDataset(validation, validation_tensor, symbol_mapping),
        batch_size=training_config.batch_size,
        shuffle=False,
        num_workers=0,
    )
    validation_candles = _candle_period(candles, args.validation_start, args.test_start)
    test_candles = _candle_period(candles, args.test_start, end_exclusive)
    args.out.mkdir(parents=True, exist_ok=True)
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    for name in args.variants:
        print(f"training GRU variant={name}", flush=True)
        _seed_everything(training_config.seed)
        model_config = SequenceModelConfig(architecture="gru", dropout=0.15, **VARIANTS[name])
        model = MultiTimeframeSequenceModel(model_config, len(symbol_mapping))
        metadata = model_metadata(model)
        model, history = _train_model(
            model, train_loader, validation_training_loader, training_config, device
        )
        predictions, metrics = _predict(model, validation_loader, validation, device)
        grid, coarse_profile, _ = search_output_profiles(
            predictions, validation_candles, chronos_config, name
        )
        if int(coarse_profile["trades"]) >= 10:
            threshold_grid, active_profile, active_trades = refine_threshold(
                predictions, validation_candles, chronos_config, coarse_profile
            )
        else:
            threshold_grid = pd.DataFrame()
            active_profile = coarse_profile
            _, active_trades = _evaluate_profile(
                active_profile, predictions, validation_candles, chronos_config
            )
        variant_dir = args.out / name
        variant_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(variant_dir / "training-history.csv", index=False)
        grid.to_csv(variant_dir / "validation-profile-grid.csv", index=False)
        threshold_grid.to_csv(variant_dir / "validation-threshold-grid.csv", index=False)
        active_trades.to_csv(variant_dir / "validation-active-trades.csv", index=False)
        predictions.to_csv(variant_dir / "validation-predictions.csv.gz", index=False)
        checkpoint_path = args.checkpoints / f"{name}.pt"
        torch.save(
            {
                "variant": name,
                "deployment_ready": False,
                "model_config": asdict(model_config),
                "training_config": asdict(training_config),
                "model_state_dict": {
                    key: value.detach().cpu() for key, value in model.state_dict().items()
                },
                "scaler": scaler.to_dict(),
                "symbol_mapping": symbol_mapping,
                "active_validation_profile": active_profile,
            },
            checkpoint_path,
        )
        results[name] = {
            "model": metadata,
            "epochs_completed": len(history),
            "best_validation_loss": min(row["validation_loss"] for row in history),
            "validation_metrics": metrics,
            "active_validation_profile": active_profile,
            "checkpoint": str(checkpoint_path),
        }
        print(
            f"completed {name}: return_bps={active_profile['total_return_bps']:.2f} "
            f"trades={int(active_profile['trades'])} auc={metrics['viability_roc_auc']:.4f}",
            flush=True,
        )

    eligible = [
        (name, result)
        for name, result in results.items()
        if int(result["active_validation_profile"]["trades"]) >= 10
    ]
    winner_name, winner_result = max(
        eligible,
        key=lambda item: (
            float(item[1]["active_validation_profile"]["total_return_bps"]),
            float(item[1]["validation_metrics"]["viability_roc_auc"]),
        ),
    )
    active_profile = winner_result["active_validation_profile"]
    selected_profile = _safe_profile(active_profile)
    winner_checkpoint = torch.load(
        args.checkpoints / f"{winner_name}.pt", map_location="cpu", weights_only=False
    )
    winner_config = SequenceModelConfig(**winner_checkpoint["model_config"])
    winner_model = MultiTimeframeSequenceModel(winner_config, len(symbol_mapping))
    winner_model.load_state_dict(winner_checkpoint["model_state_dict"])
    test_tensor = scaler.transform(frame_to_tensor(test))
    test_loader = DataLoader(
        MultiTaskSequenceDataset(test, test_tensor, symbol_mapping),
        batch_size=training_config.batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_predictions, test_metrics = _predict(winner_model, test_loader, test, device)
    test_selected, test_selected_trades = _evaluate_profile(
        selected_profile, test_predictions, test_candles, chronos_config
    )
    test_diagnostic, test_diagnostic_trades = _evaluate_profile(
        active_profile, test_predictions, test_candles, chronos_config
    )
    promotion_decision = (
        "REJECT_NO_TRADE"
        if float(test_selected["total_return_bps"]) <= 0
        else "PROSPECTIVE_PAPER_REVIEW_REQUIRED"
    )
    winner_dir = args.out / "winner-test"
    winner_dir.mkdir(parents=True, exist_ok=True)
    test_predictions.to_csv(winner_dir / "test-predictions.csv.gz", index=False)
    test_selected_trades.to_csv(winner_dir / "test-selected-trades.csv", index=False)
    test_diagnostic_trades.to_csv(winner_dir / "test-active-diagnostic-trades.csv", index=False)
    winner_checkpoint["selected_profile"] = selected_profile
    winner_checkpoint["test_metrics"] = test_metrics
    winner_checkpoint["promotion_decision"] = promotion_decision
    torch.save(winner_checkpoint, args.checkpoints / "winner.pt")

    summary = {
        "strategy": "GRU Architecture Refinement",
        "research_only": True,
        "deployment_ready": False,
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
        "variants": results,
        "winner": winner_name,
        "winner_active_validation_profile": active_profile,
        "winner_selected_profile": selected_profile,
        "winner_test_metrics": test_metrics,
        "winner_test_selected_backtest": test_selected,
        "winner_test_active_diagnostic": test_diagnostic,
        "promotion_decision": promotion_decision,
        "warning": "Architecture was selected on March; April-June was already exposed earlier.",
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    rows = []
    for name, result in results.items():
        profile = result["active_validation_profile"]
        metrics = result["validation_metrics"]
        rows.append(
            {
                "variant": name,
                "parameters": result["model"]["parameters"],
                "validation_auc": metrics["viability_roc_auc"],
                "validation_average_precision": metrics["viability_average_precision"],
                "validation_return_bps": profile["total_return_bps"],
                "validation_trades": profile["trades"],
                "validation_goal_win_rate": profile["win_rate_at_least_19bps"],
            }
        )
    pd.DataFrame(rows).sort_values("validation_return_bps", ascending=False).to_csv(
        args.out / "variant-comparison.csv", index=False
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
