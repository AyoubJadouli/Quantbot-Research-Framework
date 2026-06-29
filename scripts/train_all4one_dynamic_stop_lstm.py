from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import average_precision_score, roc_auc_score, mean_absolute_error

from quantbot.research.all4one import All4OneConfig, SYMBOL_FEATURES_5M
from train_all4one_outcome_targets import _build_long_dataset


class StopSequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        features: np.ndarray,
        stop_labels: np.ndarray,
        trough: np.ndarray,
        weights: np.ndarray,
        indices: np.ndarray,
        lookback: int,
    ) -> None:
        self.features = features
        self.stop_labels = stop_labels
        self.trough = trough
        self.weights = weights
        self.indices = indices
        self.lookback = lookback

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        end = int(self.indices[item])
        start = end - self.lookback + 1
        return (
            torch.tensor(self.features[start : end + 1], dtype=torch.float32),
            torch.tensor(self.stop_labels[end], dtype=torch.float32),
            torch.tensor(self.trough[end] / 100.0, dtype=torch.float32),
            torch.tensor(self.weights[end], dtype=torch.float32),
        )


class DynamicStopLstm(nn.Module):
    def __init__(self, input_size: int, *, hidden_size: int, lstm_layers: int, ffn_width: int, dropout: float) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_size)
        self.projection = nn.Sequential(
            nn.Linear(input_size, ffn_width),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            input_size=ffn_width,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            dropout=dropout if lstm_layers > 1 else 0.0,
            batch_first=True,
        )
        shared_width = hidden_size * 2
        self.shared = nn.Sequential(
            nn.LayerNorm(shared_width),
            nn.Linear(shared_width, ffn_width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_width, ffn_width),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.stop_head = nn.Linear(ffn_width, 4)
        self.trough_head = nn.Linear(ffn_width, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        projected = self.projection(self.input_norm(x))
        out, (hidden, _) = self.lstm(projected)
        pooled = out.mean(dim=1)
        shared = self.shared(torch.cat([hidden[-1], pooled], dim=1))
        return self.stop_head(shared), self.trough_head(shared).squeeze(-1)


def _standardize(train_x: np.ndarray, all_x: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return ((all_x - mean) / std).astype(np.float32), {"mean": mean.tolist(), "std": std.tolist()}


def _candidate_mask(frame: pd.DataFrame, *, max_dip_distance_bps: float, max_bars_since_low: int) -> np.ndarray:
    return (
        (frame["dist_to_low_4h"].astype(float).abs() <= max_dip_distance_bps)
        if "dist_to_low_4h" in frame
        else (frame["dist_to_low_4h_bps"].astype(float) <= max_dip_distance_bps)
    ).to_numpy() & (frame["bars_since_low_4h"].astype(float).to_numpy() <= max_bars_since_low)


def _sequence_indices(frame: pd.DataFrame, mask: np.ndarray, lookback: int) -> np.ndarray:
    valid = np.zeros(len(frame), dtype=bool)
    for _, group in frame.groupby("symbol", sort=False):
        positions = group.index.to_numpy()
        if len(positions) >= lookback:
            valid[positions[lookback - 1 :]] = True
    return np.flatnonzero(mask & valid)


def _weights(frame: pd.DataFrame, *, stop_loss_multiplier: float, trough_alpha: float) -> np.ndarray:
    trough_loss = np.clip(-frame["future_trough_gross_bps"].astype(float).to_numpy(), 0.0, None)
    scale = max(float(np.percentile(trough_loss[trough_loss > 0.0], 75)) if np.any(trough_loss > 0.0) else 1.0, 1.0)
    weights = 1.0 + trough_alpha * np.clip(trough_loss / scale, 0.0, 4.0)
    weights[trough_loss >= 260.0] *= stop_loss_multiplier
    return np.clip(weights, 0.1, 20.0).astype(np.float32)


def _train(
    model: DynamicStopLstm,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    positive_weights: np.ndarray,
    epochs: int,
    learning_rate: float,
    trough_loss_weight: float,
) -> None:
    stop_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weights, dtype=torch.float32), reduction="none")
    trough_loss = nn.SmoothL1Loss(reduction="none")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=2e-3)
    model.train()
    for _ in range(epochs):
        for x, stop_y, trough_y, weight in loader:
            optimizer.zero_grad(set_to_none=True)
            stop_logits, trough_pred = model(x)
            loss = (stop_loss(stop_logits, stop_y).mean(dim=1) * weight).mean()
            loss = loss + trough_loss_weight * (trough_loss(trough_pred, trough_y) * weight).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()


def _predict(model: DynamicStopLstm, dataset: StopSequenceDataset, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    stop_parts: list[np.ndarray] = []
    trough_parts: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for x, _, _, _ in loader:
            stop_logits, trough_pred = model(x)
            stop_parts.append(torch.sigmoid(stop_logits).cpu().numpy())
            trough_parts.append((trough_pred.cpu().numpy() * 100.0))
    return np.concatenate(stop_parts), np.concatenate(trough_parts)


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def _safe_ap(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return float(average_precision_score(y, p))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an LSTM dynamic stop-loss model for All4One loss situations.")
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one_dynamic_stop_lstm"))
    parser.add_argument("--train-months", type=float, default=21.0)
    parser.add_argument("--validation-months", type=float, default=3.0)
    parser.add_argument("--lookback-bars", type=int, default=72)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--lstm-layers", type=int, default=1)
    parser.add_argument("--ffn-width", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.0008)
    parser.add_argument("--trough-loss-weight", type=float, default=0.25)
    parser.add_argument("--max-dip-distance-bps", type=float, default=120.0)
    parser.add_argument("--max-bars-since-low", type=int, default=72)
    parser.add_argument("--stop-loss-multiplier", type=float, default=2.5)
    parser.add_argument("--trough-alpha", type=float, default=1.2)
    parser.add_argument("--seed", type=int, default=20260625)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    config = replace(
        All4OneConfig(),
        train_months=args.train_months,
        validation_months=args.validation_months,
        calibration_months=0.0,
        min_exit_net_bps=100.0,
        stop_loss_bps=260.0,
        max_target_net_bps=260.0,
    )
    long = _build_long_dataset(args.candle_dir, "5m", config).sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    end = pd.Timestamp(long["timestamp"].max()).tz_convert("UTC")
    validation_start = end - pd.Timedelta(days=30.4375 * args.validation_months)
    train_start = validation_start - pd.Timedelta(days=30.4375 * args.train_months)
    train_mask = (long["timestamp"] >= train_start) & (long["timestamp"] < validation_start)
    validation_mask = (long["timestamp"] >= validation_start) & (long["timestamp"] <= end)
    permissive = _candidate_mask(long, max_dip_distance_bps=args.max_dip_distance_bps, max_bars_since_low=args.max_bars_since_low)
    train_indices = _sequence_indices(long, train_mask.to_numpy() & permissive, args.lookback_bars)
    validation_indices = _sequence_indices(long, validation_mask.to_numpy() & permissive, args.lookback_bars)
    if len(train_indices) < 500 or len(validation_indices) < 100:
        raise SystemExit(f"not enough rows: train={len(train_indices)} validation={len(validation_indices)}")

    features = long[SYMBOL_FEATURES_5M].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32).to_numpy()
    standardized, scaler = _standardize(features[train_indices], features)
    trough = long["future_trough_gross_bps"].astype(float).to_numpy(np.float32)
    stop_labels = np.column_stack([(trough <= -level).astype(np.float32) for level in (140.0, 180.0, 220.0, 260.0)])
    weights = _weights(long, stop_loss_multiplier=args.stop_loss_multiplier, trough_alpha=args.trough_alpha)
    positives = np.maximum(stop_labels[train_indices].sum(axis=0), 1.0)
    negatives = np.maximum(len(train_indices) - stop_labels[train_indices].sum(axis=0), 1.0)

    train_dataset = StopSequenceDataset(standardized, stop_labels, trough, weights, train_indices, args.lookback_bars)
    validation_dataset = StopSequenceDataset(standardized, stop_labels, trough, weights, validation_indices, args.lookback_bars)
    model = DynamicStopLstm(
        standardized.shape[1],
        hidden_size=args.hidden_size,
        lstm_layers=args.lstm_layers,
        ffn_width=args.ffn_width,
        dropout=args.dropout,
    )
    _train(
        model,
        DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True),
        positive_weights=negatives / positives,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        trough_loss_weight=args.trough_loss_weight,
    )
    stop_prob, trough_pred = _predict(model, validation_dataset, args.batch_size)
    rows = long.iloc[validation_indices][["timestamp", "symbol", "future_trough_gross_bps", "future_peak_net_bps", "target_before_stop", "stop_hit_risk"]].copy()
    for idx, level in enumerate((140, 180, 220, 260)):
        rows[f"stop_{level}_probability"] = stop_prob[:, idx]
        rows[f"actual_stop_{level}"] = (rows["future_trough_gross_bps"].astype(float) <= -float(level)).astype(int)
    rows["predicted_trough_gross_bps"] = trough_pred
    rows["recommended_stop_loss_bps"] = np.select(
        [
            rows["stop_140_probability"] >= 0.70,
            rows["stop_180_probability"] >= 0.70,
            rows["stop_220_probability"] >= 0.70,
        ],
        [140.0, 180.0, 220.0],
        default=260.0,
    )

    metrics: dict[str, Any] = {}
    for level in (140, 180, 220, 260):
        y = rows[f"actual_stop_{level}"].to_numpy(int)
        p = rows[f"stop_{level}_probability"].to_numpy(float)
        metrics[f"stop_{level}_auc"] = _safe_auc(y, p)
        metrics[f"stop_{level}_ap"] = _safe_ap(y, p)
    metrics["trough_mae_bps"] = float(mean_absolute_error(rows["future_trough_gross_bps"], rows["predicted_trough_gross_bps"]))
    metrics["trough_corr"] = float(np.corrcoef(rows["future_trough_gross_bps"], rows["predicted_trough_gross_bps"])[0, 1])

    args.out.mkdir(parents=True, exist_ok=True)
    model_dir = args.out / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "dynamic_stop_lstm.pt")
    joblib.dump(scaler, model_dir / "scaler.joblib")
    predictions_path = args.out / "validation_dynamic_stop_predictions.csv"
    rows.to_csv(predictions_path, index=False)
    summary = {
        "strategy": "all4one_dynamic_stop_lstm",
        "status": "research_only_loss_situation_model",
        "config": asdict(config),
        "architecture": {
            "lookback_bars": args.lookback_bars,
            "hidden_size": args.hidden_size,
            "lstm_layers": args.lstm_layers,
            "ffn_width": args.ffn_width,
            "epochs": args.epochs,
            "max_dip_distance_bps": args.max_dip_distance_bps,
            "max_bars_since_low": args.max_bars_since_low,
            "stop_loss_multiplier": args.stop_loss_multiplier,
            "trough_alpha": args.trough_alpha,
        },
        "split": {
            "train_start": train_start.isoformat(),
            "validation_start": validation_start.isoformat(),
            "validation_end": end.isoformat(),
            "train_rows": int(len(train_indices)),
            "validation_rows": int(len(validation_indices)),
        },
        "metrics": metrics,
        "artifacts": {
            "validation_predictions_csv": str(predictions_path),
            "models_dir": str(model_dir),
        },
        "note": "Research-only dynamic stop model. It emits predictions for paper simulation and does not create broker-native orders.",
    }
    summary_path = args.out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"metrics": metrics, "summary": str(summary_path)}, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
