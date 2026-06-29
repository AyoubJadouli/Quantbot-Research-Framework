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
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score

from quantbot.research.all4one import All4OneConfig, SYMBOL_FEATURES_5M
from train_all4one_outcome_targets import _build_long_dataset


RISK_COLUMNS = ("stop_140", "stop_180", "stop_220", "stop_260", "bad_timeout", "severe_loss")


class AntiLossSequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        features: np.ndarray,
        risk_labels: np.ndarray,
        regression_targets: np.ndarray,
        weights: np.ndarray,
        indices: np.ndarray,
        lookback: int,
    ) -> None:
        self.features = features
        self.risk_labels = risk_labels
        self.regression_targets = regression_targets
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
            torch.tensor(self.risk_labels[end], dtype=torch.float32),
            torch.tensor(self.regression_targets[end] / 100.0, dtype=torch.float32),
            torch.tensor(self.weights[end], dtype=torch.float32),
        )


class AntiLossLstm(nn.Module):
    def __init__(self, input_size: int, *, hidden_size: int, lstm_layers: int, ffn_width: int, dropout: float) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_size)
        self.projection = nn.Sequential(
            nn.Linear(input_size, ffn_width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_width, ffn_width),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(
            input_size=ffn_width,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            dropout=dropout if lstm_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=True,
        )
        shared_width = hidden_size * 4
        self.shared = nn.Sequential(
            nn.LayerNorm(shared_width),
            nn.Linear(shared_width, ffn_width * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_width * 2, ffn_width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_width, ffn_width),
            nn.GELU(),
        )
        self.risk_head = nn.Linear(ffn_width, len(RISK_COLUMNS))
        self.regression_head = nn.Linear(ffn_width, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        projected = self.projection(self.input_norm(x))
        out, (hidden, _) = self.lstm(projected)
        pooled = out.mean(dim=1)
        last_forward = hidden[-2]
        last_backward = hidden[-1]
        shared = self.shared(torch.cat([last_forward, last_backward, pooled], dim=1))
        return self.risk_head(shared), self.regression_head(shared)


def _standardize(train_x: np.ndarray, all_x: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return ((all_x - mean) / std).astype(np.float32), {"mean": mean.tolist(), "std": std.tolist()}


def _candidate_mask(
    frame: pd.DataFrame,
    *,
    symbols: set[str],
    max_dip_distance_bps: float,
    max_bars_since_low: int,
    min_symbol_ret_4h_bps: float | None,
) -> np.ndarray:
    if "dist_to_low_4h_bps" in frame:
        dip_distance = frame["dist_to_low_4h_bps"].astype(float).to_numpy()
    else:
        dip_distance = frame["dist_to_low_4h"].astype(float).abs().to_numpy()
    mask = (dip_distance <= max_dip_distance_bps) & (
        frame["bars_since_low_4h"].astype(float).to_numpy() <= max_bars_since_low
    )
    if symbols:
        mask &= frame["symbol"].astype(str).isin(symbols).to_numpy()
    if min_symbol_ret_4h_bps is not None:
        mask &= frame["ret_4h_bps"].astype(float).to_numpy() >= min_symbol_ret_4h_bps
    return mask


def _sequence_indices(frame: pd.DataFrame, mask: np.ndarray, lookback: int) -> np.ndarray:
    valid = np.zeros(len(frame), dtype=bool)
    for _, group in frame.groupby("symbol", sort=False):
        positions = group.index.to_numpy()
        if len(positions) >= lookback:
            valid[positions[lookback - 1 :]] = True
    return np.flatnonzero(mask & valid)


def _labels(frame: pd.DataFrame, *, target_net_bps: float, stop_loss_bps: float) -> tuple[np.ndarray, np.ndarray]:
    trough = frame["future_trough_gross_bps"].astype(float).to_numpy(np.float32)
    peak = frame["future_peak_net_bps"].astype(float).to_numpy(np.float32)
    target_before_stop = frame["target_before_stop"].astype(int).to_numpy()
    bad_timeout = ((peak < target_net_bps) & (trough <= -80.0)).astype(np.float32)
    severe_loss = ((trough <= -stop_loss_bps) | ((peak < 60.0) & (trough <= -140.0))).astype(np.float32)
    risk_labels = np.column_stack(
        [
            (trough <= -140.0).astype(np.float32),
            (trough <= -180.0).astype(np.float32),
            (trough <= -220.0).astype(np.float32),
            (trough <= -260.0).astype(np.float32),
            bad_timeout,
            severe_loss,
        ]
    )
    regression_targets = np.column_stack([trough, peak]).astype(np.float32)
    return risk_labels.astype(np.float32), regression_targets


def _weights(
    frame: pd.DataFrame,
    risk_labels: np.ndarray,
    *,
    loss_multiplier: float,
    severe_multiplier: float,
    trough_alpha: float,
) -> np.ndarray:
    trough_loss = np.clip(-frame["future_trough_gross_bps"].astype(float).to_numpy(), 0.0, None)
    scale = max(float(np.percentile(trough_loss[trough_loss > 0.0], 75)) if np.any(trough_loss > 0.0) else 1.0, 1.0)
    weights = 1.0 + trough_alpha * np.clip(trough_loss / scale, 0.0, 5.0)
    weights[risk_labels[:, 3] >= 0.5] *= loss_multiplier
    weights[risk_labels[:, 5] >= 0.5] *= severe_multiplier
    return np.clip(weights, 0.2, 30.0).astype(np.float32)


def _train(
    model: AntiLossLstm,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    positive_weights: np.ndarray,
    epochs: int,
    learning_rate: float,
    regression_loss_weight: float,
) -> None:
    risk_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weights, dtype=torch.float32), reduction="none")
    regression_loss = nn.SmoothL1Loss(reduction="none")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=2e-3)
    model.train()
    for _ in range(epochs):
        for x, risk_y, reg_y, weight in loader:
            optimizer.zero_grad(set_to_none=True)
            risk_logits, reg_pred = model(x)
            loss = (risk_loss(risk_logits, risk_y).mean(dim=1) * weight).mean()
            loss = loss + regression_loss_weight * (regression_loss(reg_pred, reg_y).mean(dim=1) * weight).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()


def _predict(model: AntiLossLstm, dataset: AntiLossSequenceDataset, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    risk_parts: list[np.ndarray] = []
    reg_parts: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for x, _, _, _ in loader:
            risk_logits, reg_pred = model(x)
            risk_parts.append(torch.sigmoid(risk_logits).cpu().numpy())
            reg_parts.append(reg_pred.cpu().numpy() * 100.0)
    return np.concatenate(risk_parts), np.concatenate(reg_parts)


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def _safe_ap(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return float(average_precision_score(y, p))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a richer All4One anti-loss LSTM for bad-candidate detection.")
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one_anti_loss_lstm"))
    parser.add_argument("--symbols", default="")
    parser.add_argument("--train-months", type=float, default=21.0)
    parser.add_argument("--validation-months", type=float, default=3.0)
    parser.add_argument("--lookback-bars", type=int, default=72)
    parser.add_argument("--hidden-size", type=int, default=96)
    parser.add_argument("--lstm-layers", type=int, default=2)
    parser.add_argument("--ffn-width", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=384)
    parser.add_argument("--learning-rate", type=float, default=0.0006)
    parser.add_argument("--regression-loss-weight", type=float, default=0.18)
    parser.add_argument("--max-dip-distance-bps", type=float, default=140.0)
    parser.add_argument("--max-bars-since-low", type=int, default=96)
    parser.add_argument("--min-symbol-ret-4h-bps", type=float)
    parser.add_argument("--loss-multiplier", type=float, default=3.0)
    parser.add_argument("--severe-multiplier", type=float, default=2.0)
    parser.add_argument("--trough-alpha", type=float, default=1.5)
    parser.add_argument("--max-train-sequences", type=int, default=0)
    parser.add_argument("--max-validation-sequences", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260625)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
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
    symbols = {value.strip() for value in args.symbols.split(",") if value.strip()}
    candidates = _candidate_mask(
        long,
        symbols=symbols,
        max_dip_distance_bps=args.max_dip_distance_bps,
        max_bars_since_low=args.max_bars_since_low,
        min_symbol_ret_4h_bps=args.min_symbol_ret_4h_bps,
    )
    train_indices = _sequence_indices(long, train_mask.to_numpy() & candidates, args.lookback_bars)
    validation_indices = _sequence_indices(long, validation_mask.to_numpy() & candidates, args.lookback_bars)
    if len(train_indices) < 500 or len(validation_indices) < 100:
        raise SystemExit(f"not enough rows: train={len(train_indices)} validation={len(validation_indices)}")
    rng = np.random.default_rng(args.seed)
    full_train_rows = len(train_indices)
    full_validation_rows = len(validation_indices)
    if args.max_train_sequences > 0 and len(train_indices) > args.max_train_sequences:
        train_indices = np.sort(rng.choice(train_indices, size=args.max_train_sequences, replace=False))
    if args.max_validation_sequences > 0 and len(validation_indices) > args.max_validation_sequences:
        validation_indices = np.sort(rng.choice(validation_indices, size=args.max_validation_sequences, replace=False))

    features = long[SYMBOL_FEATURES_5M].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32).to_numpy()
    standardized, scaler = _standardize(features[train_indices], features)
    risk_labels, regression_targets = _labels(long, target_net_bps=config.min_exit_net_bps, stop_loss_bps=config.stop_loss_bps)
    weights = _weights(
        long,
        risk_labels,
        loss_multiplier=args.loss_multiplier,
        severe_multiplier=args.severe_multiplier,
        trough_alpha=args.trough_alpha,
    )
    positives = np.maximum(risk_labels[train_indices].sum(axis=0), 1.0)
    negatives = np.maximum(len(train_indices) - risk_labels[train_indices].sum(axis=0), 1.0)
    positive_weights = np.clip(negatives / positives, 1.0, 25.0)

    train_dataset = AntiLossSequenceDataset(
        standardized,
        risk_labels,
        regression_targets,
        weights,
        train_indices,
        args.lookback_bars,
    )
    validation_dataset = AntiLossSequenceDataset(
        standardized,
        risk_labels,
        regression_targets,
        weights,
        validation_indices,
        args.lookback_bars,
    )
    model = AntiLossLstm(
        standardized.shape[1],
        hidden_size=args.hidden_size,
        lstm_layers=args.lstm_layers,
        ffn_width=args.ffn_width,
        dropout=args.dropout,
    )
    _train(
        model,
        DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True),
        positive_weights=positive_weights,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        regression_loss_weight=args.regression_loss_weight,
    )
    risk_prob, reg_pred = _predict(model, validation_dataset, args.batch_size)

    rows = long.iloc[validation_indices][
        [
            "timestamp",
            "symbol",
            "future_trough_gross_bps",
            "future_peak_net_bps",
            "target_before_stop",
            "stop_hit_risk",
        ]
    ].copy()
    for idx, name in enumerate(RISK_COLUMNS):
        rows[f"{name}_probability"] = risk_prob[:, idx]
        rows[f"actual_{name}"] = (risk_labels[validation_indices, idx] >= 0.5).astype(int)
    rows["predicted_trough_gross_bps"] = reg_pred[:, 0]
    rows["predicted_peak_net_bps_anti_loss"] = reg_pred[:, 1]
    rows["anti_loss_probability"] = np.maximum.reduce(
        [
            rows["stop_260_probability"].to_numpy(float),
            rows["bad_timeout_probability"].to_numpy(float),
            rows["severe_loss_probability"].to_numpy(float),
        ]
    )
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
    for name in RISK_COLUMNS:
        y = rows[f"actual_{name}"].to_numpy(int)
        p = rows[f"{name}_probability"].to_numpy(float)
        metrics[f"{name}_auc"] = _safe_auc(y, p)
        metrics[f"{name}_ap"] = _safe_ap(y, p)
    metrics["anti_loss_auc_vs_stop_hit_risk"] = _safe_auc(rows["stop_hit_risk"].astype(int).to_numpy(), rows["anti_loss_probability"].to_numpy(float))
    metrics["trough_mae_bps"] = float(mean_absolute_error(rows["future_trough_gross_bps"], rows["predicted_trough_gross_bps"]))
    metrics["peak_mae_bps"] = float(mean_absolute_error(rows["future_peak_net_bps"], rows["predicted_peak_net_bps_anti_loss"]))
    metrics["trough_corr"] = float(np.corrcoef(rows["future_trough_gross_bps"], rows["predicted_trough_gross_bps"])[0, 1])
    metrics["peak_corr"] = float(np.corrcoef(rows["future_peak_net_bps"], rows["predicted_peak_net_bps_anti_loss"])[0, 1])

    args.out.mkdir(parents=True, exist_ok=True)
    model_dir = args.out / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "anti_loss_lstm.pt")
    joblib.dump(scaler, model_dir / "scaler.joblib")
    predictions_path = args.out / "validation_anti_loss_predictions.csv"
    rows.to_csv(predictions_path, index=False)
    summary = {
        "strategy": "all4one_anti_loss_lstm",
        "status": "research_only_bad_candidate_model",
        "config": asdict(config),
        "output_modelling": {
            "risk_heads": list(RISK_COLUMNS),
            "regression_heads": ["future_trough_gross_bps", "future_peak_net_bps"],
            "anti_loss_probability": "max(stop_260, bad_timeout, severe_loss)",
        },
        "architecture": {
            "lookback_bars": args.lookback_bars,
            "hidden_size": args.hidden_size,
            "lstm_layers": args.lstm_layers,
            "ffn_width": args.ffn_width,
            "epochs": args.epochs,
            "symbols": sorted(symbols),
            "max_dip_distance_bps": args.max_dip_distance_bps,
            "max_bars_since_low": args.max_bars_since_low,
            "min_symbol_ret_4h_bps": args.min_symbol_ret_4h_bps,
            "loss_multiplier": args.loss_multiplier,
            "severe_multiplier": args.severe_multiplier,
            "trough_alpha": args.trough_alpha,
        },
        "split": {
            "train_start": train_start.isoformat(),
            "validation_start": validation_start.isoformat(),
            "validation_end": end.isoformat(),
            "train_rows": int(len(train_indices)),
            "validation_rows": int(len(validation_indices)),
            "full_train_rows_before_cap": int(full_train_rows),
            "full_validation_rows_before_cap": int(full_validation_rows),
        },
        "metrics": metrics,
        "artifacts": {
            "validation_predictions_csv": str(predictions_path),
            "models_dir": str(model_dir),
        },
        "note": "Research-only anti-loss model. It emits paper-simulation risk outputs and does not create broker-native orders.",
    }
    summary_path = args.out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"metrics": metrics, "summary": str(summary_path)}, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
