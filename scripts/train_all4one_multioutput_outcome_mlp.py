from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score, roc_auc_score

from quantbot.research.all4one import All4OneConfig
from quantbot.research.volume_perturbation import load_compact_candles

from train_all4one_outcome_targets import _build_long_dataset
from test_all4one_dl_cascade import (
    _build_candle_lookup,
    _equal_weight_hold_bps,
    _simulate_trades,
    _summarize_trades,
)
from quantbot.research.all4one import SYMBOL_FEATURES_5M, _add_symbol_features_and_labels


CLASSIFIER_TARGETS = [
    "target_before_stop",
    "stop_hit_risk",
    "positive_close_return",
    "high_mfe",
    "high_future_volatility",
]


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, width),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class MultiOutputOutcomeMlp(nn.Module):
    def __init__(self, input_size: int, *, width: int, depth: int, dropout: float) -> None:
        super().__init__()
        self.input = nn.Sequential(
            nn.LayerNorm(input_size),
            nn.Linear(input_size, width),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.trunk = nn.Sequential(*[ResidualBlock(width, dropout) for _ in range(depth)])
        self.heads = nn.ModuleDict({target: nn.Linear(width, 1) for target in CLASSIFIER_TARGETS})

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        shared = self.trunk(self.input(x))
        return {target: head(shared).squeeze(-1) for target, head in self.heads.items()}


def _standardize(train_x: np.ndarray, all_x: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return ((all_x - mean) / std).astype(np.float32), {"mean": mean.tolist(), "std": std.tolist()}


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def _safe_ap(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return float(average_precision_score(y, p))


def _train_model(
    model: MultiOutputOutcomeMlp,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    *,
    positive_weights: torch.Tensor,
    epochs: int,
    learning_rate: float,
    focal_gamma: float,
) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=3e-3)
    bce = nn.BCEWithLogitsLoss(pos_weight=positive_weights, reduction="none")
    target_count = len(CLASSIFIER_TARGETS)
    model.train()
    for epoch in range(epochs):
        total = 0.0
        batches = 0
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(x)
            logits = torch.stack([outputs[target] for target in CLASSIFIER_TARGETS], dim=1)
            loss_matrix = bce(logits, y)
            if focal_gamma > 0.0:
                probability = torch.sigmoid(logits)
                pt = torch.where(y > 0.5, probability, 1.0 - probability)
                loss_matrix = loss_matrix * torch.pow(1.0 - pt, focal_gamma)
            # Emphasize the two heads that the cascade actually uses.
            weights = torch.ones(target_count, dtype=torch.float32)
            weights[CLASSIFIER_TARGETS.index("high_mfe")] = 1.5
            weights[CLASSIFIER_TARGETS.index("stop_hit_risk")] = 1.8
            loss = (loss_matrix * weights).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total += float(loss.detach().cpu())
            batches += 1
        print(
            json.dumps(
                {
                    "event": "epoch_complete",
                    "epoch": epoch + 1,
                    "epochs": epochs,
                    "avg_loss": total / max(batches, 1),
                    "batches": batches,
                },
                sort_keys=True,
            ),
            flush=True,
        )


def _predict(model: MultiOutputOutcomeMlp, x: np.ndarray, batch_size: int) -> dict[str, np.ndarray]:
    loader = DataLoader(TensorDataset(torch.tensor(x, dtype=torch.float32)), batch_size=batch_size, shuffle=False)
    out = {target: [] for target in CLASSIFIER_TARGETS}
    model.eval()
    with torch.no_grad():
        for (batch_x,) in loader:
            logits = model(batch_x)
            for target in CLASSIFIER_TARGETS:
                out[target].append(torch.sigmoid(logits[target]).cpu().numpy())
    return {target: np.concatenate(parts) for target, parts in out.items()}


def _score_symbol_rows_with_probabilities(labeled: pd.DataFrame, lstm_predictions: pd.DataFrame) -> pd.DataFrame:
    predictions = lstm_predictions.copy()
    predictions["timestamp"] = pd.to_datetime(predictions["timestamp"], utc=True)
    scored = labeled.copy()
    scored["timestamp"] = pd.to_datetime(scored["timestamp"], utc=True)
    cascade = scored.merge(
        predictions[
            [
                "timestamp",
                "buy_probability",
                "predicted_symbol",
                "predicted_peak_net_bps",
                "buy_signal",
                "best_symbol",
                "best_future_peak_net_bps",
            ]
        ],
        on="timestamp",
        how="inner",
        suffixes=("", "_lstm"),
    )
    cascade = cascade[cascade["symbol"].astype(str) == cascade["predicted_symbol"].astype(str)].copy()
    return cascade.sort_values("timestamp").reset_index(drop=True)


def _evaluate_grid(
    cascade: pd.DataFrame,
    lookup: dict[str, pd.DataFrame],
    index_lookup: dict[str, dict[pd.Timestamp, int]],
    config: All4OneConfig,
    *,
    buy_thresholds: list[float],
    mfe_thresholds: list[float],
    stop_thresholds: list[float],
    min_predicted_net_bps: float,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    rows = []
    trades_by_profile = {}
    for buy_threshold in buy_thresholds:
        for mfe_threshold in mfe_thresholds:
            for stop_threshold in stop_thresholds:
                accepted = cascade[
                    (cascade["buy_probability"] >= buy_threshold)
                    & (cascade["high_mfe_probability"] >= mfe_threshold)
                    & (cascade["stop_hit_risk_probability"] <= stop_threshold)
                    & (cascade["predicted_peak_net_bps"] >= min_predicted_net_bps)
                ].copy()
                trades = _simulate_trades(
                    accepted,
                    lookup,
                    index_lookup,
                    config,
                    min_predicted_net_bps=min_predicted_net_bps,
                    dynamic_stop_mode="off",
                    min_dynamic_stop_bps=120.0,
                    max_dynamic_stop_probability=0.70,
                    no_move_exit_bars=0,
                    no_move_min_net_bps=0.0,
                    profit_protect_bars=0,
                    profit_protect_min_net_bps=0.0,
                    profit_protect_floor_net_bps=0.0,
                )
                profile = f"grid_b{buy_threshold:.2f}_m{mfe_threshold:.2f}_s{stop_threshold:.2f}"
                trades_by_profile[profile] = trades
                rows.append(
                    {
                        "profile": profile,
                        "buy_threshold": buy_threshold,
                        "mfe_threshold": mfe_threshold,
                        "max_stop_probability": stop_threshold,
                        "candidate_rows": int(len(accepted)),
                        "candidate_high_mfe_precision": float(accepted["high_mfe"].mean()) if len(accepted) else 0.0,
                        "candidate_stop_rate": float(accepted["stop_hit_risk"].mean()) if len(accepted) else 0.0,
                        "candidate_target_before_stop_precision": float(accepted["target_before_stop"].mean())
                        if len(accepted)
                        else 0.0,
                        **_summarize_trades(trades, config),
                    }
                )
    return pd.DataFrame(rows), trades_by_profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one shared-trunk multi-output MLP for All4One outcome heads.")
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_5y_top_halal_volume_5m"))
    parser.add_argument("--lstm-predictions", type=Path, required=True)
    parser.add_argument("--baseline-summary", type=Path)
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one_5y_volume/multioutput_outcome_mlp_val3m"))
    parser.add_argument("--train-months", type=float, default=12.0)
    parser.add_argument("--validation-months", type=float, default=3.0)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--depth", type=int, default=9)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=0.00035)
    parser.add_argument("--focal-gamma", type=float, default=1.5)
    parser.add_argument("--min-predicted-net-bps", type=float, default=100.0)
    parser.add_argument("--buy-thresholds", default="0.55,0.60,0.65,0.70,0.75,0.80,0.85")
    parser.add_argument("--mfe-thresholds", default="0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85")
    parser.add_argument("--stop-thresholds", default="0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90")
    parser.add_argument("--seed", type=int, default=20260626)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    config = replace(
        All4OneConfig(),
        train_months=args.train_months,
        validation_months=args.validation_months,
        calibration_months=0.0,
        max_dip_distance_bps=30.0,
        min_buy_after_trough_bars=0,
        max_buy_after_trough_bars=1,
        min_future_net_bps=40.0,
        max_success_drawdown_bps=220.0,
        min_exit_net_bps=args.min_predicted_net_bps,
        stop_loss_bps=260.0,
        max_target_net_bps=260.0,
        max_trades_per_day=8,
    )
    long = _build_long_dataset(args.candle_dir, "5m", config)
    end = pd.Timestamp(long["timestamp"].max()).tz_convert("UTC")
    validation_start = end - pd.Timedelta(days=30.4375 * args.validation_months)
    train_start = validation_start - pd.Timedelta(days=30.4375 * args.train_months)
    train = long[(long["timestamp"] >= train_start) & (long["timestamp"] < validation_start)].copy()
    validation = long[(long["timestamp"] >= validation_start) & (long["timestamp"] <= end)].copy()
    if len(train) < 1000 or len(validation) < 100:
        raise SystemExit(f"not enough rows: train={len(train)} validation={len(validation)}")
    train_x = train[SYMBOL_FEATURES_5M].astype(np.float32).to_numpy()
    all_x = long[SYMBOL_FEATURES_5M].astype(np.float32).to_numpy()
    standardized, scaler = _standardize(train_x, all_x)
    train_idx = train.index.to_numpy()
    validation_idx = validation.index.to_numpy()
    train_y = train[CLASSIFIER_TARGETS].astype(np.float32).to_numpy()
    positives = np.maximum(train_y.sum(axis=0), 1.0)
    negatives = np.maximum(len(train_y) - train_y.sum(axis=0), 1.0)
    positive_weights = torch.tensor(negatives / positives, dtype=torch.float32)
    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(standardized[train_idx], dtype=torch.float32),
            torch.tensor(train_y, dtype=torch.float32),
        ),
        batch_size=args.batch_size,
        shuffle=True,
    )
    model = MultiOutputOutcomeMlp(len(SYMBOL_FEATURES_5M), width=args.width, depth=args.depth, dropout=args.dropout)
    _train_model(
        model,
        train_loader,
        positive_weights=positive_weights,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        focal_gamma=args.focal_gamma,
    )
    probabilities = _predict(model, standardized[validation_idx], args.batch_size)
    metrics = []
    for target in CLASSIFIER_TARGETS:
        y = validation[target].astype(int).to_numpy()
        p = probabilities[target]
        metrics.append(
            {
                "target": target,
                "roc_auc": _safe_auc(y, p),
                "average_precision": _safe_ap(y, p),
                "train_positive_rate": float(train[target].mean()),
                "validation_positive_rate": float(validation[target].mean()),
                "mean_probability": float(np.mean(p)),
            }
        )
        validation[f"{target}_probability"] = p
    validation["high_mfe_probability"] = validation["high_mfe_probability"]
    validation["stop_hit_risk_probability"] = validation["stop_hit_risk_probability"]

    lstm_predictions = pd.read_csv(args.lstm_predictions)
    cascade = _score_symbol_rows_with_probabilities(validation, lstm_predictions)
    candles = load_compact_candles(args.candle_dir, interval="5m")
    featured = pd.concat(
        [_add_symbol_features_and_labels(frame, config) for _, frame in candles.groupby("symbol", sort=False)],
        ignore_index=True,
    )
    lookup, index_lookup = _build_candle_lookup(featured)
    frontier, trades_by_profile = _evaluate_grid(
        cascade,
        lookup,
        index_lookup,
        config,
        buy_thresholds=[float(value) for value in args.buy_thresholds.split(",") if value.strip()],
        mfe_thresholds=[float(value) for value in args.mfe_thresholds.split(",") if value.strip()],
        stop_thresholds=[float(value) for value in args.stop_thresholds.split(",") if value.strip()],
        min_predicted_net_bps=args.min_predicted_net_bps,
    )
    hold_bps = _equal_weight_hold_bps(featured, validation_start, end)
    viable = frontier[frontier["fills"] >= 5].copy()
    best = (viable if not viable.empty else frontier).sort_values(
        ["return_bps", "win_rate", "fills"],
        ascending=[False, False, False],
    ).iloc[0].to_dict()
    best["return_vs_equal_weight_hold_bps"] = float(best["return_bps"] - hold_bps)
    baseline = json.loads(args.baseline_summary.read_text())["best_profile"] if args.baseline_summary else None

    args.out.mkdir(parents=True, exist_ok=True)
    model_dir = args.out / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "multioutput_outcome_mlp.pt")
    (model_dir / "scaler.json").write_text(json.dumps(scaler, indent=2), encoding="utf-8")
    pd.DataFrame(metrics).to_csv(args.out / "target_metrics.csv", index=False)
    validation.to_csv(args.out / "validation_labeled_with_multioutput_probabilities.csv", index=False)
    cascade.to_csv(args.out / "cascade_scored_candidates.csv", index=False)
    frontier.to_csv(args.out / "cascade_threshold_frontier.csv", index=False)
    trade_paths = {}
    for profile, trades in trades_by_profile.items():
        path = args.out / f"{profile}_trades.csv"
        trades.to_csv(path, index=False)
        trade_paths[profile] = str(path)
    summary = {
        "strategy": "all4one_multioutput_outcome_mlp_cascade",
        "status": "research_only_paper_test",
        "config": asdict(config),
        "architecture": {
            "shared_trunk": "residual_mlp",
            "width": args.width,
            "depth": args.depth,
            "dropout": args.dropout,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "focal_gamma": args.focal_gamma,
            "classifier_targets": CLASSIFIER_TARGETS,
        },
        "split": {
            "train_start": train_start.isoformat(),
            "validation_start": validation_start.isoformat(),
            "validation_end": end.isoformat(),
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
        },
        "metrics": metrics,
        "benchmarks": {
            "equal_weight_hold_bps": hold_bps,
            "baseline_best_profile": baseline,
            "return_delta_vs_baseline_bps": float(best["return_bps"] - baseline["return_bps"]) if baseline else None,
            "win_rate_delta_vs_baseline": float(best["win_rate"] - baseline["win_rate"]) if baseline else None,
            "fills_delta_vs_baseline": int(best["fills"] - baseline["fills"]) if baseline else None,
        },
        "best_profile": best,
        "artifacts": {
            "target_metrics_csv": str(args.out / "target_metrics.csv"),
            "validation_probabilities_csv": str(args.out / "validation_labeled_with_multioutput_probabilities.csv"),
            "cascade_threshold_frontier_csv": str(args.out / "cascade_threshold_frontier.csv"),
            "trade_csvs": trade_paths,
            "models_dir": str(model_dir),
        },
        "note": "Shared-trunk multi-output neural outcome model. Research/paper output only; no broker order path.",
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"best_profile": best, "benchmarks": summary["benchmarks"], "summary": str(args.out / "summary.json")}, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
