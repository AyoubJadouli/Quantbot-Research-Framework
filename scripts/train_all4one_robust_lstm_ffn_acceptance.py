from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_all4one_cnn_lstm_acceptance import (
    SEQUENCE_FEATURES,
    STATIC_FEATURES,
    _load_dataset,
    _score_trades,
    _select_threshold,
    _standardize,
)


class ResidualFfnBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, width),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class RobustLstmFfnAcceptance(nn.Module):
    def __init__(
        self,
        in_channels: int,
        *,
        conv_channels: int,
        lstm_hidden: int,
        lstm_layers: int,
        ffn_width: int,
        ffn_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, conv_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.BatchNorm1d(conv_channels),
            nn.Dropout(dropout),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=3, padding=2, dilation=2),
            nn.GELU(),
            nn.BatchNorm1d(conv_channels),
            nn.Dropout(dropout),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=3, padding=4, dilation=4),
            nn.GELU(),
            nn.BatchNorm1d(conv_channels),
        )
        self.lstm = nn.LSTM(
            input_size=conv_channels,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            dropout=dropout if lstm_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=False,
        )
        combined_width = lstm_hidden + conv_channels + in_channels
        self.projection = nn.Sequential(
            nn.LayerNorm(combined_width),
            nn.Linear(combined_width, ffn_width),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.ffn = nn.Sequential(*[ResidualFfnBlock(ffn_width, dropout) for _ in range(ffn_layers)])
        self.head = nn.Sequential(
            nn.LayerNorm(ffn_width),
            nn.Linear(ffn_width, max(16, ffn_width // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(16, ffn_width // 2), 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.conv(x.transpose(1, 2))[:, :, : x.shape[1]]
        conv_seq = conv.transpose(1, 2)
        _, (hidden, _) = self.lstm(conv_seq)
        lstm_last = hidden[-1]
        conv_pool = conv.mean(dim=2)
        raw_last = x[:, -1, :]
        features = torch.cat([lstm_last, conv_pool, raw_last], dim=1)
        out = self.ffn(self.projection(features))
        return self.head(out).squeeze(-1)


def _train_model(
    train_x: np.ndarray,
    train_y: np.ndarray,
    sample_weight: np.ndarray,
    *,
    conv_channels: int,
    lstm_hidden: int,
    lstm_layers: int,
    ffn_width: int,
    ffn_layers: int,
    dropout: float,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> RobustLstmFfnAcceptance:
    torch.manual_seed(seed)
    model = RobustLstmFfnAcceptance(
        train_x.shape[-1],
        conv_channels=conv_channels,
        lstm_hidden=lstm_hidden,
        lstm_layers=lstm_layers,
        ffn_width=ffn_width,
        ffn_layers=ffn_layers,
        dropout=dropout,
    )
    positives = max(1.0, float(train_y.sum()))
    negatives = max(1.0, float(len(train_y) - train_y.sum()))
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([negatives / positives], dtype=torch.float32),
        reduction="none",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=2e-3)
    dataset = TensorDataset(
        torch.tensor(train_x, dtype=torch.float32),
        torch.tensor(train_y, dtype=torch.float32),
        torch.tensor(sample_weight, dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(epochs):
        for batch_x, batch_y, batch_weight in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = (loss_fn(model(batch_x), batch_y) * batch_weight).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
    return model


def _sample_weights(
    meta: pd.DataFrame,
    *,
    mode: str,
    tail_alpha: float,
    loser_multiplier: float,
    winner_multiplier: float,
    stop_loss_multiplier: float,
) -> np.ndarray:
    weights = np.ones(len(meta), dtype=np.float32)
    if mode == "none" or meta.empty:
        return weights
    net = meta["net_bps"].astype(float).to_numpy()
    losses = np.clip(-net, 0.0, None)
    wins = np.clip(net, 0.0, None)
    loss_scale = np.percentile(losses[losses > 0.0], 75) if np.any(losses > 0.0) else 1.0
    win_scale = np.percentile(wins[wins > 0.0], 75) if np.any(wins > 0.0) else 1.0
    loss_scale = max(float(loss_scale), 1.0)
    win_scale = max(float(win_scale), 1.0)
    if mode in {"loss_tail", "both_tails"}:
        weights += tail_alpha * np.clip(losses / loss_scale, 0.0, 3.0)
        weights[net <= 0.0] *= loser_multiplier
    if mode in {"win_tail", "both_tails"}:
        weights += tail_alpha * np.clip(wins / win_scale, 0.0, 3.0)
        weights[net > 0.0] *= winner_multiplier
    if "exit_reason" in meta:
        stop_mask = meta["exit_reason"].astype(str).to_numpy() == "stop_loss"
        weights[stop_mask] *= stop_loss_multiplier
    return np.clip(weights, 0.05, 20.0).astype(np.float32)


def _predict(model: nn.Module, x: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(x, dtype=torch.float32))).cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Robust FFN+LSTM All4One acceptance filter.")
    parser.add_argument(
        "--frozen-dir",
        type=Path,
        default=Path("labs/results/all4one_walkforward_sl_supervisor/frozen_turn_focus"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("labs/results/all4one_walkforward_sl_supervisor/robust_lstm_ffn_turn_focus_v1"),
    )
    parser.add_argument("--lookback", type=int, default=9)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--conv-channels", type=int, default=64)
    parser.add_argument("--lstm-hidden", type=int, default=48)
    parser.add_argument("--lstm-layers", type=int, default=2)
    parser.add_argument("--ffn-width", type=int, default=96)
    parser.add_argument("--ffn-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.0009)
    parser.add_argument("--min-fills", type=int, default=20)
    parser.add_argument(
        "--loss-weight-mode",
        choices=("none", "loss_tail", "win_tail", "both_tails"),
        default="none",
    )
    parser.add_argument("--loss-tail-alpha", type=float, default=0.75)
    parser.add_argument("--loss-loser-multiplier", type=float, default=1.0)
    parser.add_argument("--loss-winner-multiplier", type=float, default=1.0)
    parser.add_argument("--loss-stop-multiplier", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260624)
    args = parser.parse_args()

    x, meta, symbols = _load_dataset(args.frozen_dir, args.lookback)
    if meta.empty:
        raise SystemExit(f"no focused fold candidates found under {args.frozen_dir}")

    args.out.mkdir(parents=True, exist_ok=True)
    meta.to_csv(args.out / "sequence_candidate_trades.csv", index=False)
    rows: list[dict[str, Any]] = []
    accepted_rows: list[pd.DataFrame] = []
    models_dir = args.out / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    for fold in sorted(meta["fold"].unique()):
        train_mask = meta["fold"].to_numpy() < fold
        test_mask = meta["fold"].to_numpy() == fold
        train_meta = meta[train_mask].copy()
        test_meta = meta[test_mask].copy()
        baseline = _score_trades(test_meta)
        if train_meta["fold"].nunique() < 1 or train_meta["sl_label"].nunique() < 2:
            rows.append(
                {
                    "fold": int(fold),
                    "status": "skipped_no_prior_training",
                    "baseline_return_bps": baseline["return_bps"],
                    "baseline_fills": baseline["fills"],
                    "filtered_return_bps": None,
                    "filtered_fills": 0,
                }
            )
            continue

        train_x, test_x, scaler = _standardize(x[train_mask], x[test_mask])
        train_y = train_meta["sl_label"].astype(float).to_numpy()
        train_weight = _sample_weights(
            train_meta,
            mode=args.loss_weight_mode,
            tail_alpha=args.loss_tail_alpha,
            loser_multiplier=args.loss_loser_multiplier,
            winner_multiplier=args.loss_winner_multiplier,
            stop_loss_multiplier=args.loss_stop_multiplier,
        )
        model = _train_model(
            train_x,
            train_y,
            train_weight,
            conv_channels=args.conv_channels,
            lstm_hidden=args.lstm_hidden,
            lstm_layers=args.lstm_layers,
            ffn_width=args.ffn_width,
            ffn_layers=args.ffn_layers,
            dropout=args.dropout,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed + int(fold),
        )
        train_probability = _predict(model, train_x)
        test_probability = _predict(model, test_x)
        threshold = _select_threshold(train_meta, train_probability, args.min_fills)
        test_scored = test_meta.copy()
        test_scored["robust_probability"] = test_probability
        test_scored["robust_threshold"] = threshold["threshold"]
        accepted = test_scored[test_scored["robust_probability"] >= threshold["threshold"]].copy()
        accepted_rows.append(accepted)
        filtered = _score_trades(accepted)
        rows.append(
            {
                "fold": int(fold),
                "status": "ok",
                "threshold": threshold["threshold"],
                "train_rows": int(len(train_meta)),
                "test_rows": int(len(test_meta)),
                "train_weight_mean": float(train_weight.mean()),
                "train_weight_max": float(train_weight.max()),
                "baseline_return_bps": baseline["return_bps"],
                "filtered_return_bps": filtered["return_bps"],
                "return_delta_bps": filtered["return_bps"] - baseline["return_bps"],
                "baseline_fills": baseline["fills"],
                "filtered_fills": filtered["fills"],
                "baseline_wins": baseline["wins"],
                "filtered_wins": filtered["wins"],
                "baseline_losses": baseline["losses"],
                "filtered_losses": filtered["losses"],
                "baseline_win_rate": baseline["win_rate"],
                "filtered_win_rate": filtered["win_rate"],
                "baseline_realized_loss_bps": baseline["realized_loss_bps"],
                "filtered_realized_loss_bps": filtered["realized_loss_bps"],
                "baseline_worst_trade_bps": baseline["worst_trade_bps"],
                "filtered_worst_trade_bps": filtered["worst_trade_bps"],
            }
        )
        torch.save(model.state_dict(), models_dir / f"fold_{int(fold):02d}_robust_lstm_ffn.pt")
        joblib.dump(scaler, models_dir / f"fold_{int(fold):02d}_scaler.joblib")

    fold_results = pd.DataFrame(rows).sort_values("fold")
    fold_results.to_csv(args.out / "robust_lstm_ffn_fold_results.csv", index=False)
    accepted = pd.concat(accepted_rows, ignore_index=True) if accepted_rows else pd.DataFrame()
    accepted.to_csv(args.out / "accepted_trades.csv", index=False)
    comparable = fold_results[fold_results["status"] == "ok"].copy()
    aggregate = {
        "comparable_folds": int(len(comparable)),
        "positive_filtered_folds": int((comparable["filtered_return_bps"] > 0.0).sum()) if len(comparable) else 0,
        "improved_folds": int((comparable["return_delta_bps"] > 0.0).sum()) if len(comparable) else 0,
        "baseline_return_bps_sum": float(comparable["baseline_return_bps"].sum()) if len(comparable) else 0.0,
        "filtered_return_bps_sum": float(comparable["filtered_return_bps"].sum()) if len(comparable) else 0.0,
        "return_delta_bps_sum": float(comparable["return_delta_bps"].sum()) if len(comparable) else 0.0,
        "baseline_fills": int(comparable["baseline_fills"].sum()) if len(comparable) else 0,
        "filtered_fills": int(comparable["filtered_fills"].sum()) if len(comparable) else 0,
        "baseline_losses": int(comparable["baseline_losses"].sum()) if len(comparable) else 0,
        "filtered_losses": int(comparable["filtered_losses"].sum()) if len(comparable) else 0,
        "baseline_realized_loss_bps": float(comparable["baseline_realized_loss_bps"].sum()) if len(comparable) else 0.0,
        "filtered_realized_loss_bps": float(comparable["filtered_realized_loss_bps"].sum()) if len(comparable) else 0.0,
    }
    summary = {
        "strategy": "all4one_robust_lstm_ffn_turn_focus_v1",
        "status": "research_only_deep_acceptance_filter_test",
        "architecture": {
            "kind": "all_symbol_conv_multilayer_lstm_residual_ffn",
            "lookback_bars": args.lookback,
            "lookback_minutes": args.lookback * 5,
            "input_channels": int(x.shape[-1]),
            "symbols": symbols,
            "sequence_features_per_symbol": SEQUENCE_FEATURES,
            "static_features_repeated": STATIC_FEATURES,
            "conv_channels": args.conv_channels,
            "lstm_hidden": args.lstm_hidden,
            "lstm_layers": args.lstm_layers,
            "ffn_width": args.ffn_width,
            "ffn_layers": args.ffn_layers,
            "dropout": args.dropout,
            "epochs": args.epochs,
            "loss_weight_mode": args.loss_weight_mode,
            "loss_tail_alpha": args.loss_tail_alpha,
            "loss_loser_multiplier": args.loss_loser_multiplier,
            "loss_winner_multiplier": args.loss_winner_multiplier,
            "loss_stop_multiplier": args.loss_stop_multiplier,
        },
        "candidate_rows": int(len(meta)),
        "folds": fold_results.to_dict(orient="records"),
        "aggregate": aggregate,
        "artifacts": {
            "sequence_candidate_trades_csv": str(args.out / "sequence_candidate_trades.csv"),
            "accepted_trades_csv": str(args.out / "accepted_trades.csv"),
            "fold_results_csv": str(args.out / "robust_lstm_ffn_fold_results.csv"),
            "models_dir": str(models_dir),
        },
        "note": (
            "Research-only robust FFN+LSTM acceptance filter. It filters frozen paper trades and does not "
            "create broker-native orders."
        ),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"aggregate": aggregate, "summary": str(args.out / "summary.json")}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
