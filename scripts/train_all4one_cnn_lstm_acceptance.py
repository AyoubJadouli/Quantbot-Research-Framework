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


SEQUENCE_FEATURES = [
    "ret_5m_bps",
    "ret_15m_bps",
    "ret_30m_bps",
    "ret_1h_bps",
    "ret_2h_bps",
    "ret_4h_bps",
    "ret_6h_bps",
    "ret_12h_bps",
    "volatility_1h_bps",
    "volatility_4h_bps",
    "downside_volatility_4h_bps",
    "atr_1h_bps",
    "atr_4h_bps",
    "range_5m_bps",
    "body_5m_bps",
    "close_location_5m",
    "upper_wick_5m_bps",
    "lower_wick_5m_bps",
    "volume_z_1h",
    "volume_z_4h",
    "volume_trend_1h_vs_4h",
    "dist_to_low_4h_bps",
    "dist_to_high_4h_bps",
    "bars_since_low_4h",
    "position_4h",
    "drawdown_from_4h_high_bps",
    "rebound_from_4h_low_bps",
    "rsi_1h",
    "rsi_4h",
    "macd_1h_4h_bps",
    "ema_trend_1h_4h_bps",
    "bollinger_z_4h",
    "vwap_dist_1h_bps",
    "vwap_dist_4h_bps",
    "x_ret_1h_rank",
    "x_ret_4h_rank",
    "x_volume_z_rank",
    "x_position_4h_rank",
    "x_drawdown_rank",
    "x_volatility_rank",
    "x_vwap_dist_rank",
    "x_market_ret_1h_mean_bps",
    "x_market_ret_4h_mean_bps",
    "x_market_breadth_1h",
    "x_market_volatility_4h_median_bps",
]

STATIC_FEATURES = [
    "buy_probability",
    "predicted_symbol_probability",
    "predicted_peak_net_bps",
    "predicted_peak_offset_bars",
    "target_net_bps",
    "model_score",
    "candidate_count",
]

DEFAULT_LOOKBACK_BARS = 9
DEFAULT_LOOKBACK_MINUTES = DEFAULT_LOOKBACK_BARS * 5
DEFAULT_EPOCHS = 45
DEFAULT_CONV_CHANNELS = 48
DEFAULT_LSTM_HIDDEN = 32
DEFAULT_DROPOUT = 0.20
DEFAULT_LEARNING_RATE = 0.0012


class CnnLstmAcceptance(nn.Module):
    def __init__(self, in_channels: int, conv_channels: int, lstm_hidden: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, conv_channels, kernel_size=3, padding=2, dilation=2),
            nn.GELU(),
            nn.BatchNorm1d(conv_channels),
            nn.Dropout(dropout),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=3, padding=4, dilation=4),
            nn.GELU(),
            nn.BatchNorm1d(conv_channels),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            input_size=conv_channels,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(lstm_hidden),
            nn.Linear(lstm_hidden, max(8, lstm_hidden // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(8, lstm_hidden // 2), 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: batch, time, channels
        out = x.transpose(1, 2)
        out = self.conv(out)
        out = out[:, :, : x.shape[1]]
        out = out.transpose(1, 2)
        _, (hidden, _) = self.lstm(out)
        return self.head(hidden[-1]).squeeze(-1)


def _score_trades(trades: pd.DataFrame, *, starting_cash: float = 100.0) -> dict[str, Any]:
    fills = int(len(trades))
    if fills == 0:
        return {
            "fills": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "return_bps": 0.0,
            "final_cash_usdt": starting_cash,
            "avg_net_bps": 0.0,
            "realized_loss_bps": 0.0,
            "worst_trade_bps": 0.0,
        }
    cash = starting_cash
    for net_bps in trades["net_bps"].astype(float):
        cash *= 1.0 + net_bps / 10000.0
    wins = int((trades["net_bps"].astype(float) > 0.0).sum())
    return {
        "fills": fills,
        "wins": wins,
        "losses": fills - wins,
        "win_rate": float(wins / fills),
        "return_bps": float((cash / starting_cash - 1.0) * 10000.0),
        "final_cash_usdt": float(cash),
        "avg_net_bps": float(trades["net_bps"].astype(float).mean()),
        "realized_loss_bps": float((-trades.loc[trades["net_bps"] < 0.0, "net_bps"]).sum()),
        "worst_trade_bps": float(trades["net_bps"].astype(float).min()),
    }


def _symbols_from_predictions(columns: list[str]) -> list[str]:
    symbols = sorted({column.split("__", 1)[0] for column in columns if "__" in column})
    return [symbol for symbol in symbols if f"{symbol}__ret_5m_bps" in columns]


def _prediction_symbols(path: Path) -> list[str]:
    if not path.exists():
        return []
    columns = pd.read_csv(path, nrows=0).columns.tolist()
    return _symbols_from_predictions(columns)


def _load_fold(
    fold_dir: Path,
    fold: int,
    lookback: int,
    symbols: list[str],
) -> tuple[np.ndarray, pd.DataFrame]:
    trades_path = fold_dir / "validation_trades.csv"
    predictions_path = fold_dir / "validation_predictions.csv"
    if not trades_path.exists() or not predictions_path.exists() or trades_path.stat().st_size == 0:
        return np.empty((0, lookback, 1), dtype=np.float32), pd.DataFrame()
    trades = pd.read_csv(trades_path)
    predictions = pd.read_csv(predictions_path)
    if trades.empty or predictions.empty:
        return np.empty((0, lookback, 1), dtype=np.float32), pd.DataFrame()
    trades["entry_timestamp"] = pd.to_datetime(trades["entry_timestamp"], utc=True)
    trades["exit_timestamp"] = pd.to_datetime(trades["exit_timestamp"], utc=True)
    predictions["timestamp"] = pd.to_datetime(predictions["timestamp"], utc=True)
    predictions = predictions.sort_values("timestamp").reset_index(drop=True)
    timestamp_index = {ts: idx for idx, ts in enumerate(predictions["timestamp"].tolist())}
    tensors: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    for trade in trades.itertuples(index=False):
        entry_ts = pd.Timestamp(trade.entry_timestamp)
        end_idx = timestamp_index.get(entry_ts)
        if end_idx is None or end_idx - lookback + 1 < 0:
            continue
        window = predictions.iloc[end_idx - lookback + 1 : end_idx + 1]
        channels: list[np.ndarray] = []
        for symbol in symbols:
            for feature in SEQUENCE_FEATURES:
                column = f"{symbol}__{feature}"
                channels.append(window[column].astype(float).to_numpy() if column in window else np.zeros(lookback))
        current = predictions.iloc[end_idx]
        for feature in STATIC_FEATURES:
            if feature == "target_net_bps":
                value = float(trade.target_net_bps)
            else:
                value = float(current[feature]) if feature in current else 0.0
            channels.append(np.full(lookback, value, dtype=float))
        predicted_symbol = str(trade.symbol)
        for symbol in symbols:
            channels.append(np.full(lookback, 1.0 if symbol == predicted_symbol else 0.0, dtype=float))
        channels.append(np.linspace(-1.0, 0.0, lookback))
        tensors.append(np.stack(channels, axis=1).astype(np.float32))
        rows.append(
            {
                "fold": fold,
                "entry_timestamp": entry_ts.isoformat(),
                "exit_timestamp": pd.Timestamp(trade.exit_timestamp).isoformat(),
                "symbol": predicted_symbol,
                "net_bps": float(trade.net_bps),
                "sl_label": int(float(trade.net_bps) > 0.0),
                "exit_reason": str(trade.exit_reason),
            }
        )
    if not tensors:
        channel_count = len(symbols) * len(SEQUENCE_FEATURES) + len(STATIC_FEATURES) + len(symbols) + 1
        return np.empty((0, lookback, channel_count), dtype=np.float32), pd.DataFrame()
    return np.stack(tensors, axis=0), pd.DataFrame(rows)


def _load_dataset(frozen_dir: Path, lookback: int) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    tensors: list[np.ndarray] = []
    rows: list[pd.DataFrame] = []
    fold_dirs = sorted(path for path in frozen_dir.glob("fold_*") if path.is_dir())
    symbols = sorted(
        {
            symbol
            for fold_dir in fold_dirs
            for symbol in _prediction_symbols(fold_dir / "validation_predictions.csv")
        }
    )
    for fold, fold_dir in enumerate(fold_dirs, start=1):
        x, meta = _load_fold(fold_dir, fold, lookback, symbols)
        if len(meta):
            tensors.append(x)
            rows.append(meta)
    if not tensors:
        return np.empty((0, lookback, 1), dtype=np.float32), pd.DataFrame(), symbols
    return np.concatenate(tensors, axis=0), pd.concat(rows, ignore_index=True), symbols


def _standardize(train_x: np.ndarray, test_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    mean = train_x.reshape(-1, train_x.shape[-1]).mean(axis=0)
    std = train_x.reshape(-1, train_x.shape[-1]).std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return (
        ((train_x - mean) / std).astype(np.float32),
        ((test_x - mean) / std).astype(np.float32),
        {"mean": mean.tolist(), "std": std.tolist()},
    )


def _train_model(
    train_x: np.ndarray,
    train_y: np.ndarray,
    *,
    conv_channels: int,
    lstm_hidden: int,
    dropout: float,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> CnnLstmAcceptance:
    torch.manual_seed(seed)
    model = CnnLstmAcceptance(train_x.shape[-1], conv_channels=conv_channels, lstm_hidden=lstm_hidden, dropout=dropout)
    positives = max(1.0, float(train_y.sum()))
    negatives = max(1.0, float(len(train_y) - train_y.sum()))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negatives / positives], dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-3)
    dataset = TensorDataset(torch.tensor(train_x, dtype=torch.float32), torch.tensor(train_y, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(epochs):
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
    return model


def _predict(model: nn.Module, x: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(x, dtype=torch.float32))).cpu().numpy()


def _select_threshold(train_meta: pd.DataFrame, probabilities: np.ndarray, min_fills: int) -> dict[str, float]:
    scored = train_meta.copy()
    scored["hybrid_probability"] = probabilities
    best: dict[str, float] | None = None
    for threshold in np.arange(0.35, 0.91, 0.05):
        accepted = scored[scored["hybrid_probability"] >= threshold].copy()
        metrics = _score_trades(accepted)
        score = (
            float(metrics["return_bps"])
            - 0.20 * float(metrics["realized_loss_bps"])
            + 180.0 * float(metrics["win_rate"])
            - max(0, min_fills - int(metrics["fills"])) * 70.0
        )
        row = {"threshold": float(threshold), "score": float(score)}
        if best is None or row["score"] > best["score"]:
            best = row
    return best or {"threshold": 1.0, "score": -float("inf")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--frozen-dir",
        type=Path,
        default=Path("labs/results/all4one_walkforward_sl_supervisor/frozen_turn_focus"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_turn_focus_l09"),
    )
    parser.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK_BARS)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--conv-channels", type=int, default=DEFAULT_CONV_CHANNELS)
    parser.add_argument("--lstm-hidden", type=int, default=DEFAULT_LSTM_HIDDEN)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--min-fills", type=int, default=20)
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
        model = _train_model(
            train_x,
            train_y,
            conv_channels=args.conv_channels,
            lstm_hidden=args.lstm_hidden,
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
        test_scored["hybrid_probability"] = test_probability
        test_scored["hybrid_threshold"] = threshold["threshold"]
        accepted = test_scored[test_scored["hybrid_probability"] >= threshold["threshold"]].copy()
        accepted_rows.append(accepted)
        filtered = _score_trades(accepted)
        rows.append(
            {
                "fold": int(fold),
                "status": "ok",
                "threshold": threshold["threshold"],
                "train_rows": int(len(train_meta)),
                "test_rows": int(len(test_meta)),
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
        torch.save(model.state_dict(), models_dir / f"fold_{int(fold):02d}_cnn_lstm.pt")
        joblib.dump(scaler, models_dir / f"fold_{int(fold):02d}_scaler.joblib")

    fold_results = pd.DataFrame(rows).sort_values("fold")
    fold_results.to_csv(args.out / "cnn_lstm_fold_results.csv", index=False)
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
        "strategy": "all4one_cnn_lstm_turn_focus_v1",
        "status": "research_only_deep_cross_win_filter_test",
        "architecture": {
            "kind": "all_symbol_1dcnn_lstm",
            "lookback_bars": args.lookback,
            "lookback_minutes": args.lookback * 5,
            "input_channels": int(x.shape[-1]),
            "symbols": symbols,
            "sequence_features_per_symbol": SEQUENCE_FEATURES,
            "static_features_repeated": STATIC_FEATURES,
            "conv_channels": args.conv_channels,
            "lstm_hidden": args.lstm_hidden,
            "dropout": args.dropout,
            "epochs": args.epochs,
            "turn_focus": {
                "buy_bars_since_4h_low": [0, 1],
                "sell_label_bars_before_future_peak": 1,
            },
        },
        "candidate_rows": int(len(meta)),
        "folds": fold_results.to_dict(orient="records"),
        "aggregate": aggregate,
        "artifacts": {
            "sequence_candidate_trades_csv": str(args.out / "sequence_candidate_trades.csv"),
            "accepted_trades_csv": str(args.out / "accepted_trades.csv"),
            "fold_results_csv": str(args.out / "cnn_lstm_fold_results.csv"),
            "models_dir": str(models_dir),
        },
        "note": (
            "Research-only all-symbol CNN+LSTM cross-win filter. It uses turn-focused fold artifacts "
            "and does not create broker-native orders."
        ),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"aggregate": aggregate, "summary": str(args.out / "summary.json")}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
