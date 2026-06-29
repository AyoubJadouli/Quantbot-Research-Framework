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
from sklearn.metrics import average_precision_score, roc_auc_score

from quantbot.research.all4one import All4OneConfig, build_all4one_dataset
from quantbot.research.volume_perturbation import load_compact_candles


class MeshDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, features: np.ndarray, targets: np.ndarray, indices: np.ndarray, lookback: int) -> None:
        self.features = features
        self.targets = targets
        self.indices = indices
        self.lookback = lookback

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        end = int(self.indices[item])
        start = end - self.lookback + 1
        return (
            torch.tensor(self.features[start : end + 1], dtype=torch.float32),
            torch.tensor(self.targets[end], dtype=torch.float32),
        )


class MeshLstm(nn.Module):
    def __init__(self, input_size: int, output_size: int, *, hidden_size: int, ffn_width: int, dropout: float) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_size)
        self.projection = nn.Sequential(nn.Linear(input_size, ffn_width), nn.GELU(), nn.Dropout(dropout))
        self.lstm = nn.LSTM(input_size=ffn_width, hidden_size=hidden_size, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Linear(hidden_size * 2, ffn_width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_width, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.projection(self.input_norm(x))
        out, (hidden, _) = self.lstm(projected)
        return self.head(torch.cat([hidden[-1], out.mean(dim=1)], dim=1))


def _standardize(train_x: np.ndarray, all_x: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return ((all_x - mean) / std).astype(np.float32), {"mean": mean.tolist(), "std": std.tolist()}


def _train_model(
    model: MeshLstm,
    dataset: MeshDataset,
    train_indices: np.ndarray,
    targets: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    positive_multiplier: float,
) -> None:
    y = targets[train_indices]
    positives = np.maximum(y.sum(axis=0), 1.0)
    negatives = np.maximum(len(train_indices) - y.sum(axis=0), 1.0)
    pos_weight = torch.tensor((negatives / positives) * positive_multiplier, dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=2e-3)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(epochs):
        for x, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()


def _predict(model: MeshLstm, dataset: MeshDataset, batch_size: int) -> np.ndarray:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    parts: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for x, _ in loader:
            parts.append(torch.sigmoid(model(x)).cpu().numpy())
    return np.concatenate(parts)


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def _safe_ap(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return float(average_precision_score(y, p))


def _build_pair_targets(dataset: pd.DataFrame, long: pd.DataFrame, symbols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    target = (
        long.pivot_table(index="timestamp", columns="symbol", values="entry_success", aggfunc="max")
        .reindex(dataset["timestamp"])
        .reindex(columns=symbols)
        .fillna(False)
        .astype(float)
    )
    peak = (
        long.pivot_table(index="timestamp", columns="symbol", values="future_peak_net_bps", aggfunc="max")
        .reindex(dataset["timestamp"])
        .reindex(columns=symbols)
        .fillna(0.0)
        .astype(float)
    )
    return target.to_numpy(np.float32), peak.to_numpy(np.float32)


def _valid_sequence_indices(mask: np.ndarray, lookback: int) -> np.ndarray:
    positions = np.flatnonzero(mask)
    return positions[positions >= lookback - 1]


def _simulate(
    predictions: pd.DataFrame,
    candles: pd.DataFrame,
    dynamic_stop: pd.DataFrame | None,
    config: All4OneConfig,
    *,
    threshold: float,
    dynamic_stop_mode: str,
    max_dynamic_stop_probability: float,
    min_dynamic_stop_bps: float,
    max_trades_per_day: int,
    no_move_exit_bars: int,
    no_move_min_net_bps: float,
) -> pd.DataFrame:
    if dynamic_stop is not None:
        stop = dynamic_stop.copy()
        stop["timestamp"] = pd.to_datetime(stop["timestamp"], utc=True)
        predictions = predictions.merge(
            stop[
                [
                    "timestamp",
                    "symbol",
                    "stop_260_probability",
                    "recommended_stop_loss_bps",
                    "predicted_trough_gross_bps",
                ]
            ],
            on=["timestamp", "symbol"],
            how="left",
        )
    lookup = {symbol: frame.sort_values("timestamp").reset_index(drop=True) for symbol, frame in candles.groupby("symbol")}
    index_lookup = {symbol: {pd.Timestamp(ts): i for i, ts in enumerate(frame["timestamp"])} for symbol, frame in lookup.items()}
    accepted = predictions[predictions["megamesh_probability"] >= threshold].sort_values("timestamp")
    cash = config.starting_cash_usdt
    next_allowed_ts = pd.Timestamp.min.tz_localize("UTC")
    rows: list[dict[str, Any]] = []
    trades_by_day: dict[pd.Timestamp, int] = {}
    for row in accepted.itertuples(index=False):
        ts = pd.Timestamp(row.timestamp)
        if ts < next_allowed_ts:
            continue
        day = ts.floor("D")
        if trades_by_day.get(day, 0) >= max_trades_per_day:
            continue
        symbol = str(row.symbol)
        if dynamic_stop_mode == "skip" and float(getattr(row, "stop_260_probability", 0.0) or 0.0) >= max_dynamic_stop_probability:
            continue
        frame = lookup.get(symbol)
        idx = index_lookup.get(symbol, {}).get(ts)
        if frame is None or idx is None or idx + config.peak_window_bars >= len(frame):
            continue
        entry = float(frame.at[idx, "close"])
        stop_bps = config.stop_loss_bps
        recommended = float(getattr(row, "recommended_stop_loss_bps", np.nan))
        if dynamic_stop_mode == "tighten" and not np.isnan(recommended):
            stop_bps = min(stop_bps, max(min_dynamic_stop_bps, recommended))
        target_net_bps = config.min_exit_net_bps
        target = entry * (1.0 + (target_net_bps + config.roundtrip_fee_bps) / 10000.0)
        stop_price = entry * (1.0 - stop_bps / 10000.0)
        exit_idx = idx + config.peak_window_bars
        exit_price = float(frame.at[exit_idx, "close"])
        exit_ts = frame.at[exit_idx, "timestamp"]
        reason = "timeout_close"
        net_bps = (exit_price / entry - 1.0) * 10000.0 - config.roundtrip_fee_bps
        for future_idx in range(idx + 1, exit_idx + 1):
            current_close = float(frame.at[future_idx, "close"])
            current_net_bps = (current_close / entry - 1.0) * 10000.0 - config.roundtrip_fee_bps
            if float(frame.at[future_idx, "low"]) <= stop_price:
                exit_price = stop_price
                exit_ts = frame.at[future_idx, "timestamp"]
                net_bps = -stop_bps - config.roundtrip_fee_bps
                reason = "stop_loss"
                break
            if float(frame.at[future_idx, "high"]) >= target:
                exit_price = target
                exit_ts = frame.at[future_idx, "timestamp"]
                net_bps = target_net_bps
                reason = "target_hit"
                break
            if no_move_exit_bars > 0 and (future_idx - idx) >= no_move_exit_bars and current_net_bps < no_move_min_net_bps:
                exit_price = current_close
                exit_ts = frame.at[future_idx, "timestamp"]
                net_bps = current_net_bps
                reason = "no_move_exit"
                break
        before = cash
        cash *= 1.0 + net_bps / 10000.0
        rows.append(
            {
                "entry_timestamp": ts,
                "exit_timestamp": exit_ts,
                "symbol": symbol,
                "megamesh_probability": float(row.megamesh_probability),
                "all_pair_probability": float(row.all_pair_probability),
                "pair_probability": float(row.pair_probability),
                "stop_260_probability": float(getattr(row, "stop_260_probability", np.nan)),
                "dynamic_stop_loss_bps": float(stop_bps),
                "net_bps": float(net_bps),
                "cash_before_usdt": float(before),
                "cash_after_usdt": float(cash),
                "return_usdt": float(cash - before),
                "exit_reason": reason,
                "is_win": bool(net_bps > 0.0),
            }
        )
        next_allowed_ts = pd.Timestamp(exit_ts)
        trades_by_day[day] = trades_by_day.get(day, 0) + 1
    trades = pd.DataFrame(rows)
    if not trades.empty:
        trades["cum_net_bps"] = ((trades["cash_after_usdt"] / config.starting_cash_usdt) - 1.0) * 10000.0
    return trades


def _summary(trades: pd.DataFrame, config: All4OneConfig) -> dict[str, Any]:
    if trades.empty:
        return {"fills": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "return_bps": 0.0, "realized_loss_bps": 0.0, "stop_loss_count": 0}
    wins = int((trades["net_bps"] > 0.0).sum())
    final_cash = float(trades["cash_after_usdt"].iloc[-1])
    return {
        "fills": int(len(trades)),
        "wins": wins,
        "losses": int(len(trades) - wins),
        "win_rate": float(wins / len(trades)),
        "return_bps": float((final_cash / config.starting_cash_usdt - 1.0) * 10000.0),
        "realized_loss_bps": float(-trades.loc[trades["net_bps"] < 0.0, "net_bps"].sum()),
        "stop_loss_count": int((trades["exit_reason"] == "stop_loss").sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Megamesh 50-minute cross-pair min / pair max DL strategy.")
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument("--dynamic-stop-predictions", type=Path, default=Path("labs/results/all4one_dynamic_stop_lstm_train21m_last3m_fast_v1_20260625/validation_dynamic_stop_predictions.csv"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/megamesh_train21m_last3m_v1_20260625"))
    parser.add_argument("--train-months", type=float, default=21.0)
    parser.add_argument("--validation-months", type=float, default=3.0)
    parser.add_argument("--window-bars", type=int, default=10)
    parser.add_argument("--hidden-size", type=int, default=48)
    parser.add_argument("--ffn-width", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.0008)
    parser.add_argument("--positive-multiplier", type=float, default=2.0)
    parser.add_argument("--min-future-net-bps", type=float, default=40.0)
    parser.add_argument("--stop-loss-bps", type=float, default=260.0)
    parser.add_argument("--target-net-bps", type=float, default=100.0)
    parser.add_argument("--thresholds", default="0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95")
    parser.add_argument("--max-trades-per-day", type=int, default=8)
    parser.add_argument("--no-move-exit-bars", type=int, default=0)
    parser.add_argument("--no-move-min-net-bps", type=float, default=0.0)
    parser.add_argument("--dynamic-stop-mode", choices=("off", "tighten", "skip"), default="skip")
    parser.add_argument("--max-dynamic-stop-probability", type=float, default=0.70)
    parser.add_argument("--min-dynamic-stop-bps", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=20260625)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    config = replace(
        All4OneConfig(),
        train_months=args.train_months,
        validation_months=args.validation_months,
        calibration_months=0.0,
        dip_lookback_hours=args.window_bars * 5 / 60,
        peak_window_hours=args.window_bars * 5 / 60,
        max_dip_distance_bps=25.0,
        min_buy_after_trough_bars=0,
        max_buy_after_trough_bars=args.window_bars,
        min_future_net_bps=args.min_future_net_bps,
        max_success_drawdown_bps=args.stop_loss_bps,
        stop_loss_bps=args.stop_loss_bps,
        min_exit_net_bps=args.target_net_bps,
        max_target_net_bps=args.target_net_bps,
    )
    candles = load_compact_candles(args.candle_dir, interval="5m")
    symbols = sorted(candles["symbol"].unique().tolist())
    end = pd.Timestamp(candles["timestamp"].max()).tz_convert("UTC")
    validation_start = end - pd.Timedelta(days=30.4375 * args.validation_months)
    train_start = validation_start - pd.Timedelta(days=30.4375 * args.train_months)
    warmup = pd.Timedelta(hours=24)
    candles = candles[(candles["timestamp"] >= train_start - warmup) & (candles["timestamp"] <= end)].copy()
    dataset, long, feature_columns = build_all4one_dataset(candles, config, symbols=symbols)
    dataset = dataset.sort_values("timestamp").reset_index(drop=True)
    targets, peaks = _build_pair_targets(dataset, long, symbols)
    feature_matrix = dataset[feature_columns].astype(np.float32).to_numpy()
    train_mask = ((dataset["timestamp"] >= train_start) & (dataset["timestamp"] < validation_start) & (dataset["candidate_count"] > 0)).to_numpy()
    validation_mask = ((dataset["timestamp"] >= validation_start) & (dataset["timestamp"] <= end) & (dataset["candidate_count"] > 0)).to_numpy()
    train_indices = _valid_sequence_indices(train_mask, args.window_bars)
    validation_indices = _valid_sequence_indices(validation_mask, args.window_bars)
    standardized, scaler = _standardize(feature_matrix[train_indices], feature_matrix)

    all_train_dataset = MeshDataset(standardized, targets, train_indices, args.window_bars)
    validation_dataset = MeshDataset(standardized, targets, validation_indices, args.window_bars)
    all_model = MeshLstm(standardized.shape[1], len(symbols), hidden_size=args.hidden_size, ffn_width=args.ffn_width, dropout=0.20)
    _train_model(
        all_model,
        all_train_dataset,
        train_indices,
        targets,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        positive_multiplier=args.positive_multiplier,
    )
    all_prob = _predict(all_model, validation_dataset, args.batch_size)

    pair_prob = np.zeros_like(all_prob)
    pair_metrics: list[dict[str, Any]] = []
    pair_models: dict[str, MeshLstm] = {}
    for idx, symbol in enumerate(symbols):
        single_targets = targets[:, [idx]]
        model = MeshLstm(standardized.shape[1], 1, hidden_size=args.hidden_size, ffn_width=args.ffn_width, dropout=0.20)
        _train_model(
            model,
            MeshDataset(standardized, single_targets, train_indices, args.window_bars),
            train_indices,
            single_targets,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            positive_multiplier=args.positive_multiplier,
        )
        pair_prob[:, idx] = _predict(model, MeshDataset(standardized, single_targets, validation_indices, args.window_bars), args.batch_size)[:, 0]
        y = targets[validation_indices, idx].astype(int)
        pair_metrics.append({"symbol": symbol, "auc": _safe_auc(y, pair_prob[:, idx]), "ap": _safe_ap(y, pair_prob[:, idx]), "positive_rate": float(y.mean())})
        pair_models[symbol] = model

    rows: list[dict[str, Any]] = []
    timestamps = dataset.iloc[validation_indices]["timestamp"].tolist()
    for row_idx, ts in enumerate(timestamps):
        for sym_idx, symbol in enumerate(symbols):
            blended = 0.5 * float(all_prob[row_idx, sym_idx]) + 0.5 * float(pair_prob[row_idx, sym_idx])
            rows.append(
                {
                    "timestamp": ts,
                    "symbol": symbol,
                    "all_pair_probability": float(all_prob[row_idx, sym_idx]),
                    "pair_probability": float(pair_prob[row_idx, sym_idx]),
                    "megamesh_probability": blended,
                    "actual_success": int(targets[validation_indices[row_idx], sym_idx]),
                    "actual_future_peak_net_bps": float(peaks[validation_indices[row_idx], sym_idx]),
                }
            )
    predictions = pd.DataFrame(rows)
    predictions["timestamp"] = pd.to_datetime(predictions["timestamp"], utc=True)
    best_by_time = predictions.sort_values(["timestamp", "megamesh_probability"], ascending=[True, False]).groupby("timestamp").head(1).reset_index(drop=True)
    dynamic_stop = pd.read_csv(args.dynamic_stop_predictions) if args.dynamic_stop_predictions.exists() else None
    frontier_rows: list[dict[str, Any]] = []
    trades_by_threshold: dict[str, str] = {}
    args.out.mkdir(parents=True, exist_ok=True)
    for threshold in [float(value) for value in args.thresholds.split(",") if value.strip()]:
        trades = _simulate(
            best_by_time,
            candles,
            dynamic_stop,
            config,
            threshold=threshold,
            dynamic_stop_mode=args.dynamic_stop_mode,
            max_dynamic_stop_probability=args.max_dynamic_stop_probability,
            min_dynamic_stop_bps=args.min_dynamic_stop_bps,
            max_trades_per_day=args.max_trades_per_day,
            no_move_exit_bars=args.no_move_exit_bars,
            no_move_min_net_bps=args.no_move_min_net_bps,
        )
        name = f"threshold_{threshold:.2f}"
        path = args.out / f"{name}_trades.csv"
        trades.to_csv(path, index=False)
        trades_by_threshold[name] = str(path)
        row = {"threshold": threshold, **_summary(trades, config)}
        frontier_rows.append(row)
    frontier = pd.DataFrame(frontier_rows)
    best = frontier[frontier["fills"] >= 10].sort_values("return_bps", ascending=False).head(1)
    best_profile = best.iloc[0].to_dict() if not best.empty else frontier.sort_values("return_bps", ascending=False).iloc[0].to_dict()

    model_dir = args.out / "models"
    model_dir.mkdir(exist_ok=True)
    torch.save(all_model.state_dict(), model_dir / "megamesh_all_pair.pt")
    for symbol, model in pair_models.items():
        torch.save(model.state_dict(), model_dir / f"megamesh_{symbol}.pt")
    joblib.dump(scaler, model_dir / "scaler.joblib")
    predictions_path = args.out / "validation_megamesh_predictions.csv"
    frontier_path = args.out / "megamesh_threshold_frontier.csv"
    predictions.to_csv(predictions_path, index=False)
    frontier.to_csv(frontier_path, index=False)
    summary = {
        "strategy": "megamesh",
        "status": "research_only_megamesh_50m_cross_min_pair_max",
        "config": asdict(config),
        "split": {
            "train_start": train_start.isoformat(),
            "validation_start": validation_start.isoformat(),
            "validation_end": end.isoformat(),
            "train_rows": int(len(train_indices)),
            "validation_rows": int(len(validation_indices)),
        },
        "symbols": symbols,
        "pair_metrics": pair_metrics,
        "best_profile": best_profile,
        "artifacts": {
            "predictions_csv": str(predictions_path),
            "frontier_csv": str(frontier_path),
            "trade_csvs": trades_by_threshold,
            "models_dir": str(model_dir),
        },
        "note": "Megamesh is research/paper only. It emits CSV/JSON artifacts and no broker-native orders.",
    }
    summary_path = args.out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"best_profile": best_profile, "summary": str(summary_path)}, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
