from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
from typing import Any

import joblib
import pandas as pd

from quantbot.research.all4one import (
    All4OneConfig,
    SELL_FEATURE_COLUMNS,
    _add_symbol_features_and_labels,
    _positive_probability,
    _write_validation_plots,
)
from quantbot.research.volume_perturbation import load_compact_candles


PREDICTION_COLUMNS = [
    "timestamp",
    "buy_probability",
    "predicted_symbol",
    "predicted_symbol_probability",
    "predicted_peak_net_bps",
    "predicted_peak_offset_bars",
    "model_score",
    "best_symbol",
    "best_future_peak_net_bps",
]


def _load_summary(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _build_long_features(candle_dir: Path, config: All4OneConfig, *, full_history: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    candles = load_compact_candles(candle_dir, interval="5m")
    end = pd.Timestamp(candles["timestamp"].max()).tz_convert("UTC")
    if full_history:
        start = pd.Timestamp(candles["timestamp"].min()).tz_convert("UTC")
    else:
        start = end - pd.Timedelta(days=30.4375 * config.validation_months)
    warmup = pd.Timedelta(hours=config.dip_lookback_hours + 24)
    candles = candles[(candles["timestamp"] >= start - warmup) & (candles["timestamp"] <= end)].copy()
    frames = [_add_symbol_features_and_labels(frame, config) for _, frame in candles.groupby("symbol")]
    long = pd.concat(frames, ignore_index=True).sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    for column in long.columns:
        if column not in ("timestamp", "symbol"):
            long[column] = long[column].replace([float("inf"), float("-inf")], pd.NA).fillna(0.0)
    return candles, long


def _load_predictions(path: Path, *, full_history: bool, candles: pd.DataFrame, config: All4OneConfig) -> pd.DataFrame:
    predictions = pd.read_csv(path, usecols=lambda column: column in PREDICTION_COLUMNS)
    predictions["timestamp"] = pd.to_datetime(predictions["timestamp"], utc=True)
    if not full_history:
        return predictions
    end = pd.Timestamp(candles["timestamp"].max()).tz_convert("UTC")
    start = pd.Timestamp(candles["timestamp"].min()).tz_convert("UTC")
    validation_start = end - pd.Timedelta(days=30.4375 * config.validation_months)
    # The available model predictions are validation-only. Keep this explicit so the
    # output is honest if a full-history prediction file is not provided.
    if predictions["timestamp"].min() > start + pd.Timedelta(days=30):
        print(
            "warning: prediction file does not cover full 2y history; full-history score "
            f"will cover {predictions['timestamp'].min()} to {predictions['timestamp'].max()}",
            flush=True,
        )
    return predictions[predictions["timestamp"] >= validation_start].copy()


class HistoricalSimulator:
    def __init__(self, long_features: pd.DataFrame, sell_model: Any, config: All4OneConfig) -> None:
        self.lookup = {
            symbol: frame.sort_values("timestamp").reset_index(drop=True)
            for symbol, frame in long_features.groupby("symbol", sort=False)
        }
        self.index_lookup = {
            symbol: {ts: idx for idx, ts in enumerate(frame["timestamp"].tolist())}
            for symbol, frame in self.lookup.items()
        }
        self.sell_model = sell_model
        self.config = config

    def sell_probability(self, row: dict[str, float]) -> float:
        frame = pd.DataFrame([row], columns=SELL_FEATURE_COLUMNS)
        return float(_positive_probability(self.sell_model, frame, 1)[0])

    def run(
        self,
        predictions: pd.DataFrame,
        config: All4OneConfig,
        *,
        min_buy_probability: float,
        min_symbol_probability: float,
        min_predicted_net_bps: float,
    ) -> pd.DataFrame:
        eligible = predictions[
            (predictions["buy_probability"] >= min_buy_probability)
            & (predictions["predicted_symbol_probability"] >= min_symbol_probability)
            & (predictions["predicted_peak_net_bps"] >= min_predicted_net_bps)
            & (predictions["predicted_symbol"] != "NO_TRADE")
        ].copy()
        if eligible.empty:
            return pd.DataFrame()
        eligible = (
            eligible.sort_values(["timestamp", "model_score"], ascending=[True, False])
            .drop_duplicates("timestamp")
            .sort_values("timestamp")
        )
        rows: list[dict[str, Any]] = []
        cash = config.starting_cash_usdt
        next_allowed_ts = pd.Timestamp.min.tz_localize("UTC")
        trades_by_day: dict[pd.Timestamp, int] = {}
        for row in eligible.itertuples(index=False):
            ts = pd.Timestamp(row.timestamp)
            if ts < next_allowed_ts:
                continue
            day = ts.floor("D")
            if trades_by_day.get(day, 0) >= config.max_trades_per_day:
                continue
            symbol = str(row.predicted_symbol)
            frame = self.lookup.get(symbol)
            idx = self.index_lookup.get(symbol, {}).get(ts)
            if frame is None or idx is None or idx + config.peak_window_bars >= len(frame):
                continue
            if float(frame.at[idx, "dist_to_low_4h_bps"]) > config.max_dip_distance_bps:
                continue
            entry_price = float(frame.at[idx, "close"])
            target_net_bps = min(
                max(float(row.predicted_peak_net_bps), min_predicted_net_bps, config.min_exit_net_bps),
                config.max_target_net_bps,
            )
            target_price = entry_price * (1.0 + (target_net_bps + config.roundtrip_fee_bps) / 10000.0)
            stop_price = entry_price * (1.0 - config.stop_loss_bps / 10000.0)
            exit_idx = idx + config.peak_window_bars
            exit_price = float(frame.at[exit_idx, "close"])
            exit_ts = frame.at[exit_idx, "timestamp"]
            net_bps = (exit_price / entry_price - 1.0) * 10000.0 - config.roundtrip_fee_bps
            exit_reason = "timeout_close"
            max_high = entry_price
            for future_idx in range(idx + 1, exit_idx + 1):
                max_high = max(max_high, float(frame.at[future_idx, "high"]))
                if float(frame.at[future_idx, "low"]) <= stop_price:
                    exit_price = stop_price
                    exit_ts = frame.at[future_idx, "timestamp"]
                    net_bps = -config.stop_loss_bps - config.roundtrip_fee_bps
                    exit_reason = "stop_loss"
                    break
                if float(frame.at[future_idx, "high"]) >= target_price:
                    exit_price = target_price
                    exit_ts = frame.at[future_idx, "timestamp"]
                    net_bps = target_net_bps
                    exit_reason = "target_hit"
                    break
                close_price = float(frame.at[future_idx, "close"])
                current_net_bps = (close_price / entry_price - 1.0) * 10000.0 - config.roundtrip_fee_bps
                if current_net_bps < config.min_exit_net_bps:
                    continue
                reached_predicted_peak_time = (future_idx - idx) >= int(row.predicted_peak_offset_bars)
                if reached_predicted_peak_time:
                    exit_price = close_price
                    exit_ts = frame.at[future_idx, "timestamp"]
                    net_bps = current_net_bps
                    exit_reason = "sell_model"
                    break
                sell_row = {
                    "open_net_bps": current_net_bps,
                    "max_net_so_far_bps": (max_high / entry_price - 1.0) * 10000.0 - config.roundtrip_fee_bps,
                    "bars_held": float(future_idx - idx),
                    "remaining_bars": float(exit_idx - future_idx),
                }
                for feature in SELL_FEATURE_COLUMNS:
                    if feature not in sell_row:
                        sell_row[feature] = float(frame.at[future_idx, feature])
                if self.sell_probability(sell_row) < config.min_sell_continue_probability:
                    exit_price = close_price
                    exit_ts = frame.at[future_idx, "timestamp"]
                    net_bps = current_net_bps
                    exit_reason = "sell_model"
                    break
            cash_before = cash
            cash *= 1.0 + net_bps / 10000.0
            rows.append(
                {
                    "entry_timestamp": ts,
                    "exit_timestamp": exit_ts,
                    "symbol": symbol,
                    "entry_price": entry_price,
                    "exit_price": float(exit_price),
                    "buy_probability": float(row.buy_probability),
                    "predicted_symbol_probability": float(row.predicted_symbol_probability),
                    "predicted_peak_net_bps": float(row.predicted_peak_net_bps),
                    "target_net_bps": target_net_bps,
                    "net_bps": net_bps,
                    "return_usdt": cash - cash_before,
                    "cash_before_usdt": cash_before,
                    "cash_after_usdt": cash,
                    "exit_reason": exit_reason,
                    "is_win": net_bps > 0.0,
                }
            )
            next_allowed_ts = pd.Timestamp(exit_ts)
            trades_by_day[day] = trades_by_day.get(day, 0) + 1
        trades = pd.DataFrame(rows)
        if not trades.empty:
            trades["cum_net_bps"] = (trades["cash_after_usdt"] / config.starting_cash_usdt - 1.0) * 10000.0
        return trades


def _metrics(trades: pd.DataFrame, config: All4OneConfig) -> dict[str, Any] | None:
    fills = int(len(trades))
    if fills == 0:
        return None
    final_cash = float(trades["cash_after_usdt"].iloc[-1])
    return_bps = (final_cash / config.starting_cash_usdt - 1.0) * 10000.0
    wins = int(trades["is_win"].sum())
    losses = fills - wins
    loss_bps = float((-trades.loc[trades["net_bps"] < 0, "net_bps"]).sum())
    max_loss_bps = float(trades["net_bps"].min())
    return {
        "fills": fills,
        "wins": wins,
        "losses": losses,
        "win_rate": float(wins / fills),
        "avg_net_bps": float(trades["net_bps"].mean()),
        "return_bps": return_bps,
        "final_cash_usdt": final_cash,
        "loss_bps": loss_bps,
        "max_loss_trade_bps": max_loss_bps,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=Path("labs/results/all4one_5m_indicators/summary.json"))
    parser.add_argument("--predictions", type=Path, default=Path("labs/results/all4one_5m_indicators/validation_predictions.csv"))
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument("--out", type=Path, default=Path("labs/results/all4one_5m_historical_minloss"))
    parser.add_argument("--trials", type=int, default=600)
    parser.add_argument("--seed", type=int, default=20260623)
    parser.add_argument("--full-history", action="store_true")
    args = parser.parse_args()

    summary = _load_summary(args.summary)
    config = All4OneConfig(**summary["config"])
    candles, long_features = _build_long_features(args.candle_dir, config, full_history=args.full_history)
    predictions = _load_predictions(args.predictions, full_history=args.full_history, candles=candles, config=config)
    predictions = predictions[
        (predictions["predicted_symbol"] != "NO_TRADE")
        & (predictions["buy_probability"] >= 0.40)
        & (predictions["predicted_symbol_probability"] >= 0.20)
        & (predictions["predicted_peak_net_bps"] >= 80.0)
    ].copy()
    sell_model = joblib.load(Path(summary["artifacts"]["models"]) / "sell_continue.joblib")
    simulator = HistoricalSimulator(long_features, sell_model, config)
    rng = random.Random(args.seed)
    rows: list[dict[str, Any]] = []
    best: tuple[float, dict[str, Any], pd.DataFrame, All4OneConfig] | None = None

    for trial in range(args.trials):
        candidate = replace(
            config,
            max_dip_distance_bps=float(rng.choice([5, 8, 10, 12, 15, 20, 30])),
            stop_loss_bps=float(rng.choice([90, 120, 150, 180, 220, 260])),
            min_exit_net_bps=float(rng.choice([35, 50, 65, 80, 100, 140])),
            max_target_net_bps=float(rng.choice([180, 220, 260, 320, 400, 520, 700])),
            min_sell_continue_probability=float(rng.choice([0.45, 0.55, 0.65, 0.75, 0.85])),
            max_trades_per_day=int(rng.choice([1, 2, 3, 4])),
        )
        if candidate.max_target_net_bps < candidate.min_exit_net_bps:
            continue
        min_buy = float(rng.choice([0.50, 0.55, 0.60, 0.70, 0.80, 0.90]))
        min_symbol = float(rng.choice([0.30, 0.35, 0.40, 0.45, 0.50, 0.60]))
        min_predicted = float(rng.choice([140, 180, 200, 240, 300, 380]))
        trades = simulator.run(
            predictions,
            candidate,
            min_buy_probability=min_buy,
            min_symbol_probability=min_symbol,
            min_predicted_net_bps=min_predicted,
        )
        metrics = _metrics(trades, candidate)
        if metrics is None:
            continue
        row = {
            "trial": trial,
            **metrics,
            "max_dip_distance_bps": candidate.max_dip_distance_bps,
            "stop_loss_bps": candidate.stop_loss_bps,
            "min_exit_net_bps": candidate.min_exit_net_bps,
            "max_target_net_bps": candidate.max_target_net_bps,
            "min_sell_continue_probability": candidate.min_sell_continue_probability,
            "max_trades_per_day": candidate.max_trades_per_day,
            "min_buy_probability": min_buy,
            "min_symbol_probability": min_symbol,
            "min_predicted_net_bps": min_predicted,
        }
        rows.append(row)
        # Maximize return while explicitly penalizing realized loss and very thin fill counts.
        score = (
            float(metrics["return_bps"])
            - 0.20 * float(metrics["loss_bps"])
            + 250.0 * float(metrics["win_rate"])
            - max(0, 20 - int(metrics["fills"])) * 80.0
        )
        if best is None or score > best[0]:
            best = (score, row, trades.copy(), candidate)
        if trial % 100 == 0 and best is not None:
            print(f"trial={trial} best_score={best[0]:.2f} best_return={best[1]['return_bps']:.2f}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    trials = pd.DataFrame(rows).sort_values(
        ["return_bps", "win_rate", "loss_bps"],
        ascending=[False, False, True],
    )
    trials.to_csv(args.out / "historical_minloss_trials.csv", index=False)
    if best is None:
        raise SystemExit("no trial produced fills")
    _, best_row, best_trades, best_config = best
    best_trades.to_csv(args.out / "validation_trades.csv", index=False)
    _write_validation_plots(candles, best_trades, args.out, best_config)
    equal_hold = summary["paper_trades"]["equal_weight_hold_bps"]
    result = {
        "selection_warning": (
            "Tuned directly on historical data; this is an in-sample optimizer result, "
            "not a forward-proof trading claim."
        ),
        "full_history_requested": args.full_history,
        "prediction_span": {
            "start": predictions["timestamp"].min().isoformat() if not predictions.empty else None,
            "end": predictions["timestamp"].max().isoformat() if not predictions.empty else None,
        },
        "trials": int(len(trials)),
        "best": best_row,
        "paper_account": {
            "starting_cash_usdt": config.starting_cash_usdt,
            "final_cash_usdt": best_row["final_cash_usdt"],
            "net_gain_usdt": best_row["final_cash_usdt"] - config.starting_cash_usdt,
            "return_bps": best_row["return_bps"],
        },
        "paper_trades": {
            "fills": best_row["fills"],
            "wins": best_row["wins"],
            "losses": best_row["losses"],
            "win_rate": best_row["win_rate"],
            "avg_net_bps": best_row["avg_net_bps"],
            "loss_bps": best_row["loss_bps"],
            "max_loss_trade_bps": best_row["max_loss_trade_bps"],
            "equal_weight_hold_bps": equal_hold,
            "return_minus_equal_hold_bps": best_row["return_bps"] - equal_hold,
            "exit_reasons": best_trades["exit_reason"].value_counts().to_dict(),
        },
        "artifacts": {
            "trials_csv": str(args.out / "historical_minloss_trials.csv"),
            "validation_trades_csv": str(args.out / "validation_trades.csv"),
            "validation_close_plot": str(args.out / "validation_close_dots.svg"),
            "validation_random_15d_close_plot": str(args.out / "validation_random_15d_close_dots.svg"),
        },
    }
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
