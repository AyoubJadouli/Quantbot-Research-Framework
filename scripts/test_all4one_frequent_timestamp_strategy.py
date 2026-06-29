from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SYMBOLS = ["BNBUSDT", "BTCUSDT", "ETHUSDT", "MEGAUSDT", "REUSDT", "SOLUSDT", "TAOUSDT", "WLDUSDT", "XRPUSDT", "ZECUSDT"]


@dataclass(frozen=True)
class Profile:
    name: str
    target_net_bps: float
    stop_net_bps: float
    timeout_bars: int
    cooldown_bars: int
    score_threshold: float
    max_bars_since_low: int
    min_volume_z: float
    score_kind: str


@dataclass(frozen=True)
class CandleArrays:
    timestamp: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray


def _trade_net_bps(trades: pd.DataFrame | list[dict[str, Any]]) -> np.ndarray:
    if isinstance(trades, pd.DataFrame):
        if trades.empty:
            return np.array([], dtype=float)
        return trades["net_bps"].to_numpy(dtype=float)
    if not trades:
        return np.array([], dtype=float)
    return np.array([float(trade["net_bps"]) for trade in trades], dtype=float)


def _score_trades(trades: pd.DataFrame | list[dict[str, Any]], *, starting_cash: float = 100.0) -> dict[str, Any]:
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
    net_values = _trade_net_bps(trades)
    cash = starting_cash
    for net_bps in net_values:
        cash *= 1.0 + net_bps / 10000.0
    wins = int((net_values > 0.0).sum())
    return {
        "fills": fills,
        "wins": wins,
        "losses": fills - wins,
        "win_rate": float(wins / fills),
        "return_bps": float((cash / starting_cash - 1.0) * 10000.0),
        "final_cash_usdt": float(cash),
        "avg_net_bps": float(net_values.mean()),
        "realized_loss_bps": float((-net_values[net_values < 0.0]).sum()),
        "worst_trade_bps": float(net_values.min()),
    }


def _symbols_from_predictions(columns: list[str]) -> list[str]:
    return [symbol for symbol in SYMBOLS if f"{symbol}__ret_5m_bps" in columns]


def _load_candles(candle_dir: Path, symbols: list[str]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        frame = pd.read_csv(candle_dir / f"{symbol}_5m.csv.gz")
        frame["timestamp"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True)
        out[symbol] = frame[["timestamp", "open", "high", "low", "close", "volume"]].sort_values("timestamp").reset_index(drop=True)
    return out


def _build_candle_indices(candles_by_symbol: dict[str, pd.DataFrame]) -> dict[str, dict[pd.Timestamp, int]]:
    return {
        symbol: {ts: idx for idx, ts in enumerate(candles["timestamp"].tolist())}
        for symbol, candles in candles_by_symbol.items()
    }


def _build_candle_arrays(candles_by_symbol: dict[str, pd.DataFrame]) -> dict[str, CandleArrays]:
    return {
        symbol: CandleArrays(
            timestamp=candles["timestamp"].to_numpy(),
            high=candles["high"].to_numpy(dtype=float),
            low=candles["low"].to_numpy(dtype=float),
            close=candles["close"].to_numpy(dtype=float),
        )
        for symbol, candles in candles_by_symbol.items()
    }


def _value(row: pd.Series, symbol: str, feature: str, default: float = 0.0) -> float:
    column = f"{symbol}__{feature}"
    if column not in row:
        return default
    value = row[column]
    if pd.isna(value) or np.isinf(value):
        return default
    return float(value)


def _candidate_score(row: pd.Series, symbol: str, kind: str) -> float:
    position = _value(row, symbol, "position_4h", 0.5)
    bars_since_low = _value(row, symbol, "bars_since_low_4h", 99.0)
    volume_z = _value(row, symbol, "volume_z_1h", 0.0)
    volume_rank = _value(row, symbol, "x_volume_z_rank", 0.5)
    drawdown_rank = _value(row, symbol, "x_drawdown_rank", 0.5)
    ret_5m = _value(row, symbol, "ret_5m_bps", 0.0)
    ret_15m = _value(row, symbol, "ret_15m_bps", 0.0)
    ret_1h = _value(row, symbol, "ret_1h_bps", 0.0)
    ret_4h_rank = _value(row, symbol, "x_ret_4h_rank", 0.5)
    lower_wick = _value(row, symbol, "lower_wick_5m_bps", 0.0)
    rsi_1h = _value(row, symbol, "rsi_1h", 50.0)
    vwap_dist = _value(row, symbol, "vwap_dist_1h_bps", 0.0)
    volatility_rank = _value(row, symbol, "x_volatility_rank", 0.5)
    rebound = _value(row, symbol, "rebound_from_4h_low_bps", 0.0)
    close_location = _value(row, symbol, "close_location_5m", 0.5)
    low_recency = max(0.0, 1.0 - bars_since_low / 48.0)
    dip = 1.0 - position
    if kind == "dip_rebound":
        return (
            2.0 * dip
            + 0.7 * low_recency
            + 0.35 * volume_rank
            + 0.25 * drawdown_rank
            + 0.20 * np.tanh(ret_5m / 40.0)
            + 0.18 * np.tanh(rebound / 120.0)
            + 0.12 * np.tanh(lower_wick / 30.0)
            - 0.15 * abs(vwap_dist) / 120.0
        )
    if kind == "oversold_snap":
        return (
            1.8 * dip
            + 0.9 * max(0.0, (45.0 - rsi_1h) / 45.0)
            + 0.45 * low_recency
            + 0.25 * np.tanh(lower_wick / 30.0)
            + 0.20 * np.tanh(ret_15m / 50.0)
        )
    if kind == "volume_momentum":
        return (
            0.8 * dip
            + 0.55 * volume_rank
            + 0.35 * volatility_rank
            + 0.35 * ret_4h_rank
            + 0.25 * np.tanh(ret_1h / 100.0)
            + 0.20 * np.tanh(ret_5m / 50.0)
        )
    if kind == "fast_reversion":
        return (
            1.2 * dip
            + 0.5 * low_recency
            + 0.35 * max(0.0, -ret_15m / 120.0)
            + 0.30 * np.tanh(ret_5m / 40.0)
            + 0.20 * (1.0 - close_location)
            + 0.15 * volume_rank
        )
    raise ValueError(f"unknown score kind: {kind}")


def _feature_frame(predictions: pd.DataFrame, symbol: str, feature: str, default: float = 0.0) -> pd.Series:
    column = f"{symbol}__{feature}"
    if column not in predictions.columns:
        return pd.Series(default, index=predictions.index, dtype="float64")
    values = pd.to_numeric(predictions[column], errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan).fillna(default)


def _candidate_scores(predictions: pd.DataFrame, symbol: str, kind: str) -> pd.Series:
    position = _feature_frame(predictions, symbol, "position_4h", 0.5)
    bars_since_low = _feature_frame(predictions, symbol, "bars_since_low_4h", 99.0)
    volume_rank = _feature_frame(predictions, symbol, "x_volume_z_rank", 0.5)
    drawdown_rank = _feature_frame(predictions, symbol, "x_drawdown_rank", 0.5)
    ret_5m = _feature_frame(predictions, symbol, "ret_5m_bps", 0.0)
    ret_15m = _feature_frame(predictions, symbol, "ret_15m_bps", 0.0)
    ret_1h = _feature_frame(predictions, symbol, "ret_1h_bps", 0.0)
    ret_4h_rank = _feature_frame(predictions, symbol, "x_ret_4h_rank", 0.5)
    lower_wick = _feature_frame(predictions, symbol, "lower_wick_5m_bps", 0.0)
    rsi_1h = _feature_frame(predictions, symbol, "rsi_1h", 50.0)
    vwap_dist = _feature_frame(predictions, symbol, "vwap_dist_1h_bps", 0.0)
    volatility_rank = _feature_frame(predictions, symbol, "x_volatility_rank", 0.5)
    rebound = _feature_frame(predictions, symbol, "rebound_from_4h_low_bps", 0.0)
    close_location = _feature_frame(predictions, symbol, "close_location_5m", 0.5)
    low_recency = (1.0 - bars_since_low / 48.0).clip(lower=0.0)
    dip = 1.0 - position
    if kind == "dip_rebound":
        return (
            2.0 * dip
            + 0.7 * low_recency
            + 0.35 * volume_rank
            + 0.25 * drawdown_rank
            + 0.20 * np.tanh(ret_5m / 40.0)
            + 0.18 * np.tanh(rebound / 120.0)
            + 0.12 * np.tanh(lower_wick / 30.0)
            - 0.15 * vwap_dist.abs() / 120.0
        )
    if kind == "oversold_snap":
        return (
            1.8 * dip
            + 0.9 * ((45.0 - rsi_1h) / 45.0).clip(lower=0.0)
            + 0.45 * low_recency
            + 0.25 * np.tanh(lower_wick / 30.0)
            + 0.20 * np.tanh(ret_15m / 50.0)
        )
    if kind == "volume_momentum":
        return (
            0.8 * dip
            + 0.55 * volume_rank
            + 0.35 * volatility_rank
            + 0.35 * ret_4h_rank
            + 0.25 * np.tanh(ret_1h / 100.0)
            + 0.20 * np.tanh(ret_5m / 50.0)
        )
    if kind == "fast_reversion":
        return (
            1.2 * dip
            + 0.5 * low_recency
            + 0.35 * (-ret_15m / 120.0).clip(lower=0.0)
            + 0.30 * np.tanh(ret_5m / 40.0)
            + 0.20 * (1.0 - close_location)
            + 0.15 * volume_rank
        )
    raise ValueError(f"unknown score kind: {kind}")


def _build_best_candidates(predictions: pd.DataFrame, symbols: list[str], profile: Profile) -> pd.DataFrame:
    best_score = pd.Series(-np.inf, index=predictions.index, dtype="float64")
    best_symbol = pd.Series("", index=predictions.index, dtype="object")
    for symbol in symbols:
        eligible = (
            (_feature_frame(predictions, symbol, "bars_since_low_4h", 999.0) <= profile.max_bars_since_low)
            & (_feature_frame(predictions, symbol, "volume_z_1h", 0.0) >= profile.min_volume_z)
        )
        score = _candidate_scores(predictions, symbol, profile.score_kind)
        score = score.where(eligible & (score >= profile.score_threshold), -np.inf)
        better = score > best_score
        best_score = best_score.where(~better, score)
        best_symbol = best_symbol.where(~better, symbol)
    selected = best_score.replace(-np.inf, np.nan).notna()
    if not selected.any():
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "timestamp": predictions.loc[selected, "timestamp"].to_numpy(),
            "symbol": best_symbol.loc[selected].to_numpy(),
            "score": best_score.loc[selected].to_numpy(dtype=float),
        }
    )


def _exit_trade(
    candles: CandleArrays,
    *,
    entry_idx: int,
    target_net_bps: float,
    stop_net_bps: float,
    timeout_bars: int,
    fee_bps: float,
) -> tuple[int, float, str]:
    entry_price = float(candles.close[entry_idx])
    target_gross_bps = target_net_bps + fee_bps
    stop_gross_bps = -stop_net_bps + fee_bps
    last_idx = min(entry_idx + timeout_bars, len(candles.close) - 1)
    for idx in range(entry_idx + 1, last_idx + 1):
        high_bps = (float(candles.high[idx]) / entry_price - 1.0) * 10000.0
        low_bps = (float(candles.low[idx]) / entry_price - 1.0) * 10000.0
        if low_bps <= stop_gross_bps:
            return idx, -stop_net_bps, "stop_hit"
        if high_bps >= target_gross_bps:
            return idx, target_net_bps, "target_hit"
    close_bps = (float(candles.close[last_idx]) / entry_price - 1.0) * 10000.0
    return last_idx, close_bps - fee_bps, "timeout_close"


def _simulate_fold(
    *,
    fold: int,
    predictions: pd.DataFrame,
    candle_arrays: dict[str, CandleArrays],
    candle_indices: dict[str, dict[pd.Timestamp, int]],
    symbols: list[str],
    profile: Profile,
    fee_bps: float,
) -> list[dict[str, Any]]:
    candidates = _build_best_candidates(predictions, symbols, profile)
    if candidates.empty:
        return []
    rows: list[dict[str, Any]] = []
    next_entry_time = pd.Timestamp.min.tz_localize("UTC")
    for candidate in candidates.itertuples(index=False):
        entry_ts = pd.Timestamp(candidate.timestamp)
        if entry_ts < next_entry_time:
            continue
        symbol = str(candidate.symbol)
        candles = candle_arrays[symbol]
        entry_idx = candle_indices[symbol].get(entry_ts)
        if entry_idx is None or entry_idx + 1 >= len(candles.close):
            continue
        exit_idx, net_bps, exit_reason = _exit_trade(
            candles,
            entry_idx=entry_idx,
            target_net_bps=profile.target_net_bps,
            stop_net_bps=profile.stop_net_bps,
            timeout_bars=profile.timeout_bars,
            fee_bps=fee_bps,
        )
        exit_ts = pd.Timestamp(candles.timestamp[exit_idx])
        rows.append(
            {
                "fold": fold,
                "entry_timestamp": entry_ts.isoformat(),
                "exit_timestamp": exit_ts.isoformat(),
                "symbol": symbol,
                "net_bps": float(net_bps),
                "is_win": int(net_bps > 0.0),
                "exit_reason": exit_reason,
                "score": float(candidate.score),
                "target_net_bps": profile.target_net_bps,
                "stop_net_bps": profile.stop_net_bps,
                "timeout_bars": profile.timeout_bars,
                "score_kind": profile.score_kind,
            }
        )
        cooldown_exit_idx = min(exit_idx + profile.cooldown_bars, len(candles.close) - 1)
        next_entry_time = pd.Timestamp(candles.timestamp[cooldown_exit_idx])
    return rows


def _run_profile(
    *,
    prediction_folds: list[tuple[int, pd.DataFrame, list[str]]],
    candle_arrays: dict[str, CandleArrays],
    candle_indices: dict[str, dict[pd.Timestamp, int]],
    profile: Profile,
    fee_bps: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fold, predictions, symbols in prediction_folds:
        trades = _simulate_fold(
            fold=fold,
            predictions=predictions,
            candle_arrays=candle_arrays,
            candle_indices=candle_indices,
            symbols=symbols,
            profile=profile,
            fee_bps=fee_bps,
        )
        rows.extend(trades)
    return rows


def _load_prediction_folds(frozen_dir: Path) -> list[tuple[int, pd.DataFrame, list[str]]]:
    folds: list[tuple[int, pd.DataFrame, list[str]]] = []
    for fold, fold_dir in enumerate(sorted(path for path in frozen_dir.glob("fold_*") if path.is_dir()), start=1):
        predictions = pd.read_csv(fold_dir / "validation_predictions.csv")
        predictions["timestamp"] = pd.to_datetime(predictions["timestamp"], utc=True)
        symbols = _symbols_from_predictions(predictions.columns.tolist())
        folds.append((fold, predictions, symbols))
    return folds


def _candidate_profiles(*, mode: str) -> list[Profile]:
    profiles: list[Profile] = []
    score_kinds = ["dip_rebound", "oversold_snap", "volume_momentum", "fast_reversion"]
    targets = [8.0, 12.0, 16.0, 24.0, 35.0]
    stops = [35.0, 55.0, 80.0, 120.0]
    timeouts = [3, 6, 9, 12, 18]
    thresholds = [0.35, 0.55, 0.75, 0.95, 1.15]
    max_lows = [12, 24, 48, 96]
    min_volume_z_values = [-2.5]
    cooldowns = [0]
    if mode == "quick":
        score_kinds = ["dip_rebound", "fast_reversion"]
        targets = [8.0, 12.0]
        stops = [35.0, 55.0]
        timeouts = [3, 6]
        thresholds = [0.35, 0.55]
        max_lows = [48, 96]
    elif mode == "focused":
        score_kinds = ["dip_rebound", "oversold_snap", "fast_reversion"]
        targets = [8.0, 12.0, 16.0]
        stops = [35.0, 55.0, 80.0]
        timeouts = [3, 6, 9]
        thresholds = [0.35, 0.55, 0.75]
        max_lows = [24, 48, 96]
    elif mode == "strict":
        score_kinds = ["dip_rebound", "oversold_snap", "fast_reversion"]
        targets = [8.0, 12.0, 16.0]
        stops = [55.0, 80.0, 120.0]
        timeouts = [6, 9, 12]
        thresholds = [1.0, 1.5, 2.0, 2.5]
        max_lows = [6, 12, 24]
        min_volume_z_values = [-0.5, 0.0, 0.5]
        cooldowns = [0, 3]
    elif mode == "strict-lite":
        score_kinds = ["oversold_snap"]
        targets = [8.0, 12.0, 16.0]
        stops = [80.0, 120.0]
        timeouts = [9, 12]
        thresholds = [0.75, 1.0, 1.25, 1.5, 2.0, 2.5]
        max_lows = [6, 12, 24]
        min_volume_z_values = [0.0]
        cooldowns = [3, 6]
    for score_kind in score_kinds:
        for target in targets:
            for stop in stops:
                for timeout in timeouts:
                    for threshold in thresholds:
                        for max_low in max_lows:
                            for min_volume_z in min_volume_z_values:
                                for cooldown in cooldowns:
                                    profiles.append(
                                        Profile(
                                            name=(
                                                f"{score_kind}_t{target:g}_s{stop:g}_to{timeout}_"
                                                f"th{threshold:g}_low{max_low}_vz{min_volume_z:g}_cd{cooldown}"
                                            ),
                                            target_net_bps=target,
                                            stop_net_bps=stop,
                                            timeout_bars=timeout,
                                            cooldown_bars=cooldown,
                                            score_threshold=threshold,
                                            max_bars_since_low=max_low,
                                            min_volume_z=min_volume_z,
                                            score_kind=score_kind,
                                        )
                                    )
    return profiles


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--frozen-dir",
        type=Path,
        default=Path("labs/results/all4one_walkforward_sl_supervisor/frozen_turn_focus"),
    )
    parser.add_argument("--candle-dir", type=Path, default=Path("data/klines/public_2y_top_halal_5m"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("labs/results/all4one_walkforward_sl_supervisor/frequent_timestamp_strategy_v1"),
    )
    parser.add_argument("--fee-bps", type=float, default=20.0)
    parser.add_argument("--min-fills", type=int, default=480)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--grid", choices=["quick", "focused", "strict-lite", "strict", "full"], default="quick")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    candles_by_symbol = _load_candles(args.candle_dir, SYMBOLS)
    candle_indices = _build_candle_indices(candles_by_symbol)
    candle_arrays = _build_candle_arrays(candles_by_symbol)
    prediction_folds = _load_prediction_folds(args.frozen_dir)
    trials: list[dict[str, Any]] = []
    profiles = _candidate_profiles(mode=args.grid)
    for idx, profile in enumerate(profiles, start=1):
        trades = _run_profile(
            prediction_folds=prediction_folds,
            candle_arrays=candle_arrays,
            candle_indices=candle_indices,
            profile=profile,
            fee_bps=args.fee_bps,
        )
        metrics = _score_trades(trades)
        row = {
            "trial": idx,
            **asdict(profile),
            **metrics,
            "meets_min_fills": int(metrics["fills"] >= args.min_fills),
        }
        row["score"] = (
            float(metrics["return_bps"])
            - 0.10 * float(metrics["realized_loss_bps"])
            + 140.0 * float(metrics["win_rate"])
            - max(0, args.min_fills - int(metrics["fills"])) * 20.0
        )
        trials.append(row)
    trials_df = pd.DataFrame(trials).sort_values(["meets_min_fills", "return_bps", "score"], ascending=False)
    trials_df.to_csv(args.out / "optimizer_trials.csv", index=False)
    eligible = trials_df[trials_df["fills"] >= args.min_fills].copy()
    selected = eligible.sort_values(["return_bps", "win_rate", "fills"], ascending=False).head(1)
    if selected.empty:
        selected = trials_df.sort_values(["fills", "return_bps"], ascending=False).head(1)
    selected_row = selected.iloc[0].to_dict()
    selected_profile = Profile(
        name=str(selected_row["name"]),
        target_net_bps=float(selected_row["target_net_bps"]),
        stop_net_bps=float(selected_row["stop_net_bps"]),
        timeout_bars=int(selected_row["timeout_bars"]),
        cooldown_bars=int(selected_row["cooldown_bars"]),
        score_threshold=float(selected_row["score_threshold"]),
        max_bars_since_low=int(selected_row["max_bars_since_low"]),
        min_volume_z=float(selected_row["min_volume_z"]),
        score_kind=str(selected_row["score_kind"]),
    )
    selected_trade_rows = _run_profile(
        prediction_folds=prediction_folds,
        candle_arrays=candle_arrays,
        candle_indices=candle_indices,
        profile=selected_profile,
        fee_bps=args.fee_bps,
    )
    selected_trades = pd.DataFrame(selected_trade_rows)
    selected_trades.to_csv(args.out / "selected_trades.csv", index=False)
    fold_rows = []
    if not selected_trades.empty:
        for fold, frame in selected_trades.groupby("fold"):
            fold_rows.append({"fold": int(fold), **_score_trades(frame)})
    fold_results = pd.DataFrame(fold_rows).sort_values("fold") if fold_rows else pd.DataFrame()
    fold_results.to_csv(args.out / "fold_results.csv", index=False)
    top = trials_df.head(args.top_n)
    top.to_csv(args.out / "top_trials.csv", index=False)
    summary = {
        "strategy": "all4one_frequent_timestamp_reentry",
        "status": "research_only_high_frequency_backtest",
        "target_min_fills": args.min_fills,
        "profile_count": len(profiles),
        "profile_grid": args.grid,
        "baseline_reference": {
            "practical_high_winrate_fills": 24,
            "twenty_x_practical_high_winrate_fills": 480,
            "fixed_cnn_fills": 64,
            "twenty_x_fixed_cnn_fills": 1280,
        },
        "selected_profile": asdict(selected_profile),
        "aggregate": _score_trades(selected_trades),
        "folds": fold_results.to_dict(orient="records") if not fold_results.empty else [],
        "artifacts": {
            "optimizer_trials_csv": str(args.out / "optimizer_trials.csv"),
            "top_trials_csv": str(args.out / "top_trials.csv"),
            "selected_trades_csv": str(args.out / "selected_trades.csv"),
            "fold_results_csv": str(args.out / "fold_results.csv"),
        },
        "note": (
            "Research-only high-frequency timestamp scanner over all 10 pairs. It uses past-only "
            "engineered validation features to select entries and raw 5m candles to simulate exits. "
            "It does not create broker-native orders."
        ),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"aggregate": summary["aggregate"], "summary": str(args.out / "summary.json")}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
