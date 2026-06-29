from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class VolumePerturbationParams:
    volume_weight: float = 1.0
    perturbation_weight: float = 1.5
    min_rotation_score: float = 2.0
    target_gross_bps: float = 50.0
    stop_loss_bps: float = 150.0
    roundtrip_fee_bps: float = 20.0
    max_hold_minutes: int = 60
    min_ret15_bps: float = 60.0
    min_current_volume_z: float = 1.5
    daily_window_days: int = 14


@dataclass(frozen=True)
class VolumePerturbationSearchSpace:
    volume_weights: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0)
    perturbation_weights: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0)
    min_rotation_scores: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0)
    target_gross_bps: tuple[float, ...] = (30.0, 40.0, 50.0, 60.0)
    stop_loss_bps: tuple[float, ...] = (80.0, 100.0, 150.0, 200.0)
    min_ret15_bps: tuple[float, ...] = (40.0, 60.0, 80.0, 100.0, 150.0)
    min_current_volume_z: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0)
    roundtrip_fee_bps: float = 20.0
    max_hold_minutes: int = 60
    daily_window_days: int = 14


def load_compact_candles(candle_dir: str | Path, interval: str = "1m", symbols: list[str] | None = None) -> pd.DataFrame:
    root = Path(candle_dir)
    paths = sorted(root.glob(f"*_{interval}.csv.gz"))
    if symbols is not None:
        wanted = {symbol.upper() for symbol in symbols}
        paths = [path for path in paths if path.name.split("_", 1)[0].upper() in wanted]
    frames: list[pd.DataFrame] = []
    for path in paths:
        symbol = path.name.split("_", 1)[0].upper()
        frame = pd.read_csv(path, usecols=["open_time", "open", "high", "low", "close", "quote_volume"])
        if frame.empty:
            continue
        frame["timestamp"] = pd.to_datetime(frame["open_time"].astype("int64"), unit="ms", utc=True)
        for column in ("open", "high", "low", "close", "quote_volume"):
            frame[column] = frame[column].astype(float)
        frame["symbol"] = symbol
        frames.append(frame[["timestamp", "symbol", "open", "high", "low", "close", "quote_volume"]])
    if not frames:
        raise ValueError(f"no compact candle files found in {root}")
    return pd.concat(frames, ignore_index=True).sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def build_daily_rotation_table(candles: pd.DataFrame, params: VolumePerturbationParams) -> pd.DataFrame:
    minute = candles.copy()
    minute["date"] = minute["timestamp"].dt.floor("D")
    daily = (
        minute.groupby(["symbol", "date"])
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            quote_volume=("quote_volume", "sum"),
        )
        .reset_index()
        .sort_values(["symbol", "date"])
    )
    grouped = daily.groupby("symbol")
    daily["prev_close"] = grouped["close"].shift(1)
    daily["return_bps"] = (daily["close"] / daily["prev_close"] - 1.0) * 10000.0
    daily["range_bps"] = (daily["high"] / daily["low"] - 1.0) * 10000.0
    daily["log_qv"] = np.log1p(daily["quote_volume"])
    for column in ("log_qv", "return_bps", "range_bps"):
        mean = grouped[column].transform(lambda values: values.rolling(params.daily_window_days, min_periods=5).mean())
        std = grouped[column].transform(lambda values: values.rolling(params.daily_window_days, min_periods=5).std()).replace(0, np.nan)
        daily[f"{column}_z"] = ((daily[column] - mean) / std).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    daily["trade_date"] = daily["date"] + pd.Timedelta(days=1)
    daily["perturbation_z"] = daily["return_bps_z"].abs() + 0.5 * daily["range_bps_z"].clip(lower=0.0)
    daily["rotation_score"] = params.volume_weight * daily["log_qv_z"] + params.perturbation_weight * daily["perturbation_z"]
    return daily


def choose_daily_symbols(daily: pd.DataFrame, params: VolumePerturbationParams) -> pd.DataFrame:
    chosen = daily[daily["rotation_score"] >= params.min_rotation_score].copy()
    chosen = (
        chosen.sort_values(["trade_date", "rotation_score"], ascending=[True, False])
        .drop_duplicates("trade_date")
        [
            [
                "trade_date",
                "symbol",
                "rotation_score",
                "log_qv_z",
                "perturbation_z",
                "return_bps",
                "range_bps",
            ]
        ]
        .rename(columns={"trade_date": "date", "symbol": "selected_symbol"})
    )
    return chosen.reset_index(drop=True)


def _trade_outcome(
    entry: float,
    future_high: np.ndarray,
    future_low: np.ndarray,
    future_close: np.ndarray,
    future_ts: list[Any],
    params: VolumePerturbationParams,
) -> tuple[float, Any, str]:
    target_price = entry * (1.0 + params.target_gross_bps / 10000.0)
    stop_price = entry * (1.0 - params.stop_loss_bps / 10000.0)
    for high, low, ts in zip(future_high, future_low, future_ts, strict=False):
        # Conservative same-minute ordering: stop is counted before target.
        if low <= stop_price:
            return -params.stop_loss_bps, ts, "stop"
        if high >= target_price:
            return params.target_gross_bps, ts, "target"
    gross = (float(future_close[-1]) / entry - 1.0) * 10000.0
    return gross, future_ts[-1], "timeout"


def simulate_rotation(
    candles: pd.DataFrame,
    selected_by_day: pd.DataFrame,
    params: VolumePerturbationParams,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    selected = selected_by_day.copy()
    selected["date"] = pd.to_datetime(selected["date"], utc=True)
    selected = selected[(selected["date"] >= start.floor("D")) & (selected["date"] <= end.floor("D"))]
    selected_map = selected.set_index("date")["selected_symbol"].to_dict()
    rows: list[dict[str, Any]] = []
    for symbol, frame in candles.groupby("symbol"):
        frame = frame.sort_values("timestamp").reset_index(drop=True).copy()
        quote_volume = frame["quote_volume"].astype(float)
        qv_mean = quote_volume.rolling(240, min_periods=30).mean()
        qv_std = quote_volume.rolling(240, min_periods=30).std().replace(0, np.nan)
        frame["current_volume_z"] = ((quote_volume - qv_mean) / qv_std).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        frame["ret15_bps"] = (frame["close"] / frame["close"].shift(15) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0) * 10000.0
        close = frame["close"].to_numpy(float)
        high = frame["high"].to_numpy(float)
        low = frame["low"].to_numpy(float)
        timestamps = frame["timestamp"].tolist()
        decision_indexes = frame.index[
            (frame["timestamp"] >= start)
            & (frame["timestamp"] <= end)
            & (frame["timestamp"].dt.minute == 0)
        ].tolist()
        for idx in decision_indexes:
            date = frame.at[idx, "timestamp"].floor("D")
            if selected_map.get(date) != symbol:
                continue
            if frame.at[idx, "ret15_bps"] < params.min_ret15_bps:
                continue
            if frame.at[idx, "current_volume_z"] < params.min_current_volume_z:
                continue
            end_idx = min(idx + params.max_hold_minutes + 1, len(frame))
            if idx + 1 >= end_idx:
                continue
            gross_bps, exit_timestamp, outcome = _trade_outcome(
                float(close[idx]),
                high[idx + 1 : end_idx],
                low[idx + 1 : end_idx],
                close[idx + 1 : end_idx],
                timestamps[idx + 1 : end_idx],
                params,
            )
            rows.append(
                {
                    "entry_timestamp": frame.at[idx, "timestamp"],
                    "exit_timestamp": exit_timestamp,
                    "symbol": symbol,
                    "entry_price": float(close[idx]),
                    "gross_bps": float(gross_bps),
                    "net_bps": float(gross_bps - params.roundtrip_fee_bps),
                    "outcome": outcome,
                    "ret15_bps": float(frame.at[idx, "ret15_bps"]),
                    "current_volume_z": float(frame.at[idx, "current_volume_z"]),
                }
            )
    trades = pd.DataFrame(rows)
    if trades.empty:
        return trades
    trades = trades.sort_values("entry_timestamp").reset_index(drop=True)
    trades["is_win"] = trades["net_bps"] > 0.0
    trades["cum_net_bps"] = trades["net_bps"].cumsum()
    return trades


def _equal_weight_hold_bps(candles: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> float | None:
    rows: list[float] = []
    for _, frame in candles.groupby("symbol"):
        sample = frame[(frame["timestamp"] >= start) & (frame["timestamp"] <= end)]
        if len(sample) < 2:
            continue
        rows.append((float(sample["close"].iloc[-1]) / float(sample["close"].iloc[0]) - 1.0) * 10000.0)
    return float(np.mean(rows)) if rows else None


def _max_drawdown_bps(net_bps: pd.Series) -> float:
    if net_bps.empty:
        return 0.0
    equity = net_bps.cumsum()
    drawdown = equity - equity.cummax()
    return float(drawdown.min())


def _fold_edges(start: pd.Timestamp, end: pd.Timestamp, folds: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    edges = pd.date_range(start=start, end=end, periods=folds + 1)
    return [(pd.Timestamp(edges[i]), pd.Timestamp(edges[i + 1])) for i in range(folds)]


def _precompute_hourly_outcomes(
    candles: pd.DataFrame,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    search: VolumePerturbationSearchSpace,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for symbol, frame in candles.groupby("symbol"):
        frame = frame.sort_values("timestamp").reset_index(drop=True).copy()
        quote_volume = frame["quote_volume"].astype(float)
        qv_mean = quote_volume.rolling(240, min_periods=30).mean()
        qv_std = quote_volume.rolling(240, min_periods=30).std().replace(0, np.nan)
        frame["current_volume_z"] = ((quote_volume - qv_mean) / qv_std).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        frame["ret15_bps"] = (frame["close"] / frame["close"].shift(15) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0) * 10000.0
        close = frame["close"].to_numpy(float)
        high = frame["high"].to_numpy(float)
        low = frame["low"].to_numpy(float)
        timestamps = frame["timestamp"].tolist()
        decision_indexes = frame.index[
            (frame["timestamp"] >= start)
            & (frame["timestamp"] <= end)
            & (frame["timestamp"].dt.minute == 0)
        ].tolist()
        for idx in decision_indexes:
            end_idx = min(idx + search.max_hold_minutes + 1, len(frame))
            if idx + 1 >= end_idx:
                continue
            future_high = high[idx + 1 : end_idx]
            future_low = low[idx + 1 : end_idx]
            future_close = close[idx + 1 : end_idx]
            future_ts = timestamps[idx + 1 : end_idx]
            base = {
                "timestamp": frame.at[idx, "timestamp"],
                "date": frame.at[idx, "timestamp"].floor("D"),
                "symbol": symbol,
                "entry_price": float(close[idx]),
                "ret15_bps": float(frame.at[idx, "ret15_bps"]),
                "current_volume_z": float(frame.at[idx, "current_volume_z"]),
            }
            for target_bps in search.target_gross_bps:
                for stop_bps in search.stop_loss_bps:
                    params = VolumePerturbationParams(
                        target_gross_bps=target_bps,
                        stop_loss_bps=stop_bps,
                        roundtrip_fee_bps=search.roundtrip_fee_bps,
                        max_hold_minutes=search.max_hold_minutes,
                        daily_window_days=search.daily_window_days,
                    )
                    gross_bps, exit_ts, outcome = _trade_outcome(
                        float(close[idx]),
                        future_high,
                        future_low,
                        future_close,
                        future_ts,
                        params,
                    )
                    rows.append(
                        {
                            **base,
                            "target_gross_bps": target_bps,
                            "stop_loss_bps": stop_bps,
                            "exit_timestamp": exit_ts,
                            "gross_bps": float(gross_bps),
                            "net_bps": float(gross_bps - search.roundtrip_fee_bps),
                            "outcome": outcome,
                        }
                    )
    return pd.DataFrame(rows)


def _score_trial(
    *,
    total_return_bps: float,
    win_rate: float,
    max_drawdown_bps: float,
    worst_fold_return_bps: float,
    positive_fold_rate: float,
    fills: int,
    min_fills: int,
) -> float:
    fill_penalty = max(0, min_fills - fills) * 10.0
    return (
        total_return_bps
        + 1.5 * worst_fold_return_bps
        + 250.0 * positive_fold_rate
        + 150.0 * win_rate
        + 0.35 * max_drawdown_bps
        - fill_penalty
    )


def optimize_volume_perturbation_rotation(
    *,
    candle_dir: str | Path,
    out_dir: str | Path,
    interval: str = "1m",
    symbols: list[str] | None = None,
    search: VolumePerturbationSearchSpace | None = None,
    folds: int = 4,
    min_fills: int = 40,
    write_plot: bool = True,
) -> dict[str, Any]:
    search = search or VolumePerturbationSearchSpace()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    candles = load_compact_candles(candle_dir, interval=interval, symbols=symbols)
    start = pd.Timestamp(candles["timestamp"].min()).tz_convert("UTC")
    end = pd.Timestamp(candles["timestamp"].max()).tz_convert("UTC")
    hourly = _precompute_hourly_outcomes(candles, start=start, end=end, search=search)
    daily_base = build_daily_rotation_table(
        candles,
        VolumePerturbationParams(
            roundtrip_fee_bps=search.roundtrip_fee_bps,
            max_hold_minutes=search.max_hold_minutes,
            daily_window_days=search.daily_window_days,
        ),
    )
    fold_ranges = _fold_edges(start, end, folds)
    trial_rows: list[dict[str, Any]] = []
    best_trades = pd.DataFrame()
    best_score = -float("inf")
    best_params: VolumePerturbationParams | None = None
    for volume_weight in search.volume_weights:
        for perturbation_weight in search.perturbation_weights:
            daily = daily_base.copy()
            daily["rotation_score"] = volume_weight * daily["log_qv_z"] + perturbation_weight * daily["perturbation_z"]
            for min_rotation_score in search.min_rotation_scores:
                selected = (
                    daily[daily["rotation_score"] >= min_rotation_score]
                    .sort_values(["trade_date", "rotation_score"], ascending=[True, False])
                    .drop_duplicates("trade_date")
                    [["trade_date", "symbol", "rotation_score"]]
                    .rename(columns={"trade_date": "date"})
                )
                if selected.empty:
                    continue
                rotated = hourly.merge(selected, on=["date", "symbol"], how="inner")
                if rotated.empty:
                    continue
                for target_bps in search.target_gross_bps:
                    target_frame = rotated[rotated["target_gross_bps"] == target_bps]
                    if target_frame.empty:
                        continue
                    for stop_bps in search.stop_loss_bps:
                        stop_frame = target_frame[target_frame["stop_loss_bps"] == stop_bps]
                        if stop_frame.empty:
                            continue
                        for min_ret15 in search.min_ret15_bps:
                            momentum_frame = stop_frame[stop_frame["ret15_bps"] >= min_ret15]
                            if momentum_frame.empty:
                                continue
                            for min_volume_z in search.min_current_volume_z:
                                trades = momentum_frame[momentum_frame["current_volume_z"] >= min_volume_z].copy()
                                fills = int(len(trades))
                                if fills == 0:
                                    continue
                                wins = int((trades["net_bps"] > 0.0).sum())
                                total_return = float(trades["net_bps"].sum())
                                win_rate = float(wins / fills)
                                max_drawdown = _max_drawdown_bps(trades["net_bps"])
                                fold_returns: list[float] = []
                                for fold_start, fold_end in fold_ranges:
                                    fold_trades = trades[
                                        (trades["timestamp"] >= fold_start)
                                        & (trades["timestamp"] <= fold_end)
                                    ]
                                    fold_returns.append(float(fold_trades["net_bps"].sum()) if not fold_trades.empty else 0.0)
                                worst_fold = min(fold_returns) if fold_returns else 0.0
                                positive_fold_rate = sum(value > 0.0 for value in fold_returns) / len(fold_returns)
                                score = _score_trial(
                                    total_return_bps=total_return,
                                    win_rate=win_rate,
                                    max_drawdown_bps=max_drawdown,
                                    worst_fold_return_bps=worst_fold,
                                    positive_fold_rate=positive_fold_rate,
                                    fills=fills,
                                    min_fills=min_fills,
                                )
                                row = {
                                    "score": score,
                                    "volume_weight": volume_weight,
                                    "perturbation_weight": perturbation_weight,
                                    "min_rotation_score": min_rotation_score,
                                    "target_gross_bps": target_bps,
                                    "stop_loss_bps": stop_bps,
                                    "roundtrip_fee_bps": search.roundtrip_fee_bps,
                                    "max_hold_minutes": search.max_hold_minutes,
                                    "min_ret15_bps": min_ret15,
                                    "min_current_volume_z": min_volume_z,
                                    "fills": fills,
                                    "wins": wins,
                                    "losses": fills - wins,
                                    "win_rate": win_rate,
                                    "return_bps": total_return,
                                    "avg_net_bps": total_return / fills,
                                    "max_drawdown_bps": max_drawdown,
                                    "worst_fold_return_bps": worst_fold,
                                    "positive_fold_rate": positive_fold_rate,
                                    **{f"fold_{idx + 1}_return_bps": value for idx, value in enumerate(fold_returns)},
                                }
                                trial_rows.append(row)
                                if fills >= min_fills and score > best_score:
                                    best_score = score
                                    best_params = VolumePerturbationParams(
                                        volume_weight=volume_weight,
                                        perturbation_weight=perturbation_weight,
                                        min_rotation_score=min_rotation_score,
                                        target_gross_bps=target_bps,
                                        stop_loss_bps=stop_bps,
                                        roundtrip_fee_bps=search.roundtrip_fee_bps,
                                        max_hold_minutes=search.max_hold_minutes,
                                        min_ret15_bps=min_ret15,
                                        min_current_volume_z=min_volume_z,
                                        daily_window_days=search.daily_window_days,
                                    )
                                    best_trades = trades.copy()
    if not trial_rows or best_params is None:
        raise ValueError("no volume/perturbation candidates produced trades")
    trials = pd.DataFrame(trial_rows).sort_values(["score", "return_bps"], ascending=[False, False]).reset_index(drop=True)
    trials_path = out / "optimizer_trials.csv"
    selected_trades_path = out / "selected_trades.csv"
    plot_path = out / "selected_trade_dots.png"
    trials.to_csv(trials_path, index=False)
    best_trades = best_trades.sort_values("timestamp").reset_index(drop=True)
    best_trades["is_win"] = best_trades["net_bps"] > 0.0
    best_trades["cum_net_bps"] = best_trades["net_bps"].cumsum()
    best_trades.to_csv(selected_trades_path, index=False)
    if write_plot:
        plot_frame = best_trades.rename(columns={"timestamp": "entry_timestamp"})
        plot_trade_dots(plot_frame, plot_path)
    selected = trials.iloc[0].to_dict()
    equal_hold = _equal_weight_hold_bps(candles, start, end)
    summary = {
        "strategy": "cross_pair_volume_perturbation_rotation_optimizer",
        "source_kind": "compact_candles",
        "candle_dir": str(candle_dir),
        "interval": interval,
        "symbol_count": int(candles["symbol"].nunique()),
        "symbols": sorted(candles["symbol"].unique().tolist()),
        "split": {"test_start": start.isoformat(), "test_end": end.isoformat(), "folds": folds},
        "search": asdict(search),
        "min_fills": min_fills,
        "trial_count": int(len(trials)),
        "positive_trial_count": int((trials["return_bps"] > 0.0).sum()),
        "selected": selected,
        "selected_params": asdict(best_params),
        "equal_weight_hold_bps": equal_hold,
        "selected_return_minus_equal_hold_bps": float(selected["return_bps"] - equal_hold) if equal_hold is not None else None,
        "trials_csv": str(trials_path),
        "selected_trades_csv": str(selected_trades_path),
        "plot": str(plot_path) if write_plot else None,
        "note": "Research-only in-sample optimizer; selected result requires out-of-sample validation before confidence.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return summary


def plot_trade_dots(trades: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=False, gridspec_kw={"height_ratios": [2, 1]})
    if trades.empty:
        axes[0].text(0.5, 0.5, "No trades selected", ha="center", va="center")
    else:
        colors = np.where(trades["is_win"], "green", "red")
        axes[0].plot(trades["exit_timestamp"], trades["cum_net_bps"], color="black", linewidth=1.2, label="Cumulative net bps")
        axes[0].scatter(trades["exit_timestamp"], trades["cum_net_bps"], c=colors, s=46, alpha=0.85, edgecolor="white", linewidth=0.5)
        axes[0].axhline(0, color="gray", linewidth=0.8, linestyle="--")
        axes[0].set_title("Cross-pair volume/perturbation rotation: cumulative net bps")
        axes[0].set_ylabel("Cumulative net bps")
        axes[0].grid(True, alpha=0.25)
        axes[0].legend(loc="best")
        axes[1].scatter(trades["entry_timestamp"], trades["net_bps"], c=colors, s=42, alpha=0.85, edgecolor="white", linewidth=0.5)
        axes[1].axhline(0, color="gray", linewidth=0.8, linestyle="--")
        axes[1].set_title("Per-trade net bps: green = win, red = loss")
        axes[1].set_ylabel("Net bps")
        axes[1].grid(True, alpha=0.25)
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_volume_perturbation_rotation(
    *,
    candle_dir: str | Path,
    out_dir: str | Path,
    interval: str = "1m",
    symbols: list[str] | None = None,
    test_months: float | None = None,
    test_end: str | None = None,
    params: VolumePerturbationParams | None = None,
    write_plot: bool = True,
) -> dict[str, Any]:
    params = params or VolumePerturbationParams()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    candles = load_compact_candles(candle_dir, interval=interval, symbols=symbols)
    end = pd.Timestamp(test_end) if test_end else pd.Timestamp(candles["timestamp"].max())
    end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
    if test_months is None:
        start = pd.Timestamp(candles["timestamp"].min())
    else:
        start = end - pd.Timedelta(days=30.4375 * test_months)
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
    daily = build_daily_rotation_table(candles, params)
    selected = choose_daily_symbols(daily, params)
    trades = simulate_rotation(candles, selected, params, start=start, end=end)
    selected_path = out / "daily_selected_symbols.csv"
    trades_path = out / "rotation_trades.csv"
    plot_path = out / "rotation_trade_dots.png"
    selected.to_csv(selected_path, index=False)
    trades.to_csv(trades_path, index=False)
    if write_plot:
        plot_trade_dots(trades, plot_path)
    wins = int(trades["is_win"].sum()) if not trades.empty else 0
    fills = int(len(trades))
    total_return = float(trades["net_bps"].sum()) if not trades.empty else 0.0
    equal_hold = _equal_weight_hold_bps(candles, start, end)
    summary = {
        "strategy": "cross_pair_volume_perturbation_rotation",
        "source_kind": "compact_candles",
        "candle_dir": str(candle_dir),
        "interval": interval,
        "symbol_count": int(candles["symbol"].nunique()),
        "symbols": sorted(candles["symbol"].unique().tolist()),
        "split": {"test_start": start.isoformat(), "test_end": end.isoformat(), "test_months": test_months},
        "params": asdict(params),
        "fills": fills,
        "wins": wins,
        "losses": fills - wins,
        "win_rate": float(wins / fills) if fills else 0.0,
        "return_bps": total_return,
        "avg_net_bps": float(total_return / fills) if fills else 0.0,
        "equal_weight_hold_bps": equal_hold,
        "return_minus_equal_hold_bps": total_return - equal_hold if equal_hold is not None else None,
        "daily_selected_symbols_csv": str(selected_path),
        "trades_csv": str(trades_path),
        "plot": str(plot_path) if write_plot else None,
        "note": "Research-only fixed-parameter paper simulation; not live trading evidence or halal approval.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return summary
