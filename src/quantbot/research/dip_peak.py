from __future__ import annotations

from dataclasses import asdict, dataclass
from html import escape
import json
from pathlib import Path
import shutil
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, roc_auc_score

from quantbot.research.volume_perturbation import load_compact_candles


FEATURE_COLUMNS = [
    "ret_1h_bps",
    "ret_3h_bps",
    "ret_6h_bps",
    "ret_12h_bps",
    "ret_24h_bps",
    "ret_48h_bps",
    "ret_72h_bps",
    "volatility_24h_bps",
    "volatility_72h_bps",
    "range_1h_bps",
    "body_1h_bps",
    "volume_z_24h",
    "volume_z_72h",
    "dist_to_low_24h_bps",
    "dist_to_high_24h_bps",
    "position_24h",
    "drawdown_from_24h_high_bps",
    "rebound_from_24h_low_bps",
    "confirmed_position_24h",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "x_ret_24h_rank",
    "x_volume_z_rank",
    "x_position_24h_rank",
    "x_drawdown_rank",
]


@dataclass(frozen=True)
class DipPeakConfig:
    train_months: float = 24.0
    validation_months: float = 3.0
    calibration_months: float = 3.0
    horizon_hours: int = 24
    confirmation_hours: int = 1
    max_position_24h: float = 0.35
    max_confirmed_position_24h: float = 0.35
    min_success_net_bps: float = 30.0
    max_success_drawdown_bps: float = 180.0
    roundtrip_fee_bps: float = 20.0
    stop_loss_bps: float = 250.0
    min_exit_net_bps: float = 30.0
    exit_mode: str = "predicted_limit"
    min_entry_probability_grid: tuple[float, ...] = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
    min_predicted_net_bps_grid: tuple[float, ...] = (10.0, 20.0, 30.0, 40.0, 60.0, 80.0)
    max_trades_per_day: int = 3
    seed: int = 42


@dataclass(frozen=True)
class DipPeakSearchSpace:
    horizon_hours: tuple[int, ...] = (24, 36, 48, 72)
    max_position_24h: tuple[float, ...] = (0.25, 0.35)
    max_confirmed_position_24h: tuple[float, ...] = (0.25, 0.35)
    min_success_net_bps: tuple[float, ...] = (30.0,)
    max_success_drawdown_bps: tuple[float, ...] = (300.0,)
    stop_loss_bps: tuple[float, ...] = (250.0, 400.0)
    min_exit_net_bps: tuple[float, ...] = (30.0, 50.0)
    max_trades_per_day: tuple[int, ...] = (1, 3)


def _add_symbol_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values("timestamp").reset_index(drop=True).copy()
    close = frame["close"].astype(float)
    high = frame["high"].astype(float)
    low = frame["low"].astype(float)
    open_price = frame["open"].astype(float)
    quote_volume = frame["quote_volume"].astype(float)
    for window in (1, 3, 6, 12, 24, 48, 72):
        frame[f"ret_{window}h_bps"] = (close / close.shift(window) - 1.0) * 10000.0
    ret_1h = frame["ret_1h_bps"]
    frame["volatility_24h_bps"] = ret_1h.rolling(24, min_periods=8).std()
    frame["volatility_72h_bps"] = ret_1h.rolling(72, min_periods=24).std()
    frame["range_1h_bps"] = (high / low - 1.0) * 10000.0
    frame["body_1h_bps"] = (close / open_price - 1.0) * 10000.0
    log_volume = np.log1p(quote_volume)
    frame["volume_z_24h"] = (
        (log_volume - log_volume.rolling(24, min_periods=8).mean())
        / log_volume.rolling(24, min_periods=8).std().replace(0, np.nan)
    )
    frame["volume_z_72h"] = (
        (log_volume - log_volume.rolling(72, min_periods=24).mean())
        / log_volume.rolling(72, min_periods=24).std().replace(0, np.nan)
    )
    rolling_low = low.rolling(24, min_periods=12).min()
    rolling_high = high.rolling(24, min_periods=12).max()
    span = (rolling_high - rolling_low).replace(0, np.nan)
    frame["dist_to_low_24h_bps"] = (close / rolling_low - 1.0) * 10000.0
    frame["dist_to_high_24h_bps"] = (close / rolling_high - 1.0) * 10000.0
    frame["position_24h"] = ((close - rolling_low) / span).clip(0.0, 1.0)
    frame["drawdown_from_24h_high_bps"] = (close / rolling_high - 1.0) * 10000.0
    frame["rebound_from_24h_low_bps"] = (close / rolling_low - 1.0) * 10000.0
    frame["confirmed_position_24h"] = frame["position_24h"].rolling(2, min_periods=2).max()
    hour = frame["timestamp"].dt.hour.astype(float)
    dow = frame["timestamp"].dt.dayofweek.astype(float)
    frame["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    frame["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    frame["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    frame["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    return frame


def build_dip_peak_dataset(candles: pd.DataFrame, config: DipPeakConfig) -> pd.DataFrame:
    frames = [_add_symbol_features(frame) for _, frame in candles.groupby("symbol")]
    data = pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    for rank_col, source in {
        "x_ret_24h_rank": "ret_24h_bps",
        "x_volume_z_rank": "volume_z_24h",
        "x_position_24h_rank": "position_24h",
        "x_drawdown_rank": "drawdown_from_24h_high_bps",
    }.items():
        data[rank_col] = data.groupby("timestamp")[source].rank(pct=True)
    rows: list[pd.DataFrame] = []
    for symbol, frame in data.groupby("symbol"):
        frame = frame.sort_values("timestamp").reset_index(drop=True).copy()
        high = frame["high"].to_numpy(float)
        low = frame["low"].to_numpy(float)
        close = frame["close"].to_numpy(float)
        timestamps = frame["timestamp"].tolist()
        peak_gross = np.full(len(frame), np.nan)
        peak_offset = np.full(len(frame), np.nan)
        trough_gross = np.full(len(frame), np.nan)
        exit_close_gross = np.full(len(frame), np.nan)
        for idx in range(len(frame) - config.horizon_hours):
            future_slice = slice(idx + 1, idx + config.horizon_hours + 1)
            future_high = high[future_slice]
            future_low = low[future_slice]
            future_close = close[future_slice]
            if len(future_high) < config.horizon_hours:
                continue
            peak_idx = int(np.argmax(future_high))
            peak_gross[idx] = (future_high[peak_idx] / close[idx] - 1.0) * 10000.0
            peak_offset[idx] = peak_idx + 1
            trough_gross[idx] = (float(np.min(future_low)) / close[idx] - 1.0) * 10000.0
            exit_close_gross[idx] = (future_close[peak_idx] / close[idx] - 1.0) * 10000.0
        frame["future_peak_gross_bps"] = peak_gross
        frame["future_peak_net_bps"] = peak_gross - config.roundtrip_fee_bps
        frame["future_peak_offset_hours"] = peak_offset
        frame["future_trough_gross_bps"] = trough_gross
        frame["future_exit_close_net_bps_at_peak_hour"] = exit_close_gross - config.roundtrip_fee_bps
        rows.append(frame)
    labeled = pd.concat(rows, ignore_index=True).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    dip_candidate = (
        (labeled["position_24h"] <= config.max_position_24h)
        & (labeled["confirmed_position_24h"] <= config.max_confirmed_position_24h)
    )
    labeled = labeled[dip_candidate].copy()
    labeled["entry_success"] = (
        (labeled["future_peak_net_bps"] >= config.min_success_net_bps)
        & (labeled["future_trough_gross_bps"] >= -config.max_success_drawdown_bps)
    ).astype(int)
    labeled = labeled.dropna(subset=FEATURE_COLUMNS + ["future_peak_net_bps", "future_peak_offset_hours"])
    for column in FEATURE_COLUMNS:
        labeled[column] = labeled[column].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return labeled.reset_index(drop=True)


def _fit_models(train: pd.DataFrame, config: DipPeakConfig) -> dict[str, Any]:
    x_train = train[FEATURE_COLUMNS]
    y_entry = train["entry_success"].astype(int)
    classifier = HistGradientBoostingClassifier(
        max_iter=220,
        learning_rate=0.045,
        max_leaf_nodes=31,
        l2_regularization=0.02,
        random_state=config.seed,
    )
    peak_return = HistGradientBoostingRegressor(
        max_iter=240,
        learning_rate=0.045,
        max_leaf_nodes=31,
        l2_regularization=0.02,
        random_state=config.seed + 1,
    )
    peak_offset = HistGradientBoostingRegressor(
        max_iter=180,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=0.05,
        random_state=config.seed + 2,
    )
    classifier.fit(x_train, y_entry)
    peak_return.fit(x_train, train["future_peak_net_bps"].astype(float))
    peak_offset.fit(x_train, train["future_peak_offset_hours"].astype(float))
    return {"entry": classifier, "peak_return": peak_return, "peak_offset": peak_offset}


def _predict(frame: pd.DataFrame, models: dict[str, Any], config: DipPeakConfig) -> pd.DataFrame:
    out = frame.copy()
    x = out[FEATURE_COLUMNS]
    out["entry_probability"] = models["entry"].predict_proba(x)[:, 1]
    out["predicted_peak_net_bps"] = models["peak_return"].predict(x)
    out["predicted_peak_offset_hours"] = (
        np.rint(models["peak_offset"].predict(x)).clip(1, config.horizon_hours).astype(int)
    )
    out["model_score"] = out["entry_probability"] * out["predicted_peak_net_bps"].clip(lower=0.0)
    return out


def _simulate_predictions(
    predictions: pd.DataFrame,
    candles: pd.DataFrame,
    *,
    min_entry_probability: float,
    min_predicted_net_bps: float,
    config: DipPeakConfig,
) -> pd.DataFrame:
    lookup = {
        symbol: frame.sort_values("timestamp").reset_index(drop=True)
        for symbol, frame in candles.groupby("symbol")
    }
    index_lookup = {
        symbol: {ts: idx for idx, ts in enumerate(frame["timestamp"].tolist())}
        for symbol, frame in lookup.items()
    }
    eligible = predictions[
        (predictions["entry_probability"] >= min_entry_probability)
        & (predictions["predicted_peak_net_bps"] >= min_predicted_net_bps)
    ].copy()
    if eligible.empty:
        return pd.DataFrame()
    eligible = (
        eligible.sort_values(["timestamp", "model_score"], ascending=[True, False])
        .drop_duplicates("timestamp")
        .sort_values("timestamp")
    )
    rows: list[dict[str, Any]] = []
    next_allowed_ts = pd.Timestamp.min.tz_localize("UTC")
    trades_by_day: dict[pd.Timestamp, int] = {}
    for row in eligible.itertuples(index=False):
        ts = pd.Timestamp(row.timestamp)
        if ts < next_allowed_ts:
            continue
        day = ts.floor("D")
        if trades_by_day.get(day, 0) >= config.max_trades_per_day:
            continue
        symbol = str(row.symbol)
        frame = lookup.get(symbol)
        idx = index_lookup.get(symbol, {}).get(ts)
        if frame is None or idx is None:
            continue
        exit_idx = idx + (
            config.horizon_hours
            if config.exit_mode == "predicted_limit"
            else int(row.predicted_peak_offset_hours)
        )
        if exit_idx >= len(frame):
            continue
        entry_price = float(frame.at[idx, "close"])
        exit_reason = "predicted_hour_close"
        if config.exit_mode == "predicted_limit":
            target_net_bps = max(
                float(row.predicted_peak_net_bps),
                min_predicted_net_bps,
                config.min_exit_net_bps,
            )
            target_gross_bps = target_net_bps + config.roundtrip_fee_bps
            exit_price = float(frame.at[exit_idx, "close"])
            exit_ts = frame.at[exit_idx, "timestamp"]
            net_bps = (exit_price / entry_price - 1.0) * 10000.0 - config.roundtrip_fee_bps
            exit_reason = "horizon_close"
            for future_idx in range(idx + 1, exit_idx + 1):
                low_gross_bps = (float(frame.at[future_idx, "low"]) / entry_price - 1.0) * 10000.0
                high_gross_bps = (float(frame.at[future_idx, "high"]) / entry_price - 1.0) * 10000.0
                if low_gross_bps <= -config.stop_loss_bps:
                    exit_price = entry_price * (1.0 - config.stop_loss_bps / 10000.0)
                    exit_ts = frame.at[future_idx, "timestamp"]
                    net_bps = -config.stop_loss_bps - config.roundtrip_fee_bps
                    exit_reason = "stop_loss"
                    break
                if high_gross_bps >= target_gross_bps:
                    exit_price = entry_price * (1.0 + target_gross_bps / 10000.0)
                    exit_ts = frame.at[future_idx, "timestamp"]
                    net_bps = target_net_bps
                    exit_reason = "predicted_limit"
                    break
        else:
            exit_price = float(frame.at[exit_idx, "close"])
            exit_ts = frame.at[exit_idx, "timestamp"]
            net_bps = (exit_price / entry_price - 1.0) * 10000.0 - config.roundtrip_fee_bps
        rows.append(
            {
                "entry_timestamp": ts,
                "exit_timestamp": exit_ts,
                "symbol": symbol,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "predicted_peak_offset_hours": int(row.predicted_peak_offset_hours),
                "entry_probability": float(row.entry_probability),
                "predicted_peak_net_bps": float(row.predicted_peak_net_bps),
                "actual_future_peak_net_bps": float(row.future_peak_net_bps),
                "actual_exit_close_net_bps_at_peak_hour": float(
                    row.future_exit_close_net_bps_at_peak_hour
                ),
                "net_bps": float(net_bps),
                "exit_reason": exit_reason,
                "is_win": bool(net_bps > 0.0),
                "ret_24h_bps": float(row.ret_24h_bps),
                "position_24h": float(row.position_24h),
            }
        )
        next_allowed_ts = pd.Timestamp(exit_ts)
        trades_by_day[day] = trades_by_day.get(day, 0) + 1
    trades = pd.DataFrame(rows)
    if not trades.empty:
        trades["cum_net_bps"] = trades["net_bps"].cumsum()
    return trades


def _choose_thresholds(
    predictions: pd.DataFrame,
    candles: pd.DataFrame,
    config: DipPeakConfig,
) -> dict[str, float]:
    best: tuple[float, dict[str, float]] | None = None
    for min_probability in config.min_entry_probability_grid:
        for min_predicted in config.min_predicted_net_bps_grid:
            trades = _simulate_predictions(
                predictions,
                candles,
                min_entry_probability=min_probability,
                min_predicted_net_bps=min_predicted,
                config=config,
            )
            fills = len(trades)
            total = float(trades["net_bps"].sum()) if fills else 0.0
            win_rate = float(trades["is_win"].mean()) if fills else 0.0
            score = total + 150.0 * win_rate - max(0, 20 - fills) * 20.0
            candidate = {
                "min_entry_probability": float(min_probability),
                "min_predicted_net_bps": float(min_predicted),
                "calibration_fills": float(fills),
                "calibration_return_bps": total,
                "calibration_win_rate": win_rate,
                "calibration_score": score,
            }
            if best is None or score > best[0]:
                best = (score, candidate)
    if best is None:
        return {
            "min_entry_probability": 0.6,
            "min_predicted_net_bps": 30.0,
            "calibration_fills": 0.0,
            "calibration_return_bps": 0.0,
            "calibration_win_rate": 0.0,
            "calibration_score": -float("inf"),
        }
    return best[1]


def _classification_auc(frame: pd.DataFrame) -> float | None:
    if frame["entry_success"].nunique() < 2:
        return None
    return float(roc_auc_score(frame["entry_success"].astype(int), frame["entry_probability"]))


def _hold_bps(candles: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> float | None:
    values: list[float] = []
    for _, frame in candles.groupby("symbol"):
        sample = frame[(frame["timestamp"] >= start) & (frame["timestamp"] <= end)]
        if len(sample) >= 2:
            values.append((float(sample["close"].iloc[-1]) / float(sample["close"].iloc[0]) - 1.0) * 10000.0)
    return float(np.mean(values)) if values else None


def _write_trade_plot(trades: pd.DataFrame, path: Path) -> None:
    if trades.empty:
        return
    plot_frame = trades.copy()
    plot_frame["entry_timestamp"] = pd.to_datetime(plot_frame["entry_timestamp"], utc=True)
    width, height = 960, 420
    left, right, top, bottom = 70, 24, 42, 56
    xs = plot_frame["entry_timestamp"].astype("int64").to_numpy(float)
    ys = plot_frame["cum_net_bps"].astype(float).to_numpy(float)
    if len(xs) == 0:
        return
    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = min(float(ys.min()), 0.0), max(float(ys.max()), 0.0)
    if x_max == x_min:
        x_max = x_min + 1.0
    if y_max == y_min:
        y_max = y_min + 1.0
    plot_w = width - left - right
    plot_h = height - top - bottom

    def scale_x(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_w

    def scale_y(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * plot_h

    zero_y = scale_y(0.0)
    points: list[str] = []
    for row, x_value, y_value in zip(plot_frame.itertuples(index=False), xs, ys, strict=False):
        color = "#15803d" if float(row.net_bps) > 0.0 else "#b91c1c"
        title = (
            f"{row.entry_timestamp} {row.symbol} "
            f"net={float(row.net_bps):.2f}bps cum={float(row.cum_net_bps):.2f}bps"
        )
        points.append(
            f'<circle cx="{scale_x(float(x_value)):.2f}" cy="{scale_y(float(y_value)):.2f}" '
            f'r="4.5" fill="{color}"><title>{escape(title)}</title></circle>'
        )
    start_label = plot_frame["entry_timestamp"].iloc[0].strftime("%Y-%m-%d")
    end_label = plot_frame["entry_timestamp"].iloc[-1].strftime("%Y-%m-%d")
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="{left}" y="24" font-family="Arial, sans-serif" font-size="16" font-weight="700" fill="#0f172a">Cross-pair dip/peak ML validation trades</text>
  <line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#94a3b8"/>
  <line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#94a3b8"/>
  <line x1="{left}" y1="{zero_y:.2f}" x2="{width-right}" y2="{zero_y:.2f}" stroke="#475569" stroke-width="0.8"/>
  <text x="12" y="{top+6}" font-family="Arial, sans-serif" font-size="12" fill="#475569">{y_max:.0f} bps</text>
  <text x="12" y="{height-bottom}" font-family="Arial, sans-serif" font-size="12" fill="#475569">{y_min:.0f} bps</text>
  <text x="{left}" y="{height-22}" font-family="Arial, sans-serif" font-size="12" fill="#475569">{escape(start_label)}</text>
  <text x="{width-right-76}" y="{height-22}" font-family="Arial, sans-serif" font-size="12" fill="#475569">{escape(end_label)}</text>
  <text x="{width-238}" y="24" font-family="Arial, sans-serif" font-size="12" fill="#15803d">green = win</text>
  <text x="{width-140}" y="24" font-family="Arial, sans-serif" font-size="12" fill="#b91c1c">red = loss</text>
  {''.join(points)}
</svg>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg, encoding="utf-8")


def run_dip_peak_research(
    *,
    candle_dir: str | Path,
    out_dir: str | Path,
    interval: str = "1h",
    symbols: list[str] | None = None,
    config: DipPeakConfig | None = None,
    write_plot: bool = True,
) -> dict[str, Any]:
    config = config or DipPeakConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    candles = load_compact_candles(candle_dir, interval=interval, symbols=symbols)
    end = pd.Timestamp(candles["timestamp"].max()).tz_convert("UTC")
    validation_start = end - pd.Timedelta(days=30.4375 * config.validation_months)
    train_start = validation_start - pd.Timedelta(days=30.4375 * config.train_months)
    calibration_start = validation_start - pd.Timedelta(days=30.4375 * config.calibration_months)
    candles = candles[(candles["timestamp"] >= train_start - pd.Timedelta(days=10)) & (candles["timestamp"] <= end)].copy()
    dataset = build_dip_peak_dataset(candles, config)
    train_full = dataset[(dataset["timestamp"] >= train_start) & (dataset["timestamp"] < validation_start)].copy()
    model_train = train_full[train_full["timestamp"] < calibration_start].copy()
    calibration = train_full[train_full["timestamp"] >= calibration_start].copy()
    validation = dataset[(dataset["timestamp"] >= validation_start) & (dataset["timestamp"] <= end)].copy()
    if len(model_train) < 100 or len(calibration) < 20 or len(validation) < 20:
        raise ValueError(
            "not enough dip candidates for 24m train / calibration / 3m validation split: "
            f"model_train={len(model_train)} calibration={len(calibration)} validation={len(validation)}"
        )
    inner_models = _fit_models(model_train, config)
    calibration_predictions = _predict(calibration, inner_models, config)
    threshold = _choose_thresholds(calibration_predictions, candles, config)
    final_models = _fit_models(train_full, config)
    validation_predictions = _predict(validation, final_models, config)
    trades = _simulate_predictions(
        validation_predictions,
        candles,
        min_entry_probability=threshold["min_entry_probability"],
        min_predicted_net_bps=threshold["min_predicted_net_bps"],
        config=config,
    )
    model_dir = out / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_models["entry"], model_dir / "entry_classifier.joblib")
    joblib.dump(final_models["peak_return"], model_dir / "peak_return_regressor.joblib")
    joblib.dump(final_models["peak_offset"], model_dir / "peak_offset_regressor.joblib")
    validation_predictions.to_csv(out / "validation_predictions.csv", index=False)
    trades.to_csv(out / "validation_trades.csv", index=False)
    if write_plot:
        _write_trade_plot(trades, out / "validation_trade_dots.svg")
    dataset_manifest = {
        "rows": int(len(dataset)),
        "train_rows": int(len(train_full)),
        "model_train_rows": int(len(model_train)),
        "calibration_rows": int(len(calibration)),
        "validation_rows": int(len(validation)),
        "feature_columns": FEATURE_COLUMNS,
    }
    (out / "dataset_manifest.json").write_text(json.dumps(dataset_manifest, indent=2), encoding="utf-8")
    fills = int(len(trades))
    wins = int(trades["is_win"].sum()) if fills else 0
    total_return = float(trades["net_bps"].sum()) if fills else 0.0
    equal_hold = _hold_bps(candles, validation_start, end)
    summary = {
        "strategy": "cross_pair_dip_peak_ml",
        "source_kind": "compact_1h_candles",
        "candle_dir": str(candle_dir),
        "interval": interval,
        "symbol_count": int(candles["symbol"].nunique()),
        "symbols": sorted(candles["symbol"].unique().tolist()),
        "split": {
            "train_start": train_start.isoformat(),
            "calibration_start": calibration_start.isoformat(),
            "validation_start": validation_start.isoformat(),
            "validation_end": end.isoformat(),
            "train_months": config.train_months,
            "validation_months": config.validation_months,
            "calibration_months": config.calibration_months,
        },
        "config": asdict(config),
        "dataset": dataset_manifest,
        "threshold": threshold,
        "metrics": {
            "calibration_auc": _classification_auc(calibration_predictions),
            "validation_auc": _classification_auc(validation_predictions),
            "validation_peak_return_mae_bps": float(
                mean_absolute_error(
                    validation_predictions["future_peak_net_bps"],
                    validation_predictions["predicted_peak_net_bps"],
                )
            ),
            "validation_peak_offset_mae_hours": float(
                mean_absolute_error(
                    validation_predictions["future_peak_offset_hours"],
                    validation_predictions["predicted_peak_offset_hours"],
                )
            ),
        },
        "paper_trades": {
            "fills": fills,
            "wins": wins,
            "losses": fills - wins,
            "win_rate": float(wins / fills) if fills else 0.0,
            "return_bps": total_return,
            "avg_net_bps": float(total_return / fills) if fills else 0.0,
            "equal_weight_hold_bps": equal_hold,
            "return_minus_equal_hold_bps": total_return - equal_hold if equal_hold is not None else None,
        },
        "artifacts": {
            "validation_predictions_csv": str(out / "validation_predictions.csv"),
            "validation_trades_csv": str(out / "validation_trades.csv"),
            "validation_trade_plot": str(out / "validation_trade_dots.svg"),
            "dataset_manifest": str(out / "dataset_manifest.json"),
            "models": str(model_dir),
        },
        "note": "Research-only dip/peak ML paper simulation; not live trading evidence or halal approval.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return summary


def optimize_dip_peak_research(
    *,
    candle_dir: str | Path,
    out_dir: str | Path,
    interval: str = "1h",
    symbols: list[str] | None = None,
    base_config: DipPeakConfig | None = None,
    search: DipPeakSearchSpace | None = None,
    max_trials: int | None = 24,
) -> dict[str, Any]:
    base_config = base_config or DipPeakConfig()
    search = search or DipPeakSearchSpace()
    out = Path(out_dir)
    trials_dir = out / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)
    trial_rows: list[dict[str, Any]] = []
    best: tuple[float, dict[str, Any], Path] | None = None
    trial_id = 0
    for horizon_hours in search.horizon_hours:
        for min_exit_net_bps in search.min_exit_net_bps:
            for max_position in search.max_position_24h:
                for max_confirmed in search.max_confirmed_position_24h:
                    if max_confirmed < max_position:
                        continue
                    for min_success in search.min_success_net_bps:
                        for max_drawdown in search.max_success_drawdown_bps:
                            for stop_loss in search.stop_loss_bps:
                                for max_trades in search.max_trades_per_day:
                                    if max_trials is not None and trial_id >= max_trials:
                                        break
                                    config = DipPeakConfig(
                                        train_months=base_config.train_months,
                                        validation_months=base_config.validation_months,
                                        calibration_months=base_config.calibration_months,
                                        horizon_hours=horizon_hours,
                                        confirmation_hours=base_config.confirmation_hours,
                                        max_position_24h=max_position,
                                        max_confirmed_position_24h=max_confirmed,
                                        min_success_net_bps=min_success,
                                        max_success_drawdown_bps=max_drawdown,
                                        roundtrip_fee_bps=base_config.roundtrip_fee_bps,
                                        stop_loss_bps=stop_loss,
                                        min_exit_net_bps=min_exit_net_bps,
                                        exit_mode=base_config.exit_mode,
                                        min_entry_probability_grid=base_config.min_entry_probability_grid,
                                        min_predicted_net_bps_grid=base_config.min_predicted_net_bps_grid,
                                        max_trades_per_day=max_trades,
                                        seed=base_config.seed,
                                    )
                                    trial_path = trials_dir / f"trial_{trial_id:03d}"
                                    try:
                                        summary = run_dip_peak_research(
                                            candle_dir=candle_dir,
                                            out_dir=trial_path,
                                            interval=interval,
                                            symbols=symbols,
                                            config=config,
                                            write_plot=False,
                                        )
                                    except ValueError as exc:
                                        trial_rows.append(
                                            {
                                                "trial": trial_id,
                                                "status": "skipped",
                                                "error": str(exc),
                                                **asdict(config),
                                            }
                                        )
                                        trial_id += 1
                                        continue
                                    trades = summary["paper_trades"]
                                    threshold = summary["threshold"]
                                    score = (
                                        float(trades["return_bps"])
                                        + 200.0 * float(trades["win_rate"])
                                        - max(0, 12 - int(trades["fills"])) * 15.0
                                    )
                                    row = {
                                        "trial": trial_id,
                                        "status": "ok",
                                        "validation_score": score,
                                        "validation_return_bps": trades["return_bps"],
                                        "validation_fills": trades["fills"],
                                        "validation_win_rate": trades["win_rate"],
                                        "validation_avg_net_bps": trades["avg_net_bps"],
                                        "return_minus_equal_hold_bps": trades["return_minus_equal_hold_bps"],
                                        "calibration_return_bps": threshold["calibration_return_bps"],
                                        "calibration_fills": threshold["calibration_fills"],
                                        "calibration_win_rate": threshold["calibration_win_rate"],
                                        "min_entry_probability": threshold["min_entry_probability"],
                                        "min_predicted_net_bps": threshold["min_predicted_net_bps"],
                                        **asdict(config),
                                    }
                                    trial_rows.append(row)
                                    if best is None or score > best[0]:
                                        best = (score, summary, trial_path)
                                    trial_id += 1
                                if max_trials is not None and trial_id >= max_trials:
                                    break
                            if max_trials is not None and trial_id >= max_trials:
                                break
                        if max_trials is not None and trial_id >= max_trials:
                            break
                    if max_trials is not None and trial_id >= max_trials:
                        break
                if max_trials is not None and trial_id >= max_trials:
                    break
            if max_trials is not None and trial_id >= max_trials:
                break
        if max_trials is not None and trial_id >= max_trials:
            break
    trials = pd.DataFrame(trial_rows)
    trials_csv = out / "optimizer_trials.csv"
    trials.to_csv(trials_csv, index=False)
    if best is None:
        raise ValueError("dip/peak optimizer found no feasible trial")
    _, selected_summary, selected_path = best
    selected_out = out / "selected"
    if selected_out.exists():
        shutil.rmtree(selected_out)
    shutil.copytree(selected_path, selected_out)
    _write_trade_plot(pd.read_csv(selected_out / "validation_trades.csv"), selected_out / "validation_trade_dots.svg")
    selected_summary = json.loads((selected_out / "summary.json").read_text(encoding="utf-8"))
    selected_summary["artifacts"] = {
        "validation_predictions_csv": str(selected_out / "validation_predictions.csv"),
        "validation_trades_csv": str(selected_out / "validation_trades.csv"),
        "validation_trade_plot": str(selected_out / "validation_trade_dots.svg"),
        "dataset_manifest": str(selected_out / "dataset_manifest.json"),
        "models": str(selected_out / "models"),
        "optimizer_trials_csv": str(trials_csv),
        "selected_dir": str(selected_out),
    }
    selected_summary["optimizer"] = {
        "selection": "best validation score after calibration-selected thresholds; use as research, not proof",
        "trials": int(len(trials)),
        "ok_trials": int((trials["status"] == "ok").sum()) if "status" in trials else 0,
        "search_space": asdict(search),
    }
    (out / "summary.json").write_text(
        json.dumps(selected_summary, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    (selected_out / "summary.json").write_text(
        json.dumps(selected_summary, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    return selected_summary
