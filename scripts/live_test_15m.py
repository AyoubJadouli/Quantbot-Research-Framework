from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import joblib
import pandas as pd
import yaml
from rich.align import Align
from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from quantbot.adapters.binance_public.klines import BinancePublicKlineClient
from quantbot.research.dip_peak_15m import (
    FEATURE_COLUMNS_15M,
    DipPeak15mConfig,
    _add_symbol_features,
)


@dataclass
class RotationConfig:
    formation_days: int
    min_formation_bars: int
    min_market_return_bps: float
    min_symbol_return_bps: float
    max_entries_per_month: int
    hold_days: int
    stop_loss_bps: float | None
    roundtrip_fee_bps: float


@dataclass
class RuntimeConfig:
    strategy_mode: str
    starting_cash_usdt: float
    refresh_seconds: float
    history_limit: int
    interval: str
    rest_base: str
    symbols: list[str]
    summary_path: Path
    model_dir: Path
    max_trades_per_day: int
    min_entry_probability: float
    min_predicted_net_bps: float
    min_exit_net_bps: float
    stop_loss_bps: float
    timeout_hours: float
    rotation: RotationConfig


@dataclass
class Position:
    symbol: str
    entry_time: pd.Timestamp
    entry_price: float
    qty: float
    entry_value_usdt: float
    target_net_bps: float
    stop_loss_bps: float
    timeout_time: pd.Timestamp


@dataclass
class PaperState:
    starting_cash_usdt: float
    cash_usdt: float
    position: Position | None = None
    closed_trades: list[dict[str, Any]] = field(default_factory=list)
    daily_entries: dict[str, int] = field(default_factory=dict)
    last_action_timestamp: pd.Timestamp | None = None
    status: str = "starting"
    last_error: str | None = None


def _load_runtime_config(path: Path) -> tuple[RuntimeConfig, dict[str, Any]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    strategy_mode = str(raw.get("strategy_mode", "dip_peak_15m"))
    model_raw = raw.get("model") or {}
    summary_path = Path(model_raw.get("summary_path", "labs/results/dip_peak_15m_4h_6h_8h_optimizer/selected/summary.json"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    model_dir = Path(model_raw.get("model_dir", (summary.get("artifacts") or {}).get("models", ".")))
    paper_rules = raw.get("paper_rules") or {}
    selected_config = summary.get("config") or {}
    threshold = summary.get("threshold") or {}
    rotation_raw = raw.get("rotation") or {}
    formation_days = int(rotation_raw.get("formation_days", 60))
    rotation = RotationConfig(
        formation_days=formation_days,
        min_formation_bars=int(rotation_raw.get("min_formation_bars", max(20, int(formation_days * 0.7)))),
        min_market_return_bps=float(rotation_raw.get("min_market_return_bps", 0.0)),
        min_symbol_return_bps=float(rotation_raw.get("min_symbol_return_bps", 0.0)),
        max_entries_per_month=int(rotation_raw.get("max_entries_per_month", 1)),
        hold_days=int(rotation_raw.get("hold_days", 30)),
        stop_loss_bps=(
            None
            if rotation_raw.get("stop_loss_bps") is None
            else float(rotation_raw["stop_loss_bps"])
        ),
        roundtrip_fee_bps=float(rotation_raw.get("roundtrip_fee_bps", selected_config.get("roundtrip_fee_bps", 20.0))),
    )
    max_trades_per_day = paper_rules.get("max_trades_per_day")
    if max_trades_per_day is None:
        max_trades_per_day = selected_config.get("max_trades_per_day", 1)
    cfg = RuntimeConfig(
        strategy_mode=strategy_mode,
        starting_cash_usdt=float(raw.get("starting_cash_usdt", 100.0)),
        refresh_seconds=float(raw.get("refresh_seconds", 30.0)),
        history_limit=int(raw.get("history_limit", 320)),
        interval=str(raw.get("interval", "15m")),
        rest_base=str(raw.get("rest_base", "https://data-api.binance.vision")),
        symbols=[str(symbol).upper() for symbol in raw.get("symbols", summary.get("symbols", []))],
        summary_path=summary_path,
        model_dir=model_dir,
        max_trades_per_day=int(max_trades_per_day),
        min_entry_probability=float(
            paper_rules.get("min_entry_probability")
            if paper_rules.get("min_entry_probability") is not None
            else threshold.get("min_entry_probability", 1.0)
        ),
        min_predicted_net_bps=float(
            paper_rules.get("min_predicted_net_bps")
            if paper_rules.get("min_predicted_net_bps") is not None
            else threshold.get("min_predicted_net_bps", 0.0)
        ),
        min_exit_net_bps=float(
            paper_rules.get("min_exit_net_bps")
            if paper_rules.get("min_exit_net_bps") is not None
            else selected_config.get("min_exit_net_bps", 0.0)
        ),
        stop_loss_bps=float(
            paper_rules.get("stop_loss_bps")
            if paper_rules.get("stop_loss_bps") is not None
            else selected_config.get("stop_loss_bps", 0.0)
        ),
        timeout_hours=float(
            paper_rules.get("timeout_hours")
            if paper_rules.get("timeout_hours") is not None
            else selected_config.get("timeout_hours", 0.0)
        ),
        rotation=rotation,
    )
    if not cfg.symbols:
        raise ValueError("live-test config must define at least one symbol")
    return cfg, summary


def _model_config(summary: dict[str, Any]) -> DipPeak15mConfig:
    config = summary["config"]
    allowed = {field.name for field in DipPeak15mConfig.__dataclass_fields__.values()}
    return DipPeak15mConfig(**{key: value for key, value in config.items() if key in allowed})


def _load_models(model_dir: Path) -> dict[str, Any]:
    return {
        "entry": joblib.load(model_dir / "entry_classifier.joblib"),
        "peak_return": joblib.load(model_dir / "peak_return_regressor.joblib"),
        "peak_offset": joblib.load(model_dir / "peak_offset_regressor.joblib"),
    }


def _fetch_candles(
    client: BinancePublicKlineClient,
    symbols: list[str],
    *,
    interval: str,
    limit: int,
) -> pd.DataFrame:
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    frames: list[pd.DataFrame] = []
    for symbol in symbols:
        rows = client.klines(symbol=symbol, interval=interval, limit=limit)
        if not rows:
            continue
        frame = pd.DataFrame(
            rows,
            columns=[
                "open_time",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "close_time",
                "quote_volume",
                "trade_count",
                "taker_buy_base_volume",
                "taker_buy_quote_volume",
                "ignore",
            ],
        )
        frame = frame[frame["close_time"].astype("int64") <= now_ms].copy()
        if frame.empty:
            continue
        frame["timestamp"] = pd.to_datetime(frame["open_time"].astype("int64"), unit="ms", utc=True)
        for column in ("open", "high", "low", "close", "quote_volume"):
            frame[column] = frame[column].astype(float)
        frame["symbol"] = symbol
        frames.append(frame[["timestamp", "symbol", "open", "high", "low", "close", "quote_volume"]])
    if not frames:
        raise RuntimeError("no complete candles returned from Binance public data")
    return pd.concat(frames, ignore_index=True).sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def _latest_predictions(
    candles: pd.DataFrame,
    *,
    models: dict[str, Any],
    model_config: DipPeak15mConfig,
) -> pd.DataFrame:
    frames = [_add_symbol_features(frame, model_config) for _, frame in candles.groupby("symbol")]
    data = pd.concat(frames, ignore_index=True).sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    for rank_col, source in {
        "x_ret_4h_rank": "ret_4h_bps",
        "x_volume_z_rank": "volume_z_4h",
        "x_position_4h_rank": "position_4h",
        "x_drawdown_rank": "drawdown_from_4h_high_bps",
    }.items():
        data[rank_col] = data.groupby("timestamp")[source].rank(pct=True)
    latest_ts = data["timestamp"].max()
    latest = data[data["timestamp"] == latest_ts].copy()
    for column in FEATURE_COLUMNS_15M:
        latest[column] = latest[column].replace([float("inf"), -float("inf")], pd.NA).fillna(0.0)
    x = latest[FEATURE_COLUMNS_15M]
    latest["entry_probability"] = models["entry"].predict_proba(x)[:, 1]
    latest["predicted_peak_net_bps"] = models["peak_return"].predict(x)
    latest["predicted_peak_offset_bars"] = models["peak_offset"].predict(x).round().clip(1, model_config.peak_window_bars).astype(int)
    latest["predicted_peak_offset_minutes"] = latest["predicted_peak_offset_bars"] * model_config.interval_minutes
    latest["model_score"] = latest["entry_probability"] * latest["predicted_peak_net_bps"].clip(lower=0.0)
    return latest.sort_values("model_score", ascending=False).reset_index(drop=True)


def _latest_rotation_predictions(candles: pd.DataFrame, *, cfg: RuntimeConfig) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    lookback = pd.Timedelta(days=cfg.rotation.formation_days)
    for symbol, frame in candles.groupby("symbol"):
        ordered = frame.sort_values("timestamp").reset_index(drop=True)
        if ordered.empty:
            continue
        latest = ordered.iloc[-1]
        latest_ts = pd.Timestamp(latest["timestamp"])
        window = ordered[ordered["timestamp"] >= latest_ts - lookback].copy()
        history_bars = len(window)
        if history_bars < cfg.rotation.min_formation_bars:
            formation_bps = float("nan")
            predicted_net_bps = float("nan")
        else:
            start_close = float(window.iloc[0]["close"])
            end_close = float(latest["close"])
            formation_bps = (end_close / start_close - 1.0) * 10000.0
            predicted_net_bps = formation_bps - cfg.rotation.roundtrip_fee_bps
        rows.append(
            {
                "timestamp": latest_ts,
                "symbol": symbol,
                "close": float(latest["close"]),
                "formation_return_bps": formation_bps,
                "predicted_peak_net_bps": predicted_net_bps,
                "predicted_peak_offset_minutes": cfg.rotation.hold_days * 24 * 60,
                "history_bars": history_bars,
                "entry_probability": 0.0,
                "model_score": 0.0,
                "position_4h": 0.0,
                "market_return_bps": float("nan"),
                "eligible": False,
            }
        )
    if not rows:
        return pd.DataFrame()
    latest = pd.DataFrame(rows)
    valid = latest[latest["formation_return_bps"].notna()].copy()
    if valid.empty:
        return latest.sort_values("symbol").reset_index(drop=True)
    market_return_bps = float(valid["formation_return_bps"].mean())
    latest["market_return_bps"] = market_return_bps
    latest["eligible"] = (
        latest["formation_return_bps"].notna()
        & (market_return_bps >= cfg.rotation.min_market_return_bps)
        & (latest["formation_return_bps"] >= cfg.rotation.min_symbol_return_bps)
    )
    latest["entry_probability"] = latest["eligible"].map({True: 1.0, False: 0.0})
    latest["model_score"] = latest["predicted_peak_net_bps"].fillna(-1e9)
    return latest.sort_values("model_score", ascending=False).reset_index(drop=True)


def _current_price(candles: pd.DataFrame, symbol: str) -> tuple[pd.Timestamp, float, float, float]:
    frame = candles[candles["symbol"] == symbol].sort_values("timestamp")
    row = frame.iloc[-1]
    return pd.Timestamp(row["timestamp"]), float(row["close"]), float(row["high"]), float(row["low"])


def _exit_position(
    state: PaperState,
    *,
    exit_time: pd.Timestamp,
    exit_price: float,
    reason: str,
    fee_bps: float,
) -> None:
    if state.position is None:
        return
    position = state.position
    gross_bps = (exit_price / position.entry_price - 1.0) * 10000.0
    net_bps = gross_bps - fee_bps
    exit_value = position.entry_value_usdt * (1.0 + net_bps / 10000.0)
    state.cash_usdt = max(exit_value, 0.0)
    state.closed_trades.append(
        {
            "symbol": position.symbol,
            "entry_time": position.entry_time,
            "exit_time": exit_time,
            "entry_price": position.entry_price,
            "exit_price": exit_price,
            "gross_bps": gross_bps,
            "net_bps": net_bps,
            "pnl_usdt": state.cash_usdt - position.entry_value_usdt,
            "is_win": net_bps > 0.0,
            "reason": reason,
        }
    )
    state.status = f"closed {position.symbol} via {reason}"
    state.last_action_timestamp = exit_time
    state.position = None


def _update_paper_state(
    state: PaperState,
    *,
    candles: pd.DataFrame,
    predictions: pd.DataFrame,
    cfg: RuntimeConfig,
    model_config: DipPeak15mConfig,
) -> None:
    fee_bps = model_config.roundtrip_fee_bps
    if state.position is not None:
        ts, close, high, low = _current_price(candles, state.position.symbol)
        stop_price = state.position.entry_price * (1.0 - state.position.stop_loss_bps / 10000.0)
        target_price = state.position.entry_price * (1.0 + (state.position.target_net_bps + fee_bps) / 10000.0)
        if low <= stop_price:
            _exit_position(state, exit_time=ts, exit_price=stop_price, reason="stop_loss", fee_bps=fee_bps)
        elif high >= target_price:
            _exit_position(state, exit_time=ts, exit_price=target_price, reason="predicted_limit", fee_bps=fee_bps)
        elif ts >= state.position.timeout_time:
            _exit_position(state, exit_time=ts, exit_price=close, reason="timeout_close", fee_bps=fee_bps)
        else:
            state.status = f"holding {state.position.symbol}"
        return
    if state.cash_usdt <= 0:
        state.status = "cash depleted"
        return
    eligible = predictions[
        (predictions["entry_probability"] >= cfg.min_entry_probability)
        & (predictions["predicted_peak_net_bps"] >= cfg.min_predicted_net_bps)
    ].copy()
    if eligible.empty:
        state.status = "waiting for signal"
        return
    best = eligible.sort_values("model_score", ascending=False).iloc[0]
    ts = pd.Timestamp(best["timestamp"])
    if state.last_action_timestamp is not None and ts <= state.last_action_timestamp:
        state.status = "waiting for new candle"
        return
    day_key = ts.floor("D").isoformat()
    if state.daily_entries.get(day_key, 0) >= cfg.max_trades_per_day:
        state.status = "daily paper trade limit reached"
        return
    entry_price = float(best["close"])
    entry_value = state.cash_usdt
    qty = entry_value / entry_price
    target_net_bps = max(float(best["predicted_peak_net_bps"]), cfg.min_predicted_net_bps, cfg.min_exit_net_bps)
    state.position = Position(
        symbol=str(best["symbol"]),
        entry_time=ts,
        entry_price=entry_price,
        qty=qty,
        entry_value_usdt=entry_value,
        target_net_bps=target_net_bps,
        stop_loss_bps=cfg.stop_loss_bps,
        timeout_time=ts + pd.Timedelta(hours=cfg.timeout_hours),
    )
    state.cash_usdt = 0.0
    state.daily_entries[day_key] = state.daily_entries.get(day_key, 0) + 1
    state.status = f"opened paper {state.position.symbol}"
    state.last_action_timestamp = ts


def _update_rotation_paper_state(
    state: PaperState,
    *,
    candles: pd.DataFrame,
    predictions: pd.DataFrame,
    cfg: RuntimeConfig,
) -> None:
    fee_bps = cfg.rotation.roundtrip_fee_bps
    if state.position is not None:
        ts, close, _, low = _current_price(candles, state.position.symbol)
        if cfg.rotation.stop_loss_bps is not None:
            stop_price = state.position.entry_price * (1.0 - cfg.rotation.stop_loss_bps / 10000.0)
            if low <= stop_price:
                _exit_position(state, exit_time=ts, exit_price=stop_price, reason="rotation_stop_loss", fee_bps=fee_bps)
                return
        if ts >= state.position.timeout_time:
            _exit_position(state, exit_time=ts, exit_price=close, reason="monthly_rotation_hold_close", fee_bps=fee_bps)
        else:
            state.status = f"holding {state.position.symbol}"
        return
    if state.cash_usdt <= 0:
        state.status = "cash depleted"
        return
    if predictions.empty or predictions["formation_return_bps"].notna().sum() == 0:
        state.status = "insufficient rotation history"
        return
    eligible = predictions[predictions["eligible"]].copy()
    if eligible.empty:
        market_return = float(predictions["market_return_bps"].dropna().iloc[0]) if predictions["market_return_bps"].notna().any() else float("nan")
        state.status = f"rotation guard no-trade market={market_return:.2f} bps"
        return
    best = eligible.sort_values("model_score", ascending=False).iloc[0]
    ts = pd.Timestamp(best["timestamp"])
    month_key = ts.strftime("%Y-%m")
    if state.daily_entries.get(month_key, 0) >= cfg.rotation.max_entries_per_month:
        state.status = "monthly paper trade limit reached"
        return
    if state.last_action_timestamp is not None and ts <= state.last_action_timestamp:
        state.status = "waiting for new rotation candle"
        return
    entry_price = float(best["close"])
    entry_value = state.cash_usdt
    state.position = Position(
        symbol=str(best["symbol"]),
        entry_time=ts,
        entry_price=entry_price,
        qty=entry_value / entry_price,
        entry_value_usdt=entry_value,
        target_net_bps=float(best["predicted_peak_net_bps"]),
        stop_loss_bps=cfg.rotation.stop_loss_bps or 0.0,
        timeout_time=ts + pd.Timedelta(days=cfg.rotation.hold_days),
    )
    state.cash_usdt = 0.0
    state.daily_entries[month_key] = state.daily_entries.get(month_key, 0) + 1
    state.status = f"opened rotation paper {state.position.symbol}"
    state.last_action_timestamp = ts


def _equity(state: PaperState, candles: pd.DataFrame, roundtrip_fee_bps: float) -> tuple[float, float]:
    if state.position is None:
        return state.cash_usdt, 0.0
    _, close, _, _ = _current_price(candles, state.position.symbol)
    gross_bps = (close / state.position.entry_price - 1.0) * 10000.0
    net_bps = gross_bps - roundtrip_fee_bps
    equity = state.position.entry_value_usdt * (1.0 + net_bps / 10000.0)
    return equity, net_bps


def _bps_summary(state: PaperState) -> tuple[float, float, int, int]:
    gross = sum(float(trade["gross_bps"]) for trade in state.closed_trades)
    net = sum(float(trade["net_bps"]) for trade in state.closed_trades)
    wins = sum(1 for trade in state.closed_trades if trade["is_win"])
    losses = len(state.closed_trades) - wins
    return gross, net, wins, losses


def _ascii_curve(values: list[float], width: int = 48) -> str:
    if not values:
        return "no closed trades yet"
    sample = values[-width:]
    min_value = min(sample)
    max_value = max(sample)
    if max_value == min_value:
        return "#" * len(sample)
    chars = "._-=+*#%@"
    out = []
    for value in sample:
        idx = int((value - min_value) / (max_value - min_value) * (len(chars) - 1))
        out.append(chars[idx])
    return "".join(out)


def _render(
    *,
    state: PaperState,
    predictions: pd.DataFrame | None,
    candles: pd.DataFrame | None,
    cfg: RuntimeConfig,
    roundtrip_fee_bps: float,
    started_at: datetime,
) -> Group:
    now = datetime.now(timezone.utc)
    equity, open_net_bps = _equity(state, candles, roundtrip_fee_bps) if candles is not None else (state.cash_usdt, 0.0)
    realized_gross, realized_net, wins, losses = _bps_summary(state)
    total_net_bps = (equity / state.starting_cash_usdt - 1.0) * 10000.0

    summary = Table.grid(expand=True)
    summary.add_column(justify="left")
    summary.add_column(justify="right")
    summary.add_row("Mode", "[bold yellow]PAPER LIVE TEST - NO ORDERS[/bold yellow]")
    summary.add_row("Strategy", cfg.strategy_mode)
    summary.add_row("Started", started_at.strftime("%Y-%m-%d %H:%M:%S UTC"))
    summary.add_row("Updated", now.strftime("%Y-%m-%d %H:%M:%S UTC"))
    summary.add_row("Status", state.status)
    if state.last_error:
        summary.add_row("Last error", f"[red]{state.last_error}[/red]")

    metrics = Table(title="Paper Account", expand=True)
    for column in ("Start", "Equity", "Wins", "Losses", "Gross bps", "Net bps", "Open net bps"):
        metrics.add_column(column, justify="right")
    metrics.add_row(
        f"{state.starting_cash_usdt:.2f} USDT",
        f"{equity:.2f} USDT",
        f"[green]{wins}[/green]",
        f"[red]{losses}[/red]",
        f"{realized_gross:.2f}",
        f"[{'green' if total_net_bps >= 0 else 'red'}]{total_net_bps:.2f}[/]",
        f"[{'green' if open_net_bps >= 0 else 'red'}]{open_net_bps:.2f}[/]",
    )

    position_table = Table(title="Open Position", expand=True)
    for column in ("Symbol", "Entry", "Qty", "Target net", "Stop", "Timeout"):
        position_table.add_column(column, justify="right")
    if state.position is None:
        position_table.add_row("-", "-", "-", "-", "-", "-")
    else:
        stop_text = "-" if state.position.stop_loss_bps <= 0 else f"{state.position.stop_loss_bps:.2f}"
        position_table.add_row(
            state.position.symbol,
            f"{state.position.entry_price:.8g}",
            f"{state.position.qty:.8f}",
            f"{state.position.target_net_bps:.2f}",
            stop_text,
            state.position.timeout_time.strftime("%m-%d %H:%M UTC"),
        )

    signal_table = Table(title="Latest Signals", expand=True)
    if cfg.strategy_mode == "guarded_monthly_rotation":
        for column in ("Rank", "Symbol", "Price", "Form bps", "Market bps", "Eligible", "Score", "Bars"):
            signal_table.add_column(column, justify="right")
        if predictions is not None and not predictions.empty:
            for rank, row in enumerate(predictions.head(8).itertuples(index=False), start=1):
                style = "green" if bool(row.eligible) else "dim"
                signal_table.add_row(
                    str(rank),
                    str(row.symbol),
                    f"{float(row.close):.8g}",
                    f"[{style}]{float(row.formation_return_bps):.2f}[/]" if pd.notna(row.formation_return_bps) else "-",
                    f"{float(row.market_return_bps):.2f}" if pd.notna(row.market_return_bps) else "-",
                    "yes" if bool(row.eligible) else "no",
                    f"{float(row.model_score):.2f}",
                    str(int(row.history_bars)),
                )
    else:
        for column in ("Rank", "Symbol", "Price", "Prob", "Pred net", "Offset", "Score", "Pos4h"):
            signal_table.add_column(column, justify="right")
        if predictions is not None and not predictions.empty:
            for rank, row in enumerate(predictions.head(8).itertuples(index=False), start=1):
                style = "green" if (
                    float(row.entry_probability) >= cfg.min_entry_probability
                    and float(row.predicted_peak_net_bps) >= cfg.min_predicted_net_bps
                ) else "dim"
                signal_table.add_row(
                    str(rank),
                    str(row.symbol),
                    f"{float(row.close):.8g}",
                    f"[{style}]{float(row.entry_probability):.3f}[/]",
                    f"[{style}]{float(row.predicted_peak_net_bps):.2f}[/]",
                    f"{int(row.predicted_peak_offset_minutes)}m",
                    f"{float(row.model_score):.2f}",
                    f"{float(row.position_4h):.3f}",
                )
        else:
            signal_table.add_row("-", "-", "-", "-", "-", "-", "-", "-")
    if predictions is None or predictions.empty:
        signal_table.add_row("-", "-", "-", "-", "-", "-", "-", "-")

    recent = Table(title="Recent Closed Trades", expand=True)
    for column in ("#", "Symbol", "Reason", "Gross bps", "Net bps", "PnL USDT"):
        recent.add_column(column, justify="right")
    for idx, trade in enumerate(state.closed_trades[-6:], start=max(1, len(state.closed_trades) - 5)):
        color = "green" if trade["is_win"] else "red"
        recent.add_row(
            str(idx),
            str(trade["symbol"]),
            str(trade["reason"]),
            f"{float(trade['gross_bps']):.2f}",
            f"[{color}]{float(trade['net_bps']):.2f}[/]",
            f"[{color}]{float(trade['pnl_usdt']):.4f}[/]",
        )
    if not state.closed_trades:
        recent.add_row("-", "-", "-", "-", "-", "-")

    cumulative = []
    running = 0.0
    for trade in state.closed_trades:
        running += float(trade["net_bps"])
        cumulative.append(running)
    curve = Panel(
        Text(_ascii_curve(cumulative), style="cyan"),
        title="ASCII cumulative closed-trade net bps",
        border_style="blue",
    )
    title = "Quantbot Guarded Monthly Rotation Paper Test" if cfg.strategy_mode == "guarded_monthly_rotation" else "Quantbot 15m Dip/Peak Live Paper Test"
    header = Panel(summary, title=title, border_style="magenta")
    return Group(header, metrics, position_table, signal_table, recent, curve)


def _json_value(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _state_payload(
    *,
    state: PaperState,
    predictions: pd.DataFrame | None,
    candles: pd.DataFrame | None,
    cfg: RuntimeConfig,
    roundtrip_fee_bps: float,
    started_at: datetime,
) -> dict[str, Any]:
    equity, open_net_bps = _equity(state, candles, roundtrip_fee_bps) if candles is not None else (state.cash_usdt, 0.0)
    realized_gross, _, wins, losses = _bps_summary(state)
    total_net_bps = (equity / state.starting_cash_usdt - 1.0) * 10000.0
    position = None
    if state.position is not None:
        position = {
            "symbol": state.position.symbol,
            "entry_time": state.position.entry_time.isoformat(),
            "entry_price": state.position.entry_price,
            "qty": state.position.qty,
            "entry_value_usdt": state.position.entry_value_usdt,
            "target_net_bps": state.position.target_net_bps,
            "stop_loss_bps": state.position.stop_loss_bps,
            "timeout_time": state.position.timeout_time.isoformat(),
        }
    top_signals: list[dict[str, Any]] = []
    if predictions is not None and not predictions.empty:
        signal_columns = [
            column
            for column in [
                "timestamp",
                "symbol",
                "close",
                "entry_probability",
                "predicted_peak_net_bps",
                "predicted_peak_offset_minutes",
                "model_score",
                "formation_return_bps",
                "market_return_bps",
                "eligible",
                "history_bars",
            ]
            if column in predictions.columns
        ]
        for row in predictions.head(10)[signal_columns].to_dict(orient="records"):
            top_signals.append({key: _json_value(value) for key, value in row.items()})
    return {
        "mode": "paper_live_test",
        "strategy_mode": cfg.strategy_mode,
        "started_at": started_at.isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "status": state.status,
        "last_error": state.last_error,
        "starting_cash_usdt": state.starting_cash_usdt,
        "cash_usdt": state.cash_usdt,
        "equity_usdt": equity,
        "total_net_bps": total_net_bps,
        "open_net_bps": open_net_bps,
        "realized_gross_bps": realized_gross,
        "wins": wins,
        "losses": losses,
        "closed_trade_count": len(state.closed_trades),
        "position": position,
        "recent_closed_trades": state.closed_trades[-10:],
        "top_signals": top_signals,
        "config": {
            "interval": cfg.interval,
            "history_limit": cfg.history_limit,
            "symbols": cfg.symbols,
            "summary_path": str(cfg.summary_path),
            "roundtrip_fee_bps": roundtrip_fee_bps,
        },
        "safety": {
            "paper_only": True,
            "exchange_orders": "disabled",
            "default_action": "NO_TRADE",
        },
    }


def _write_state_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    tmp.replace(path)


def run_live(
    config_path: Path,
    iterations: int | None,
    refresh_seconds: float | None,
    state_json: Path | None = None,
    no_screen: bool = False,
) -> None:
    cfg, summary = _load_runtime_config(config_path)
    if refresh_seconds is not None:
        cfg.refresh_seconds = refresh_seconds
    model_config: DipPeak15mConfig | None = None
    models: dict[str, Any] | None = None
    roundtrip_fee_bps = cfg.rotation.roundtrip_fee_bps
    if cfg.strategy_mode == "dip_peak_15m":
        model_config = _model_config(summary)
        models = _load_models(cfg.model_dir)
        roundtrip_fee_bps = model_config.roundtrip_fee_bps
    elif cfg.strategy_mode != "guarded_monthly_rotation":
        raise ValueError(f"unsupported strategy_mode: {cfg.strategy_mode}")
    client = BinancePublicKlineClient(rest_base=cfg.rest_base, timeout_seconds=20.0)
    state = PaperState(starting_cash_usdt=cfg.starting_cash_usdt, cash_usdt=cfg.starting_cash_usdt)
    started_at = datetime.now(timezone.utc)
    predictions: pd.DataFrame | None = None
    candles: pd.DataFrame | None = None
    def _tick() -> None:
        nonlocal candles, predictions
        candles = _fetch_candles(
            client,
            cfg.symbols,
            interval=cfg.interval,
            limit=cfg.history_limit,
        )
        if cfg.strategy_mode == "guarded_monthly_rotation":
            predictions = _latest_rotation_predictions(candles, cfg=cfg)
            _update_rotation_paper_state(
                state,
                candles=candles,
                predictions=predictions,
                cfg=cfg,
            )
        else:
            if models is None or model_config is None:
                raise RuntimeError("dip_peak_15m mode requires loaded sklearn models")
            predictions = _latest_predictions(candles, models=models, model_config=model_config)
            _update_paper_state(
                state,
                candles=candles,
                predictions=predictions,
                cfg=cfg,
                model_config=model_config,
            )
        state.last_error = None

    def _write_if_requested() -> None:
        if state_json is None:
            return
        _write_state_json(
            state_json,
            _state_payload(
                state=state,
                predictions=predictions,
                candles=candles,
                cfg=cfg,
                roundtrip_fee_bps=roundtrip_fee_bps,
                started_at=started_at,
            ),
        )

    _write_if_requested()
    if no_screen:
        loop = 0
        while iterations is None or loop < iterations:
            try:
                _tick()
            except Exception as exc:  # noqa: BLE001 - terminal loop should keep running.
                state.last_error = str(exc)
                state.status = "error; retrying"
            _write_if_requested()
            loop += 1
            if iterations is not None and loop >= iterations:
                break
            time.sleep(cfg.refresh_seconds)
        return

    with Live(
        _render(
            state=state,
            predictions=predictions,
            candles=candles,
            cfg=cfg,
            roundtrip_fee_bps=roundtrip_fee_bps,
            started_at=started_at,
        ),
        refresh_per_second=4,
        screen=True,
    ) as live:
        loop = 0
        while iterations is None or loop < iterations:
            try:
                _tick()
            except Exception as exc:  # noqa: BLE001 - terminal loop should keep running.
                state.last_error = str(exc)
                state.status = "error; retrying"
            _write_if_requested()
            live.update(
                _render(
                    state=state,
                    predictions=predictions,
                    candles=candles,
                    cfg=cfg,
                    roundtrip_fee_bps=roundtrip_fee_bps,
                    started_at=started_at,
                )
            )
            loop += 1
            if iterations is not None and loop >= iterations:
                break
            time.sleep(cfg.refresh_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description="15m dip/peak model live paper tester.")
    parser.add_argument("--config", type=Path, default=Path("config/live-test-15m.yaml"))
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--refresh-seconds", type=float, default=None)
    parser.add_argument("--state-json", type=Path, default=None)
    parser.add_argument("--no-screen", action="store_true")
    args = parser.parse_args()
    run_live(args.config, args.iterations, args.refresh_seconds, args.state_json, args.no_screen)


if __name__ == "__main__":
    main()
