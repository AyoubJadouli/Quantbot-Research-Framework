from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from typing import Any

import pandas as pd

from quantbot.research.volume_perturbation import load_compact_candles
from quantbot.ui.view_model import read_json


CANDLE_DIR = Path("data/klines/public_2y_top_halal_5m")
MODEL_SUMMARY_PATH = Path("labs/results/one4all_live_agent_13m12train_1val_20260628/summary.json")
LIVE_DIR = Path("labs/results/ui_live_test")
LIVE_STATE_PATH = LIVE_DIR / "live_state.json"
LIVE_PID_PATH = LIVE_DIR / "live_test.pid"
LIVE_LOG_PATH = LIVE_DIR / "live_test.log"


@lru_cache(maxsize=2)
def _candles() -> pd.DataFrame:
    candles = load_compact_candles(CANDLE_DIR, interval="5m")
    candles["timestamp"] = pd.to_datetime(candles["timestamp"], utc=True)
    return candles.sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def _downsample(frame: pd.DataFrame, max_points: int) -> pd.DataFrame:
    if len(frame) <= max_points:
        return frame
    step = max(1, len(frame) // max_points)
    sampled = frame.iloc[::step].copy()
    if sampled.iloc[-1]["timestamp"] != frame.iloc[-1]["timestamp"]:
        sampled = pd.concat([sampled, frame.tail(1)], ignore_index=True)
    return sampled


def _series_rows(frame: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in frame[columns].to_dict(orient="records"):
        item: dict[str, Any] = {}
        for key, value in row.items():
            if isinstance(value, pd.Timestamp):
                item[key] = value.isoformat()
            elif pd.isna(value):
                item[key] = None
            elif hasattr(value, "item"):
                item[key] = value.item()
            else:
                item[key] = value
        rows.append(item)
    return rows


def model_summary_payload() -> dict[str, Any]:
    summary = read_json(MODEL_SUMMARY_PATH, {})
    metrics = summary.get("metrics", {}) if isinstance(summary, dict) else {}
    split = summary.get("split", {}) if isinstance(summary, dict) else {}
    architecture = summary.get("architecture", {}) if isinstance(summary, dict) else {}
    artifacts = summary.get("artifacts", {}) if isinstance(summary, dict) else {}
    best_one4all = metrics.get("best_one4all_threshold", {}) if isinstance(metrics, dict) else {}
    return {
        "path": str(MODEL_SUMMARY_PATH),
        "exists": MODEL_SUMMARY_PATH.exists(),
        "strategy": summary.get("strategy") if isinstance(summary, dict) else None,
        "status": summary.get("status") if isinstance(summary, dict) else "missing",
        "metrics": metrics,
        "split": split,
        "architecture": architecture,
        "best_one4all_threshold": best_one4all,
        "artifacts": artifacts,
        "note": "Research-only DL validation artifact; not a live trading promotion.",
    }


@lru_cache(maxsize=2)
def _validation_predictions_frame(path_text: str) -> pd.DataFrame:
    frame = pd.read_csv(
        Path(path_text),
        usecols=[
            "timestamp",
            "buy_signal",
            "is_min_probability",
            "market_confidence",
            "predicted_pair_blacklist_probability",
        ],
    )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame


def training_data_payload(symbol: str = "BTCUSDT", max_points: int = 900) -> dict[str, Any]:
    symbol = symbol.upper()
    candles = _candles()
    symbols = sorted(str(value) for value in candles["symbol"].dropna().unique())
    frame = candles[candles["symbol"] == symbol].sort_values("timestamp")
    if frame.empty and symbols:
        symbol = symbols[0]
        frame = candles[candles["symbol"] == symbol].sort_values("timestamp")
    sampled = _downsample(frame[["timestamp", "open", "high", "low", "close", "quote_volume"]], max_points)
    summary = model_summary_payload()
    return {
        "symbol": symbol,
        "symbols": symbols,
        "candles": _series_rows(sampled, ["timestamp", "open", "high", "low", "close", "quote_volume"]),
        "split": summary.get("split", {}),
        "model_summary_path": str(MODEL_SUMMARY_PATH),
    }


def validation_predictions_payload(max_points: int = 700) -> dict[str, Any]:
    summary = model_summary_payload()
    prediction_path = (summary.get("artifacts") or {}).get("validation_predictions_csv")
    path = Path(prediction_path) if prediction_path else Path("labs/results/missing_validation_predictions.csv")
    if not path.exists():
        return {"path": str(path), "exists": False, "points": []}
    frame = _validation_predictions_frame(str(path))
    sampled = _downsample(frame, max_points)
    return {
        "path": str(path),
        "exists": True,
        "points": _series_rows(
            sampled,
            [
                "timestamp",
                "buy_signal",
                "is_min_probability",
                "market_confidence",
                "predicted_pair_blacklist_probability",
            ],
        ),
    }


def _window_return_bps(frame: pd.DataFrame) -> float:
    ordered = frame.sort_values("timestamp")
    return float((ordered["close"].iloc[-1] / ordered["open"].iloc[0] - 1.0) * 10000.0)


def _monthly_windows(start: str, end: str) -> list[pd.Timestamp]:
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    if start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize("UTC")
    else:
        start_ts = start_ts.tz_convert("UTC")
    if end_ts.tzinfo is None:
        end_ts = end_ts.tz_localize("UTC")
    else:
        end_ts = end_ts.tz_convert("UTC")
    starts = list(pd.date_range(start=start_ts, end=end_ts, freq="MS", tz="UTC"))
    if not starts or starts[0] > start_ts:
        starts.insert(0, start_ts)
    if starts[-1] != end_ts:
        starts.append(end_ts)
    return starts


def run_rotation_backtest_payload(
    *,
    start: str,
    end: str,
    formation_days: float = 60.0,
    roundtrip_fee_bps: float = 20.0,
    starting_cash_usdt: float = 100.0,
) -> dict[str, Any]:
    candles = _candles()
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    if start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize("UTC")
    else:
        start_ts = start_ts.tz_convert("UTC")
    if end_ts.tzinfo is None:
        end_ts = end_ts.tz_localize("UTC")
    else:
        end_ts = end_ts.tz_convert("UTC")
    if end_ts <= start_ts:
        raise ValueError("end must be after start")
    formation_delta = pd.Timedelta(days=formation_days)
    minimum_window_rows = max(24, int(formation_days * 24 * 12 * 0.35))
    rows: list[dict[str, Any]] = []
    symbols = sorted(str(value) for value in candles["symbol"].dropna().unique())
    boundaries = _monthly_windows(start_ts.isoformat(), end_ts.isoformat())
    symbol_frames = {symbol: candles[candles["symbol"] == symbol] for symbol in symbols}
    for hold_start, hold_end in zip(boundaries[:-1], boundaries[1:]):
        formation_start = hold_start - formation_delta
        stats: list[dict[str, Any]] = []
        for symbol in symbols:
            frame = symbol_frames[symbol]
            formation = frame[(frame["timestamp"] >= formation_start) & (frame["timestamp"] < hold_start)]
            hold = frame[(frame["timestamp"] >= hold_start) & (frame["timestamp"] < hold_end)]
            if len(formation) >= minimum_window_rows and len(hold) >= 24:
                stats.append(
                    {
                        "symbol": symbol,
                        "formation_bps": _window_return_bps(formation),
                        "hold_bps": _window_return_bps(hold),
                    }
                )
        stat_frame = pd.DataFrame(stats).sort_values("formation_bps") if stats else pd.DataFrame()
        if stat_frame.empty:
            rows.append(
                {
                    "hold_start": hold_start.isoformat(),
                    "hold_end": hold_end.isoformat(),
                    "selected_symbol": "NO_TRADE",
                    "rule_trade": False,
                    "formation_equal_weight_bps": 0.0,
                    "hold_equal_weight_bps": 0.0,
                    "selected_formation_bps": 0.0,
                    "selected_hold_bps": 0.0,
                    "rule_return_bps": 0.0,
                }
            )
            continue
        market_formation_bps = float(stat_frame["formation_bps"].mean())
        hold_equal_weight_bps = float(stat_frame["hold_bps"].mean())
        best = stat_frame.iloc[-1]
        should_trade = market_formation_bps > 0 and float(best["formation_bps"]) > 0
        rows.append(
            {
                "hold_start": hold_start.isoformat(),
                "hold_end": hold_end.isoformat(),
                "selected_symbol": str(best["symbol"]) if should_trade else "NO_TRADE",
                "rule_trade": bool(should_trade),
                "formation_equal_weight_bps": market_formation_bps,
                "hold_equal_weight_bps": hold_equal_weight_bps,
                "selected_formation_bps": float(best["formation_bps"]) if should_trade else 0.0,
                "selected_hold_bps": float(best["hold_bps"]) if should_trade else 0.0,
                "rule_return_bps": float(best["hold_bps"] - roundtrip_fee_bps) if should_trade else 0.0,
            }
        )
    cash = starting_cash_usdt
    peak = cash
    equity: list[dict[str, Any]] = []
    max_drawdown_bps = 0.0
    for row in rows:
        cash *= 1.0 + float(row["rule_return_bps"]) / 10000.0
        peak = max(peak, cash)
        drawdown_bps = float((cash / peak - 1.0) * 10000.0)
        max_drawdown_bps = min(max_drawdown_bps, drawdown_bps)
        equity.append(
            {
                "timestamp": row["hold_end"],
                "cash_usdt": cash,
                "drawdown_bps": drawdown_bps,
                "return_bps": row["rule_return_bps"],
                "symbol": row["selected_symbol"],
            }
        )
    wins = sum(1 for row in rows if row["rule_return_bps"] > 0)
    losses = sum(1 for row in rows if row["rule_return_bps"] < 0)
    trades = sum(1 for row in rows if row["rule_trade"])
    return {
        "status": "research_only_backtest",
        "note": "Local monthly guarded rotation backtest. Paper/research only.",
        "config": {
            "start": start_ts.isoformat(),
            "end": end_ts.isoformat(),
            "formation_days": formation_days,
            "roundtrip_fee_bps": roundtrip_fee_bps,
            "starting_cash_usdt": starting_cash_usdt,
        },
        "summary": {
            "windows": len(rows),
            "trades": trades,
            "wins": wins,
            "losses": losses,
            "final_cash_usdt": cash,
            "compounded_return_bps": float((cash / starting_cash_usdt - 1.0) * 10000.0),
            "return_sum_bps": float(sum(float(row["rule_return_bps"]) for row in rows)),
            "max_drawdown_bps": max_drawdown_bps,
        },
        "rows": rows,
        "equity": equity,
    }


def _pid_is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        status = subprocess.run(
            ["ps", "-p", str(pid), "-o", "stat="],
            check=False,
            capture_output=True,
            text=True,
            timeout=1.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return True
    if status.returncode != 0:
        return False
    return "Z" not in status.stdout.strip()


def _read_pid() -> int | None:
    try:
        return int(LIVE_PID_PATH.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _live_test_processes() -> list[dict[str, Any]] | None:
    try:
        status = subprocess.run(
            ["ps", "-axo", "pid,command"],
            check=False,
            capture_output=True,
            text=True,
            timeout=1.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if status.returncode != 0:
        return None
    rows: list[dict[str, Any]] = []
    current_pid = os.getpid()
    for line in status.stdout.splitlines():
        stripped = line.strip()
        if "scripts/live_test_15m.py" not in stripped:
            continue
        parts = stripped.split(maxsplit=1)
        if len(parts) != 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid == current_pid:
            continue
        rows.append({"pid": pid, "command": parts[1]})
    return rows


def live_test_status_payload() -> dict[str, Any]:
    pid = _read_pid()
    running = bool(pid and _pid_is_running(pid))
    if pid and not running:
        try:
            LIVE_PID_PATH.unlink()
        except OSError:
            pass
    state = read_json(LIVE_STATE_PATH, {})
    processes = _live_test_processes()
    process_inspection_available = processes is not None
    visible_processes = processes or []
    managed_processes = [row for row in visible_processes if row["pid"] == pid]
    external_processes = [row for row in visible_processes if row["pid"] != pid]
    return {
        "running": running and (not process_inspection_available or bool(managed_processes)),
        "pid": pid if running else None,
        "external_running": bool(external_processes),
        "external_processes": external_processes,
        "process_inspection_available": process_inspection_available,
        "state_path": str(LIVE_STATE_PATH),
        "log_path": str(LIVE_LOG_PATH),
        "state": state,
        "safety": {
            "paper_only": True,
            "exchange_orders": "disabled",
            "command": "scripts/live_test_15m.py --config config/live-test-15m.yaml",
        },
    }


def start_live_test() -> dict[str, Any]:
    status = live_test_status_payload()
    if status["running"]:
        return status | {"started": False, "message": "paper live test already running"}
    if status["external_running"]:
        return status | {
            "started": False,
            "message": "a separate live_test_15m.py process is already running; stop or restart it with UI state-json before using UI start",
        }
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "scripts/live_test_15m.py",
        "--config",
        "config/live-test-15m.yaml",
        "--state-json",
        str(LIVE_STATE_PATH),
        "--no-screen",
    ]
    try:
        with LIVE_LOG_PATH.open("ab") as log_handle:
            process = subprocess.Popen(command, stdout=log_handle, stderr=subprocess.STDOUT)
    except OSError as exc:
        return status | {"started": False, "message": f"could not start paper live test: {exc}"}
    LIVE_PID_PATH.write_text(str(process.pid), encoding="utf-8")
    return live_test_status_payload() | {"started": True, "message": "paper live test started"}


def stop_live_test() -> dict[str, Any]:
    pid = _read_pid()
    if not pid or not _pid_is_running(pid):
        try:
            LIVE_PID_PATH.unlink()
        except OSError:
            pass
        return live_test_status_payload() | {"stopped": False, "message": "paper live test is not running"}
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError as exc:
        return live_test_status_payload() | {"stopped": False, "message": f"could not stop paper live test: {exc}"}
    return live_test_status_payload() | {"stopped": True, "message": "paper live test stop requested"}
