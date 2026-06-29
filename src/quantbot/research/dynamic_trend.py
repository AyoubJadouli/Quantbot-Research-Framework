from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from decimal import Decimal
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from quantbot.adapters.replay.recorder import read_events, write_events
from quantbot.backtest.engine import run_backtest
from quantbot.config.loader import load_config
from quantbot.config.schema import AppConfig, CostConfig, RiskConfig, StrategyConfig
from quantbot.ml.decision_utility import _dataset_hash, _frame_hash
from quantbot.strategy.dynamic_trend import DynamicTrendConfig, DynamicTrendFollowingStrategy


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _merge_model(model_cls, current, overrides: dict[str, Any]):
    payload = current.model_dump()
    payload.update(overrides)
    return model_cls.model_validate(payload)


def _apply_overrides(config: AppConfig, raw: dict[str, Any], *, symbol: str | None = None) -> AppConfig:
    updates: dict[str, Any] = {}
    if symbol:
        symbol = symbol.upper()
        updates["symbol"] = symbol
        updates["base_asset"] = symbol.removesuffix("USDT")
        updates["quote_asset"] = "USDT"
    if isinstance(raw.get("strategy"), dict):
        updates["strategy"] = _merge_model(StrategyConfig, config.strategy, raw["strategy"])
    if isinstance(raw.get("risk"), dict):
        updates["risk"] = _merge_model(RiskConfig, config.risk, raw["risk"])
    if isinstance(raw.get("cost"), dict):
        updates["cost"] = _merge_model(CostConfig, config.cost, raw["cost"])
    return config.model_copy(update=updates)


def _slice_replay(events_path: str | Path, out_path: str | Path, start: pd.Timestamp, end: pd.Timestamp) -> Path:
    events = [
        event
        for event in read_events(events_path)
        if start.to_pydatetime() <= event.exchange_time < end.to_pydatetime()
    ]
    if not events:
        raise ValueError(f"empty replay slice start={start} end={end}")
    return write_events(out_path, events)


def _load_dynamic_trend_config(path: str | Path) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("dynamic trend config must be a mapping")
    if not isinstance(raw.get("profiles"), list):
        raise ValueError("dynamic trend config requires profiles list")
    return raw


def _trend_config(payload: dict[str, Any]) -> DynamicTrendConfig:
    values = dict(payload)
    decimal_keys = {
        "entry_momentum_bps",
        "exit_momentum_bps",
        "min_trend_bps",
        "trailing_atr_multiple",
        "min_trailing_stop_bps",
        "max_trailing_stop_bps",
        "max_relative_spread_bps",
        "min_dollar_volume",
        "max_volatility_bps",
        "min_volatility_bps",
    }
    for key in decimal_keys:
        if key in values:
            values[key] = Decimal(str(values[key]))
    return DynamicTrendConfig(**values)


def run_dynamic_trend_validation(
    *,
    dataset_csv: str | Path,
    events_path: str | Path,
    config_path: str | Path,
    trend_config_path: str | Path = Path("config/dynamic-trend.research.yaml"),
    out_dir: str | Path = Path("labs/results/dynamic_trend_SOLUSDT_validation"),
    symbol: str | None = None,
    test_months: float = 3.0,
    test_end: str | None = None,
    max_trials: int | None = None,
) -> dict[str, Any]:
    raw = _load_dynamic_trend_config(trend_config_path)
    base_overrides = raw.get("base_overrides", {})
    if not isinstance(base_overrides, dict):
        raise ValueError("base_overrides must be a mapping")
    profiles = [profile for profile in raw["profiles"] if isinstance(profile, dict)]
    if max_trials is not None:
        profiles = profiles[: max(1, max_trials)]
    if not profiles:
        raise ValueError("no dynamic trend profiles selected")

    out = Path(out_dir)
    split_dir = out / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(dataset_csv)
    if "timestamp" not in df:
        raise ValueError("dataset missing timestamp")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    last_ts = pd.Timestamp(test_end) if test_end else df["timestamp"].max()
    if last_ts.tzinfo is None:
        last_ts = last_ts.tz_localize("UTC")
    else:
        last_ts = last_ts.tz_convert("UTC")
    df = df[df["timestamp"] <= last_ts].copy()
    test_start = last_ts - pd.Timedelta(days=30.4375 * test_months)
    test_df = df[df["timestamp"] >= test_start].copy()
    if len(test_df) < 1_000:
        raise ValueError(f"not enough test rows: {len(test_df)}")
    validation_replay = split_dir / "validation_replay.jsonl.gz"
    if not validation_replay.exists():
        validation_replay = _slice_replay(
            events_path,
            validation_replay,
            test_start,
            last_ts + pd.Timedelta(minutes=1),
        )

    base_config = load_config(config_path)
    rows: list[dict[str, Any]] = []
    for index, profile in enumerate(profiles, start=1):
        name = str(profile.get("name") or f"profile_{index}")
        profile_overrides = _deep_merge(base_overrides, {k: v for k, v in profile.items() if k not in {"name", "trend"}})
        cfg = _apply_overrides(base_config, profile_overrides, symbol=symbol)
        trend_payload = profile.get("trend", {})
        if not isinstance(trend_payload, dict):
            raise ValueError(f"profile {name} trend must be a mapping")
        trend_cfg = _trend_config(trend_payload)
        strategy = DynamicTrendFollowingStrategy(trend_cfg, cfg.symbol)
        result = run_backtest(
            cfg,
            validation_replay,
            out / "trials" / f"{index:03d}_{name}",
            strategy_override=strategy,
            mode="rules",
            include_detail_json=False,
            include_csv=False,
        )
        total_return = float(result.summary.get("total_return_bps", 0.0))
        hold_return = float(result.summary.get("buy_hold_return_bps", 0.0))
        rows.append(
            {
                "trial": index,
                "profile": name,
                "return_minus_hold_bps": total_return - hold_return,
                **asdict(trend_cfg),
                **{f"validation_{key}": value for key, value in result.summary.items()},
            }
        )
        pd.DataFrame(rows).sort_values(
            ["validation_total_return_bps", "return_minus_hold_bps"],
            ascending=[False, False],
        ).to_csv(out / "dynamic_trend_trials.partial.csv", index=False)

    leaderboard = pd.DataFrame(rows).sort_values(
        ["validation_total_return_bps", "return_minus_hold_bps"],
        ascending=[False, False],
    )
    trials_path = out / "dynamic_trend_trials.csv"
    leaderboard.to_csv(trials_path, index=False)
    best = leaderboard.iloc[0].to_dict()
    split_summary = {
        "test_start": test_start.isoformat(),
        "test_end": last_ts.isoformat(),
        "test_months": test_months,
        "test_rows": int(len(test_df)),
    }
    metadata = {
        "model_type": "non_ml_dynamic_trend_following_validation",
        "source_dataset_hash": _dataset_hash(Path(dataset_csv)),
        "validation_dataset_hash": _frame_hash(test_df),
        "trend_config": str(trend_config_path),
        "trial_count": len(rows),
        "split": split_summary,
        "limitations": "Rule-only validation sweep; overfit-prone and not evidence of future profitability.",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    summary = {
        "metadata_path": str(out / "metadata.json"),
        "trials_csv": str(trials_path),
        "selected": best,
        "split": split_summary,
        "note": "Non-ML dynamic trend validation; paper-only and overfit-prone.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return summary
