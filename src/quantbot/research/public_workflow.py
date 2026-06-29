from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from quantbot.adapters.binance_public.klines import (
    BinancePublicKlineClient,
    download_public_kline_replay,
    kline_rows_to_events,
)
from quantbot.adapters.binance_public.universe_scan import (
    BinancePublicResearchClient,
)
from quantbot.adapters.replay.recorder import validate_replay, write_events
from quantbot.backtest.engine import run_backtest
from quantbot.config.loader import load_config
from quantbot.data.datasets import build_dataset
from quantbot.ml.baseline import load_model, train_baseline
from quantbot.research.optimizer import top_public_usdt_symbols
from quantbot.simulation.engine import run_simulation


DEFAULT_PUBLIC_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]


@dataclass(frozen=True)
class PublicDatasetArtifacts:
    replay_paths: dict[str, str]
    dataset_paths: dict[str, str]
    combined_dataset_csv: str
    manifest_path: str


@dataclass(frozen=True)
class PublicTrainingArtifacts:
    model_path: str
    metadata_path: str
    metrics_path: str
    dataset_csv: str


def parse_symbols(raw: str | list[str] | tuple[str, ...]) -> list[str]:
    if isinstance(raw, str):
        symbols = [item.strip().upper() for item in raw.split(",")]
    else:
        symbols = [str(item).strip().upper() for item in raw]
    out = [symbol for symbol in symbols if symbol]
    if not out:
        raise ValueError("at least one symbol is required")
    return out


def download_public_replays(
    symbols: list[str],
    out_dir: str | Path,
    interval: str = "1m",
    limit: int = 1000,
    lookback_days: float | None = None,
    reuse_existing: bool = False,
    client: BinancePublicKlineClient | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    replay_paths: dict[str, str] = {}
    start_time_ms: int | None = None
    end_time_ms: int | None = None
    if lookback_days is not None:
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=lookback_days)
        start_time_ms = int(start.timestamp() * 1000)
        end_time_ms = int(end.timestamp() * 1000)
    for symbol in symbols:
        path = out / f"{symbol}_{interval}.jsonl.gz"
        if reuse_existing and path.exists() and path.stat().st_size > 0:
            replay_paths[symbol] = str(path)
            continue
        replay_paths[symbol] = str(
            download_public_kline_replay(
                symbol=symbol,
                out=path,
                interval=interval,
                limit=limit,
                start_time_ms=start_time_ms,
                end_time_ms=end_time_ms,
                client=client,
                progress_callback=progress_callback,
            )
        )
    return replay_paths


def _config_for_symbol(config_path: str | Path, symbol: str):
    base = symbol.removesuffix("USDT")
    return load_config(config_path).model_copy(
        update={
            "symbol": symbol,
            "base_asset": base,
            "quote_asset": "USDT",
        }
    )


def run_public_history_research(
    *,
    symbols: list[str] | None = None,
    top: int | None = None,
    out_dir: str | Path = Path("labs/results/public_1y_research"),
    replay_dir: str | Path = Path("data/replays/public_1y"),
    dataset_dir: str | Path = Path("data/datasets/public_1y"),
    model_dir: str | Path = Path("labs/checkpoints/public_1y"),
    backtest_dir: str | Path = Path("labs/results/backtest_public_1y"),
    config_path: str | Path = Path("config/research-sol.example.yaml"),
    interval: str = "1m",
    lookback_days: float = 365.0,
    limit_per_symbol: int = 525_600,
    seed: int = 42,
    reuse_existing: bool = True,
    validate_replays: bool = False,
    halal_candidates_only: bool = True,
    progress_callback: Callable[[str, int, int], None] | None = None,
    kline_client: BinancePublicKlineClient | None = None,
    universe_client: BinancePublicResearchClient | None = None,
) -> dict[str, Any]:
    """Run a public-data historical research pass, one model and backtest per symbol."""
    if symbols is None:
        if top is None:
            selected_symbols = ["SOLUSDT"]
        else:
            selected_symbols = top_public_usdt_symbols(
                top=top,
                halal_candidates_only=halal_candidates_only,
                client=universe_client,
            )
    else:
        selected_symbols = parse_symbols(symbols)
    if not selected_symbols:
        raise ValueError("no symbols selected")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    replay_root = Path(replay_dir)
    dataset_root = Path(dataset_dir)
    model_root = Path(model_dir)
    backtest_root = Path(backtest_dir)
    started_at = datetime.now(timezone.utc)
    replay_paths = download_public_replays(
        selected_symbols,
        replay_root,
        interval=interval,
        limit=limit_per_symbol,
        lookback_days=lookback_days,
        reuse_existing=reuse_existing,
        client=kline_client,
        progress_callback=progress_callback,
    )

    symbol_results: dict[str, dict[str, Any]] = {}
    failures: dict[str, str] = {}
    for symbol in selected_symbols:
        try:
            replay_path = Path(replay_paths[symbol])
            replay_report: dict[str, Any] | None = None
            if validate_replays:
                replay_report = asdict(validate_replay(replay_path))
            dataset_artifacts = build_dataset(replay_path, dataset_root / symbol)
            training = train_public_baseline(
                dataset_artifacts["dataset_csv"],
                model_root / symbol,
                seed=seed,
            )
            model = load_model(training.model_path)
            cfg = _config_for_symbol(config_path, symbol)
            backtest = run_backtest(
                cfg,
                replay_path,
                backtest_root / symbol,
                model=model,
                mode="ml",
            )
            metrics = json.loads(Path(training.metrics_path).read_text(encoding="utf-8"))
            manifest = json.loads(Path(dataset_artifacts["manifest"]).read_text(encoding="utf-8"))
            symbol_results[symbol] = {
                "replay_path": str(replay_path),
                "replay_report": replay_report,
                "dataset": dataset_artifacts,
                "dataset_rows": manifest.get("rows", 0),
                "model": asdict(training),
                "validation_metrics": metrics,
                "backtest_summary": backtest.summary,
                "backtest_dir": str(backtest_root / symbol),
            }
        except Exception as exc:
            failures[symbol] = f"{type(exc).__name__}: {exc}"

    ranked = sorted(
        (
            {
                "symbol": symbol,
                "validation_auc": result["validation_metrics"].get("auc"),
                "validation_f1": result["validation_metrics"].get("f1"),
                "backtest_return_bps": result["backtest_summary"].get("total_return_bps"),
                "backtest_max_drawdown_bps": result["backtest_summary"].get("max_drawdown_bps"),
                "orders": result["backtest_summary"].get("orders"),
                "fills": result["backtest_summary"].get("fills"),
                "dataset_rows": result.get("dataset_rows"),
            }
            for symbol, result in symbol_results.items()
        ),
        key=lambda row: (
            float(row["backtest_return_bps"] or -1_000_000.0),
            float(row["validation_auc"] or 0.0),
        ),
        reverse=True,
    )
    summary: dict[str, Any] = {
        "started_at": started_at.isoformat(),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "interval": interval,
        "lookback_days": lookback_days,
        "limit_per_symbol": limit_per_symbol,
        "symbol_count": len(selected_symbols),
        "completed_symbol_count": len(symbol_results),
        "failed_symbol_count": len(failures),
        "symbols": selected_symbols,
        "ranked": ranked,
        "failures": failures,
        "artifact_roots": {
            "replays": str(replay_root),
            "datasets": str(dataset_root),
            "models": str(model_root),
            "backtests": str(backtest_root),
        },
        "note": "Public-data research only; not live trading evidence, not halal approval.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    (out / "symbol_results.json").write_text(
        json.dumps(symbol_results, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    pd.DataFrame(ranked).to_csv(out / "ranked_symbols.csv", index=False)
    return summary


def build_public_datasets(
    replay_paths: dict[str, str],
    out_dir: str | Path,
) -> PublicDatasetArtifacts:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dataset_paths: dict[str, str] = {}
    frames: list[pd.DataFrame] = []
    for symbol, replay_path in replay_paths.items():
        symbol_dir = out / symbol
        artifacts = build_dataset(replay_path, symbol_dir)
        dataset_paths[symbol] = artifacts["dataset_csv"]
        frame = pd.read_csv(artifacts["dataset_csv"])
        frame["source_symbol"] = symbol
        frames.append(frame)
    if not frames:
        raise ValueError("no datasets built")
    combined = pd.concat(frames, ignore_index=True)
    combined_csv = out / "combined_public_dataset.csv"
    combined.to_csv(combined_csv, index=False)
    manifest = {
        "symbols": sorted(replay_paths),
        "replay_paths": replay_paths,
        "dataset_paths": dataset_paths,
        "combined_dataset_csv": str(combined_csv),
        "rows": int(len(combined)),
        "note": "Public market data research dataset only.",
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return PublicDatasetArtifacts(
        replay_paths=replay_paths,
        dataset_paths=dataset_paths,
        combined_dataset_csv=str(combined_csv),
        manifest_path=str(manifest_path),
    )


def train_public_baseline(
    dataset_csv: str | Path,
    out_dir: str | Path,
    seed: int = 42,
) -> PublicTrainingArtifacts:
    artifacts = train_baseline(dataset_csv, out_dir, seed=seed)
    return PublicTrainingArtifacts(
        model_path=artifacts.model_path,
        metadata_path=artifacts.metadata_path,
        metrics_path=artifacts.metrics_path,
        dataset_csv=str(dataset_csv),
    )


def prepare_and_train_public_baseline(
    symbols: list[str],
    replay_dir: str | Path = Path("data/replays/public"),
    dataset_dir: str | Path = Path("data/datasets/public"),
    model_dir: str | Path = Path("labs/checkpoints/public_baseline"),
    interval: str = "1m",
    limit: int = 1000,
    lookback_days: float | None = None,
    seed: int = 42,
) -> dict[str, object]:
    replay_paths = download_public_replays(
        symbols,
        replay_dir,
        interval=interval,
        limit=limit,
        lookback_days=lookback_days,
    )
    datasets = build_public_datasets(replay_paths, dataset_dir)
    training = train_public_baseline(datasets.combined_dataset_csv, model_dir, seed=seed)
    return {
        "replays": replay_paths,
        "datasets": asdict(datasets),
        "training": asdict(training),
    }


def run_realtime_public_paper_simulation(
    symbol: str,
    config_path: str | Path = Path("config/research.example.yaml"),
    out_dir: str | Path = Path("labs/results/realtime_public_sol"),
    model_path: str | Path | None = None,
    interval: str = "1m",
    iterations: int = 5,
    poll_seconds: float = 10.0,
    history_limit: int = 120,
    client: BinancePublicKlineClient | None = None,
) -> dict[str, object]:
    if iterations < 1:
        raise ValueError("iterations must be positive")
    symbol = symbol.upper()
    public_client = client or BinancePublicKlineClient()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path).model_copy(
        update={
            "symbol": symbol,
            "base_asset": symbol.removesuffix("USDT"),
            "quote_asset": "USDT",
        }
    )
    model = load_model(model_path) if model_path else None
    runs: list[dict[str, object]] = []
    replay_path = out / f"{symbol}_{interval}_latest.jsonl.gz"
    for iteration in range(1, iterations + 1):
        rows = public_client.klines(symbol=symbol, interval=interval, limit=history_limit)
        events = kline_rows_to_events(symbol, rows)
        write_events(replay_path, events)
        validate_replay(replay_path)
        run_out = out / f"iteration_{iteration:03d}"
        if model is not None:
            result = run_backtest(config, replay_path, run_out, model=model, mode="ml")
        else:
            result = run_backtest(config, replay_path, run_out, mode="rules")
        runs.append(
            {
                "iteration": iteration,
                "summary": result.summary,
                "out": str(run_out),
            }
        )
        if iteration < iterations and poll_seconds > 0:
            time.sleep(poll_seconds)
    final_summary = {
        "symbol": symbol,
        "interval": interval,
        "iterations": iterations,
        "mode": "ml" if model is not None else "rules",
        "paper_only": True,
        "latest_replay": str(replay_path),
        "runs": runs,
    }
    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(final_summary, indent=2, sort_keys=True), encoding="utf-8")
    return final_summary
