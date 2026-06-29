from __future__ import annotations

import argparse
from dataclasses import fields, replace
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantbot.research.all4one import All4OneConfig, _add_symbol_features_and_labels
from quantbot.research.volume_perturbation import load_compact_candles

from test_all4one_dl_cascade import _build_candle_lookup, _equal_weight_hold_bps, _simulate_trades, _summarize_trades


DEFAULT_SOURCE = Path("labs/results/all4one_5y_volume/weekly_2w_continuous_retrain_signalheavy_v1_20260626")
DEFAULT_OUT = Path("labs/results/one4all_validation_optimization_20260627/weekly_base_tree_causal_threshold_v1")
DEFAULT_CANDLES = Path("data/klines/public_5y_top_halal_volume_5m")


def _float_grid(raw: str) -> list[float]:
    return [float(part.strip()) for part in raw.split(",") if part.strip()]


def _symbol_float_map(raw: str) -> dict[str, float]:
    mapping: dict[str, float] = {}
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        symbol, value = item.split(":", 1)
        mapping[symbol.strip().upper()] = float(value)
    return mapping


def _symbol_set(raw: str) -> set[str]:
    return {part.strip().upper() for part in raw.split(",") if part.strip()}


def _config_from_source(
    source: Path,
    *,
    max_trades_per_day: int | None,
    roundtrip_fee_bps: float | None,
) -> All4OneConfig:
    config = All4OneConfig()
    summary_path = source / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        raw_config = summary.get("config", {})
        allowed = {field.name for field in fields(All4OneConfig)}
        updates = {key: value for key, value in raw_config.items() if key in allowed}
        config = replace(config, **updates)
    if max_trades_per_day is not None:
        config = replace(config, max_trades_per_day=max_trades_per_day)
    if roundtrip_fee_bps is not None:
        config = replace(config, roundtrip_fee_bps=roundtrip_fee_bps)
    return config


def _load_featured_candles(candle_dir: Path, config: All4OneConfig) -> pd.DataFrame:
    candles = load_compact_candles(candle_dir, interval="5m")
    frames = []
    for _, symbol_frame in candles.groupby("symbol", sort=False):
        frames.append(_add_symbol_features_and_labels(symbol_frame, config))
    return pd.concat(frames, ignore_index=True).sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def _fold_dirs(source: Path) -> list[Path]:
    return sorted(path for path in source.glob("fold_*") if (path / "cascade_scored_candidates.csv").exists())


def _read_fold(source: Path, fold: int) -> pd.DataFrame:
    path = source / f"fold_{fold:02d}" / "cascade_scored_candidates.csv"
    frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame.sort_values("timestamp").reset_index(drop=True)


def _read_fold_summary(source: Path, fold: int) -> dict[str, Any]:
    path = source / f"fold_{fold:02d}" / "summary.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _accepted(
    cascade: pd.DataFrame,
    *,
    buy_threshold: float,
    mfe_threshold: float,
    max_stop_probability: float,
    min_predicted_net_bps: float,
    block_vol_drawdown: bool,
    drawdown_rank_max: float,
    volatility_rank_min: float,
    exclude_symbols: set[str],
    symbol_min_mfe: dict[str, float],
    symbol_min_predicted_net_bps: dict[str, float],
) -> pd.DataFrame:
    accepted = cascade[
        (cascade["buy_probability"] >= buy_threshold)
        & (cascade["high_mfe_probability"] >= mfe_threshold)
        & (cascade["stop_hit_risk_probability"] <= max_stop_probability)
        & (cascade["predicted_peak_net_bps"] >= min_predicted_net_bps)
    ].copy()
    if block_vol_drawdown:
        accepted = accepted[
            ~(
                (accepted["x_drawdown_rank"] <= drawdown_rank_max)
                & (accepted["x_volatility_rank"] >= volatility_rank_min)
            )
        ].copy()
    if exclude_symbols:
        accepted = accepted[~accepted["symbol"].astype(str).isin(exclude_symbols)].copy()
    for symbol, min_mfe in symbol_min_mfe.items():
        accepted = accepted[
            (accepted["symbol"].astype(str) != symbol) | (accepted["high_mfe_probability"] >= min_mfe)
        ].copy()
    for symbol, min_predicted in symbol_min_predicted_net_bps.items():
        accepted = accepted[
            (accepted["symbol"].astype(str) != symbol) | (accepted["predicted_peak_net_bps"] >= min_predicted)
        ].copy()
    return accepted


def _simulate_profile(
    folds: list[int],
    *,
    source: Path,
    lookup: dict[str, pd.DataFrame],
    index_lookup: dict[str, dict[pd.Timestamp, int]],
    config: All4OneConfig,
    buy_threshold: float,
    mfe_threshold: float,
    max_stop_probability: float,
    min_predicted_net_bps: float,
    block_vol_drawdown: bool,
    drawdown_rank_max: float,
    volatility_rank_min: float,
    exclude_symbols: set[str],
    symbol_min_mfe: dict[str, float],
    symbol_min_predicted_net_bps: dict[str, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fold_rows: list[dict[str, Any]] = []
    trade_frames: list[pd.DataFrame] = []
    for fold in folds:
        cascade = _read_fold(source, fold)
        accepted = _accepted(
            cascade,
            buy_threshold=buy_threshold,
            mfe_threshold=mfe_threshold,
            max_stop_probability=max_stop_probability,
            min_predicted_net_bps=min_predicted_net_bps,
            block_vol_drawdown=block_vol_drawdown,
            drawdown_rank_max=drawdown_rank_max,
            volatility_rank_min=volatility_rank_min,
            exclude_symbols=exclude_symbols,
            symbol_min_mfe=symbol_min_mfe,
            symbol_min_predicted_net_bps=symbol_min_predicted_net_bps,
        )
        trades = _simulate_trades(
            accepted,
            lookup,
            index_lookup,
            config,
            min_predicted_net_bps=min_predicted_net_bps,
            dynamic_stop_mode="off",
            min_dynamic_stop_bps=120.0,
            max_dynamic_stop_probability=0.70,
            no_move_exit_bars=0,
            no_move_min_net_bps=0.0,
            profit_protect_bars=0,
            profit_protect_min_net_bps=0.0,
            profit_protect_floor_net_bps=0.0,
        )
        summary = _summarize_trades(trades, config)
        if not trades.empty:
            trades = trades.copy()
            trades["fold"] = fold
            trade_frames.append(trades)
        fold_rows.append(
            {
                "fold": fold,
                "candidate_rows": int(len(accepted)),
                "candidate_high_mfe_precision": float(accepted["high_mfe"].mean()) if len(accepted) else 0.0,
                "candidate_stop_rate": float(accepted["stop_hit_risk"].mean()) if len(accepted) else 0.0,
                "candidate_target_before_stop_precision": float(accepted["target_before_stop"].mean())
                if len(accepted)
                else 0.0,
                **summary,
            }
        )
    all_trades = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    return pd.DataFrame(fold_rows), all_trades


def _aggregate(folds: pd.DataFrame, trades: pd.DataFrame) -> dict[str, Any]:
    if trades.empty:
        return {
            "folds": int(len(folds)),
            "positive_return_folds": 0,
            "fills": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "return_bps_compounded_trade_path": 0.0,
            "sum_fold_return_bps": float(folds["return_bps"].sum()) if len(folds) else 0.0,
            "realized_loss_bps": 0.0,
            "stop_loss_count": 0,
            "worst_trade_bps": 0.0,
            "avg_trade_bps": 0.0,
        }
    wins = int((trades["net_bps"] > 0.0).sum())
    losses = int((trades["net_bps"] <= 0.0).sum())
    return {
        "folds": int(len(folds)),
        "positive_return_folds": int((folds["return_bps"] > 0.0).sum()) if len(folds) else 0,
        "fills": int(len(trades)),
        "wins": wins,
        "losses": losses,
        "win_rate": float(wins / len(trades)),
        "return_bps_compounded_trade_path": float((trades["net_bps"] / 10000.0 + 1.0).prod() * 10000.0 - 10000.0),
        "sum_fold_return_bps": float(folds["return_bps"].sum()) if len(folds) else 0.0,
        "realized_loss_bps": float(-trades.loc[trades["net_bps"] < 0.0, "net_bps"].sum()),
        "stop_loss_count": int((trades["exit_reason"] == "stop_loss").sum()),
        "worst_trade_bps": float(trades["net_bps"].min()),
        "avg_trade_bps": float(trades["net_bps"].mean()),
    }


def _score(
    row: dict[str, Any],
    *,
    min_fills: int,
    stop_loss_penalty_bps: float,
    loss_penalty_rate: float,
    worst_trade_penalty_rate: float,
) -> float:
    fills = float(row["fills"])
    low_trade_penalty = max(0.0, min_fills - fills) * 120.0
    loss_penalty = loss_penalty_rate * float(row["realized_loss_bps"])
    worst_trade_penalty = max(0.0, -float(row["worst_trade_bps"]) - 120.0) * worst_trade_penalty_rate
    stop_loss_penalty = stop_loss_penalty_bps * float(row["stop_loss_count"])
    fold_penalty = max(0.0, float(row["folds"]) - float(row["positive_return_folds"])) * 75.0
    return float(
        row["sum_fold_return_bps"]
        - loss_penalty
        - worst_trade_penalty
        - stop_loss_penalty
        - low_trade_penalty
        - fold_penalty
    )


def _grid_search(
    folds: list[int],
    *,
    source: Path,
    lookup: dict[str, pd.DataFrame],
    index_lookup: dict[str, dict[pd.Timestamp, int]],
    config: All4OneConfig,
    buy_thresholds: list[float],
    mfe_thresholds: list[float],
    stop_thresholds: list[float],
    min_predicted_net_bps_values: list[float],
    min_calibration_fills: int,
    stop_loss_penalty_bps: float,
    loss_penalty_rate: float,
    worst_trade_penalty_rate: float,
    block_vol_drawdown: bool,
    drawdown_rank_max: float,
    volatility_rank_min: float,
    exclude_symbols: set[str],
    symbol_min_mfe: dict[str, float],
    symbol_min_predicted_net_bps: dict[str, float],
) -> tuple[dict[str, Any], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for buy_threshold in buy_thresholds:
        for mfe_threshold in mfe_thresholds:
            for stop_threshold in stop_thresholds:
                for min_predicted_net_bps in min_predicted_net_bps_values:
                    fold_summary, trades = _simulate_profile(
                        folds,
                        source=source,
                        lookup=lookup,
                        index_lookup=index_lookup,
                        config=config,
                        buy_threshold=buy_threshold,
                        mfe_threshold=mfe_threshold,
                        max_stop_probability=stop_threshold,
                        min_predicted_net_bps=min_predicted_net_bps,
                        block_vol_drawdown=block_vol_drawdown,
                        drawdown_rank_max=drawdown_rank_max,
                        volatility_rank_min=volatility_rank_min,
                        exclude_symbols=exclude_symbols,
                        symbol_min_mfe=symbol_min_mfe,
                        symbol_min_predicted_net_bps=symbol_min_predicted_net_bps,
                    )
                    aggregate = _aggregate(fold_summary, trades)
                    row = {
                        "buy_threshold": buy_threshold,
                        "mfe_threshold": mfe_threshold,
                        "max_stop_probability": stop_threshold,
                        "min_predicted_net_bps": min_predicted_net_bps,
                        **aggregate,
                    }
                    row["score"] = _score(
                        row,
                        min_fills=min_calibration_fills,
                        stop_loss_penalty_bps=stop_loss_penalty_bps,
                        loss_penalty_rate=loss_penalty_rate,
                        worst_trade_penalty_rate=worst_trade_penalty_rate,
                    )
                    rows.append(row)
    frontier = pd.DataFrame(rows).sort_values(["score", "sum_fold_return_bps"], ascending=False)
    viable = frontier[frontier["fills"] >= min_calibration_fills].copy()
    selected = (viable if len(viable) else frontier).iloc[0].to_dict()
    return selected, frontier


def _write_baseline_inventory(source: Path, out: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    known = [
        ("frozen_all4one_walkforward", Path("labs/results/all4one_walkforward_sl_supervisor/frozen_champion/summary.json")),
        ("sl_acceptance_logistic_v1", Path("labs/results/all4one_walkforward_sl_supervisor/sl_acceptance_v1/summary.json")),
        ("weekly_2w_base_tree_fixed", source / "summary.json"),
        ("one4all_staged_continuous_practical", Path("labs/results/one4all_staged_continuous_practical_v1_20260626/summary.json")),
        ("one4all_single_train_bestparams", Path("labs/results/one4all_single_train_bestparams_v1_20260626/summary.json")),
    ]
    for name, path in known:
        row: dict[str, Any] = {"name": name, "path": str(path), "present": path.exists()}
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            aggregate = payload.get("aggregate", {})
            paper = payload.get("paper_simulation", {}) or payload.get("paper_sim_summary", {})
            row.update(
                {
                    "fills": aggregate.get("fills", paper.get("fills")),
                    "wins": aggregate.get("wins", paper.get("wins")),
                    "losses": aggregate.get("losses", paper.get("losses")),
                    "win_rate": aggregate.get("win_rate", paper.get("win_rate")),
                    "return_bps": aggregate.get(
                        "return_bps_compounded_trade_path",
                        paper.get("return_bps", aggregate.get("sum_fold_return_bps")),
                    ),
                    "sum_return_vs_hold_bps": aggregate.get("sum_return_vs_hold_bps"),
                    "realized_loss_bps": aggregate.get("realized_loss_bps", paper.get("realized_loss_bps")),
                    "stop_loss_count": aggregate.get("stop_loss_count", paper.get("stop_loss_count")),
                }
            )
        rows.append(row)
    inventory = pd.DataFrame(rows)
    inventory.to_csv(out / "baseline_inventory.csv", index=False)
    return inventory


def run(args: argparse.Namespace) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    config = _config_from_source(
        args.source,
        max_trades_per_day=args.max_trades_per_day,
        roundtrip_fee_bps=args.roundtrip_fee_bps,
    )
    featured_candles = _load_featured_candles(args.candle_dir, config)
    lookup, index_lookup = _build_candle_lookup(featured_candles)
    fold_count = len(_fold_dirs(args.source))
    if fold_count < args.calibration_folds + 1:
        raise SystemExit(f"not enough source folds for calibration: {fold_count}")

    baseline_inventory = _write_baseline_inventory(args.source, args.out)
    all_selection_rows: list[dict[str, Any]] = []
    all_frontiers: list[pd.DataFrame] = []
    all_validation_trades: list[pd.DataFrame] = []
    all_validation_folds: list[pd.DataFrame] = []

    for validation_fold in range(args.calibration_folds + 1, fold_count + 1):
        calibration_start = validation_fold - args.calibration_folds
        calibration_folds = list(range(calibration_start, validation_fold))
        selected, frontier = _grid_search(
            calibration_folds,
            source=args.source,
            lookup=lookup,
            index_lookup=index_lookup,
            config=config,
            buy_thresholds=args.buy_thresholds,
            mfe_thresholds=args.mfe_thresholds,
            stop_thresholds=args.stop_thresholds,
            min_predicted_net_bps_values=args.min_predicted_net_bps_values,
            min_calibration_fills=args.min_calibration_fills,
            stop_loss_penalty_bps=args.stop_loss_penalty_bps,
            loss_penalty_rate=args.loss_penalty_rate,
            worst_trade_penalty_rate=args.worst_trade_penalty_rate,
            block_vol_drawdown=args.block_vol_drawdown,
            drawdown_rank_max=args.drawdown_rank_max,
            volatility_rank_min=args.volatility_rank_min,
            exclude_symbols=args.exclude_symbols,
            symbol_min_mfe=args.symbol_min_mfe,
            symbol_min_predicted_net_bps=args.symbol_min_predicted_net_bps,
        )
        validation_summary, validation_trades = _simulate_profile(
            [validation_fold],
            source=args.source,
            lookup=lookup,
            index_lookup=index_lookup,
            config=config,
            buy_threshold=float(selected["buy_threshold"]),
            mfe_threshold=float(selected["mfe_threshold"]),
            max_stop_probability=float(selected["max_stop_probability"]),
            min_predicted_net_bps=float(selected["min_predicted_net_bps"]),
            block_vol_drawdown=args.block_vol_drawdown,
            drawdown_rank_max=args.drawdown_rank_max,
            volatility_rank_min=args.volatility_rank_min,
            exclude_symbols=args.exclude_symbols,
            symbol_min_mfe=args.symbol_min_mfe,
            symbol_min_predicted_net_bps=args.symbol_min_predicted_net_bps,
        )
        fold_meta = _read_fold_summary(args.source, validation_fold)
        hold_bps = float(fold_meta.get("equal_weight_hold_bps", 0.0))
        validation_aggregate = _aggregate(validation_summary, validation_trades)
        validation_row = {
            "validation_fold": validation_fold,
            "calibration_folds": ",".join(str(fold) for fold in calibration_folds),
            "validation_start": fold_meta.get("validation_start"),
            "validation_end": fold_meta.get("validation_end"),
            "equal_weight_hold_bps": hold_bps,
            "return_vs_equal_weight_hold_bps": float(validation_aggregate["sum_fold_return_bps"] - hold_bps),
            **{f"selected_{key}": selected[key] for key in [
                "buy_threshold",
                "mfe_threshold",
                "max_stop_probability",
                "min_predicted_net_bps",
                "score",
                "fills",
                "sum_fold_return_bps",
                "win_rate",
                "realized_loss_bps",
            ]},
            **validation_aggregate,
        }
        all_selection_rows.append(validation_row)
        frontier = frontier.copy()
        frontier["validation_fold"] = validation_fold
        frontier["calibration_folds"] = validation_row["calibration_folds"]
        all_frontiers.append(frontier)
        validation_summary = validation_summary.copy()
        validation_summary["validation_fold"] = validation_fold
        all_validation_folds.append(validation_summary)
        if not validation_trades.empty:
            validation_trades = validation_trades.copy()
            validation_trades["validation_fold"] = validation_fold
            all_validation_trades.append(validation_trades)
        print(json.dumps({"event": "validated_fold", **validation_row}, sort_keys=True), flush=True)

    selections = pd.DataFrame(all_selection_rows)
    frontiers = pd.concat(all_frontiers, ignore_index=True) if all_frontiers else pd.DataFrame()
    validation_folds = pd.concat(all_validation_folds, ignore_index=True) if all_validation_folds else pd.DataFrame()
    validation_trades_all = pd.concat(all_validation_trades, ignore_index=True) if all_validation_trades else pd.DataFrame()
    selections.to_csv(args.out / "causal_threshold_selections.csv", index=False)
    frontiers.to_csv(args.out / "causal_calibration_frontiers.csv", index=False)
    validation_folds.to_csv(args.out / "causal_validation_fold_results.csv", index=False)
    validation_trades_all.to_csv(args.out / "causal_validation_trades.csv", index=False)

    aggregate = _aggregate(validation_folds, validation_trades_all)
    aggregate["sum_hold_bps"] = float(selections["equal_weight_hold_bps"].sum()) if len(selections) else 0.0
    aggregate["sum_return_vs_hold_bps"] = (
        float(selections["return_vs_equal_weight_hold_bps"].sum()) if len(selections) else 0.0
    )
    aggregate["positive_vs_hold_folds"] = (
        int((selections["return_vs_equal_weight_hold_bps"] > 0.0).sum()) if len(selections) else 0
    )
    summary = {
        "strategy": "one4all_validation_optimization_weekly_causal_thresholds",
        "status": "research_only_paper_test",
        "source": str(args.source),
        "calibration_folds": args.calibration_folds,
        "threshold_grid": {
            "buy_thresholds": args.buy_thresholds,
            "mfe_thresholds": args.mfe_thresholds,
            "stop_thresholds": args.stop_thresholds,
            "min_predicted_net_bps_values": args.min_predicted_net_bps_values,
        },
        "roundtrip_fee_bps": config.roundtrip_fee_bps,
        "risk_filters": {
            "block_vol_drawdown": args.block_vol_drawdown,
            "drawdown_rank_max": args.drawdown_rank_max,
            "volatility_rank_min": args.volatility_rank_min,
            "exclude_symbols": sorted(args.exclude_symbols),
            "symbol_min_mfe": args.symbol_min_mfe,
            "symbol_min_predicted_net_bps": args.symbol_min_predicted_net_bps,
        },
        "score": {
            "stop_loss_penalty_bps": args.stop_loss_penalty_bps,
            "loss_penalty_rate": args.loss_penalty_rate,
            "worst_trade_penalty_rate": args.worst_trade_penalty_rate,
        },
        "aggregate": aggregate,
        "artifacts": {
            "baseline_inventory_csv": str(args.out / "baseline_inventory.csv"),
            "causal_threshold_selections_csv": str(args.out / "causal_threshold_selections.csv"),
            "causal_calibration_frontiers_csv": str(args.out / "causal_calibration_frontiers.csv"),
            "causal_validation_fold_results_csv": str(args.out / "causal_validation_fold_results.csv"),
            "causal_validation_trades_csv": str(args.out / "causal_validation_trades.csv"),
        },
        "note": "Thresholds are chosen only from prior fold simulations, then frozen for the next validation fold. Research/paper output only.",
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({"aggregate": aggregate, "summary": str(args.out / "summary.json")}, indent=2, sort_keys=True))
    print(baseline_inventory.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate One4All/All4One validation optimization artifacts.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--candle-dir", type=Path, default=DEFAULT_CANDLES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--calibration-folds", type=int, default=1)
    parser.add_argument("--min-calibration-fills", type=int, default=3)
    parser.add_argument("--buy-thresholds", type=_float_grid, default=_float_grid("0.55,0.60,0.65,0.70,0.75,0.80,0.85"))
    parser.add_argument("--mfe-thresholds", type=_float_grid, default=_float_grid("0.65,0.70,0.75,0.80,0.85"))
    parser.add_argument("--stop-thresholds", type=_float_grid, default=_float_grid("0.60,0.70,0.75,0.80,0.85,0.90"))
    parser.add_argument("--min-predicted-net-bps-values", type=_float_grid, default=_float_grid("0,20,40,60,80,100"))
    parser.add_argument("--max-trades-per-day", type=int, default=None)
    parser.add_argument("--roundtrip-fee-bps", type=float, default=None)
    parser.add_argument("--block-vol-drawdown", action="store_true")
    parser.add_argument("--drawdown-rank-max", type=float, default=0.20)
    parser.add_argument("--volatility-rank-min", type=float, default=0.80)
    parser.add_argument("--exclude-symbols", type=_symbol_set, default="")
    parser.add_argument("--symbol-min-mfe", type=_symbol_float_map, default="")
    parser.add_argument("--symbol-min-predicted-net-bps", type=_symbol_float_map, default="")
    parser.add_argument("--stop-loss-penalty-bps", type=float, default=0.0)
    parser.add_argument("--loss-penalty-rate", type=float, default=0.10)
    parser.add_argument("--worst-trade-penalty-rate", type=float, default=3.0)
    args = parser.parse_args()
    if isinstance(args.exclude_symbols, str):
        args.exclude_symbols = _symbol_set(args.exclude_symbols)
    if isinstance(args.symbol_min_mfe, str):
        args.symbol_min_mfe = _symbol_float_map(args.symbol_min_mfe)
    if isinstance(args.symbol_min_predicted_net_bps, str):
        args.symbol_min_predicted_net_bps = _symbol_float_map(args.symbol_min_predicted_net_bps)
    run(args)


if __name__ == "__main__":
    main()
