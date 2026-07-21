from __future__ import annotations

import gzip
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_FEATURES = (
    "spread_bps",
    "microprice_distance_bps",
    "imbalance_1",
    "imbalance_20",
    "log_bid_notional_20",
    "log_ask_notional_20",
    "mid_return_1s_bps",
    "mid_return_10s_bps",
    "order_flow_imbalance",
)


@dataclass(frozen=True)
class AegisFlowDatasetConfig:
    sequence_length: int = 120
    sample_stride_seconds: int = 60
    entry_ttl_minutes: int = 45
    horizon_hours: int = 4
    entry_offset_bps: float = 20.0
    take_profit_bps: float = 50.0
    stop_loss_bps: float = 30.0
    minimum_observation_hours: float = 24.0


def _open(path: Path):
    return (
        gzip.open(path, "rt", encoding="utf-8")
        if path.suffix == ".gz"
        else path.open(encoding="utf-8")
    )


def _depth_features(record: dict[str, Any]) -> dict[str, float | int | str] | None:
    bids = [(float(price), float(quantity)) for price, quantity in record.get("bids", [])]
    asks = [(float(price), float(quantity)) for price, quantity in record.get("asks", [])]
    if not bids or not asks or bids[0][0] <= 0 or asks[0][0] <= bids[0][0]:
        return None
    bid, bid_quantity = bids[0]
    ask, ask_quantity = asks[0]
    mid = (bid + ask) / 2.0

    def imbalance(levels: int) -> float:
        bid_depth = sum(quantity for _, quantity in bids[:levels])
        ask_depth = sum(quantity for _, quantity in asks[:levels])
        total = bid_depth + ask_depth
        return (bid_depth - ask_depth) / total if total else 0.0

    denominator = bid_quantity + ask_quantity
    microprice = (ask * bid_quantity + bid * ask_quantity) / denominator if denominator else mid
    return {
        "received_at_ns": int(record["received_at_ns"]),
        "symbol": str(record["symbol"]),
        "best_bid": bid,
        "best_ask": ask,
        "mid": mid,
        "spread_bps": (ask - bid) / mid * 10_000.0,
        "microprice_distance_bps": (microprice / mid - 1.0) * 10_000.0,
        "imbalance_1": imbalance(1),
        "imbalance_20": imbalance(20),
        "log_bid_notional_20": float(np.log1p(sum(price * qty for price, qty in bids[:20]))),
        "log_ask_notional_20": float(np.log1p(sum(price * qty for price, qty in asks[:20]))),
    }


def _read_records(paths: list[Path]) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    depth_rows: dict[str, list[dict[str, object]]] = {}
    trade_rows: dict[str, list[dict[str, object]]] = {}
    for path in paths:
        with _open(path) as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                symbol = str(record.get("symbol", ""))
                if record.get("kind") == "depth20":
                    features = _depth_features(record)
                    if features is not None:
                        depth_rows.setdefault(symbol, []).append(features)
                elif record.get("kind") == "agg_trade":
                    trade_rows.setdefault(symbol, []).append(
                        {
                            "received_at_ns": int(record["received_at_ns"]),
                            "price": float(record["price"]),
                            "buyer_is_maker": bool(record["buyer_is_maker"]),
                        }
                    )
    depths = {
        symbol: pd.DataFrame(rows).sort_values("received_at_ns")
        for symbol, rows in depth_rows.items()
        if rows
    }
    trades = {
        symbol: pd.DataFrame(rows).sort_values("received_at_ns")
        for symbol, rows in trade_rows.items()
        if rows
    }
    return depths, trades


def _one_second_frame(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame.index = pd.to_datetime(frame.pop("received_at_ns"), unit="ns", utc=True)
    frame = frame[~frame.index.duplicated(keep="last")]
    numeric = frame.drop(columns=["symbol"]).resample("1s").last().ffill(limit=2).dropna()
    numeric["mid_return_1s_bps"] = numeric["mid"].pct_change().fillna(0.0) * 10_000.0
    numeric["mid_return_10s_bps"] = numeric["mid"].pct_change(10).fillna(0.0) * 10_000.0
    numeric["order_flow_imbalance"] = numeric["imbalance_20"].diff().fillna(0.0)
    return numeric


def build_dataset(
    paths: list[Path],
    output: Path,
    config: AegisFlowDatasetConfig,
) -> dict[str, Any]:
    depths, trades = _read_records(paths)
    if not depths:
        raise ValueError("no depth20 records found")
    symbols = sorted(depths)
    feature_names = list(BASE_FEATURES) + [f"symbol_{symbol}" for symbol in symbols]
    features: list[np.ndarray] = []
    decision_times: list[int] = []
    symbol_ids: list[int] = []
    entry_filled: list[int] = []
    outcome_class: list[int] = []
    timeout_bps: list[float] = []
    mfe_bps: list[float] = []
    mae_bps: list[float] = []

    for symbol_id, symbol in enumerate(symbols):
        frame = _one_second_frame(depths[symbol])
        if frame.empty:
            continue
        observation_hours = (frame.index[-1] - frame.index[0]).total_seconds() / 3600.0
        if observation_hours < config.minimum_observation_hours:
            continue
        trade_frame = trades.get(symbol, pd.DataFrame())
        trade_ns = (
            trade_frame["received_at_ns"].to_numpy(dtype=np.int64)
            if not trade_frame.empty
            else np.array([], dtype=np.int64)
        )
        trade_prices = (
            trade_frame["price"].to_numpy(dtype=float)
            if not trade_frame.empty
            else np.array([], dtype=float)
        )
        sell_aggressor = (
            trade_frame["buyer_is_maker"].to_numpy(dtype=bool)
            if not trade_frame.empty
            else np.array([], dtype=bool)
        )
        frame_ns = frame.index.view("int64")
        matrix = frame[list(BASE_FEATURES)].to_numpy(dtype=np.float32)
        one_hot = np.zeros((len(frame), len(symbols)), dtype=np.float32)
        one_hot[:, symbol_id] = 1.0
        matrix = np.concatenate([matrix, one_hot], axis=1)
        stride = max(1, config.sample_stride_seconds)
        horizon_seconds = config.horizon_hours * 3600
        final_index = len(frame) - horizon_seconds
        for index in range(config.sequence_length - 1, final_index, stride):
            sequence = matrix[index - config.sequence_length + 1 : index + 1]
            if not np.isfinite(sequence).all():
                continue
            decision_ns = int(frame_ns[index])
            mid = float(frame.iloc[index]["mid"])
            entry_price = mid * (1.0 - config.entry_offset_bps / 10_000.0)
            entry_deadline_ns = decision_ns + config.entry_ttl_minutes * 60 * 1_000_000_000
            left = int(np.searchsorted(trade_ns, decision_ns, side="right"))
            right = int(np.searchsorted(trade_ns, entry_deadline_ns, side="right"))
            candidates = np.flatnonzero(
                sell_aggressor[left:right] & (trade_prices[left:right] <= entry_price)
            )
            filled = bool(len(candidates))
            outcome = 2
            timeout_return = 0.0
            favorable = 0.0
            adverse = 0.0
            if filled:
                fill_ns = int(trade_ns[left + int(candidates[0])])
                fill_index = int(np.searchsorted(frame_ns, fill_ns, side="left"))
                horizon_index = min(len(frame), fill_index + horizon_seconds + 1)
                future_bids = frame["best_bid"].to_numpy(dtype=float)[fill_index:horizon_index]
                if len(future_bids) < horizon_seconds:
                    continue
                target = entry_price * (1.0 + config.take_profit_bps / 10_000.0)
                stop = entry_price * (1.0 - config.stop_loss_bps / 10_000.0)
                target_hits = np.flatnonzero(future_bids >= target)
                stop_hits = np.flatnonzero(future_bids <= stop)
                first_target = int(target_hits[0]) if len(target_hits) else horizon_seconds + 1
                first_stop = int(stop_hits[0]) if len(stop_hits) else horizon_seconds + 1
                outcome = 0 if first_target < first_stop else 1 if first_stop < first_target else 2
                timeout_return = (float(future_bids[-1]) / entry_price - 1.0) * 10_000.0
                favorable = max(0.0, (float(future_bids.max()) / entry_price - 1.0) * 10_000.0)
                adverse = max(0.0, (1.0 - float(future_bids.min()) / entry_price) * 10_000.0)
            features.append(sequence)
            decision_times.append(decision_ns)
            symbol_ids.append(symbol_id)
            entry_filled.append(int(filled))
            outcome_class.append(outcome)
            timeout_bps.append(timeout_return)
            mfe_bps.append(favorable)
            mae_bps.append(adverse)

    if len(features) < 300:
        raise ValueError(
            f"only {len(features)} labeled samples; record at least "
            f"{config.minimum_observation_hours:g} hours per pair and preserve four-hour futures"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        features=np.stack(features).astype(np.float32),
        decision_time_ns=np.asarray(decision_times, dtype=np.int64),
        symbol_id=np.asarray(symbol_ids, dtype=np.int16),
        entry_filled=np.asarray(entry_filled, dtype=np.int8),
        outcome_class=np.asarray(outcome_class, dtype=np.int8),
        timeout_bps=np.asarray(timeout_bps, dtype=np.float32),
        mfe_bps=np.asarray(mfe_bps, dtype=np.float32),
        mae_bps=np.asarray(mae_bps, dtype=np.float32),
    )
    metadata = {
        "research_only": True,
        "source_files": [str(path) for path in paths],
        "symbols": symbols,
        "feature_names": feature_names,
        "samples": len(features),
        "filled_samples": int(sum(entry_filled)),
        "config": asdict(config),
        "labels": {"take_profit_first": 0, "stop_first": 1, "timeout": 2},
        "warning": (
            "Trade-through fill labels are conservative approximations, not exact queue position."
        ),
    }
    output.with_suffix(output.suffix + ".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata
