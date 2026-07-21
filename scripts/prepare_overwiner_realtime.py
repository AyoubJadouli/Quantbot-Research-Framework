#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from quantbot.adapters.binance_public.klines import BinancePublicKlineClient
from quantbot.ml.overwiner_realtime import (
    OverWinerRealtimeConfig,
    RealtimePreparationError,
    prepare_overwiner_realtime_input,
    realtime_config_from_model_metadata,
    write_overwiner_realtime_input,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare a fail-closed OverWiner 10-pair/44-feature shadow-model input "
            "from Binance public one-minute klines. This command has no order path."
        )
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("labs/results/overwiner-realtime"),
        help="Directory receiving latest-input.npz and its authority manifest.",
    )
    parser.add_argument(
        "--model-metadata",
        type=Path,
        help=(
            "Frozen JSON metadata with symbols, feature_names/feature_columns, "
            "schema hashes, and history_length."
        ),
    )
    parser.add_argument(
        "--history-length",
        type=int,
        help="Fixed model sequence length; overrides metadata when explicitly supplied.",
    )
    parser.add_argument(
        "--max-staleness-seconds",
        type=float,
        default=90.0,
        help="Maximum age of the most recent completed one-minute candle.",
    )
    parser.add_argument(
        "--state-after-timestamp-ns",
        type=int,
        help="Last timestamp already consumed by a carried recurrent state.",
    )
    parser.add_argument(
        "--as-of",
        help="Optional timezone-aware ISO-8601 clock for deterministic replay/testing.",
    )
    return parser


def _as_of(value: str | None) -> datetime:
    if value is None:
        return datetime.now(UTC)
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("--as-of must include a UTC offset")
    return parsed.astimezone(UTC)


def _metadata_contract(raw: object) -> dict[str, object]:
    if not isinstance(raw, dict):
        raise RealtimePreparationError("model metadata must be a JSON object")
    nested = raw.get("realtime_input_contract", raw.get("input_contract"))
    if nested is None:
        return dict(raw)
    if not isinstance(nested, dict):
        raise RealtimePreparationError("model input contract must be a JSON object")
    contract = dict(nested)
    # Permit history_length to remain at the model-metadata top level while
    # keeping all ordered schema fields in the explicit input contract.
    if "history_length" not in contract and "history_length" in raw:
        contract["history_length"] = raw["history_length"]
    return contract


def _config(args: argparse.Namespace) -> OverWinerRealtimeConfig:
    if args.model_metadata is None:
        return OverWinerRealtimeConfig(
            history_length=args.history_length or 256,
            max_staleness_seconds=args.max_staleness_seconds,
            state_after_timestamp_ns=args.state_after_timestamp_ns,
        )
    raw: Any = json.loads(args.model_metadata.read_text(encoding="utf-8"))
    return realtime_config_from_model_metadata(
        _metadata_contract(raw),
        history_length=args.history_length,
        max_staleness_seconds=args.max_staleness_seconds,
        state_after_timestamp_ns=args.state_after_timestamp_ns,
    )


def main() -> int:
    args = _parser().parse_args()
    rejection_reason: str | None = None
    try:
        config = _config(args)
    except (OSError, json.JSONDecodeError, RealtimePreparationError, ValueError) as exc:
        # Force the normal preparation boundary to emit empty tensors and a
        # NO_TRADE manifest without performing a network request.
        config = OverWinerRealtimeConfig(expected_feature_schema_sha256="invalid_metadata")
        rejection_reason = f"model metadata rejected: {type(exc).__name__}"

    try:
        as_of = _as_of(args.as_of)
    except (TypeError, ValueError, OverflowError) as exc:
        # Invalid replay clocks also produce an auditable empty NO_TRADE artifact.
        # Invalidate the schema contract so this path never performs a network call.
        config = replace(config, expected_feature_schema_sha256="invalid_as_of")
        as_of = datetime.now(UTC)
        rejection_reason = f"as-of timestamp rejected: {type(exc).__name__}"

    result = prepare_overwiner_realtime_input(
        BinancePublicKlineClient(), config=config, as_of=as_of
    )
    if rejection_reason is not None:
        result = replace(result, reason=rejection_reason)
    tensor_path, manifest_path = write_overwiner_realtime_input(result, args.out)
    print(
        json.dumps(
            {
                "data_ready": result.data_ready,
                "operational_action": result.operational_action,
                "reason": result.reason,
                "latest_completed_timestamp_ns": result.latest_completed_timestamp_ns,
                "fixed_shape": list(result.fixed_model_input.shape),
                "stateful_shape": list(result.stateful_model_input.shape),
                "tensor": str(tensor_path),
                "manifest": str(manifest_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if result.data_ready else 2


if __name__ == "__main__":
    raise SystemExit(main())
