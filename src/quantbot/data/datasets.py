from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from quantbot.adapters.replay.recorder import read_events
from quantbot.data.features import FEATURE_COLUMNS, events_to_frame, feature_schema_hash
from quantbot.data.labels import triple_barrier_labels


def build_dataset(events_path: str | Path, out: str | Path, friction_bps: float = 30.0) -> dict[str, str]:
    outdir = Path(out)
    outdir.mkdir(parents=True, exist_ok=True)
    events = read_events(events_path)
    df = events_to_frame(events)
    labeled = triple_barrier_labels(df, friction_bps=friction_bps)
    csv_path = outdir / "dataset.csv"
    labeled.to_csv(csv_path, index=False)
    parquet_status = "NOT_RUN: pyarrow or fastparquet unavailable"
    parquet_path = outdir / "dataset.parquet"
    try:
        labeled.to_parquet(parquet_path, index=False)
        parquet_status = "written"
    except Exception:
        parquet_path = outdir / "dataset.parquet.NOT_WRITTEN"
        parquet_path.write_text(parquet_status, encoding="utf-8")
    dataset_hash = sha256(csv_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": 1,
        "events_path": str(events_path),
        "rows": int(len(labeled)),
        "feature_columns": FEATURE_COLUMNS,
        "feature_schema_hash": feature_schema_hash(),
        "dataset_hash": dataset_hash,
        "parquet_status": parquet_status,
    }
    manifest_path = outdir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return {"dataset_csv": str(csv_path), "manifest": str(manifest_path), "dataset_hash": dataset_hash, "parquet": str(parquet_path)}


def load_dataset(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)
