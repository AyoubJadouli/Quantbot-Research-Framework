from __future__ import annotations
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any
import yaml

@dataclass(frozen=True)
class AssetScreen:
    asset: str
    status: str
    stablecoin_status: str
    authority: str
    reason: str
    evidence_reference: str
    prohibited_activity_flags: tuple[str, ...]

@dataclass(frozen=True)
class ScreeningFile:
    version: int
    source_authority: str
    screening_date: date
    review_expiry: date
    assets: dict[str, AssetScreen]


def load_screening(path: str | Path) -> ScreeningFile:
    data: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    assets = {
        asset: AssetScreen(
            asset=asset,
            status=str(item.get("status", "missing")),
            stablecoin_status=str(item.get("stablecoin_status", "unknown")),
            authority=str(item.get("authority", "")),
            reason=str(item.get("reason", "")),
            evidence_reference=str(item.get("evidence_reference", "")),
            prohibited_activity_flags=tuple(item.get("prohibited_activity_flags", []) or []),
        )
        for asset, item in (data.get("assets", {}) or {}).items()
    }
    return ScreeningFile(
        version=int(data.get("version", 0)),
        source_authority=str(data.get("source_authority", "")),
        screening_date=date.fromisoformat(str(data.get("screening_date"))),
        review_expiry=date.fromisoformat(str(data.get("review_expiry"))),
        assets=assets,
    )
