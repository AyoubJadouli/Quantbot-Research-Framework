from __future__ import annotations
from contextlib import suppress
from dataclasses import dataclass, asdict, field
from pathlib import Path
import json
from typing import Any

@dataclass
class BacktestResult:
    summary: dict[str, Any]
    equity: list[dict[str, Any]] = field(default_factory=list)
    orders: list[dict[str, Any]] = field(default_factory=list)
    fills: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    abstentions: list[dict[str, Any]] = field(default_factory=list)

    def write(
        self,
        out: str | Path,
        include_detail_json: bool = True,
        include_csv: bool = True,
    ) -> dict[str, str]:
        p = Path(out); p.mkdir(parents=True, exist_ok=True)
        paths = {}
        names = ['summary','equity','orders','fills','decisions','abstentions'] if include_detail_json else ['summary']
        for name in names:
            path = p / f'{name}.json'
            payload = getattr(self, name)
            path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding='utf-8')
            paths[name] = str(path)
        if include_csv:
            with suppress(Exception):
                import pandas as pd

                pd.DataFrame(self.equity).to_csv(p / 'equity.csv', index=False)
                pd.DataFrame(self.orders).to_csv(p / 'orders.csv', index=False)
        return paths
