from __future__ import annotations

from pathlib import Path
import json
import shutil
import sqlite3
from typing import Any

TABLES = [
    "events", "signal_proposals", "order_intents", "decisions", "approved_paper_orders", "broker_events",
    "fills", "balances", "reservations", "reconciliations", "kill_switch_events", "supervisor_decisions",
    "model_versions", "run_metadata",
]

class SQLiteLedger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.migrate()

    def migrate(self) -> None:
        for table in TABLES:
            self.conn.execute(f"CREATE TABLE IF NOT EXISTS {table} (id TEXT PRIMARY KEY, created_at TEXT DEFAULT CURRENT_TIMESTAMP, payload TEXT NOT NULL)")  # nosec B608
        self.conn.commit()

    def append_json(self, table: str, record_id: str, payload: dict[str, Any]) -> None:
        if table not in TABLES:
            raise ValueError(f"unknown table {table}")
        raw = json.dumps(payload, sort_keys=True, default=str)
        with self.conn:
            self.conn.execute(f"INSERT OR IGNORE INTO {table} (id, payload) VALUES (?, ?)", (record_id, raw))  # nosec B608

    def latest(self, table: str, limit: int = 10) -> list[dict[str, Any]]:
        if table not in TABLES:
            raise ValueError(f"unknown table {table}")
        cur = self.conn.execute(f"SELECT id, created_at, payload FROM {table} ORDER BY created_at DESC LIMIT ?", (limit,))  # nosec B608
        return [{"id": rid, "created_at": created, "payload": json.loads(payload)} for rid, created, payload in cur.fetchall()]

    def counts(self) -> dict[str, int]:
        return {table: int(self.conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]) for table in TABLES}  # nosec B608

    def backup(self, dest: str | Path) -> Path:
        self.conn.commit()
        d = Path(dest); d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.path, d)
        return d

    def integrity_check(self) -> str:
        return str(self.conn.execute("PRAGMA integrity_check").fetchone()[0])
