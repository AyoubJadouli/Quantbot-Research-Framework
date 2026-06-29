from __future__ import annotations
from pathlib import Path
import subprocess
import sys


def test_architecture_check_script_passes() -> None:
    root = Path(__file__).resolve().parents[2]
    completed = subprocess.run([sys.executable, "scripts/architecture_check.py"], cwd=root, text=True, capture_output=True, check=False)
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_no_mainnet_order_endpoint_or_mode_in_source() -> None:
    root = Path(__file__).resolve().parents[2]
    source = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in (root / "src").rglob("*.py"))
    assert "/api/v3/order" not in source
    assert "api.binance.com" not in source
    assert "mainnet" not in source.lower()
