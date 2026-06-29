from __future__ import annotations

def digest_summary(summary: dict[str, object]) -> str:
    return f"mode={summary.get('mode')} orders={summary.get('orders')} return_bps={summary.get('total_return_bps')}"
